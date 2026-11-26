"""
Chatbot orchestration for the Smart Legal Advice Chatbot.

This module is the meeting point of the project's five AI/data modules:

    nlp.py               -> preprocessing, keywords, TF-IDF, cosine similarity
    semantic_network.py  -> concept graph and activation spreading
    reasoning.py         -> rule-based reasoning, confidence and fallback policy
    knowledge_base.json  -> curated Indian legal question/answer records
    app.py               -> Flask REST API (calls this class)

The orchestration is deliberately thin: no legal answer is hard-coded here.
Answers always come from knowledge_base.json, and the decision to answer,
clarify or fall back is made by reasoning.py.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import Counter, OrderedDict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

APP_VERSION = "1.0.0"

DISCLAIMER = (
    "This chatbot provides general legal information for educational purposes only. "
    "It does not provide professional legal advice. Please consult a qualified lawyer "
    "for advice regarding your specific legal situation."
)

MAX_MESSAGE_LENGTH = 1000
MAX_SESSION_ID_LENGTH = 128
CONTEXT_TURNS = 4          # answers retained per conversation
MAX_SESSIONS = 500         # bounded in-memory session store
MIN_KB_RECORDS = 100       # expected corpus size for this project

# ---------------------------------------------------------------------------
# Category catalogue
#
# Category names are the canonical values used inside knowledge_base.json.
# The frontend also uses the ids below to choose icons and colours.
# ---------------------------------------------------------------------------

CATEGORY_CATALOGUE: List[Dict[str, str]] = [
    {
        "id": "constitution",
        "name": "Constitution & Fundamental Rights",
        "description": "Equality, freedom, constitutional remedies and the basic structure of your rights.",
        "act_name": "Constitution of India, 1950",
        "source_url": "https://www.indiacode.nic.in/",
        "starter_question": "What are my fundamental rights under the Constitution of India?",
    },
    {
        "id": "consumer-protection",
        "name": "Consumer Protection Act, 2019",
        "description": "Consumer rights, unfair trade practices, refunds and complaint remedies.",
        "act_name": "Consumer Protection Act, 2019",
        "source_url": "https://consumerhelpline.gov.in/",
        "starter_question": "What are my rights as a consumer under the Consumer Protection Act, 2019?",
    },
    {
        "id": "information-technology",
        "name": "Information Technology Act, 2000",
        "description": "Electronic records, digital signatures, intermediary duties and cyber offences.",
        "act_name": "Information Technology Act, 2000",
        "source_url": "https://www.indiacode.nic.in/",
        "starter_question": "What does the Information Technology Act, 2000 cover?",
    },
    {
        "id": "bharatiya-nyaya-sanhita",
        "name": "Bharatiya Nyaya Sanhita, 2023",
        "description": "Core criminal offences, punishments and general principles of criminal law.",
        "act_name": "Bharatiya Nyaya Sanhita, 2023",
        "source_url": "https://www.indiacode.nic.in/",
        "starter_question": "What is the Bharatiya Nyaya Sanhita, 2023?",
    },
    {
        "id": "bharatiya-nagarik-suraksha-sanhita",
        "name": "Bharatiya Nagarik Suraksha Sanhita, 2023",
        "description": "FIRs, investigation, arrest, bail and everyday criminal procedure.",
        "act_name": "Bharatiya Nagarik Suraksha Sanhita, 2023",
        "source_url": "https://www.indiacode.nic.in/",
        "starter_question": "How do I file an FIR under the Bharatiya Nagarik Suraksha Sanhita, 2023?",
    },
    {
        "id": "cybercrime",
        "name": "Cybercrime & Online Fraud",
        "description": "UPI fraud, phishing, identity theft, hacking and where to report a cyber incident.",
        "act_name": "Information Technology Act, 2000 & Bharatiya Nyaya Sanhita, 2023",
        "source_url": "https://www.cybercrime.gov.in/",
        "starter_question": "I think I am a victim of online fraud. What should I do?",
    },
    {
        "id": "womens-rights",
        "name": "Women's Legal Rights",
        "description": "Dignity, workplace safety, protection from harassment, maintenance and support.",
        "act_name": "Multiple Acts protecting women's rights",
        "source_url": "https://www.indiacode.nic.in/",
        "starter_question": "What legal protection is available against workplace sexual harassment?",
    },
    {
        "id": "motor-vehicles",
        "name": "Motor Vehicles Act, 1988",
        "description": "Licences, traffic penalties, insurance and compensation after road accidents.",
        "act_name": "Motor Vehicles Act, 1988",
        "source_url": "https://www.indiacode.nic.in/",
        "starter_question": "What is the penalty for driving without a valid licence?",
    },
    {
        "id": "right-to-information",
        "name": "Right to Information Act, 2005",
        "description": "How to request public information, timelines, fees and the appeal process.",
        "act_name": "Right to Information Act, 2005",
        "source_url": "https://rtionline.gov.in/",
        "starter_question": "How do I file a Right to Information application?",
    },
    {
        "id": "employment-labour",
        "name": "Employment & Labour Laws",
        "description": "Wages, provident fund, working conditions and workplace grievance remedies.",
        "act_name": "Applicable central and state labour laws",
        "source_url": "https://www.indiacode.nic.in/",
        "starter_question": "What are my rights if my employer does not pay my salary?",
    },
]

CATEGORY_NAMES = {category["name"] for category in CATEGORY_CATALOGUE}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ChatbotError(Exception):
    """Base class for recoverable chatbot failures."""


class ChatbotNotReady(ChatbotError):
    """Raised when the NLP/reasoning pipeline could not be initialised."""


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def _utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp with a trailing Z."""
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _clean_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _normalise_keywords(value: Any) -> List[str]:
    """Accept a list or comma-separated string and return unique lowercase keywords."""
    if isinstance(value, str):
        raw_items = value.replace(";", ",").split(",")
    elif isinstance(value, list):
        raw_items = value
    else:
        raw_items = []

    keywords: List[str] = []
    seen = set()
    for item in raw_items:
        if not isinstance(item, str):
            continue
        keyword = item.strip().lower()
        if not keyword or keyword in seen:
            continue
        seen.add(keyword)
        keywords.append(keyword)
    return keywords


def _is_http_url(value: str) -> bool:
    return isinstance(value, str) and value.startswith(("http://", "https://"))


# ---------------------------------------------------------------------------
# Chatbot engine
# ---------------------------------------------------------------------------

class ChatbotEngine:
    """Loads the knowledge base and orchestrates the AI pipeline."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self.base_dir = Path(base_dir) if base_dir else Path(__file__).resolve().parent
        self.knowledge_base_path = self.base_dir / "knowledge_base.json"

        self.records: List[Dict[str, Any]] = []
        self.records_by_id: Dict[str, Dict[str, Any]] = {}
        self.categories: List[Dict[str, Any]] = [
            {
                **category,
                "question_count": 0,
            }
            for category in CATEGORY_CATALOGUE
        ]

        self.nlp = None
        self.semantic_network = None
        self.reasoning = None

        self._initialised = False
        self._init_error = ""
        self._init_lock = threading.Lock()
        self._started_at = time.time()
        self._skipped_records = 0

        # Bounded, thread-safe conversation memory. The key is a session id and
        # the value is a short deque of recent answers.
        self._contexts: "OrderedDict[str, deque]" = OrderedDict()
        self._context_lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------

    @property
    def ready(self) -> bool:
        return self._initialised

    @property
    def init_error(self) -> str:
        return self._init_error

    def initialize(self) -> bool:
        """
        Load the KB and build the NLP, semantic-network and reasoning objects.

        Failure is deliberately non-fatal: the Flask server can still start and
        /api/health can explain what is missing, which is much friendlier than a
        stack trace during a classroom demo.
        """
        with self._init_lock:
            if self._initialised:
                return True

            try:
                self._load_knowledge_base()

                # Imported here so app.py can start (and report a useful health
                # status) even while the AI modules are still being built.
                from nlp import NLPEngine  # noqa: WPS433 (local import is intentional)
                from reasoning import ReasoningEngine  # noqa: WPS433
                from semantic_network import SemanticNetwork  # noqa: WPS433

                self.nlp = NLPEngine(self.records)
                self._call_initialise(self.nlp, "NLP engine")

                self.semantic_network = SemanticNetwork(self.records)
                self._call_initialise(self.semantic_network, "semantic network")

                self.reasoning = ReasoningEngine(self.records, self.categories)
                self._call_initialise(self.reasoning, "reasoning engine")

            except Exception as exc:  # noqa: BLE001 - we surface the reason via /api/health
                self._init_error = str(exc)
                self.nlp = None
                self.semantic_network = None
                self.reasoning = None
                LOGGER.error("Chatbot initialisation failed: %s", exc)
                return False

            self._init_error = ""
            self._initialised = True
            LOGGER.info(
                "Chatbot ready: %d records across %d categories.",
                len(self.records),
                len([c for c in self.categories if c["question_count"] > 0]),
            )
            return True

    @staticmethod
    def _call_initialise(component: Any, label: str) -> None:
        """Call component.initialize() when the component provides one."""
        initialise = getattr(component, "initialize", None)
        if callable(initialise):
            initialise()

    def _require_ready(self) -> None:
        if not self._initialised:
            raise ChatbotNotReady(
                "The chatbot is not ready. "
                + (self._init_error or "Run the backend setup steps in README.md and restart the server.")
            )

    # -- knowledge base ----------------------------------------------------

    def _load_knowledge_base(self) -> None:
        """Read and validate knowledge_base.json into normalised records."""
        if not self.knowledge_base_path.is_file():
            raise FileNotFoundError(
                "knowledge_base.json was not found at "
                f"{self.knowledge_base_path}. Create the knowledge base and restart the server."
            )

        try:
            with self.knowledge_base_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"knowledge_base.json is not valid JSON: line {exc.lineno}, column {exc.colno}."
            ) from exc

        if isinstance(payload, dict):
            payload = (
                payload.get("records")
                or payload.get("questions")
                or payload.get("knowledge_base")
                or []
            )
        if not isinstance(payload, list):
            raise ValueError("knowledge_base.json must contain a JSON array of records.")

        records: List[Dict[str, Any]] = []
        by_id: Dict[str, Dict[str, Any]] = {}
        skipped = 0

        for index, raw in enumerate(payload, start=1):
            record, reason = self._normalise_record(raw, index)
            if record is None:
                skipped += 1
                LOGGER.warning("Skipping knowledge-base record %d: %s", index, reason)
                continue
            if record["id"] in by_id:
                skipped += 1
                LOGGER.warning(
                    "Skipping duplicate knowledge-base id %r at record %d.",
                    record["id"],
                    index,
                )
                continue
            records.append(record)
            by_id[record["id"]] = record

        if not records:
            raise ValueError(
                "No valid records were loaded from knowledge_base.json. "
                "Each record needs id, question, answer, category, keywords, act_name and source_url."
            )
        if len(records) < MIN_KB_RECORDS:
            LOGGER.warning(
                "Knowledge base has %d records; the project target is at least %d.",
                len(records),
                MIN_KB_RECORDS,
            )

        counts = Counter(record["category"] for record in records)
        for category in self.categories:
            category["question_count"] = counts.get(category["name"], 0)

        self.records = records
        self.records_by_id = by_id
        self._skipped_records = skipped
        LOGGER.info("Loaded %d knowledge-base records (skipped %d).", len(records), skipped)

    def _normalise_record(self, raw: Any, index: int):
        """Validate one JSON record. Returns (record, error_reason)."""
        if not isinstance(raw, dict):
            return None, "record is not a JSON object"

        record_id = _clean_text(raw.get("id"))
        question = _clean_text(raw.get("question"))
        answer = _clean_text(raw.get("answer"))
        category = _clean_text(raw.get("category"))
        act_name = _clean_text(raw.get("act_name"))
        source_url = _clean_text(raw.get("source_url"))
        keywords = _normalise_keywords(raw.get("keywords"))

        if not record_id:
            return None, "missing id"
        if not question:
            return None, "missing question"
        if not answer:
            return None, "missing answer"
        if not category:
            return None, "missing category"
        if category not in CATEGORY_NAMES:
            return None, f"unknown category {category!r}"
        if not act_name:
            return None, "missing act_name"
        if not _is_http_url(source_url):
            return None, "source_url must start with http:// or https://"
        if not keywords:
            return None, "keywords must be a non-empty list"

        record: Dict[str, Any] = {
            "id": record_id,
            "question": question,
            "answer": answer,
            "category": category,
            "keywords": keywords,
            "act_name": act_name,
            "source_url": source_url,
        }

        # Optional, verifiable metadata. These are passed through only when the
        # knowledge base actually contains a value.
        for optional_field in ("section", "effective_date", "note"):
            value = _clean_text(raw.get(optional_field))
            if value:
                record[optional_field] = value

        return record, ""

    # -- read endpoints ----------------------------------------------------

    def get_categories(self) -> List[Dict[str, Any]]:
        """Return category metadata with live question counts."""
        return [dict(category) for category in self.categories]

    def category_exists(self, value: str) -> bool:
        return self.resolve_category_name(value) is not None

    def resolve_category_name(self, value: str) -> Optional[str]:
        """Accept an id, exact name, or loose name (case/space/hyphen insensitive)."""
        if not isinstance(value, str):
            return None
        needle = value.strip().lower().replace("_", " ").replace("-", " ")
        if not needle:
            return None
        for category in self.categories:
            candidates = {
                category["id"].lower(),
                category["id"].lower().replace("-", " "),
                category["name"].lower(),
                category["name"].lower().replace("&", "and"),
            }
            if needle in candidates:
                return category["name"]
        return None

    def get_sample_questions(
        self, category: Optional[str] = None, limit: int = 30
    ) -> List[Dict[str, Any]]:
        """
        Return sample questions. Without a category filter the selection is
        round-robin across categories so every practice area is represented.
        """
        limit = max(1, min(int(limit), 100))
        category_name = self.resolve_category_name(category) if category else None

        if category:
            pool = [r for r in self.records if r["category"] == category_name]
            return [self._question_item(record) for record in pool[:limit]]

        groups: "OrderedDict[str, List[Dict[str, Any]]]" = OrderedDict(
            (item["name"], []) for item in self.categories
        )
        for record in self.records:
            groups[record["category"]].append(record)

        picked: List[Dict[str, Any]] = []
        index = 0
        while len(picked) < limit:
            added = False
            for records in groups.values():
                if index < len(records):
                    picked.append(records[index])
                    added = True
                    if len(picked) >= limit:
                        break
            if not added:
                break
            index += 1

        return [self._question_item(record) for record in picked]

    @staticmethod
    def _question_item(record: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": record["id"],
            "question": record["question"],
            "category": record["category"],
            "act_name": record["act_name"],
            "source_url": record["source_url"],
        }

    def search(
        self, query_text: str, category: Optional[str] = None, limit: int = 10
    ) -> List[Dict[str, Any]]:
        """Rank knowledge-base questions against a free-text search query."""
        self._require_ready()

        text = _clean_text(query_text)
        if len(text) < 2:
            raise ChatbotError("The search query must contain at least two characters.")
        limit = max(1, min(int(limit), 50))
        category_name = self.resolve_category_name(category) if category else None

        scored = self.nlp.search(text, top_k=max(limit * 4, 20))
        results: List[Dict[str, Any]] = []

        for item in scored:
            record = item.record
            if category_name and record["category"] != category_name:
                continue
            similarity = float(getattr(item, "similarity", 0.0) or 0.0)
            if similarity <= 0:
                continue
            results.append(
                {
                    "id": record["id"],
                    "question": record["question"],
                    "category": record["category"],
                    "act_name": record["act_name"],
                    "source_url": record["source_url"],
                    "similarity": round(similarity, 4),
                }
            )
            if len(results) >= limit:
                break

        return results

    # -- conversation ------------------------------------------------------

    def answer(self, message: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Run the full pipeline for one user message and return the API payload.

        Pipeline:
            preprocess -> TF-IDF retrieval -> semantic activation ->
            rule-based decision -> response composition -> context update
        """
        self._require_ready()

        text = _clean_text(message)
        if not text:
            raise ChatbotError("Please provide a non-empty legal question.")
        if len(text) > MAX_MESSAGE_LENGTH:
            raise ChatbotError(
                f"Your question is too long. Please keep it under {MAX_MESSAGE_LENGTH} characters."
            )

        sid = self._normalise_session_id(session_id)
        context = self._context_snapshot(sid)

        try:
            processed = self.nlp.process(text)
            ranked = self.nlp.rank(processed, top_k=10)
            semantic = self.semantic_network.analyze(
                tokens=processed.filtered_tokens or processed.tokens,
                lemmas=processed.lemmas,
                keywords=processed.keywords,
            )
            decision = self.reasoning.evaluate(
                query=processed,
                ranked=ranked,
                semantic=semantic,
                context=context,
            )
        except ChatbotError:
            raise
        except Exception as exc:  # noqa: BLE001 - convert library errors to a clean API error
            LOGGER.exception("The NLP pipeline failed while answering a question.")
            raise ChatbotError(
                "The language-processing pipeline could not analyse that question. "
                "Please try a different wording."
            ) from exc

        intent = getattr(decision, "intent", "legal_query")

        if intent in {"greeting", "thanks", "help", "about", "identity"}:
            return self._build_intent_response(sid, decision)

        if getattr(decision, "fallback", True) or getattr(decision, "record", None) is None:
            return self._build_fallback_response(sid, decision, processed)

        return self._build_legal_response(sid, decision, processed, context)

    def _build_legal_response(
        self,
        session_id: str,
        decision: Any,
        processed: Any,
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        record = decision.record
        confidence = round(float(getattr(decision, "confidence", 0.0) or 0.0), 4)
        similarity = round(float(getattr(decision, "similarity", 0.0) or 0.0), 4)
        related = list(getattr(decision, "related_concepts", []) or [])
        suggestions = self._clean_suggestions(
            getattr(decision, "suggestions", None), record, limit=4
        )

        response: Dict[str, Any] = {
            "session_id": session_id,
            "reply": record["answer"],
            "intent": "legal_query",
            "category": record["category"],
            "act_name": record["act_name"],
            "source_url": record["source_url"],
            "confidence": confidence,
            "similarity": similarity,
            "matched_question": record["question"],
            "related_concepts": related[:8],
            "fallback": False,
            "clarification": "",
            "suggestions": suggestions,
            "disclaimer": DISCLAIMER,
            "timestamp": _utc_timestamp(),
        }

        if record.get("section"):
            response["section"] = record["section"]
        if record.get("effective_date"):
            response["effective_date"] = record["effective_date"]

        self._remember_turn(
            session_id,
            {
                "question": record["question"],
                "user_message": processed.original,
                "record_id": record["id"],
                "category": record["category"],
                "keywords": list(processed.keywords)[:10],
                "intent": "legal_query",
                "confidence": confidence,
                "follow_up_used": bool(context.get("last_category")),
            },
        )
        return response

    def _build_fallback_response(
        self, session_id: str, decision: Any, processed: Any
    ) -> Dict[str, Any]:
        clarification = _clean_text(getattr(decision, "clarification", ""))
        confidence = round(float(getattr(decision, "confidence", 0.0) or 0.0), 4)
        similarity = round(float(getattr(decision, "similarity", 0.0) or 0.0), 4)
        related = list(getattr(decision, "related_concepts", []) or [])

        if clarification:
            reply = clarification
        else:
            reply = (
                "I could not confidently match that question to a verified topic in my "
                "legal knowledge base, and I would rather not give you an unrelated law. "
                "Could you add a little more detail, or choose one of the questions below?"
            )

        return {
            "session_id": session_id,
            "reply": reply,
            "intent": "unknown",
            "category": "",
            "act_name": "",
            "source_url": "",
            "confidence": confidence,
            "similarity": similarity,
            "matched_question": "",
            "related_concepts": related[:8],
            "fallback": True,
            "clarification": clarification,
            "suggestions": self._clean_suggestions(
                getattr(decision, "suggestions", None), None, limit=4
            ),
            "disclaimer": DISCLAIMER,
            "timestamp": _utc_timestamp(),
        }

    def _build_intent_response(self, session_id: str, decision: Any) -> Dict[str, Any]:
        intent = getattr(decision, "intent", "greeting")
        replies = {
            "greeting": (
                "Namaste! I am the Smart Legal Assistant. I explain basic Indian law in simple "
                "English and point you to the Act and an official government source.\n\n"
                "What would you like to understand today?"
            ),
            "thanks": (
                "You are welcome. I am glad the information was useful. "
                "If you have another question about basic Indian law, ask me any time."
            ),
            "help": (
                "I can help with fundamental rights, consumer complaints, the IT Act, criminal "
                "law under the BNS and BNSS, cybercrime, women's legal rights, motor vehicles, "
                "RTI and employment issues. Ask your question in simple English, for example: "
                "\"How do I file a consumer complaint?\""
            ),
            "about": (
                "I am an AI-based educational project built with Python Flask, NLTK, TF-IDF, "
                "cosine similarity, a semantic network and rule-based reasoning. My answers come "
                "from a curated JSON knowledge base of Indian legal information. I am not a "
                "lawyer and I do not provide professional legal advice."
            ),
            "identity": (
                "I am a software assistant, not a lawyer, and I cannot represent you or give "
                "professional legal advice. I can explain general Indian legal information for "
                "educational purposes; for your specific situation please consult a qualified lawyer."
            ),
        }

        suggestions = [
            item["question"] for item in self.get_sample_questions(limit=4)
        ]

        return {
            "session_id": session_id,
            "reply": replies.get(intent, replies["greeting"]),
            "intent": intent,
            "category": "",
            "act_name": "",
            "source_url": "",
            "confidence": None,
            "similarity": None,
            "matched_question": "",
            "related_concepts": [],
            "fallback": False,
            "clarification": "",
            "suggestions": suggestions,
            "disclaimer": DISCLAIMER,
            "timestamp": _utc_timestamp(),
        }

    # -- suggestions -------------------------------------------------------

    def _clean_suggestions(
        self,
        suggestions: Any,
        matched_record: Optional[Dict[str, Any]],
        limit: int = 4,
    ) -> List[str]:
        """Normalise suggestions and never repeat the question just answered."""
        cleaned: List[str] = []
        seen = set()
        excluded = matched_record["question"].strip().lower() if matched_record else ""

        if isinstance(suggestions, (list, tuple)):
            for item in suggestions:
                if isinstance(item, dict):
                    item = item.get("question", "")
                if not isinstance(item, str):
                    continue
                text = item.strip()
                key = text.lower()
                if not text or key == excluded or key in seen:
                    continue
                seen.add(key)
                cleaned.append(text)
                if len(cleaned) >= limit:
                    return cleaned

        # Fill with related questions from the same category first, then from
        # the rest of the corpus. This keeps follow-up options genuinely useful.
        if matched_record:
            same_category = [
                r
                for r in self.records
                if r["category"] == matched_record["category"]
                and r["id"] != matched_record["id"]
            ]
            others = [
                r
                for r in self.records
                if r["category"] != matched_record["category"]
            ]
            for record in same_category + others:
                text = record["question"]
                key = text.strip().lower()
                if key == excluded or key in seen:
                    continue
                seen.add(key)
                cleaned.append(text)
                if len(cleaned) >= limit:
                    return cleaned

        # Final fallback for early-boot or filtered corpora.
        for item in self.get_sample_questions(limit=limit * 2):
            text = item["question"]
            key = text.strip().lower()
            if key == excluded or key in seen:
                continue
            seen.add(key)
            cleaned.append(text)
            if len(cleaned) >= limit:
                break

        return cleaned

    # -- conversation memory ----------------------------------------------

    def _normalise_session_id(self, session_id: Optional[str]) -> str:
        if session_id is None or session_id == "":
            return str(uuid.uuid4())
        if not isinstance(session_id, str):
            raise ChatbotError("session_id must be a string.")
        sid = session_id.strip()
        if not sid:
            return str(uuid.uuid4())
        if len(sid) > MAX_SESSION_ID_LENGTH:
            raise ChatbotError(
                f"session_id must be at most {MAX_SESSION_ID_LENGTH} characters long."
            )
        return sid

    def _context_snapshot(self, session_id: str) -> Dict[str, Any]:
        with self._context_lock:
            turns = list(self._contexts.get(session_id, ()))
        if not turns:
            return {
                "last_category": "",
                "last_record_id": "",
                "last_question": "",
                "last_keywords": [],
                "turn_count": 0,
            }
        last = turns[-1]
        return {
            "last_category": last.get("category", ""),
            "last_record_id": last.get("record_id", ""),
            "last_question": last.get("question", ""),
            "last_keywords": list(last.get("keywords", [])),
            "turn_count": len(turns),
        }

    def _remember_turn(self, session_id: str, turn: Dict[str, Any]) -> None:
        with self._context_lock:
            history = self._contexts.get(session_id)
            if history is None:
                history = deque(maxlen=CONTEXT_TURNS)
                self._contexts[session_id] = history
            history.append(turn)
            self._contexts.move_to_end(session_id)
            while len(self._contexts) > MAX_SESSIONS:
                self._contexts.popitem(last=False)

    def clear_context(self, session_id: str) -> None:
        with self._context_lock:
            self._contexts.pop(session_id, None)

    # -- health ------------------------------------------------------------

    def get_health(self) -> Dict[str, Any]:
        components = {
            "knowledge_base": bool(self.records),
            "nlp": self.nlp is not None,
            "semantic_network": self.semantic_network is not None,
            "reasoning": self.reasoning is not None,
        }
        active_categories = len(
            [category for category in self.categories if category["question_count"] > 0]
        )
        with self._context_lock:
            active_sessions = len(self._contexts)

        payload: Dict[str, Any] = {
            "status": "ok" if self._initialised else "degraded",
            "api": "ok",
            "version": APP_VERSION,
            "ready": self._initialised,
            "kb_records": len(self.records),
            "kb_skipped_records": self._skipped_records,
            "categories": len(self.categories),
            "categories_with_records": active_categories,
            "components": components,
            "active_sessions": active_sessions,
            "uptime_seconds": round(time.time() - self._started_at, 1),
            "timestamp": _utc_timestamp(),
        }

        if self._initialised and self.nlp is not None:
            stats = getattr(self.nlp, "stats", None)
            if callable(stats):
                try:
                    payload["nlp"] = stats()
                except Exception:  # noqa: BLE001 - diagnostics must never break health
                    LOGGER.debug("Could not collect NLP stats.", exc_info=True)

        if not self._initialised:
            payload["error"] = self._init_error or "The chatbot engine is not initialised."
            payload["hint"] = (
                "Install requirements, download the NLTK datasets and make sure "
                "knowledge_base.json is present, then restart the backend."
            )

        return payload
