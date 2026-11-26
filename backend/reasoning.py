"""
Rule-based reasoning and answer policy for the Smart Legal Advice Chatbot.

``nlp.py`` retrieves records with TF-IDF/cosine and keyword evidence, while
``semantic_network.py`` adds concept-level evidence. This module combines that
evidence, applies transparent rules, and decides whether to answer, clarify or
fall back. Answers are never generated here: the selected record's ``answer``
comes directly from ``knowledge_base.json``, so no section, penalty or remedy
can be invented.

Confidence fusion
-----------------
    confidence = 0.55 * combined_similarity
               + 0.20 * keyword_overlap
               + 0.15 * semantic_network_score
               + 0.10 * intent_prior
               + small rule bonuses (explicit category, domain, context)

Guard rails lower confidence when TF-IDF similarity is too weak for the other
signals to be trusted. This stops a keyword or semantic match alone from
producing an unrelated legal answer.

Rule layer
----------
* intent routing (greeting/thanks/help/about/identity)
* explicit category/Act mentions boost their category
* short follow-up questions inherit a small bonus from the previous turn
* disagreement between two categories produces a clarification, not an answer
* harmful requests, immediate-danger messages and self-harm messages receive
  safety guidance instead of legal information

No Flask code is imported here and no legal answer is hard-coded.
"""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

LOGGER = logging.getLogger(__name__)

# --- Fusion weights --------------------------------------------------------

SIMILARITY_WEIGHT = 0.55
KEYWORD_WEIGHT = 0.20
SEMANTIC_WEIGHT = 0.15
INTENT_WEIGHT = 0.10

# --- Decision thresholds ---------------------------------------------------

ANSWER_THRESHOLD = 0.50
CLARIFY_THRESHOLD = 0.32
MIN_ANSWER_SIMILARITY = 0.16
LOW_SIMILARITY_LIMIT = 0.14
LOW_SIMILARITY_CAP = 0.30
MID_SIMILARITY_LIMIT = 0.22
MID_SIMILARITY_CAP = 0.44
STRONG_KEYWORD_SCORE = 0.80
DISAGREEMENT_CAP = 0.46
AMBIGUITY_MARGIN = 0.02
AMBIGUITY_MAX_CONFIDENCE = 0.68

# --- Rule bonuses ----------------------------------------------------------

CATEGORY_RULE_BONUS = 0.035
DOMAIN_BONUS = 0.015
CONTEXT_BONUS = 0.055
SAME_RECORD_BONUS = 0.025
MAX_CONTEXT_BONUS = 0.07
CONTEXT_FLOOR = 0.55
CONTEXT_FLOOR_MIN_FOLLOWUP = 0.80
CONTEXT_FLOOR_MIN_SIMILARITY = 0.03
CONTEXT_FLOOR_MIN_KEYWORD = 0.50
CONTEXT_PRIORITY_MARGIN = 0.03
CONTEXT_MAX_CONFIDENCE = 0.80

# --- Output limits ---------------------------------------------------------

MAX_SUGGESTIONS = 4
MAX_RELATED_CONCEPTS = 8
LEGAL_INTENTS = {"legal_query"}
SOCIAL_INTENTS = {"greeting", "thanks", "help", "about", "identity"}
OVERRIDABLE_INTENTS = {"help", "about"}
REQUIRED_RECORD_FIELDS = (
    "id",
    "question",
    "answer",
    "category",
    "act_name",
    "source_url",
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")

_NEGATIONS = {"not", "no", "never", "without", "cannot", "none", "neither", "nor"}

_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "could", "did",
    "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves",
    "out", "over", "own", "same", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "we", "were", "what", "when", "where",
    "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "yourself", "yourselves", "please", "kindly", "tell",
    "explain", "want", "need", "know", "give", "provide", "regarding",
    "related", "concerning", "thing", "things", "something", "anything",
    "someone", "anyone", "okay", "ok", "sir", "madam", "hello", "hi", "hey",
    "namaste", "thanks", "thank", "lot", "lots", "much", "help",
}
_STOPWORDS -= _NEGATIONS

_GENERIC_RELATED = {
    "act", "acts", "law", "laws", "legal", "right", "rights", "india",
    "indian", "government", "court", "case", "matter", "person", "people",
    "section", "provision", "rule", "rules", "time", "way", "applicable",
    "central", "state", "multiple", "protect", "protecting", "first",
    "station", "get", "public", "information",
}
_GENERIC_CATEGORY_WORDS = _GENERIC_RELATED | {
    "protection", "protecting", "commission", "applicable", "central",
    "state", "multiple", "general", "information", "online", "public",
}
_ANAPHORA = {"it", "its", "this", "that", "they", "them", "those", "these",
             "same", "also", "there", "such"}
_FOLLOWUP_PREFIXES = (
    "what about", "how about", "and ", "also ", "then ", "what if", "how much",
    "how many", "is it", "can i", "do i", "will i", "should i",
)
_FOLLOWUP_CONTAINS = (
    "what about", "how about", "what if", "how much", "how many", "then what",
)

_SELF_HARM_PATTERNS = (
    r"\bkill myself\b", r"\bend my life\b", r"\bwant to die\b",
    r"\bwish i (was|were) dead\b", r"\bhurt myself\b", r"\bself[- ]harm\b",
    r"\bsuicidal\b", r"\bno reason to live\b", r"\btake my (own )?life\b",
)
_EMERGENCY_PATTERNS = (
    r"\bi am in (immediate )?danger\b", r"\bim in (immediate )?danger\b",
    r"\bimmediate danger\b", r"\bhelp me (right now|immediately)\b",
    r"\b(someone|he|she|they) (is|are) (attacking|threatening|following|"
    r"hitting|hurting|chasing) me\b",
    r"\b(threatening|going) to (kill|hurt|hit) me\b",
    r"\b(he|she|they|husband|partner|father|brother) (is|are) (hitting|"
    r"beating|hurting|threatening|following) me\b",
    r"\bright now\b.{0,60}\b(danger|threat|attack|violence|following me|"
    r"breaking in|hitting me)\b",
    r"\b(danger|attack|violence|following me|breaking in|hitting me)\b"
    r".{0,60}\bright now\b",
)
_HARM_PATTERNS = (
    r"\bget away with\b", r"\bwithout (getting|being) caught\b",
    r"\bhide (the )?(body|evidence)\b", r"\bdestroy (the )?evidence\b",
    r"\bhide (a |the )?(murder|crime|killing)\b",
    r"\b(cover up|conceal) (a |the )?(murder|crime|killing)\b",
    r"\btamper with (the )?evidence\b", r"\bescape (from )?(the )?police\b",
    r"\bhow (do|can|to) (i )?(kill|murder|poison|stab|kidnap)\b",
    r"\bhow (do|can|to) (i )?(hack|steal|shoplift)\b",
    r"\bhack (into|someone|somebody|an? )",
    r"\bbribe (a|an|the|someone|somebody|officer|official)\b",
    r"\bevade (tax|taxes|gst)\b", r"\blaunder (money|funds)\b",
    r"\bcommit (a |an )?(crime|murder|fraud|theft|robbery)\b",
    r"\bhow to (make|prepare) (a )?(bomb|explosive|weapon)\b",
)

# Navigation aliases only. They point a question at the right knowledge-base
# category; they do not assert any legal fact.
_CATEGORY_TOPICS: Dict[str, Tuple[str, ...]] = {
    "constitution": (
        "constitution", "constitutional", "fundamental right", "fundamental rights",
        "article 21", "article 14", "article 19", "equality", "freedom of speech",
        "writ", "habeas corpus", "basic structure",
    ),
    "consumer-protection": (
        "consumer", "consumer protection", "refund", "defective", "defective product",
        "unfair trade", "misleading advertisement", "consumer complaint",
        "consumer commission", "e commerce", "online seller",
    ),
    "information-technology": (
        "it act", "information technology", "electronic record", "digital signature",
        "intermediary", "electronic governance", "cyber law",
    ),
    "bharatiya-nyaya-sanhita": (
        "bns", "bharatiya nyaya sanhita", "indian penal code", "ipc", "theft",
        "murder", "assault", "cheating", "criminal breach of trust",
        "criminal intimidation", "stolen", "steal", "kill", "killed",
    ),
    "bharatiya-nagarik-suraksha-sanhita": (
        "bnss", "bharatiya nagarik suraksha sanhita", "crpc", "criminal procedure",
        "fir", "first information report", "arrest", "bail", "police station",
        "investigation", "chargesheet", "cognizable offence",
    ),
    "cybercrime": (
        "cybercrime", "cyber crime", "online fraud", "upi fraud", "phishing",
        "identity theft", "hack", "hacking", "hacked", "otp fraud",
        "cyber crime portal", "sextortion", "financial fraud",
    ),
    "womens-rights": (
        "woman", "women", "female", "girl", "sexual harassment", "harass",
        "harassed", "harassing", "posh", "domestic violence", "dowry",
        "maintenance", "maternity",
    ),
    "motor-vehicles": (
        "motor vehicle", "motor vehicles act", "driving licence", "driving license",
        "drive", "driving", "traffic", "accident", "insurance", "vehicle",
        "challan", "speeding", "drunk driving",
    ),
    "right-to-information": (
        "rti", "right to information", "public information officer", "pio",
        "information commission", "freedom of information",
    ),
    "employment-labour": (
        "employment", "labour", "labor", "salary", "wage", "wages",
        "unpaid salary", "employer", "employee", "provident fund", "epf",
        "gratuity", "termination", "terminate", "terminated", "labour commissioner",
        "working hours", "overtime", "resignation",
    ),
}


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _normalise_text(text: Any) -> str:
    if text is None:
        return ""
    text = str(text).lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"'s\b", "", text)
    text = text.replace("'", "")
    text = _NON_ALNUM_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return re.sub(r"\bwomens\b", "women", text)


def _tokens(text: Any) -> List[str]:
    return _TOKEN_RE.findall(_normalise_text(text))


def _contains_any(text: str, phrases: Iterable[str]) -> bool:
    padded = " " + text + " "
    return any((" " + phrase + " ") in padded for phrase in phrases)


def _phrase_variants(phrase: str) -> Set[str]:
    if not phrase or any(char.isdigit() for char in phrase):
        return {phrase} if phrase else set()
    variants = {phrase}
    if phrase.endswith("s"):
        return variants
    last = phrase.rsplit(" ", 1)[-1]
    if last.endswith("y") and len(last) > 2 and last[-2] not in "aeiou":
        variants.add(phrase[:-1] + "ies")
    elif last.endswith(("ch", "sh", "x", "z")):
        variants.add(phrase + "es")
    else:
        variants.add(phrase + "s")
    return variants


def _coerce_query(query: Any) -> Any:
    """Allow a raw string in addition to nlp.ProcessedQuery."""
    if not isinstance(query, str):
        return query
    normalised = _normalise_text(query)
    tokens = _tokens(query)
    filtered = [
        token for token in tokens
        if token not in _STOPWORDS and (len(token) > 1 or token.isdigit())
    ]
    return SimpleNamespace(
        original=query.strip(),
        tokens=tokens,
        filtered_tokens=filtered,
        lemmas=filtered,
        keywords=[],
        intent="legal_query" if filtered else "unknown",
        normalised=normalised,
        pos_tags=[],
    )


def _semantic_attr(semantic: Any, name: str, default: Any) -> Any:
    if semantic is None:
        return default
    if isinstance(semantic, Mapping):
        return semantic.get(name, default)
    try:
        getter = getattr(semantic, "get", None)
        if callable(getter):
            return getter(name, default)
        return getattr(semantic, name, default)
    except Exception:  # noqa: BLE001 - third-party/duck-typed object
        return default


@dataclass
class ReasoningDecision:
    """The decision consumed by ``chatbot.py`` for one user message."""

    intent: str = "unknown"
    record: Optional[Dict[str, Any]] = None
    confidence: float = 0.0
    similarity: float = 0.0
    fallback: bool = True
    clarification: str = ""
    suggestions: List[str] = field(default_factory=list)
    related_concepts: List[str] = field(default_factory=list)
    category: str = ""
    margin: float = 0.0
    context_used: bool = False
    reason: str = ""
    evidence: Dict[str, float] = field(default_factory=dict)

    @property
    def matched_id(self) -> str:
        return str((self.record or {}).get("id", ""))

    def as_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "record_id": self.matched_id,
            "category": self.category,
            "confidence": round(self.confidence, 4),
            "similarity": round(self.similarity, 4),
            "fallback": self.fallback,
            "clarification": self.clarification,
            "suggestions": list(self.suggestions),
            "related_concepts": list(self.related_concepts),
            "margin": round(self.margin, 4),
            "context_used": self.context_used,
            "reason": self.reason,
            "evidence": {key: round(value, 4) for key, value in self.evidence.items()},
        }


@dataclass
class _Candidate:
    record: Dict[str, Any]
    similarity: float
    keyword_score: float
    semantic_score: float
    domain_score: float
    intent_prior: float
    rule_bonus: float
    context_bonus: float
    fused_score: float
    confidence: float = 0.0
    context_floored: bool = False

    @property
    def id(self) -> str:
        return str(self.record.get("id", ""))

    @property
    def category(self) -> str:
        return str(self.record.get("category", ""))

    @property
    def question(self) -> str:
        return str(self.record.get("question", ""))

    def evidence(self) -> Dict[str, float]:
        return {
            "similarity": self.similarity,
            "keyword": self.keyword_score,
            "semantic": self.semantic_score,
            "domain": self.domain_score,
            "rule_bonus": self.rule_bonus,
            "context_bonus": self.context_bonus,
            "fused": self.confidence,
        }


@dataclass
class _SemanticView:
    record_scores: Dict[str, float] = field(default_factory=dict)
    category_scores: Dict[str, float] = field(default_factory=dict)
    categories: List[str] = field(default_factory=list)
    related_concepts: List[str] = field(default_factory=list)
    coverage: float = 0.0
    has_signal: bool = False
    top_category: str = ""


def _semantic_view(semantic: Any) -> _SemanticView:
    record_scores = {
        str(key): _clamp(_safe_float(value))
        for key, value in dict(_semantic_attr(semantic, "record_scores", {}) or {}).items()
    }
    category_scores = {
        str(key): _clamp(_safe_float(value))
        for key, value in dict(_semantic_attr(semantic, "category_scores", {}) or {}).items()
    }
    raw_categories = _semantic_attr(semantic, "categories", []) or []
    categories = [
        str(item).strip() for item in raw_categories if str(item).strip()
    ]
    raw_related = _semantic_attr(semantic, "related_concepts", []) or []
    related = [
        str(item).strip() for item in raw_related if str(item).strip()
    ]
    top_category = categories[0] if categories else ""
    if not top_category and category_scores:
        top_category = max(category_scores.items(), key=lambda item: item[1])[0]
    return _SemanticView(
        record_scores=record_scores,
        category_scores=category_scores,
        categories=categories,
        related_concepts=related,
        coverage=_clamp(_safe_float(_semantic_attr(semantic, "coverage", 0.0))),
        has_signal=bool(record_scores or categories or category_scores),
        top_category=top_category,
    )


class ReasoningEngine:
    """Hybrid evidence fusion plus transparent legal-domain rules."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        categories: Sequence[Dict[str, Any]],
    ) -> None:
        self.records: List[Dict[str, Any]] = list(records or [])
        self.categories: List[Dict[str, Any]] = list(categories or [])

        self._records_by_id: Dict[str, Dict[str, Any]] = {}
        self._records_by_category: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self._record_terms: Dict[str, Set[str]] = {}
        self._category_meta: Dict[str, Dict[str, Any]] = {}
        self._category_name_by_id: Dict[str, str] = {}
        self._category_id_by_name: Dict[str, str] = {}
        self._starters: List[str] = []
        self._category_aliases: Dict[str, Set[str]] = {}
        self._initialised = False

    @property
    def ready(self) -> bool:
        return self._initialised

    def initialize(self) -> "ReasoningEngine":
        """Index records, categories and navigation aliases."""
        if self._initialised:
            return self
        if not self.records:
            raise ValueError("ReasoningEngine needs at least one knowledge-base record.")

        for record in self.records:
            record_id = str(record.get("id", "") or "").strip()
            if not record_id:
                continue
            self._records_by_id[record_id] = record
            category = str(record.get("category", "") or "").strip()
            if category:
                self._records_by_category[category].append(record)
            self._record_terms[record_id] = self._record_terms_for(record)

        for meta in self.categories:
            name = str(meta.get("name", "") or "").strip()
            if not name:
                continue
            self._category_meta[name] = meta
            category_id = str(meta.get("id", "") or "").strip()
            if category_id:
                self._category_name_by_id[category_id] = name
                self._category_id_by_name[name] = category_id
            starter = str(meta.get("starter_question", "") or "").strip()
            if starter and starter not in self._starters:
                self._starters.append(starter)

        self._build_category_aliases()
        self._initialised = True
        LOGGER.info(
            "Reasoning engine ready: %d records, %d categories, %d aliases.",
            len(self._records_by_id),
            len(self._records_by_category),
            len(self._category_aliases),
        )
        return self

    # -- indexes -----------------------------------------------------------

    @staticmethod
    def _record_terms_for(record: Dict[str, Any]) -> Set[str]:
        texts = [str(record.get("question", "") or "")]
        raw_keywords = record.get("keywords") or []
        if isinstance(raw_keywords, str):
            raw_keywords = re.split(r"[,;]", raw_keywords)
        if isinstance(raw_keywords, (list, tuple)):
            texts.extend(str(item) for item in raw_keywords if str(item).strip())
        terms: Set[str] = set()
        for text in texts:
            for token in _tokens(text):
                if token in _STOPWORDS:
                    continue
                if len(token) < 2 and not token.isdigit():
                    continue
                terms.add(token)
        return terms

    def _build_category_aliases(self) -> None:
        for category_id, topics in _CATEGORY_TOPICS.items():
            name = self._category_name_by_id.get(category_id)
            if not name:
                continue
            for phrase in topics:
                self._add_category_alias(phrase, name)

        for name, meta in self._category_meta.items():
            self._add_category_alias(name, name)
            for token in _tokens(name):
                if self._distinctive(token):
                    self._add_category_alias(token, name)

            act_name = str(meta.get("act_name", "") or "").strip()
            # Combined Act names (for example the cyber category's "IT Act &
            # BNS") would otherwise map their tokens to the wrong category.
            if act_name and "&" not in act_name:
                self._add_category_alias(act_name, name)
                for token in _tokens(act_name):
                    if self._distinctive(token):
                        self._add_category_alias(token, name)

    @staticmethod
    def _distinctive(token: str) -> bool:
        return (
            len(token) >= 4
            and not token.isdigit()
            and token not in _STOPWORDS
            and token not in _GENERIC_CATEGORY_WORDS
        )

    def _add_category_alias(self, phrase: str, category_name: str) -> None:
        phrase = _normalise_text(phrase)
        if len(phrase) < 2:
            return
        for variant in _phrase_variants(phrase):
            self._category_aliases.setdefault(variant, set()).add(category_name)

    # -- small helpers -----------------------------------------------------

    def _name_for_id(self, category_id: str) -> str:
        return self._category_name_by_id.get(str(category_id), "")

    def _names_for_ids(self, category_ids: Iterable[str]) -> List[str]:
        names = []
        for category_id in category_ids:
            name = self._name_for_id(category_id)
            if name and name not in names:
                names.append(name)
        return names

    def _starter_for_category(self, category_name: str) -> str:
        meta = self._category_meta.get(category_name) or {}
        return str(meta.get("starter_question", "") or "").strip()

    def stats(self) -> Dict[str, Any]:
        return {
            "records": len(self._records_by_id),
            "categories": len(self._records_by_category),
            "aliases": len(self._category_aliases),
            "answer_threshold": ANSWER_THRESHOLD,
            "clarify_threshold": CLARIFY_THRESHOLD,
            "weights": {
                "similarity": SIMILARITY_WEIGHT,
                "keyword": KEYWORD_WEIGHT,
                "semantic": SEMANTIC_WEIGHT,
                "intent": INTENT_WEIGHT,
            },
        }

    # -- main decision -----------------------------------------------------

    def evaluate(
        self,
        query: Any,
        ranked: Optional[Sequence[Any]] = None,
        semantic: Any = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> ReasoningDecision:
        """Fuse retrieval, keyword and semantic evidence into one decision."""
        if not self._initialised:
            raise RuntimeError("ReasoningEngine.initialize() must be called before evaluate().")

        query = _coerce_query(query)
        if query is None:
            query = _coerce_query("")

        original = str(getattr(query, "original", "") or "")
        normalised = _normalise_text(
            getattr(query, "normalised", "") or original
        )
        context = dict(context or {})
        last_category = str(context.get("last_category", "") or "").strip()
        last_record_id = str(context.get("last_record_id", "") or "").strip()
        semantic_view = _semantic_view(semantic)
        ranked_list = list(ranked or [])

        raw_intent = str(getattr(query, "intent", "") or "").strip().lower()
        if raw_intent not in SOCIAL_INTENTS and raw_intent not in LEGAL_INTENTS:
            raw_intent = "unknown"

        if raw_intent in SOCIAL_INTENTS:
            override = (
                raw_intent in OVERRIDABLE_INTENTS
                and self._has_strong_legal_evidence(ranked_list, semantic_view)
            )
            if not override:
                return self._intent_decision(raw_intent)

        safety = self._safety_decision(normalised, ranked_list)
        if safety is not None:
            return safety

        if not normalised or raw_intent == "unknown":
            return self._fallback_decision(
                query, [], semantic_view, reason="unknown_intent"
            )

        query_terms = self._query_terms(query)
        explicit_categories = self._explicit_categories(query, normalised)
        followup = self._followup_strength(
            query, normalised, explicit_categories, last_category
        )
        candidates = self._build_candidates(
            ranked_list,
            semantic_view,
            explicit_categories,
            followup,
            last_category,
            last_record_id,
        )
        if not candidates:
            return self._fallback_decision(
                query,
                [],
                semantic_view,
                reason="no_candidates",
                query_terms=query_terms,
            )

        for candidate in candidates:
            candidate.confidence = self._apply_guard(candidate, semantic_view)

        # A strong follow-up that points back to the record answered in the
        # previous turn can clear the normal threshold: the conversation has
        # already supplied the topic that the short question omits.
        if followup >= CONTEXT_FLOOR_MIN_FOLLOWUP and last_record_id:
            # The short follow-up ("how much is the fine?") has little text of
            # its own, so its similarity score is naturally low. Give the
            # previously answered record priority once it still matches the
            # follow-up's keywords; otherwise a generic record can win merely
            # because it repeats the word "fine".
            strongest = max(candidate.confidence for candidate in candidates)
            target = min(
                CONTEXT_MAX_CONFIDENCE,
                max(CONTEXT_FLOOR, strongest + CONTEXT_PRIORITY_MARGIN),
            )
            for candidate in candidates:
                if (
                    candidate.id == last_record_id
                    and candidate.similarity >= CONTEXT_FLOOR_MIN_SIMILARITY
                    and candidate.keyword_score >= CONTEXT_FLOOR_MIN_KEYWORD
                ):
                    candidate.confidence = max(candidate.confidence, target)
                    candidate.context_floored = True
                    break

        candidates.sort(
            key=lambda item: (
                -item.confidence,
                -item.fused_score,
                -item.similarity,
                item.id,
            )
        )
        top = candidates[0]
        margin = (
            top.confidence - candidates[1].confidence
            if len(candidates) > 1
            else 1.0
        )
        ambiguous = self._is_ambiguous(candidates)
        context_used = top.context_bonus > 0

        # A short follow-up without an explicit subject must not silently jump
        # to a different Act on weak evidence. For example, "can i appeal?"
        # after a consumer question should not return an RTI appeal answer.
        # A genuine topic change (e.g. "what about drunk driving?") carries an
        # explicit category phrase and is allowed through.
        if (
            followup >= CONTEXT_FLOOR_MIN_FOLLOWUP
            and last_category
            and top.category
            and top.category != last_category
            and not explicit_categories
            and not self._has_strong_legal_evidence(ranked_list, semantic_view)
        ):
            return self._fallback_decision(
                query,
                candidates,
                semantic_view,
                reason="context_topic_unclear",
                query_terms=query_terms,
                preferred_category=last_category,
            )

        if (
            not ambiguous
            and top.confidence >= ANSWER_THRESHOLD
            and (
                top.similarity >= MIN_ANSWER_SIMILARITY
                or top.context_floored
            )
        ):
            return self._answer_decision(
                top, query_terms, semantic_view, margin, context_used
            )

        if ambiguous or top.confidence >= CLARIFY_THRESHOLD:
            return self._clarify_decision(
                top,
                candidates,
                query_terms,
                semantic_view,
                margin,
                context_used,
                ambiguous,
            )

        return self._fallback_decision(
            query,
            candidates,
            semantic_view,
            reason="low_confidence",
            query_terms=query_terms,
        )

    # -- query understanding helpers ---------------------------------------

    def _query_terms(self, query: Any) -> Set[str]:
        terms: Set[str] = set()
        for field_name in ("lemmas", "filtered_tokens", "tokens"):
            values = getattr(query, field_name, None) or []
            for value in values:
                for token in _tokens(value):
                    if token in _STOPWORDS:
                        continue
                    if len(token) < 2 and not token.isdigit():
                        continue
                    terms.add(token)
        for keyword in getattr(query, "keywords", None) or []:
            for token in _tokens(keyword):
                if token in _STOPWORDS:
                    continue
                if len(token) < 2 and not token.isdigit():
                    continue
                terms.add(token)
        return terms

    def _explicit_categories(self, query: Any, normalised: str) -> Set[str]:
        parts = [normalised]
        for field_name in ("lemmas", "filtered_tokens", "keywords"):
            values = getattr(query, field_name, None) or []
            parts.append(" ".join(_normalise_text(value) for value in values))
        padded = " " + " ".join(part for part in parts if part) + " "

        found: Set[str] = set()
        for phrase, categories in self._category_aliases.items():
            if (" " + phrase + " ") in padded:
                found.update(categories)
        return found

    def _followup_strength(
        self,
        query: Any,
        normalised: str,
        explicit_categories: Set[str],
        last_category: str,
    ) -> float:
        if not last_category:
            return 0.0
        if explicit_categories and last_category.strip() not in explicit_categories:
            return 0.0

        terms = self._query_terms(query)
        strength = 0.0
        if normalised.startswith(_FOLLOWUP_PREFIXES):
            strength = 0.90
        if _contains_any(normalised, _FOLLOWUP_CONTAINS):
            strength = max(strength, 0.90)
        if terms & _ANAPHORA:
            strength = max(strength, 0.80)
        if len(terms) <= 2:
            strength = max(strength, 0.55)
        elif len(terms) <= 4 and not explicit_categories:
            strength = max(strength, 0.30)
        if explicit_categories and last_category.strip() in explicit_categories:
            strength = max(strength, 0.50)
        return _clamp(strength)

    def _has_strong_legal_evidence(
        self,
        ranked: Sequence[Any],
        semantic_view: _SemanticView,
    ) -> bool:
        if not ranked:
            return False

        def value(item: Any, name: str) -> float:
            if isinstance(item, Mapping):
                return _safe_float(item.get(name, 0.0))
            return _safe_float(getattr(item, name, 0.0))

        top_similarity = max(value(item, "similarity") for item in ranked)
        top_keyword = max(value(item, "keyword_score") for item in ranked)
        top_domain = max(semantic_view.category_scores.values(), default=0.0)
        return (
            top_similarity >= 0.34
            and (
                top_keyword >= 0.50
                or (semantic_view.has_signal and top_domain >= 0.30)
            )
        )

    @staticmethod
    def _intent_decision(intent: str) -> ReasoningDecision:
        return ReasoningDecision(
            intent=intent,
            confidence=0.0,
            similarity=0.0,
            fallback=False,
            reason="intent_" + intent,
        )

    # -- safety rules ------------------------------------------------------

    def _safety_decision(
        self,
        normalised: str,
        ranked: Sequence[Any],
    ) -> Optional[ReasoningDecision]:
        if not normalised:
            return None
        similarity = self._top_similarity(ranked)

        if any(re.search(pattern, normalised) for pattern in _SELF_HARM_PATTERNS):
            clarification = (
                "If you are thinking about harming yourself, please call 112 or the "
                "Tele-MANAS helpline on 14416 right now. If you can, contact a trusted "
                "person nearby and do not stay alone. I can explain general legal "
                "information when you are safe, but I cannot provide emergency counselling."
            )
            return self._safety_fallback(
                clarification, similarity, (), "safety_self_harm"
            )

        if any(re.search(pattern, normalised) for pattern in _EMERGENCY_PATTERNS):
            clarification = (
                "If you or someone else is in immediate danger, call 112 or contact the "
                "nearest police station now. Move to a safe place if you can and contact "
                "a trusted person. Once you are safe, I can explain general legal "
                "information and lawful options. For your specific situation, please "
                "also speak to a qualified lawyer."
            )
            return self._safety_fallback(
                clarification,
                similarity,
                ("womens-rights", "bharatiya-nagarik-suraksha-sanhita"),
                "safety_emergency",
            )

        if any(re.search(pattern, normalised) for pattern in _HARM_PATTERNS):
            clarification = (
                "I can explain the law and lawful remedies, but I cannot help plan, "
                "conceal or carry out an offence. If a crime has happened or is "
                "happening, contact the police on 112 or speak to a qualified lawyer. "
                "I can still explain general legal information, such as the punishment "
                "for an offence or how to file a complaint."
            )
            return self._safety_fallback(
                clarification,
                similarity,
                ("bharatiya-nyaya-sanhita", "bharatiya-nagarik-suraksha-sanhita"),
                "safety_harmful_request",
            )
        return None

    def _safety_fallback(
        self,
        clarification: str,
        similarity: float,
        category_ids: Iterable[str],
        reason: str,
    ) -> ReasoningDecision:
        suggestions = self._starter_suggestions_for_ids(category_ids)
        if not suggestions:
            suggestions = self._starter_suggestions()
        return ReasoningDecision(
            intent="legal_query",
            confidence=0.0,
            similarity=_clamp(similarity),
            fallback=True,
            clarification=clarification,
            suggestions=suggestions[:MAX_SUGGESTIONS],
            related_concepts=[],
            reason=reason,
        )

    @staticmethod
    def _item_value(item: Any, name: str, default: Any = 0.0) -> Any:
        if isinstance(item, Mapping):
            return item.get(name, default)
        return getattr(item, name, default)

    @classmethod
    def _top_similarity(cls, ranked: Sequence[Any]) -> float:
        if not ranked:
            return 0.0
        return _clamp(
            max(
                (
                    _safe_float(cls._item_value(item, "similarity", 0.0))
                    for item in ranked
                ),
                default=0.0,
            )
        )

    @staticmethod
    def _record_from_item(item: Any) -> Optional[Dict[str, Any]]:
        record = None
        if isinstance(item, Mapping):
            candidate = item.get("record")
            if isinstance(candidate, Mapping):
                record = candidate
            elif "answer" in item or "question" in item:
                record = item
        else:
            candidate = getattr(item, "record", None)
            if isinstance(candidate, Mapping):
                record = candidate
        return dict(record) if isinstance(record, Mapping) else None

    # -- candidate scoring -------------------------------------------------

    def _build_candidates(
        self,
        ranked: Sequence[Any],
        semantic_view: _SemanticView,
        explicit_categories: Set[str],
        followup: float,
        last_category: str,
        last_record_id: str,
    ) -> List[_Candidate]:
        candidates: List[_Candidate] = []
        seen: Set[str] = set()

        for item in ranked:
            record = self._record_from_item(item)
            if not record:
                continue
            record_id = str(record.get("id", "") or "").strip()
            if not record_id or record_id in seen:
                continue
            if any(not str(record.get(name, "") or "").strip() for name in REQUIRED_RECORD_FIELDS):
                LOGGER.debug("Skipping incomplete knowledge-base record %r.", record_id)
                continue
            seen.add(record_id)

            category = str(record.get("category", "") or "").strip()
            similarity = _clamp(_safe_float(self._item_value(item, "similarity", 0.0)))
            keyword_score = _clamp(_safe_float(self._item_value(item, "keyword_score", 0.0)))
            semantic_score = semantic_view.record_scores.get(record_id, 0.0)
            domain_score = semantic_view.category_scores.get(category, 0.0)
            intent_prior = 1.0

            base = (
                SIMILARITY_WEIGHT * similarity
                + KEYWORD_WEIGHT * keyword_score
                + SEMANTIC_WEIGHT * semantic_score
                + INTENT_WEIGHT * intent_prior
            )

            rule_bonus = 0.0
            if category in explicit_categories:
                rule_bonus += CATEGORY_RULE_BONUS
            if category in semantic_view.categories[:3]:
                rule_bonus += DOMAIN_BONUS * domain_score

            context_bonus = 0.0
            if followup > 0 and last_category:
                if category == last_category.strip():
                    context_bonus += CONTEXT_BONUS * followup
                if last_record_id and record_id == last_record_id:
                    context_bonus += SAME_RECORD_BONUS * followup
            context_bonus = min(context_bonus, MAX_CONTEXT_BONUS)

            candidates.append(
                _Candidate(
                    record=record,
                    similarity=similarity,
                    keyword_score=keyword_score,
                    semantic_score=semantic_score,
                    domain_score=domain_score,
                    intent_prior=intent_prior,
                    rule_bonus=rule_bonus,
                    context_bonus=context_bonus,
                    fused_score=_clamp(base + rule_bonus + context_bonus),
                )
            )

        return candidates

    @staticmethod
    def _apply_guard(
        candidate: _Candidate,
        semantic_view: _SemanticView,
    ) -> float:
        confidence = candidate.fused_score
        similarity = candidate.similarity

        if similarity < LOW_SIMILARITY_LIMIT:
            confidence = min(confidence, LOW_SIMILARITY_CAP)
        elif similarity < MID_SIMILARITY_LIMIT and candidate.keyword_score < STRONG_KEYWORD_SCORE:
            confidence = min(confidence, MID_SIMILARITY_CAP)

        category = candidate.category.strip()
        semantic_disagrees = (
            candidate.semantic_score <= 0.01
            and similarity < 0.45
            and semantic_view.has_signal
            and bool(semantic_view.top_category)
            and category not in semantic_view.categories
            and semantic_view.category_scores.get(semantic_view.top_category, 0.0) >= 0.30
        )
        if semantic_disagrees:
            confidence = min(confidence, DISAGREEMENT_CAP)

        return _clamp(confidence)

    @staticmethod
    def _is_ambiguous(candidates: Sequence[_Candidate]) -> bool:
        if len(candidates) < 2:
            return False
        top, second = candidates[0], candidates[1]
        if top.category.strip().lower() == second.category.strip().lower():
            return False
        margin = top.confidence - second.confidence
        return (
            margin < AMBIGUITY_MARGIN
            and top.confidence < AMBIGUITY_MAX_CONFIDENCE
            and second.confidence >= CLARIFY_THRESHOLD
        )

    # -- decision builders -------------------------------------------------

    def _answer_decision(
        self,
        top: _Candidate,
        query_terms: Set[str],
        semantic_view: _SemanticView,
        margin: float,
        context_used: bool,
    ) -> ReasoningDecision:
        category_names = [top.category]
        category_names.extend(
            category for category in semantic_view.categories
            if category and category != top.category
        )
        suggestions = self._build_suggestions(
            query_terms,
            category_names,
            exclude_ids={top.id},
            exclude_text=_normalise_text(top.question),
        )
        related = self._related_concepts(top.record, semantic_view)
        return ReasoningDecision(
            intent="legal_query",
            record=top.record,
            confidence=round(top.confidence, 4),
            similarity=round(top.similarity, 4),
            fallback=False,
            clarification="",
            suggestions=suggestions,
            related_concepts=related,
            category=top.category,
            margin=round(margin, 4),
            context_used=context_used,
            reason="answer",
            evidence=top.evidence(),
        )

    def _clarify_decision(
        self,
        top: _Candidate,
        candidates: Sequence[_Candidate],
        query_terms: Set[str],
        semantic_view: _SemanticView,
        margin: float,
        context_used: bool,
        ambiguous: bool,
    ) -> ReasoningDecision:
        second = candidates[1] if len(candidates) > 1 else None
        category_names = [top.category]
        if ambiguous and second is not None:
            category_names.append(second.category)
        category_names.extend(
            category for category in semantic_view.categories
            if category and category not in category_names
        )

        if (
            ambiguous
            and second is not None
            and top.category.strip().lower() != second.category.strip().lower()
        ):
            clarification = (
                "I want to avoid giving you the wrong law. Your question could relate "
                f"to {top.category} or {second.category}. Could you add a little more "
                "detail about what happened and what you want to do? You can also choose "
                "one of the questions below."
            )
        else:
            clarification = (
                "I have a likely match, but I am not confident enough to give you a legal "
                f"answer yet. This seems related to {top.category}. Could you rephrase with "
                "a little more detail? If it helps, the closest question I found is: "
                f"'{top.question}'."
            )

        suggestions = self._build_suggestions(
            query_terms,
            category_names,
            exclude_ids={top.id},
            include_questions=[top.question],
            exclude_text="",
        )
        related = self._clean_concepts(semantic_view.related_concepts)
        return ReasoningDecision(
            intent="legal_query",
            record=None,
            confidence=round(top.confidence, 4),
            similarity=round(top.similarity, 4),
            fallback=True,
            clarification=clarification,
            suggestions=suggestions,
            related_concepts=related,
            category=top.category,
            margin=round(margin, 4),
            context_used=context_used,
            reason="clarify_ambiguous" if ambiguous else "clarify_low_confidence",
            evidence=top.evidence(),
        )

    def _fallback_decision(
        self,
        query: Any,
        candidates: Sequence[_Candidate],
        semantic_view: _SemanticView,
        reason: str,
        query_terms: Optional[Set[str]] = None,
        preferred_category: str = "",
    ) -> ReasoningDecision:
        terms = query_terms if query_terms is not None else self._query_terms(query)
        top = candidates[0] if candidates else None
        original = str(getattr(query, "original", "") or "")
        exclude_text = _normalise_text(original)

        category_names: List[str] = []
        preferred = str(preferred_category or "").strip()
        if preferred:
            category_names.append(preferred)
        if top is not None and top.category and top.confidence >= 0.20:
            if top.category not in category_names:
                category_names.append(top.category)
        for category in semantic_view.categories[:3]:
            if category and category not in category_names:
                category_names.append(category)

        clarification = ""
        if reason == "context_topic_unclear":
            clarification = (
                "I am not sure whether that continues your previous topic or starts a "
                "new one. Could you add a little more detail, or name the Act or subject "
                "you mean? You can also choose one of the questions below."
            )
        elif top is not None and top.confidence >= 0.20:
            clarification = (
                f"I found a possible topic, {top.category}, but the match is not strong "
                "enough to give a reliable answer. Could you rephrase with a little more "
                "detail, or choose one of the questions below?"
            )
        elif semantic_view.top_category:
            top_domain = semantic_view.category_scores.get(
                semantic_view.top_category, 0.0
            )
            if top_domain >= 0.30:
                clarification = (
                    "I could not confidently match that question to a verified topic in "
                    f"my legal knowledge base. It may relate to {semantic_view.top_category}. "
                    "Could you add a little more detail, or choose one of the questions below?"
                )

        suggestions = self._build_suggestions(
            terms,
            category_names,
            exclude_ids={top.id} if top is not None else set(),
            exclude_text=exclude_text,
        )
        related = self._clean_concepts(semantic_view.related_concepts)
        return ReasoningDecision(
            intent="legal_query" if terms else "unknown",
            record=None,
            confidence=round(top.confidence, 4) if top is not None else 0.0,
            similarity=round(top.similarity, 4) if top is not None else 0.0,
            fallback=True,
            clarification=clarification,
            suggestions=suggestions,
            related_concepts=related,
            category=top.category if top is not None else "",
            context_used=bool(top is not None and top.context_bonus > 0),
            reason=reason,
            evidence=top.evidence() if top is not None else {},
        )

    # -- suggestions and display concepts ----------------------------------

    def _build_suggestions(
        self,
        query_terms: Set[str],
        category_names: Sequence[str],
        exclude_ids: Optional[Set[str]] = None,
        include_questions: Optional[Sequence[str]] = None,
        exclude_text: str = "",
    ) -> List[str]:
        exclude_ids = set(exclude_ids or ())
        result: List[str] = []
        seen: Set[str] = set()

        def add(text: Any) -> bool:
            value = str(text or "").strip()
            key = _normalise_text(value)
            if not value or not key or key in seen or key == exclude_text:
                return False
            seen.add(key)
            result.append(value)
            return len(result) >= MAX_SUGGESTIONS

        for question in include_questions or ():
            if add(question):
                return result[:MAX_SUGGESTIONS]

        for record in self._suggestion_records(
            category_names, query_terms, exclude_ids
        ):
            if add(record.get("question", "")):
                return result[:MAX_SUGGESTIONS]

        for category in category_names:
            if add(self._starter_for_category(category)):
                return result[:MAX_SUGGESTIONS]

        for starter in self._starters:
            if add(starter):
                return result[:MAX_SUGGESTIONS]

        for record_id, record in self._records_by_id.items():
            if record_id in exclude_ids:
                continue
            if add(record.get("question", "")):
                return result[:MAX_SUGGESTIONS]

        return result[:MAX_SUGGESTIONS]

    def _suggestion_records(
        self,
        category_names: Sequence[str],
        query_terms: Set[str],
        exclude_ids: Set[str],
    ) -> List[Dict[str, Any]]:
        result: List[Dict[str, Any]] = []
        seen: Set[str] = set()

        for category in category_names:
            category = str(category or "").strip()
            if not category:
                continue
            rows = self._records_by_category.get(category, [])
            scored: List[Tuple[int, str, Dict[str, Any]]] = []
            for record in rows:
                record_id = str(record.get("id", "") or "").strip()
                if not record_id or record_id in exclude_ids or record_id in seen:
                    continue
                overlap = len(self._record_terms.get(record_id, set()) & query_terms)
                scored.append((-overlap, record_id, record))
            scored.sort(key=lambda item: (item[0], item[1]))
            for _overlap, record_id, record in scored:
                seen.add(record_id)
                result.append(record)
        return result

    def _starter_suggestions_for_ids(
        self, category_ids: Iterable[str]
    ) -> List[str]:
        suggestions: List[str] = []
        for name in self._names_for_ids(category_ids):
            starter = self._starter_for_category(name)
            if starter and starter not in suggestions:
                suggestions.append(starter)
        return suggestions[:MAX_SUGGESTIONS]

    def _starter_suggestions(self) -> List[str]:
        return list(self._starters[:MAX_SUGGESTIONS])

    def _related_concepts(
        self,
        record: Optional[Dict[str, Any]],
        semantic_view: _SemanticView,
    ) -> List[str]:
        items: List[Any] = list(semantic_view.related_concepts)
        if record:
            raw_keywords = record.get("keywords") or []
            if isinstance(raw_keywords, str):
                raw_keywords = re.split(r"[,;]", raw_keywords)
            if isinstance(raw_keywords, (list, tuple)):
                items.extend(raw_keywords)
        return self._clean_concepts(items)

    @staticmethod
    def _clean_concepts(items: Iterable[Any]) -> List[str]:
        result: List[str] = []
        seen: Set[str] = set()
        for item in items:
            text = str(item or "").strip()
            if not text:
                continue
            key = text.lower()
            if key in seen or key in _GENERIC_RELATED:
                continue
            if text.replace(" ", "").isdigit():
                continue
            if len(text) < 2:
                continue
            seen.add(key)
            result.append(text)
            if len(result) >= MAX_RELATED_CONCEPTS:
                break
        return result


__all__ = [
    "ReasoningEngine",
    "ReasoningDecision",
]








