"""
Semantic network for the Smart Legal Advice Chatbot.

The network is built from the knowledge base at start-up and is used to add
meaning-based evidence to the TF-IDF ranking produced by ``nlp.py``.

Graph model
-----------
Concept nodes
    Legal terms extracted from each record's keywords, Act name, category and
    question (for example ``fundamental right``, ``consumer complaint`` or
    ``upi fraud``).

Concept-concept edges
    Two concepts are linked when they occur in the same knowledge-base record.
    Edge weight is a Jaccard-style co-occurrence score, so a term that appears
    in every record is not allowed to dominate the graph.

Record/concept evidence
    Each record keeps the concept weights that describe it. A query activates
    matching concepts and activation is spread for a few iterations. The
    resulting concept activation is projected back onto records and categories.

The output is a ``SemanticAnalysis`` object. Its ``record_scores`` are used by
``reasoning.py`` to re-rank the TF-IDF candidates; ``categories`` and
``related_concepts`` are also displayed by the chat interface.

No legal answer is produced here and no Flask code is imported.
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import nltk
from nltk.corpus import stopwords as nltk_stopwords
from nltk.stem import WordNetLemmatizer

LOGGER = logging.getLogger(__name__)

# Activation dictionaries are plain ``{concept_label: weight}`` mappings.
MappingLike = Dict[str, float]

# ---------------------------------------------------------------------------
# Tuning constants
# ---------------------------------------------------------------------------

MAX_CONCEPTS_PER_RECORD = 18
MAX_NEIGHBOURS = 10
SPREAD_ITERATIONS = 3
SEED_RETENTION = 0.55
SPREAD_FACTOR = 0.50
MIN_ACTIVATION = 0.03
MAX_RELATED_CONCEPTS = 8
MAX_ACTIVATED_CONCEPTS = 12

# Terms that are legally meaningful but very common. They are still allowed to
# activate concepts, at a reduced weight, so a question like "what are my
# rights" is not treated exactly like a precise multi-word phrase.
_HUB_TERMS = {
    "act",
    "section",
    "law",
    "legal",
    "india",
    "indian",
    "government",
    "right",
    "rights",
    "court",
    "case",
    "matter",
    "person",
    "people",
    "time",
    "way",
}

# Polite/filler words that should not become concept nodes.
_EXTRA_STOPWORDS = {
    "please",
    "kindly",
    "sir",
    "madam",
    "hello",
    "hi",
    "hey",
    "namaste",
    "thanks",
    "thank",
    "okay",
    "ok",
    "just",
    "really",
    "actually",
    "basically",
    "tell",
    "explain",
    "define",
    "meaning",
    "want",
    "need",
    "know",
    "ask",
    "give",
    "provide",
    "say",
    "says",
    "said",
    "sort",
    "kind",
    "thing",
    "things",
    "something",
    "anything",
    "everything",
    "someone",
    "anyone",
    "regarding",
    "related",
    "relating",
    "concerning",
}

_NEGATIONS = {"not", "no", "never", "without", "cannot", "none", "neither", "nor"}

_FALLBACK_STOPWORDS = {
    "i",
    "me",
    "my",
    "myself",
    "we",
    "our",
    "ours",
    "ourselves",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
    "he",
    "him",
    "his",
    "himself",
    "she",
    "her",
    "hers",
    "herself",
    "it",
    "its",
    "itself",
    "they",
    "them",
    "their",
    "theirs",
    "themselves",
    "what",
    "which",
    "who",
    "whom",
    "this",
    "that",
    "these",
    "those",
    "am",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "having",
    "do",
    "does",
    "did",
    "doing",
    "a",
    "an",
    "the",
    "and",
    "but",
    "if",
    "or",
    "because",
    "as",
    "until",
    "while",
    "of",
    "at",
    "by",
    "for",
    "with",
    "about",
    "into",
    "through",
    "during",
    "before",
    "after",
    "above",
    "below",
    "to",
    "from",
    "up",
    "down",
    "in",
    "out",
    "on",
    "off",
    "over",
    "under",
    "again",
    "further",
    "then",
    "once",
    "here",
    "there",
    "when",
    "where",
    "why",
    "how",
    "all",
    "any",
    "both",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "only",
    "own",
    "same",
    "so",
    "than",
    "too",
    "very",
    "s",
    "t",
    "can",
    "could",
    "would",
    "should",
    "will",
    "shall",
    "may",
    "might",
    "must",
    "ought",
}

_QUOTE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u02bc": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
    }
)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")
_NUMBER_RE = re.compile(r"^[0-9]+[a-z]?$")

_PENN_TO_WORDNET = {"N": "n", "V": "v", "J": "a", "R": "r"}

_PROTECTED_LEMMAS = {"boss", "bus", "gas"}

_IRREGULAR_LEMMAS = {
    "paid": "pay",
    "went": "go",
    "gone": "go",
    "was": "be",
    "were": "be",
    "has": "have",
    "had": "have",
    "did": "do",
    "does": "do",
    "done": "do",
    "children": "child",
    "women": "woman",
    "womens": "woman",
    "men": "man",
    "people": "person",
    "feet": "foot",
    "teeth": "tooth",
    "data": "data",
    "media": "medium",
    "criteria": "criterion",
}


# ---------------------------------------------------------------------------
# Public result object
# ---------------------------------------------------------------------------


@dataclass
class SemanticAnalysis:
    """Activation produced for one user question.

    ``record_scores`` and ``category_scores`` are normalised to 0..1 and are
    then multiplied by ``coverage``. A query that only matches one word of a
    longer sentence therefore cannot pretend to have full semantic confidence.
    """

    activated_concepts: List[str]
    categories: List[str]
    related_concepts: List[str]
    activation: Dict[str, float] = field(default_factory=dict)
    category_scores: Dict[str, float] = field(default_factory=dict)
    record_scores: Dict[str, float] = field(default_factory=dict)
    seed_concepts: List[str] = field(default_factory=list)
    matched_terms: List[str] = field(default_factory=list)
    coverage: float = 0.0

    @property
    def top_category(self) -> str:
        return self.categories[0] if self.categories else ""

    @property
    def domain_confidence(self) -> float:
        return max(self.category_scores.values(), default=0.0)

    @property
    def has_signal(self) -> bool:
        return bool(self.record_scores) or bool(self.categories)

    # Convenience access for callers that prefer dictionary-style results.
    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "activated_concepts": list(self.activated_concepts),
            "categories": list(self.categories),
            "related_concepts": list(self.related_concepts),
            "activation": dict(self.activation),
            "category_scores": dict(self.category_scores),
            "record_scores": dict(self.record_scores),
            "seed_concepts": list(self.seed_concepts),
            "matched_terms": list(self.matched_terms),
            "coverage": round(self.coverage, 4),
            "top_category": self.top_category,
        }


@dataclass
class _ConceptNode:
    """One node in the semantic network."""

    label: str
    display: str
    source: str
    priority: int
    tokens: Tuple[str, ...]
    records: Dict[str, float] = field(default_factory=dict)
    categories: Counter = field(default_factory=Counter)


# ---------------------------------------------------------------------------
# Semantic network
# ---------------------------------------------------------------------------


class SemanticNetwork:
    """Concept graph with spreading activation over the legal knowledge base."""

    def __init__(self, records: Sequence[Dict[str, Any]]) -> None:
        self.records: List[Dict[str, Any]] = list(records or [])

        self._stopwords: Set[str] = set()
        self._lemmatizer: Optional[WordNetLemmatizer] = None
        self._stopwords_ready = False
        self._wordnet_ready = False
        self._tagger_ready = False

        self._concepts: Dict[str, _ConceptNode] = {}
        self._token_index: Dict[str, Set[str]] = defaultdict(set)
        self._record_concepts: Dict[str, Dict[str, float]] = {}
        self._record_category: Dict[str, str] = {}
        self._category_records: Dict[str, List[str]] = {}
        self._category_concepts: Dict[str, Dict[str, float]] = {}
        self._neighbours: Dict[str, Dict[str, float]] = {}
        self._edge_count = 0

        self._initialised = False

    # -- lifecycle ---------------------------------------------------------

    @property
    def ready(self) -> bool:
        return self._initialised

    def initialize(self) -> "SemanticNetwork":
        """Build concept nodes, co-occurrence edges and record indexes."""
        if self._initialised:
            return self

        if not self.records:
            raise ValueError("SemanticNetwork needs at least one knowledge-base record.")

        self._setup_text_tools()
        self._build_concepts()

        if not self._concepts or not self._record_concepts:
            raise ValueError(
                "The semantic network could not build any concept nodes from the knowledge base. "
                "Check that records contain id, question, category and keywords."
            )

        self._build_neighbourhood()
        self._build_category_index()
        self._initialised = True

        LOGGER.info(
            "Semantic network ready: %d concepts, %d records, %d concept links.",
            len(self._concepts),
            len(self._record_concepts),
            self._edge_count,
        )
        return self

    # -- text tools --------------------------------------------------------

    def _setup_text_tools(self) -> None:
        try:
            self._stopwords = set(nltk_stopwords.words("english"))
            self._stopwords_ready = True
        except Exception as exc:  # noqa: BLE001 - offline fallback
            LOGGER.warning("Semantic network stop-word list unavailable: %s", exc)
            self._stopwords = set(_FALLBACK_STOPWORDS)
            self._stopwords_ready = False

        self._stopwords |= _EXTRA_STOPWORDS
        self._stopwords -= _NEGATIONS
        self._stopwords.discard("")

        try:
            lemmatizer = WordNetLemmatizer()
            if lemmatizer.lemmatize("rights", "n") != "rights":
                self._lemmatizer = lemmatizer
                self._wordnet_ready = True
            else:
                self._lemmatizer = None
                self._wordnet_ready = False
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Semantic network lemmatiser unavailable: %s", exc)
            self._lemmatizer = None
            self._wordnet_ready = False

        try:
            nltk.pos_tag(["rights"])
            self._tagger_ready = True
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Semantic network POS tagger unavailable: %s", exc)
            self._tagger_ready = False

    def _normalise(self, text: str) -> str:
        if not text:
            return ""
        text = unicodedata.normalize("NFKC", str(text)).translate(_QUOTE_TRANSLATION)
        text = text.lower().replace("'", "")
        text = _NON_ALNUM_RE.sub(" ", text)
        return _WHITESPACE_RE.sub(" ", text).strip()

    def _content_tokens(self, text: str) -> List[str]:
        normalised = self._normalise(text)
        return [
            token
            for token in _TOKEN_RE.findall(normalised)
            if token not in self._stopwords
            and (len(token) > 1 or token.isdigit())
        ]

    def _pos_tag(self, tokens: Sequence[str]) -> List[Tuple[str, str]]:
        if not tokens:
            return []
        if self._tagger_ready:
            try:
                return [(str(word), str(tag)) for word, tag in nltk.pos_tag(list(tokens))]
            except Exception:  # noqa: BLE001
                pass
        return [(token, "NN") for token in tokens]

    def _lemmatize(self, token: str, tag: str = "NN") -> str:
        token = token.strip().lower()
        if not token:
            return ""
        if _NUMBER_RE.match(token):
            return token
        if token in _PROTECTED_LEMMAS:
            return token

        if self._lemmatizer is not None:
            wordnet_pos = _PENN_TO_WORDNET.get(tag[:1].upper(), "n")
            try:
                lemma = self._lemmatizer.lemmatize(token, wordnet_pos)
                if lemma:
                    return lemma
            except Exception:  # noqa: BLE001
                pass
        return self._simple_lemmatize(token)

    @staticmethod
    def _simple_lemmatize(token: str) -> str:
        if token in _IRREGULAR_LEMMAS:
            return _IRREGULAR_LEMMAS[token]
        if len(token) <= 3:
            return token
        if token.endswith("ies") and len(token) > 4:
            return token[:-3] + "y"
        if token.endswith(("sses", "shes", "ches", "xes", "zes")):
            return token[:-2]
        if token.endswith("ing") and len(token) > 5:
            stem = token[:-3]
            if len(stem) > 2 and stem[-1] == stem[-2]:
                stem = stem[:-1]
            return stem
        if token.endswith("ed") and len(token) > 4:
            return token[:-2]
        if token.endswith("s") and not token.endswith(("ss", "us", "is")) and len(token) > 3:
            return token[:-1]
        return token

    def _terms(self, text: str) -> List[str]:
        tokens = self._content_tokens(text)
        if not tokens:
            return []
        return [self._lemmatize(token, tag) for token, tag in self._pos_tag(tokens)]

    def _phrase(self, text: str) -> str:
        return " ".join(self._terms(text))

    # -- graph construction ------------------------------------------------

    def _add_concept(
        self,
        label: str,
        display: str,
        record_id: str,
        category: str,
        weight: float,
        source: str,
        priority: int,
    ) -> None:
        label = (label or "").strip()
        if not label or not record_id:
            return
        if len(label) < 2 and not label.isdigit():
            return

        node = self._concepts.get(label)
        if node is None:
            node = _ConceptNode(
                label=label,
                display=(display or label).strip(),
                source=source,
                priority=priority,
                tokens=tuple(label.split()),
            )
            self._concepts[label] = node
        else:
            # Prefer a human-readable keyword/Act name over a bare question
            # token when the same concept appears in several sources.
            if priority > node.priority and display:
                node.display = display.strip()
                node.source = source
                node.priority = priority

        is_new_for_record = record_id not in node.records
        if is_new_for_record:
            node.records[record_id] = float(weight)
            if category:
                node.categories[category] += 1
        else:
            node.records[record_id] = max(node.records[record_id], float(weight))

        for token in node.tokens:
            self._token_index[token].add(label)

        record_map = self._record_concepts.setdefault(record_id, {})
        record_map[label] = max(record_map.get(label, 0.0), float(weight))

    def _keywords_from_record(self, record: Dict[str, Any]) -> List[str]:
        raw = record.get("keywords") or []
        if isinstance(raw, str):
            raw = re.split(r"[,;]", raw)
        if not isinstance(raw, (list, tuple)):
            return []
        return [str(item).strip() for item in raw if str(item).strip()]

    def _build_concepts(self) -> None:
        for record in self.records:
            record_id = str(record.get("id", "") or "").strip()
            if not record_id:
                continue

            category = str(record.get("category", "") or "").strip()
            self._record_category[record_id] = category
            self._category_records.setdefault(category, []).append(record_id)

            keywords = self._keywords_from_record(record)
            for keyword in keywords:
                label = self._phrase(keyword)
                self._add_concept(
                    label, keyword, record_id, category, 1.0, "keyword", 4
                )
                for token in label.split():
                    self._add_concept(
                        token, token, record_id, category, 0.55, "keyword-token", 2
                    )

            act_name = str(record.get("act_name", "") or "").strip()
            if act_name:
                act_label = self._phrase(act_name)
                self._add_concept(
                    act_label, act_name, record_id, category, 0.80, "act", 3
                )
                for token in act_label.split():
                    self._add_concept(
                        token, token, record_id, category, 0.45, "act-token", 1
                    )

            if category:
                category_label = self._phrase(category)
                self._add_concept(
                    category_label, category, record_id, category, 0.70, "category", 3
                )
                for token in category_label.split():
                    self._add_concept(
                        token, token, record_id, category, 0.45, "category-token", 1
                    )

            # Question terms make user paraphrases bridge to records whose
            # keyword list does not contain the exact user wording.
            question = str(record.get("question", "") or "")
            seen_terms: Set[str] = set()
            for term in self._terms(question):
                if term in seen_terms:
                    continue
                seen_terms.add(term)
                if len(seen_terms) > 10:
                    break
                self._add_concept(
                    term, term, record_id, category, 0.35, "question", 1
                )

    def _build_neighbourhood(self) -> None:
        co_occurrence: Counter = Counter()

        for record_id, concepts in self._record_concepts.items():
            ranked = sorted(
                concepts.items(),
                key=lambda item: (-item[1], -len(item[0].split()), item[0]),
            )[:MAX_CONCEPTS_PER_RECORD]
            labels = [label for label, _ in ranked]
            for index, left in enumerate(labels):
                for right in labels[index + 1 :]:
                    if left == right:
                        continue
                    pair = (left, right) if left < right else (right, left)
                    co_occurrence[pair] += 1

        raw_neighbours: Dict[str, Dict[str, float]] = defaultdict(dict)
        for (left, right), count in co_occurrence.items():
            left_node = self._concepts.get(left)
            right_node = self._concepts.get(right)
            if left_node is None or right_node is None:
                continue
            union = len(left_node.records) + len(right_node.records) - count
            if union <= 0:
                continue
            weight = 0.60 * (count / union)
            if weight < 0.02:
                continue
            raw_neighbours[left][right] = weight
            raw_neighbours[right][left] = weight

        self._neighbours = {}
        for label, neighbours in raw_neighbours.items():
            trimmed = sorted(
                neighbours.items(),
                key=lambda item: (-item[1], item[0]),
            )[:MAX_NEIGHBOURS]
            if trimmed:
                self._neighbours[label] = dict(trimmed)

        self._edge_count = sum(len(items) for items in self._neighbours.values()) // 2

    def _build_category_index(self) -> None:
        category_concepts: Dict[str, Dict[str, float]] = defaultdict(dict)
        for record_id, concepts in self._record_concepts.items():
            category = self._record_category.get(record_id, "")
            if not category:
                continue
            bucket = category_concepts[category]
            for label, weight in concepts.items():
                bucket[label] = max(bucket.get(label, 0.0), weight)
        self._category_concepts = dict(category_concepts)

    # -- query activation --------------------------------------------------

    def _match_seeds(
        self,
        tokens: Sequence[str],
        lemmas: Sequence[str],
        keywords: Sequence[str],
    ) -> Tuple[Dict[str, float], Set[str], Set[str]]:
        token_set = {
            str(item).strip().lower()
            for item in tokens
            if str(item).strip()
        }
        lemma_set = {
            str(item).strip().lower()
            for item in lemmas
            if str(item).strip()
        }
        query_terms = token_set | lemma_set

        keyword_labels: Set[str] = set()
        for item in keywords:
            if isinstance(item, dict):
                item = item.get("keyword", "") or item.get("name", "")
            label = self._phrase(str(item))
            if not label:
                continue
            keyword_labels.add(label)
            query_terms.update(label.split())

        seeds: Dict[str, float] = {}

        def add(label: str, weight: float) -> None:
            if label in self._concepts:
                seeds[label] = max(seeds.get(label, 0.0), float(weight))

        # 1. Exact multi-word keyword phrases carry the strongest signal.
        for label in keyword_labels:
            adjusted = 0.85 if label in _HUB_TERMS else 1.25
            add(label, adjusted)

        # 2. Individual lemmas and tokens.
        for term in lemma_set:
            add(term, 0.45 if term in _HUB_TERMS else 0.95)
        for term in token_set:
            add(term, 0.35 if term in _HUB_TERMS else 0.70)

        # 3. Components of keyword phrases.
        for label in keyword_labels:
            for token in label.split():
                add(token, 0.30 if token in _HUB_TERMS else 0.55)

        # 4. A multi-word concept whose every token is present in the query.
        #    This catches paraphrases such as "right information" matching
        #    "right to information" without requiring the exact wording.
        candidates: Set[str] = set()
        for term in query_terms:
            candidates.update(self._token_index.get(term, ()))
        for label in candidates:
            node = self._concepts.get(label)
            if node is None or len(node.tokens) < 2:
                continue
            if all(token in query_terms for token in node.tokens):
                add(label, 1.05 if label in keyword_labels else 0.80)

        matched_terms = {
            term for term in query_terms if term in self._concepts
        }
        return seeds, matched_terms, query_terms

    def _spread(self, seeds: Dict[str, float]) -> Dict[str, float]:
        if not seeds:
            return {}

        max_seed = max(seeds.values(), default=0.0)
        if max_seed <= 0:
            return {}

        base = {label: weight / max_seed for label, weight in seeds.items()}
        current = dict(base)

        for _ in range(SPREAD_ITERATIONS):
            incoming: Dict[str, float] = defaultdict(float)
            for label, value in current.items():
                for neighbour, edge_weight in self._neighbours.get(label, {}).items():
                    incoming[neighbour] += value * edge_weight * SPREAD_FACTOR

            new_activation: Dict[str, float] = {}
            for label in set(base) | set(incoming):
                value = SEED_RETENTION * base.get(label, 0.0) + incoming.get(label, 0.0)
                if value > 0:
                    new_activation[label] = value

            max_value = max(new_activation.values(), default=0.0)
            if max_value <= 0:
                break
            current = {
                label: value / max_value
                for label, value in new_activation.items()
                if value / max_value >= MIN_ACTIVATION
            }

        # Keep the original query concepts visible even if a strongly linked
        # neighbour briefly outscored them.
        for label, value in base.items():
            current[label] = max(current.get(label, 0.0), value * 0.90)

        return current

    # -- projection to records and categories ------------------------------

    def _score_records(self, activation: MappingLike) -> Dict[str, float]:
        raw_scores: Dict[str, float] = {}
        for record_id, concepts in self._record_concepts.items():
            score = 0.0
            for label, weight in concepts.items():
                score += activation.get(label, 0.0) * weight
            if score > 0:
                raw_scores[record_id] = score

        if not raw_scores:
            return {}

        max_score = max(raw_scores.values())
        if max_score <= 0:
            return {}

        normalised = {
            record_id: score / max_score
            for record_id, score in raw_scores.items()
        }
        return {
            record_id: round(score, 4)
            for record_id, score in sorted(
                normalised.items(), key=lambda item: (-item[1], item[0])
            )
            if score >= 0.01
        }

    def _score_categories(
        self,
        record_scores: Dict[str, float],
        activation: MappingLike,
    ) -> Dict[str, float]:
        direct_raw: Dict[str, float] = {}
        for category, concepts in self._category_concepts.items():
            direct_raw[category] = sum(
                activation.get(label, 0.0) * weight
                for label, weight in concepts.items()
            )
        max_direct = max(direct_raw.values(), default=0.0)

        raw_scores: Dict[str, float] = {}
        for category, record_ids in self._category_records.items():
            values = [record_scores.get(record_id, 0.0) for record_id in record_ids]
            if not values:
                continue
            best = max(values)
            mean = sum(values) / len(values)
            direct = (
                direct_raw.get(category, 0.0) / max_direct
                if max_direct > 0
                else 0.0
            )
            raw_scores[category] = 0.60 * best + 0.25 * mean + 0.15 * direct

        max_raw = max(raw_scores.values(), default=0.0)
        if max_raw <= 0:
            return {}

        normalised = {
            category: score / max_raw
            for category, score in raw_scores.items()
        }
        return {
            category: round(score, 4)
            for category, score in sorted(
                normalised.items(), key=lambda item: (-item[1], item[0])
            )
            if score >= 0.01
        }

    # -- output helpers ----------------------------------------------------

    def _display_concepts(
        self,
        labels: Iterable[str],
        limit: int,
    ) -> List[str]:
        result: List[str] = []
        seen: Set[str] = set()
        for label in labels:
            node = self._concepts.get(label)
            if node is None:
                continue
            display = node.display.strip()
            key = display.lower()
            if not display or key in seen:
                continue
            # Bare article/helpline/year numbers are kept inside the graph but
            # are not useful as user-facing "related concept" chips.
            if label.replace(" ", "").isdigit():
                continue
            seen.add(key)
            result.append(display)
            if len(result) >= limit:
                break
        return result

    def _related_concepts(
        self,
        activation: MappingLike,
        seed_labels: Set[str],
        record_scores: Dict[str, float],
    ) -> List[str]:
        scores: Dict[str, float] = {}

        for label, value in activation.items():
            if label in seed_labels:
                continue
            node = self._concepts.get(label)
            if node is None or label in _HUB_TERMS:
                continue
            specificity = 1.0 / (1.0 + math.log1p(len(node.records)))
            scores[label] = max(scores.get(label, 0.0), value * specificity)

        # Concepts belonging to the strongest records are often more useful to
        # display than a weakly activated global neighbour.
        for record_id, _record_score in sorted(
            record_scores.items(), key=lambda item: (-item[1], item[0])
        )[:3]:
            for label, edge_weight in self._record_concepts.get(record_id, {}).items():
                if label in seed_labels or label in _HUB_TERMS:
                    continue
                node = self._concepts.get(label)
                if node is None:
                    continue
                value = activation.get(label, 0.0)
                if value <= 0:
                    continue
                specificity = 1.0 / (1.0 + math.log1p(len(node.records)))
                score = value * specificity * (0.70 + 0.30 * edge_weight)
                scores[label] = max(scores.get(label, 0.0), score)

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return self._display_concepts(
            [label for label, _ in ranked], MAX_RELATED_CONCEPTS
        )

    def _empty_analysis(self) -> SemanticAnalysis:
        return SemanticAnalysis(
            activated_concepts=[],
            categories=[],
            related_concepts=[],
        )

    # -- public API --------------------------------------------------------

    def analyze(
        self,
        tokens: Optional[Sequence[str]] = None,
        lemmas: Optional[Sequence[str]] = None,
        keywords: Optional[Sequence[str]] = None,
    ) -> SemanticAnalysis:
        """Activate the network for a processed user question."""
        if not self._initialised:
            raise RuntimeError(
                "SemanticNetwork.initialize() must be called before analyze()."
            )

        token_list = list(tokens or [])
        lemma_list = list(lemmas or [])
        keyword_list = list(keywords or [])

        if not token_list and not lemma_list and not keyword_list:
            return self._empty_analysis()

        seeds, matched_terms, _query_terms = self._match_seeds(
            token_list, lemma_list, keyword_list
        )
        if not seeds:
            return self._empty_analysis()

        activation = self._spread(seeds)
        if not activation:
            return self._empty_analysis()

        # Coverage is measured over unique lemmas (falling back to tokens) so
        # that an inflected token and its lemma are not counted twice. A term
        # counts as understood when it, or its simple lemma, is a concept.
        coverage_units = {
            str(item).strip().lower()
            for item in (lemma_list or token_list)
            if str(item).strip()
        }
        matched_units = {
            term
            for term in coverage_units
            if term in matched_terms
            or self._simple_lemmatize(term) in matched_terms
        }
        coverage = (
            len(matched_units) / len(coverage_units)
            if coverage_units
            else 0.0
        )
        coverage = max(0.0, min(1.0, coverage))

        record_scores = self._score_records(activation)
        category_scores = self._score_categories(record_scores, activation)

        # Low query coverage means only a small part of the question was
        # understood by the graph, so the semantic contribution is reduced.
        if coverage < 1.0:
            record_scores = {
                record_id: score * coverage
                for record_id, score in record_scores.items()
            }
            category_scores = {
                category: score * coverage
                for category, score in category_scores.items()
            }

        categories = [
            category
            for category, score in category_scores.items()
            if score >= 0.05
        ][:5]

        seed_labels = set(seeds)
        activated_labels = sorted(
            activation.items(), key=lambda item: (-item[1], item[0])
        )
        activated_concepts = self._display_concepts(
            [label for label, _ in activated_labels], MAX_ACTIVATED_CONCEPTS
        )
        seed_concepts = self._display_concepts(
            [
                label
                for label, _ in sorted(
                    seeds.items(), key=lambda item: (-item[1], item[0])
                )
            ],
            MAX_RELATED_CONCEPTS,
        )
        related_concepts = self._related_concepts(
            activation, seed_labels, record_scores
        )

        # Keep the payload compact for the health/debug view.
        activation_view = {
            label: round(value, 4)
            for label, value in activated_labels[:25]
        }

        return SemanticAnalysis(
            activated_concepts=activated_concepts,
            categories=categories,
            related_concepts=related_concepts,
            activation=activation_view,
            category_scores={
                category: round(score, 4)
                for category, score in category_scores.items()
            },
            record_scores={
                record_id: round(score, 4)
                for record_id, score in record_scores.items()
            },
            seed_concepts=seed_concepts,
            matched_terms=sorted(matched_terms),
            coverage=round(coverage, 4),
        )

    # -- diagnostics -------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        average_concepts = (
            sum(len(concepts) for concepts in self._record_concepts.values())
            / len(self._record_concepts)
            if self._record_concepts
            else 0.0
        )
        return {
            "concepts": len(self._concepts),
            "records": len(self._record_concepts),
            "categories": len(self._category_records),
            "concept_links": self._edge_count,
            "average_concepts_per_record": round(average_concepts, 1),
            "max_concepts_per_record": MAX_CONCEPTS_PER_RECORD,
            "max_neighbours": MAX_NEIGHBOURS,
            "spread_iterations": SPREAD_ITERATIONS,
            "nltk": {
                "stopwords": self._stopwords_ready,
                "wordnet": self._wordnet_ready,
                "pos_tagger": self._tagger_ready,
            },
        }


# A tiny type alias keeps the scoring helpers readable without importing
# typing.Mapping at runtime in older Python versions.
__all__ = [
    "SemanticNetwork",
    "SemanticAnalysis",
]
