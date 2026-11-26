"""
NLP and retrieval engine for the Smart Legal Advice Chatbot.

Pipeline implemented here
-------------------------
    raw question
        -> unicode/contraction normalisation
        -> tokenisation (NLTK punkt, regex fallback)
        -> stop-word removal
        -> POS tagging
        -> WordNet lemmatisation
        -> legal keyword extraction
        -> intent recognition
        -> dual TF-IDF vectorisation (word 1-2 grams + char 3-5 grams)
        -> cosine-similarity ranking of knowledge-base questions
        -> keyword-overlap evidence for the rule-based reasoning stage

The module deliberately has no Flask or UI code, and no legal answers are
stored here. It only transforms text and ranks the records it is given.

Only NLTK is required. TF-IDF and cosine similarity are implemented directly
with sparse dictionaries so the project does not need scikit-learn/numpy.
"""

from __future__ import annotations

import difflib
import logging
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import nltk
from nltk.corpus import stopwords as nltk_stopwords
from nltk.stem import WordNetLemmatizer

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tunable constants
# ---------------------------------------------------------------------------

MAX_KEYWORDS = 12
WORD_SIMILARITY_WEIGHT = 0.72
CHAR_SIMILARITY_WEIGHT = 0.28
WORD_NGRAM_RANGE = (1, 2)
CHAR_NGRAM_RANGE = (3, 5)

# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------

_URL_OR_EMAIL_RE = re.compile(r"https?://\S+|www\.\S+|\S+@\S+\.\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_FALLBACK_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_NUMBER_RE = re.compile(r"^[0-9]+[a-z]?$")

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

_CONTRACTIONS = {
    "what's": "what is",
    "whats": "what is",
    "it's": "it is",
    "its": "its",
    "i'm": "i am",
    "im": "i am",
    "don't": "do not",
    "dont": "do not",
    "doesn't": "does not",
    "doesnt": "does not",
    "didn't": "did not",
    "didnt": "did not",
    "can't": "cannot",
    "cant": "cannot",
    "won't": "will not",
    "wont": "will not",
    "isn't": "is not",
    "isnt": "is not",
    "aren't": "are not",
    "arent": "are not",
    "wasn't": "was not",
    "wasnt": "was not",
    "weren't": "were not",
    "werent": "were not",
    "haven't": "have not",
    "havent": "have not",
    "hasn't": "has not",
    "hasnt": "has not",
    "hadn't": "had not",
    "hadnt": "had not",
    "wouldn't": "would not",
    "wouldnt": "would not",
    "shouldn't": "should not",
    "shouldnt": "should not",
    "couldn't": "could not",
    "couldnt": "could not",
    "mustn't": "must not",
    "mustnt": "must not",
    "let's": "let us",
    "lets": "let us",
    "i've": "i have",
    "ive": "i have",
    "we've": "we have",
    "weve": "we have",
    "they've": "they have",
    "theyve": "they have",
    "you've": "you have",
    "youve": "you have",
    "i'll": "i will",
    "they're": "they are",
    "theyre": "they are",
    "we're": "we are",
    "you're": "you are",
    "youre": "you are",
    "who's": "who is",
    "whos": "who is",
    "that's": "that is",
    "thats": "that is",
    "there's": "there is",
    "theres": "there is",
    "here's": "here is",
    "heres": "here is",
    "ain't": "is not",
}

# Negations are deliberately removed from the stop-word list. "My salary is
# not paid" must not be reduced to the same bag of words as "my salary is
# paid"; the reasoning layer also uses these terms as signals.
_NEGATIONS = {"not", "no", "never", "without", "cannot", "none", "neither", "nor"}

# Generic words that are useful in a sentence but weak on their own as legal
# keywords. Multi-word phrases containing them are still allowed.
_WEAK_KEYWORDS = {
    "a",
    "an",
    "the",
    "act",
    "section",
    "law",
    "laws",
    "legal",
    "legally",
    "india",
    "indian",
    "government",
    "question",
    "answer",
    "case",
    "matter",
    "thing",
    "things",
    "person",
    "people",
    "time",
    "way",
    "please",
    "kindly",
    "help",
    "need",
    "want",
    "know",
    "tell",
    "say",
    "give",
    "provide",
    "explain",
    "define",
    "mean",
    "meaning",
    "can",
    "could",
    "would",
    "should",
    "will",
    "may",
    "might",
    "must",
    "do",
    "does",
    "did",
    "is",
    "are",
    "was",
    "were",
}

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
    "thankyou",
    "okay",
    "ok",
    "yeah",
    "yes",
    "also",
    "just",
    "really",
    "exactly",
    "basically",
    "actually",
    "tell",
    "explain",
    "define",
    "meaning",
    "mean",
    "want",
    "need",
    "know",
    "ask",
    "asking",
    "give",
    "provide",
    "say",
    "says",
    "said",
    "kind",
    "sort",
    "something",
    "anything",
    "everything",
    "someone",
    "anyone",
    "thing",
    "things",
    "able",
    "possible",
    "regarding",
    "related",
    "relating",
    "concerning",
    "lot",
    "lots",
}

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

# ---------------------------------------------------------------------------
# NLTK data bootstrap
# ---------------------------------------------------------------------------

_NLTK_RESOURCES: Tuple[Tuple[str, str], ...] = (
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
)


def _nltk_resource_available(path: str) -> bool:
    """True when an NLTK resource can be loaded, including zipped packages.

    ``nltk.data.find("corpora/wordnet")`` does not always resolve a resource
    that is installed as ``wordnet.zip`` (NLTK 3.10 behaviour), so test the
    archive path as well.
    """
    for candidate in (path, path.rstrip("/") + ".zip"):
        try:
            nltk.data.find(candidate)
            return True
        except LookupError:
            continue
    return False


def _ensure_nltk_data() -> None:
    """Download only the NLTK datasets that are missing.

    If the machine has no internet access the download fails quietly and the
    engine falls back to its built-in tokeniser/stop-word/lemmatiser rules.
    That keeps a classroom demo working even on an offline laptop.
    """
    missing: List[str] = []
    for path, package in _NLTK_RESOURCES:
        if not _nltk_resource_available(path):
            missing.append(package)

    if not missing:
        return

    LOGGER.info("Downloading missing NLTK datasets: %s", ", ".join(missing))
    for package in missing:
        try:
            nltk.download(package, quiet=True, raise_on_error=False)
        except Exception as exc:  # noqa: BLE001 - offline machines must still work
            LOGGER.warning("Could not download NLTK package %r: %s", package, exc)


# ---------------------------------------------------------------------------
# Lightweight, sklearn-free TF-IDF
# ---------------------------------------------------------------------------

SparseVector = Dict[str, float]


def _cosine_similarity(left: SparseVector, right: SparseVector) -> float:
    """Cosine similarity of two L2-normalised sparse vectors."""
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    score = 0.0
    for term, weight in left.items():
        other = right.get(term)
        if other:
            score += weight * other
    if score < 0.0:
        return 0.0
    if score > 1.0:
        return 1.0
    return score


class _TfidfVectorizer:
    """Small sparse TF-IDF vectoriser with cosine-normalised output.

    Supports the two analysers used by the project:

    ``word``  unigrams + bigrams of pre-lemmatised tokens
    ``char``  3-5 character n-grams inside padded word boundaries

    The character analyser gives the retrieval step tolerance for spelling
    mistakes ("harrasment" still shares most character n-grams with
    "harassment"), while the word analyser provides precise legal matching.
    """

    def __init__(
        self,
        analyzer: str,
        ngram_range: Tuple[int, int],
        max_features: Optional[int] = None,
        min_df: int = 1,
        sublinear_tf: bool = True,
    ) -> None:
        if analyzer not in {"word", "char"}:
            raise ValueError("analyzer must be 'word' or 'char'")
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = max(1, int(min_df))
        self.sublinear_tf = sublinear_tf

        self.idf: Dict[str, float] = {}
        self.document_vectors: List[SparseVector] = []
        self.vocabulary_size = 0

    # -- analysis ---------------------------------------------------------

    def _analyze(self, document: Union[str, Sequence[str]]) -> List[str]:
        if self.analyzer == "word":
            tokens = [str(token) for token in document if str(token).strip()]
            low, high = self.ngram_range
            terms: List[str] = []
            for size in range(low, high + 1):
                if size == 1:
                    terms.extend(tokens)
                elif size > 1 and len(tokens) >= size:
                    for index in range(len(tokens) - size + 1):
                        terms.append(" ".join(tokens[index : index + size]))
            return terms

        text = str(document).lower()
        low, high = self.ngram_range
        terms = []
        for token in _FALLBACK_TOKEN_RE.findall(text):
            padded = f" {token} "
            for size in range(low, high + 1):
                if len(padded) < size:
                    continue
                for index in range(len(padded) - size + 1):
                    terms.append(padded[index : index + size])
        return terms

    # -- fitting / transforming ------------------------------------------

    def fit_transform(self, documents: Sequence[Union[str, Sequence[str]]]) -> List[SparseVector]:
        if not documents:
            self.idf = {}
            self.document_vectors = []
            self.vocabulary_size = 0
            return []

        document_frequency: Counter = Counter()
        analyzed_documents: List[List[str]] = []

        for document in documents:
            terms = self._analyze(document)
            analyzed_documents.append(terms)
            document_frequency.update(set(terms))

        candidates = [
            (term, count)
            for term, count in document_frequency.items()
            if count >= self.min_df
        ]
        if self.max_features and len(candidates) > self.max_features:
            candidates.sort(key=lambda item: (-item[1], item[0]))
            candidates = candidates[: self.max_features]

        document_count = len(documents)
        self.idf = {
            term: math.log((1.0 + document_count) / (1.0 + count)) + 1.0
            for term, count in candidates
        }
        self.vocabulary_size = len(self.idf)
        self.document_vectors = [
            self._vectorize(terms) for terms in analyzed_documents
        ]
        return self.document_vectors

    def transform(self, document: Union[str, Sequence[str]]) -> SparseVector:
        return self._vectorize(self._analyze(document))

    def _vectorize(self, terms: Iterable[str]) -> SparseVector:
        counts = Counter(terms)
        vector: SparseVector = {}
        for term, count in counts.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            if self.sublinear_tf:
                tf = 1.0 + math.log(count)
            else:
                tf = float(count)
            vector[term] = tf * idf

        norm = math.sqrt(sum(weight * weight for weight in vector.values()))
        if norm > 0.0:
            for term in vector:
                vector[term] /= norm
        return vector


# ---------------------------------------------------------------------------
# Public result objects
# ---------------------------------------------------------------------------


@dataclass
class ProcessedQuery:
    """Everything the rest of the pipeline needs to know about one question.

    The first five fields form the locked interface used by ``chatbot.py`` and
    ``reasoning.py``. The remaining fields are optional metadata.
    """

    original: str
    tokens: List[str]
    filtered_tokens: List[str]
    lemmas: List[str]
    keywords: List[str]
    intent: str = "legal_query"
    normalised: str = ""
    pos_tags: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def content_terms(self) -> List[str]:
        """Unique, order-preserving content terms (lemmas first)."""
        return list(dict.fromkeys(self.lemmas or self.filtered_tokens))

    def as_dict(self) -> Dict[str, Any]:
        return {
            "original": self.original,
            "tokens": list(self.tokens),
            "filtered_tokens": list(self.filtered_tokens),
            "lemmas": list(self.lemmas),
            "keywords": list(self.keywords),
            "intent": self.intent,
        }


@dataclass
class ScoredRecord:
    """One knowledge-base record and every score attached to it."""

    record: Dict[str, Any]
    similarity: float
    keyword_score: float = 0.0
    matched_keywords: List[str] = field(default_factory=list)
    word_similarity: float = 0.0
    char_similarity: float = 0.0

    @property
    def id(self) -> str:
        return str(self.record.get("id", ""))

    @property
    def question(self) -> str:
        return str(self.record.get("question", ""))

    @property
    def category(self) -> str:
        return str(self.record.get("category", ""))

    def as_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "category": self.category,
            "similarity": round(self.similarity, 4),
            "keyword_score": round(self.keyword_score, 4),
            "word_similarity": round(self.word_similarity, 4),
            "char_similarity": round(self.char_similarity, 4),
            "matched_keywords": list(self.matched_keywords),
        }


@dataclass
class _IndexedRecord:
    """A record plus the pre-computed fields needed for fast ranking."""

    record: Dict[str, Any]
    word_tokens: List[str]
    char_text: str
    keyword_phrases: Set[str]
    keyword_tokens: Set[str]


# ---------------------------------------------------------------------------
# Intent recognition vocabulary
# ---------------------------------------------------------------------------

_IDENTITY_PHRASES = (
    "are you a lawyer",
    "are you lawyer",
    "are you an advocate",
    "are you advocate",
    "are you a legal professional",
    "are you a human",
    "are you human",
    "are you a robot",
    "are you a bot",
    "are you real",
    "are you an ai",
    "can you represent me",
    "can you fight my case",
    "will you represent me",
    "do you represent clients",
    "is this legal advice",
    "are you giving legal advice",
    "is this professional legal advice",
    "who are you",
    "what are you",
)

_ABOUT_PHRASES = (
    "about yourself",
    "about you",
    "about this project",
    "about this chatbot",
    "about the chatbot",
    "tell me about yourself",
    "tell me about this project",
    "tell me about this chatbot",
    "how do you work",
    "how does this work",
    "how does it work",
    "what technology",
    "what model",
    "who made you",
    "who built you",
    "who created you",
    "what can you do",
    "what are your features",
    "what is this chatbot",
    "what is this project",
    "what do you do",
)

_HELP_PHRASES = (
    "how to use",
    "how do i use",
    "how can i use",
    "how can you help",
    "how do you help",
    "what can i ask",
    "what should i ask",
    "what can i ask you",
    "give me examples",
    "show me examples",
    "help me use",
    "what are the options",
)

_GREETING_TERMS = {
    "hi",
    "hello",
    "hey",
    "namaste",
    "greetings",
    "good",
    "morning",
    "afternoon",
    "evening",
    "night",
    "day",
    "there",
    "everyone",
    "all",
    "sir",
    "madam",
    "assistant",
    "bot",
    "chatbot",
}

_THANKS_TERMS = {
    "thanks",
    "thank",
    "thankyou",
    "thx",
    "appreciate",
    "appreciated",
    "grateful",
    "gratitude",
    "lot",
    "lots",
    "much",
    "very",
}

_POLITE_FILLER = {
    "please",
    "kindly",
    "just",
    "quick",
    "question",
    "asking",
    "ask",
    "want",
    "need",
    "to",
    "a",
    "an",
    "the",
    "you",
    "your",
    "i",
    "me",
    "my",
}

# Common abbreviations and synonyms. Expanding them helps the keyword layer
# connect a short user phrase to the full legal term used in the knowledge
# base. The keys are matched against the normalised question text.
_ALIAS_MAP: Dict[str, str] = {
    "it act": "information technology act",
    "it act 2000": "information technology act 2000",
    "bns": "bharatiya nyaya sanhita",
    "bnss": "bharatiya nagarik suraksha sanhita",
    "ipc": "indian penal code",
    "crpc": "code of criminal procedure",
    "rti": "right to information",
    "rti act": "right to information act",
    "fir": "first information report",
    "cp act": "consumer protection act",
    "consumer act": "consumer protection act",
    "mv act": "motor vehicles act",
    "motor vehicle act": "motor vehicles act",
    "posh act": "sexual harassment of women at workplace act",
    "pocso": "protection of children from sexual offences act",
    "epf": "employees provident fund",
    "pf": "provident fund",
    "gst": "goods and services tax",
    "upi": "unified payments interface",
    "otp": "one time password",
    "cctv": "closed circuit television",
}

# POS tag -> WordNet part of speech.
_PENN_TO_WORDNET = {
    "N": "n",
    "V": "v",
    "J": "a",
    "R": "r",
}

# A few words that WordNet's morphological rules handle surprisingly badly
# (for example "boss" is reduced to the Latin genus "bos"). They are kept as
# they are because they are common in workplace questions.
_PROTECTED_LEMMAS = {"boss", "bus", "gas"}

# Irregular forms used by the offline suffix fallback.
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
    "men": "man",
    "people": "person",
    "feet": "foot",
    "teeth": "tooth",
    "data": "data",
    "media": "medium",
    "criteria": "criterion",
}


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------


class NLPEngine:
    """Preprocesses questions and ranks knowledge-base records."""

    def __init__(self, records: Sequence[Dict[str, Any]]) -> None:
        self.records: List[Dict[str, Any]] = list(records or [])

        self.stopwords: Set[str] = set()
        self._lemmatizer: Optional[WordNetLemmatizer] = None
        self._tokenizer_ready = False
        self._stopwords_ready = False
        self._wordnet_ready = False
        self._tagger_ready = False

        self._documents: List[_IndexedRecord] = []
        self._word_vectorizer = _TfidfVectorizer(
            analyzer="word",
            ngram_range=WORD_NGRAM_RANGE,
            max_features=30000,
        )
        self._char_vectorizer = _TfidfVectorizer(
            analyzer="char",
            ngram_range=CHAR_NGRAM_RANGE,
            max_features=50000,
        )
        self._word_vectors: List[SparseVector] = []
        self._char_vectors: List[SparseVector] = []

        # Global vocabulary built from the knowledge base.
        self._keyword_phrases: List[Tuple[str, str]] = []
        self._keyword_tokens: Set[str] = set()
        self._aliases: Dict[str, str] = {}

        # Conservative spelling correction. ``priority`` holds the words that
        # appear on the retrieval surface (questions, keywords, Act names and
        # categories); ``vocabulary`` additionally covers answer text so a
        # correctly spelled but rare word is not accidentally rewritten.
        self._spelling_priority: Set[str] = set()
        self._spelling_vocabulary: Set[str] = set()
        self._spelling_priority_candidates: List[str] = []
        self._spelling_candidates: List[str] = []
        self._spelling_cache: Dict[str, Optional[str]] = {}

        self._initialised = False
        self._average_document_terms = 0.0
        self._fitted_documents = 0

    # -- lifecycle ---------------------------------------------------------

    @property
    def ready(self) -> bool:
        return self._initialised

    def initialize(self) -> "NLPEngine":
        """Prepare NLTK resources, vocabulary and TF-IDF indexes."""
        if self._initialised:
            return self

        if not self.records:
            raise ValueError("NLPEngine needs at least one knowledge-base record.")

        _ensure_nltk_data()
        self._setup_nltk()
        self._build_vocabulary()
        self._build_documents()
        self._fit_indexes()
        self._initialised = True

        LOGGER.info(
            "NLP ready: %d documents, word vocab %d, char vocab %d.",
            self._fitted_documents,
            self._word_vectorizer.vocabulary_size,
            self._char_vectorizer.vocabulary_size,
        )
        return self

    def _ensure_initialised(self) -> None:
        if not self._initialised:
            raise RuntimeError("NLPEngine.initialize() must be called before processing text.")

    def _setup_nltk(self) -> None:
        # Tokeniser. NLTK >= 3.9 needs punkt_tab; old versions use punkt.
        try:
            nltk.word_tokenize("This is a tokenizer check.")
            self._tokenizer_ready = True
        except Exception as exc:  # noqa: BLE001 - fallback keeps the model usable
            LOGGER.warning("NLTK tokeniser unavailable, using regex tokeniser: %s", exc)
            self._tokenizer_ready = False

        # Stop words.
        try:
            self.stopwords = set(nltk_stopwords.words("english"))
            self._stopwords_ready = True
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("NLTK stop-word list unavailable, using built-in list: %s", exc)
            self.stopwords = set(_FALLBACK_STOPWORDS)
            self._stopwords_ready = False

        self.stopwords |= _EXTRA_STOPWORDS
        self.stopwords -= _NEGATIONS
        self.stopwords.discard("")

        # Lemmatiser.
        try:
            lemmatizer = WordNetLemmatizer()
            if lemmatizer.lemmatize("rights", "n") != "rights":
                self._lemmatizer = lemmatizer
                self._wordnet_ready = True
            else:
                self._lemmatizer = None
                self._wordnet_ready = False
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("WordNet lemmatiser unavailable, using suffix rules: %s", exc)
            self._lemmatizer = None
            self._wordnet_ready = False

        # POS tagger.
        try:
            nltk.pos_tag(["rights"])
            self._tagger_ready = True
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("NLTK POS tagger unavailable, treating words as nouns: %s", exc)
            self._tagger_ready = False

    # -- public API --------------------------------------------------------

    def process(self, text: str) -> ProcessedQuery:
        """Run the full preprocessing pipeline on one question."""
        self._ensure_initialised()

        original = text.strip() if isinstance(text, str) else ""
        normalised = self._normalise(original)
        normalised = self._correct_spelling_text(normalised)
        tokens = self._tokenize(normalised)

        filtered_tokens: List[str] = []
        for token in tokens:
            if token in self.stopwords:
                continue
            if len(token) == 1 and not token.isdigit():
                continue
            filtered_tokens.append(token)

        pos_tags = self._pos_tag(filtered_tokens)
        lemmas = self._lemmatize_tags(pos_tags)
        keywords = self._extract_keywords(
            normalised=normalised,
            tokens=tokens,
            filtered_tokens=filtered_tokens,
            lemmas=lemmas,
            pos_tags=pos_tags,
        )
        intent = self._detect_intent(
            normalised=normalised,
            tokens=tokens,
            filtered_tokens=filtered_tokens,
        )

        return ProcessedQuery(
            original=original,
            tokens=tokens,
            filtered_tokens=filtered_tokens,
            lemmas=lemmas,
            keywords=keywords,
            intent=intent,
            normalised=normalised,
            pos_tags=pos_tags,
        )

    def rank(
        self,
        query: Union[str, ProcessedQuery],
        top_k: int = 10,
    ) -> List[ScoredRecord]:
        """Rank records for a question using TF-IDF, cosine and keywords."""
        self._ensure_initialised()

        if isinstance(query, ProcessedQuery):
            processed = query
        else:
            processed = self.process(str(query or ""))

        limit = max(1, min(int(top_k), len(self.records)))
        if not processed.filtered_tokens:
            return []

        # The alias/keyword expansion is added to both analysers. Without this
        # a short query such as "IT Act" would reach the word vectoriser as
        # only ["act"], while the full phrase exists in the knowledge base.
        query_word_tokens = list(processed.lemmas)
        for keyword in processed.keywords:
            query_word_tokens.extend(str(keyword).split())

        query_words = self._word_vectorizer.transform(query_word_tokens)
        query_char_text = processed.normalised
        if processed.keywords:
            # Repeating the extracted legal keywords gives them a slightly
            # higher term frequency, which is a simple and effective form of
            # query expansion for short questions.
            query_char_text = " ".join([query_char_text, " ".join(processed.keywords)])
        query_chars = self._char_vectorizer.transform(query_char_text)

        scored: List[ScoredRecord] = []
        for index, document in enumerate(self._documents):
            word_similarity = _cosine_similarity(query_words, self._word_vectors[index])
            char_similarity = _cosine_similarity(query_chars, self._char_vectors[index])
            similarity = (
                WORD_SIMILARITY_WEIGHT * word_similarity
                + CHAR_SIMILARITY_WEIGHT * char_similarity
            )

            keyword_score, matched_keywords = self._keyword_overlap(
                processed, document
            )
            scored.append(
                ScoredRecord(
                    record=document.record,
                    similarity=similarity,
                    keyword_score=keyword_score,
                    matched_keywords=matched_keywords,
                    word_similarity=word_similarity,
                    char_similarity=char_similarity,
                )
            )

        scored.sort(
            key=lambda item: (
                -item.similarity,
                -item.keyword_score,
                str(item.record.get("id", "")),
            )
        )
        return scored[:limit]

    def search(self, text: str, top_k: int = 20) -> List[ScoredRecord]:
        """Convenience wrapper used by the /api/legal/search endpoint."""
        self._ensure_initialised()
        if not isinstance(text, str) or not text.strip():
            return []
        return self.rank(self.process(text), top_k=top_k)

    def detect_intent(self, text: str) -> str:
        """Public intent helper for callers that only have raw text."""
        self._ensure_initialised()
        processed = self.process(text)
        return processed.intent

    # -- text cleaning -----------------------------------------------------

    @staticmethod
    def _normalise(text: str) -> str:
        if not text:
            return ""
        text = unicodedata.normalize("NFKC", text).translate(_QUOTE_TRANSLATION)
        text = text.lower()
        text = _URL_OR_EMAIL_RE.sub(" ", text)

        for contraction, expansion in _CONTRACTIONS.items():
            if contraction in text:
                text = re.sub(
                    r"(?<![a-z0-9])" + re.escape(contraction) + r"(?![a-z0-9])",
                    expansion,
                    text,
                )

        # Remaining apostrophes are possessives or unusual contractions. Drop
        # them so "lawyer's" becomes "lawyers" and lemmatises to "lawyer".
        text = text.replace("'", "")
        text = _NON_ALNUM_RE.sub(" ", text)
        return _WHITESPACE_RE.sub(" ", text).strip()

    def _tokenize(self, normalised: str) -> List[str]:
        if not normalised:
            return []
        if self._tokenizer_ready:
            try:
                tokens = nltk.word_tokenize(normalised)
            except Exception:  # noqa: BLE001 - one failed call must not break chat
                tokens = _FALLBACK_TOKEN_RE.findall(normalised)
        else:
            tokens = _FALLBACK_TOKEN_RE.findall(normalised)
        return [
            token
            for token in (str(item).strip().lower() for item in tokens)
            if token and re.search(r"[a-z0-9]", token)
        ]

    # -- POS tagging and lemmatisation ------------------------------------

    def _pos_tag(self, tokens: Sequence[str]) -> List[Tuple[str, str]]:
        if not tokens:
            return []
        if self._tagger_ready:
            try:
                return [(str(word), str(tag)) for word, tag in nltk.pos_tag(list(tokens))]
            except Exception:  # noqa: BLE001
                pass
        return [(token, "NN") for token in tokens]

    def _lemmatize_tags(self, pos_tags: Sequence[Tuple[str, str]]) -> List[str]:
        lemmas: List[str] = []
        for token, tag in pos_tags:
            lemmas.append(self._lemmatize(token, tag))
        return lemmas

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
            except Exception:  # noqa: BLE001 - fall back to suffix rules
                pass

        return self._simple_lemmatize(token)

    @staticmethod
    def _simple_lemmatize(token: str) -> str:
        """Small suffix-based fallback used when WordNet is unavailable."""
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

    def _lemmatize_text(self, text: str) -> List[str]:
        """Normalise, tokenise, remove stop words and lemmatise a text field."""
        normalised = self._normalise(text)
        tokens = self._tokenize(normalised)
        content = [
            token
            for token in tokens
            if token not in self.stopwords
            and (len(token) > 1 or token.isdigit())
        ]
        return self._lemmatize_tags(self._pos_tag(content))

    # -- knowledge-base vocabulary ----------------------------------------

    def _build_vocabulary(self) -> None:
        phrases: Dict[str, str] = {}
        keyword_tokens: Set[str] = set()

        for record in self.records:
            raw_keywords = record.get("keywords") or []
            if isinstance(raw_keywords, str):
                raw_keywords = re.split(r"[,;]", raw_keywords)
            if not isinstance(raw_keywords, (list, tuple)):
                raw_keywords = []

            for raw_keyword in raw_keywords:
                keyword = str(raw_keyword).strip().lower()
                if not keyword:
                    continue
                for form in self._keyword_forms(keyword):
                    phrases.setdefault(form, keyword)
                    keyword_tokens.update(form.split())

            for field in ("act_name", "category"):
                value = str(record.get(field, "") or "").strip()
                if not value:
                    continue
                for form in self._keyword_forms(value):
                    keyword_tokens.update(form.split())
                    # Long act/category names are useful phrases too.
                    if len(form.split()) >= 2:
                        phrases.setdefault(form, value.lower())

        # Longest phrases first so "consumer protection act" is preferred over
        # the standalone token "consumer".
        self._keyword_phrases = sorted(
            phrases.items(),
            key=lambda item: (-len(item[0].split()), -len(item[0]), item[0]),
        )
        self._keyword_tokens = {
            token for token in keyword_tokens if token not in _WEAK_KEYWORDS
        }

        self._aliases = {
            self._normalise(alias): self._normalise(canonical)
            for alias, canonical in _ALIAS_MAP.items()
            if self._normalise(alias) and self._normalise(canonical)
        }

        self._build_spelling_vocabulary()

    def _build_spelling_vocabulary(self) -> None:
        """Collect words used for conservative typo correction.

        Only words of four or more alphabetic characters are considered.
        Numbers, stop words and one-letter answers are excluded, so ordinary
        sentences cannot be rewritten into legal terms.
        """
        priority: Set[str] = set()
        vocabulary: Set[str] = set()

        def add(text: str, retrieval_surface: bool) -> None:
            for token in self._normalise(str(text or "")).split():
                if len(token) < 4 or not token.isalpha():
                    continue
                if token in self.stopwords:
                    continue
                vocabulary.add(token)
                if retrieval_surface:
                    priority.add(token)

        for record in self.records:
            raw_keywords = record.get("keywords") or []
            if isinstance(raw_keywords, str):
                raw_keywords = re.split(r"[,;]", raw_keywords)
            if not isinstance(raw_keywords, (list, tuple)):
                raw_keywords = []

            add(record.get("question", ""), True)
            add(record.get("act_name", ""), True)
            add(record.get("category", ""), True)
            add(record.get("answer", ""), False)
            for keyword in raw_keywords:
                add(keyword, True)

        for alias, canonical in _ALIAS_MAP.items():
            add(alias, True)
            add(canonical, True)

        self._spelling_priority = priority
        self._spelling_vocabulary = vocabulary
        self._spelling_priority_candidates = sorted(priority)
        self._spelling_candidates = sorted(vocabulary)
        self._spelling_cache = {}

    def _correct_spelling_text(self, normalised: str) -> str:
        """Correct likely misspellings in a normalised query."""
        if not normalised:
            return normalised

        corrected: List[str] = []
        for token in normalised.split():
            replacement = self._correct_spelling(token)
            corrected.append(replacement or token)
        return " ".join(corrected)

    def _correct_spelling(self, token: str) -> Optional[str]:
        """Return a close, in-vocabulary replacement for one token.

        The check is deliberately strict: tokens shorter than four characters,
        numbers, stop words and words already present on the retrieval surface
        are never changed. ``difflib`` only suggests near-identical spellings,
        which keeps normal English words safe.
        """
        if (
            len(token) < 4
            or len(token) > 40
            or not token.isalpha()
            or token in self.stopwords
            or token in self._spelling_priority
        ):
            return None

        if token in self._spelling_cache:
            return self._spelling_cache[token]

        replacement: Optional[str] = None

        def closest(candidates: Sequence[str], cutoff: float) -> Optional[str]:
            matches = difflib.get_close_matches(
                token,
                candidates,
                n=1,
                cutoff=cutoff,
            )
            if not matches:
                return None
            candidate = matches[0]
            # Keep the correction conservative: a typo almost always keeps
            # the first letter. This also stops dangerous swaps such as
            # "kill" -> "skill" while still fixing "crim" -> "crime".
            if candidate[:1] != token[:1]:
                return None
            if abs(len(candidate) - len(token)) > 3:
                return None
            return candidate

        # Prefer words that appear in questions/keywords/Act names, because
        # those are what the retrieval indexes compare against.
        replacement = closest(self._spelling_priority_candidates, 0.86)
        if replacement is None and token not in self._spelling_vocabulary:
            # A word that is unknown to the knowledge base can still be
            # corrected from a longer answer-only term.
            replacement = closest(self._spelling_candidates, 0.88)

        if replacement == token:
            replacement = None

        self._spelling_cache[token] = replacement
        return replacement

    def _keyword_forms(self, keyword: str) -> Set[str]:
        """Return the raw and lemmatised forms of a keyword phrase."""
        forms: Set[str] = set()
        raw = self._normalise(keyword)
        if raw:
            forms.add(raw)
        lemmatised = " ".join(self._lemmatize_text(keyword))
        if lemmatised:
            forms.add(lemmatised)
        return forms

    # -- keyword extraction ------------------------------------------------

    def _extract_keywords(
        self,
        normalised: str,
        tokens: Sequence[str],
        filtered_tokens: Sequence[str],
        lemmas: Sequence[str],
        pos_tags: Sequence[Tuple[str, str]],
    ) -> List[str]:
        keywords: List[str] = []
        seen: Set[str] = set()

        def add(value: str, allow_weak: bool = False) -> None:
            candidate = _WHITESPACE_RE.sub(" ", str(value).strip().lower())
            if not candidate or candidate in seen:
                return
            if len(candidate) <= 1:
                return
            if (
                not allow_weak
                and len(candidate.split()) == 1
                and candidate in _WEAK_KEYWORDS
            ):
                return
            seen.add(candidate)
            keywords.append(candidate)

        # A text without stop words, used to match multi-word legal phrases.
        lemma_text = " ".join(str(item) for item in lemmas)
        raw_text = " ".join(str(item) for item in tokens)

        # 1. Multi-word phrases from the knowledge-base vocabulary.
        for phrase, canonical in self._keyword_phrases:
            if len(phrase.split()) < 2:
                continue
            if _contains_phrase(lemma_text, phrase) or _contains_phrase(raw_text, phrase):
                add(canonical)

        # 2. Common abbreviations and official long forms.
        padded_raw = f" {normalised} "
        for alias, canonical in self._aliases.items():
            if len(alias) < 3:
                continue
            if f" {alias} " in padded_raw or _contains_phrase(raw_text, alias):
                add(canonical)
                add(alias, allow_weak=True)

        # 3. Single legal terms present in the knowledge-base vocabulary.
        for token in dict.fromkeys([*lemmas, *filtered_tokens]):
            if token in self._keyword_tokens:
                add(token)

        # 4. Proper nouns and nouns/adjectives chosen by the POS tagger.
        for token, tag in pos_tags:
            if len(keywords) >= MAX_KEYWORDS:
                break
            if tag.startswith(("NN", "JJ")) or tag in {"VBG", "VBN"}:
                add(self._lemmatize(token, tag))

        # 5. Final fallback: remaining informative words in sentence order.
        if len(keywords) < min(4, len(set(lemmas))):
            for token in lemmas:
                add(token, allow_weak=True)

        return keywords[:MAX_KEYWORDS]

    # -- intent recognition ------------------------------------------------

    def _detect_intent(
        self,
        normalised: str,
        tokens: Sequence[str],
        filtered_tokens: Sequence[str],
    ) -> str:
        if not normalised:
            return "unknown"

        raw = " ".join(str(item) for item in tokens)

        # Intent phrases are checked longest-first because some phrases are
        # substrings of longer ones ("about you" vs "tell me about yourself").
        for phrase in sorted(_IDENTITY_PHRASES, key=len, reverse=True):
            if _contains_phrase(raw, phrase):
                return "identity"

        for phrase in sorted(_ABOUT_PHRASES, key=len, reverse=True):
            if _contains_phrase(raw, phrase):
                return "about"

        for phrase in sorted(_HELP_PHRASES, key=len, reverse=True):
            if _contains_phrase(raw, phrase):
                return "help"

        if raw in {"help", "help me", "i need help", "need help", "assistance", "support"}:
            return "help"

        # Greeting/thanks words are stop words for retrieval, so the trigger
        # must look at the complete token list, not only filtered_tokens.
        token_set = set(tokens)
        filtered_set = set(filtered_tokens)

        # Thanks: "thanks", "thank you", "thanks a lot", ...
        if token_set & _THANKS_TERMS:
            residual = filtered_set - _THANKS_TERMS - _POLITE_FILLER
            if not residual:
                return "thanks"

        # Greeting: "hello", "good morning", "hi there", ...
        if token_set & _GREETING_TERMS:
            residual = filtered_set - _GREETING_TERMS - _POLITE_FILLER
            if not residual:
                return "greeting"

        if filtered_tokens:
            return "legal_query"
        return "unknown"

    # -- TF-IDF indexes ----------------------------------------------------

    def _build_documents(self) -> None:
        self._documents = []

        for record in self.records:
            question = str(record.get("question", "") or "")
            answer = str(record.get("answer", "") or "")
            act_name = str(record.get("act_name", "") or "")
            category = str(record.get("category", "") or "")

            raw_keywords = record.get("keywords") or []
            if isinstance(raw_keywords, str):
                raw_keywords = re.split(r"[,;]", raw_keywords)
            keyword_strings = [
                str(item).strip()
                for item in raw_keywords
                if str(item).strip()
            ]

            question_lemmas = self._lemmatize_text(question)
            keyword_lemmas = self._lemmatize_text(" ".join(keyword_strings))
            act_lemmas = self._lemmatize_text(f"{act_name} {category}")
            answer_lemmas = self._lemmatize_text(answer)

            # Question and keywords are repeated to give them more weight in
            # the term-frequency calculation; the answer provides context.
            word_tokens = (
                question_lemmas * 3
                + keyword_lemmas * 2
                + act_lemmas * 2
                + answer_lemmas
            )

            char_text = " ".join(
                [question, question]
                + keyword_strings
                + [act_name, category, answer]
            )

            phrase_forms: Set[str] = set()
            token_forms: Set[str] = set()
            for keyword in keyword_strings + [act_name, category]:
                for form in self._keyword_forms(keyword):
                    if form:
                        phrase_forms.add(form)
                        token_forms.update(form.split())
            token_forms = {
                token for token in token_forms if token not in _WEAK_KEYWORDS
            }

            self._documents.append(
                _IndexedRecord(
                    record=record,
                    word_tokens=word_tokens,
                    char_text=char_text,
                    keyword_phrases=phrase_forms,
                    keyword_tokens=token_forms,
                )
            )

    def _fit_indexes(self) -> None:
        self._word_vectors = self._word_vectorizer.fit_transform(
            [document.word_tokens for document in self._documents]
        )
        self._char_vectors = self._char_vectorizer.fit_transform(
            [document.char_text for document in self._documents]
        )
        self._fitted_documents = len(self._documents)

        if self._word_vectors:
            self._average_document_terms = sum(
                len(vector) for vector in self._word_vectors
            ) / len(self._word_vectors)
        else:
            self._average_document_terms = 0.0

    # -- keyword evidence ---------------------------------------------------

    def _keyword_overlap(
        self,
        processed: ProcessedQuery,
        document: _IndexedRecord,
    ) -> Tuple[float, List[str]]:
        query_terms = {
            term
            for term in [*processed.lemmas, *processed.filtered_tokens]
            if len(term) > 1 and term not in _WEAK_KEYWORDS
        }
        if not query_terms:
            return 0.0, []

        overlap = query_terms & document.keyword_tokens
        token_score = len(overlap) / max(1, len(query_terms))

        query_keywords = set(processed.keywords)
        phrase_matches = {
            keyword
            for keyword in query_keywords
            if keyword in document.keyword_phrases
        }
        phrase_score = (
            len(phrase_matches) / max(1, len(query_keywords))
            if query_keywords
            else 0.0
        )

        score = min(1.0, 0.6 * token_score + 0.4 * phrase_score)
        matched = sorted(phrase_matches | overlap)
        return score, matched[:MAX_KEYWORDS]

    # -- diagnostics -------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        return {
            "documents": self._fitted_documents,
            "word_vocabulary": self._word_vectorizer.vocabulary_size,
            "char_vocabulary": self._char_vectorizer.vocabulary_size,
            "word_analyzer": "word n-grams %d-%d" % WORD_NGRAM_RANGE,
            "char_analyzer": "char n-grams %d-%d" % CHAR_NGRAM_RANGE,
            "word_weight": WORD_SIMILARITY_WEIGHT,
            "char_weight": CHAR_SIMILARITY_WEIGHT,
            "stopwords": len(self.stopwords),
            "keyword_phrases": len(self._keyword_phrases),
            "average_document_terms": round(self._average_document_terms, 1),
            "nltk": {
                "tokenizer": self._tokenizer_ready,
                "stopwords": self._stopwords_ready,
                "wordnet": self._wordnet_ready,
                "pos_tagger": self._tagger_ready,
            },
        }


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _contains_phrase(text: str, phrase: str) -> bool:
    """Whole-word phrase check on a space-separated, normalised string."""
    if not text or not phrase:
        return False
    return f" {phrase} " in f" {text} "


__all__ = [
    "NLPEngine",
    "ProcessedQuery",
    "ScoredRecord",
]
