"""Chat-history and admin-audit storage.

Two interchangeable backends implement the same small interface:

* ``MongoStore``  - MongoDB Atlas through PyMongo (used when MONGODB_URI is set).
* ``LocalStore``  - a local JSON file used when Atlas is not configured or is
  temporarily unreachable, so the chatbot and dashboard keep working.

Data model (``chat_history`` collection)::

    {
      "message_id": "uuid string",
      "session_id": "anonymous session string",
      "question": "what the user asked",
      "answer": "the generated answer",
      "category": "matched legal category, or empty",
      "intent": "legal_query / unknown / ...",
      "confidence": 0.0 - 1.0,
      "similarity": 0.0 - 1.0,
      "fallback": bool,
      "matched_question": "knowledge-base question, if matched",
      "act_name": "...",
      "source_url": "...",
      "created_at": UTC datetime (Mongo) / UTC ISO string (local JSON)
    }

No password, IP address, browser fingerprint or account identifier is stored.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

LOGGER = logging.getLogger(__name__)

UTC = timezone.utc
DATA_DIR = Path(__file__).resolve().parent / "data"
LOCAL_HISTORY_FILE = DATA_DIR / "chat_history.json"
LOCAL_LOG_FILE = DATA_DIR / "admin_logs.json"
MAX_LOCAL_RECORDS = 10000
MAX_EXPORT_ROWS = 10000
PREVIEW_ANSWER_LENGTH = 260

FIELDS = (
    "message_id",
    "session_id",
    "question",
    "answer",
    "category",
    "intent",
    "confidence",
    "similarity",
    "fallback",
    "matched_question",
    "act_name",
    "source_url",
    "created_at",
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def utc_now() -> datetime:
    return datetime.now(UTC)


def iso_utc(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_iso(value: Any) -> datetime:
    """Parse a stored UTC timestamp without raising on legacy data."""
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value or "").strip().replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return datetime.min.replace(tzinfo=UTC)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def new_message_id(
    session_id: str, timestamp: str, question: str, answer: str
) -> str:
    """Deterministic id: replaying the exact same response cannot duplicate it."""
    seed = "slac-v1|{0}|{1}|{2}|{3}".format(session_id, timestamp, question, answer)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


def clamp_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number < 0:
        return 0.0
    if number > 1:
        return 1.0
    return round(number, 4)


def build_record(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalise one interaction before persisting it."""
    timestamp = str(payload.get("timestamp") or "").strip()
    created_at = parse_iso(timestamp) if timestamp else utc_now()

    question = str(payload.get("question") or "").strip()[:1000]
    answer = str(payload.get("answer") or "").strip()[:8000]
    if not question or not answer:
        raise ValueError("A chat record needs both a question and an answer.")

    session_id = str(payload.get("session_id") or "anonymous").strip()[:128]
    if not session_id:
        session_id = "anonymous"

    return {
        "message_id": str(payload.get("message_id") or new_message_id(
            session_id, iso_utc(created_at), question, answer
        )),
        "session_id": session_id,
        "question": question,
        "answer": answer,
        "category": str(payload.get("category") or "").strip()[:160],
        "intent": str(payload.get("intent") or "unknown").strip()[:48],
        "confidence": clamp_float(payload.get("confidence")),
        "similarity": clamp_float(payload.get("similarity")),
        "fallback": bool(payload.get("fallback")),
        "matched_question": str(payload.get("matched_question") or "").strip()[:1000],
        "act_name": str(payload.get("act_name") or "").strip()[:240],
        "source_url": str(payload.get("source_url") or "").strip()[:500],
        "created_at": created_at,
    }


def serialize_record(doc: Dict[str, Any], full: bool = True) -> Dict[str, Any]:
    """Convert a stored document into a JSON-safe admin API item."""
    created = parse_iso(doc.get("created_at"))
    created_text = iso_utc(created)
    answer = str(doc.get("answer") or "")
    if not full and len(answer) > PREVIEW_ANSWER_LENGTH:
        answer = answer[:PREVIEW_ANSWER_LENGTH].rstrip() + "\u2026"

    item: Dict[str, Any] = {
        "id": str(doc.get("message_id") or doc.get("_id") or ""),
        "question": str(doc.get("question") or ""),
        "answer": answer,
        "session_id": str(doc.get("session_id") or ""),
        "category": str(doc.get("category") or ""),
        "date": created_text[:10],
        "time": created_text[11:19],
        "created_at": created_text,
        "intent": str(doc.get("intent") or ""),
        "confidence": clamp_float(doc.get("confidence")),
        "fallback": bool(doc.get("fallback")),
    }
    if full:
        item["similarity"] = clamp_float(doc.get("similarity"))
        item["matched_question"] = str(doc.get("matched_question") or "")
        item["act_name"] = str(doc.get("act_name") or "")
        item["source_url"] = str(doc.get("source_url") or "")
    return item


def fill_daily_counts(mapping: Dict[str, int], days: int = 14) -> List[Dict[str, Any]]:
    """Return a zero-filled UTC daily series ending today."""
    today = utc_now().date()
    result: List[Dict[str, Any]] = []
    for offset in range(days - 1, -1, -1):
        day = today - timedelta(days=offset)
        key = day.isoformat()
        result.append({"date": key, "count": int(mapping.get(key, 0))})
    return result


def normalise_category(category: Optional[str]) -> str:
    return (category or "").strip() or "Uncategorised"


def make_date_range(
    date_from: Optional[date], date_to: Optional[date]
) -> Tuple[Optional[datetime], Optional[datetime]]:
    """Inclusive UTC date bounds transformed into [start, end)."""
    start = (
        datetime.combine(date_from, time.min, tzinfo=UTC)
        if date_from is not None
        else None
    )
    end = (
        datetime.combine(date_to + timedelta(days=1), time.min, tzinfo=UTC)
        if date_to is not None
        else None
    )
    return start, end


@dataclass
class HistoryQuery:
    """Parsed, validated filters for chat-history reads and CSV export."""

    page: int = 1
    limit: int = 20
    q: str = ""
    category: str = ""
    session_id: str = ""
    date_from: Optional[date] = None
    date_to: Optional[date] = None

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.limit


# ---------------------------------------------------------------------------
# MongoDB Atlas backend
# ---------------------------------------------------------------------------


class MongoStore:
    """PyMongo-backed store. All timestamps are timezone-aware UTC datetimes."""

    backend_name = "mongodb-atlas"

    def __init__(self, uri: str, database_name: str) -> None:
        from pymongo import ASCENDING, DESCENDING, MongoClient

        self._descending = DESCENDING
        self._client = MongoClient(
            uri,
            serverSelectionTimeoutMS=4000,
            connectTimeoutMS=4000,
            socketTimeoutMS=8000,
            retryWrites=True,
            appname="SmartLegalAdviceChatbot",
        )
        self._database_name = database_name
        self._db = self._client[database_name]
        self._chat = self._db["chat_history"]
        self._logs = self._db["admin_logs"]
        self._ascending = ASCENDING
        self._ready = False
        self._last_error = ""

    def connect(self) -> None:
        """Ping Atlas and create the indexes. Raises on connection failure."""
        self._client.admin.command("ping")
        self._chat.create_index("message_id", unique=True, name="unique_message_id")
        self._chat.create_index(
            [("created_at", self._descending)], name="created_at_desc"
        )
        self._chat.create_index(
            [("category", self._ascending), ("created_at", self._descending)],
            name="category_created_at",
        )
        self._chat.create_index(
            [("session_id", self._ascending), ("created_at", self._descending)],
            name="session_created_at",
        )
        self._logs.create_index(
            [("created_at", self._descending)], name="admin_log_created_at"
        )
        self._ready = True

    def close(self) -> None:
        self._client.close()

    # -- filters ----------------------------------------------------------

    @staticmethod
    def _mongo_filter(query: HistoryQuery) -> Dict[str, Any]:
        criteria: Dict[str, Any] = {}
        if query.q:
            pattern = re.escape(query.q[:200])
            criteria["$or"] = [
                {"question": {"$regex": pattern, "$options": "i"}},
                {"answer": {"$regex": pattern, "$options": "i"}},
            ]
        if query.category:
            criteria["category"] = query.category
        if query.session_id:
            criteria["session_id"] = query.session_id
        start, end = make_date_range(query.date_from, query.date_to)
        if start is not None or end is not None:
            bounds: Dict[str, datetime] = {}
            if start is not None:
                bounds["$gte"] = start
            if end is not None:
                bounds["$lt"] = end
            criteria["created_at"] = bounds
        return criteria

    def _sort(self) -> List[Tuple[str, int]]:
        return [("created_at", self._descending), ("message_id", self._descending)]

    # -- interface --------------------------------------------------------

    def save_interaction(self, payload: Dict[str, Any]) -> bool:
        doc = build_record(payload)
        result = self._chat.update_one(
            {"message_id": doc["message_id"]},
            {"$setOnInsert": doc},
            upsert=True,
        )
        return bool(result.acknowledged)

    def get_by_id(self, record_id: str) -> Optional[Dict[str, Any]]:
        doc = self._chat.find_one({"message_id": str(record_id)}, {"_id": 0})
        return doc if isinstance(doc, dict) else None

    def query(self, query: HistoryQuery) -> Dict[str, Any]:
        criteria = self._mongo_filter(query)
        total = int(self._chat.count_documents(criteria))
        cursor = (
            self._chat.find(criteria, {"_id": 0})
            .sort(self._sort())
            .skip(query.offset)
            .limit(query.limit)
        )
        return {
            "total": total,
            "records": [serialize_record(doc, full=False) for doc in cursor],
        }

    def export_rows(self, query: HistoryQuery) -> List[Dict[str, Any]]:
        cursor = (
            self._chat.find(self._mongo_filter(query), {"_id": 0})
            .sort(self._sort())
            .limit(MAX_EXPORT_ROWS)
        )
        return [serialize_record(doc, full=True) for doc in cursor]

    def stats(self) -> Dict[str, Any]:
        start_of_today = datetime.combine(utc_now().date(), time.min, tzinfo=UTC)
        return {
            "total_questions": int(self._chat.count_documents({})),
            "total_sessions": len(self._chat.distinct("session_id")),
            "today_questions": int(
                self._chat.count_documents({"created_at": {"$gte": start_of_today}})
            ),
        }

    def analytics(self) -> Dict[str, Any]:
        categories = self._chat.aggregate(
            [
                {"$group": {"_id": "$category", "count": {"$sum": 1}}},
                {"$sort": {"count": -1, "_id": 1}},
            ]
        )
        category_rows = [
            {
                "category": normalise_category(row.get("_id")),
                "count": int(row.get("count") or 0),
            }
            for row in categories
        ]

        daily_rows = self._chat.aggregate(
            [
                {
                    "$group": {
                        "_id": {
                            "$dateToString": {
                                "format": "%Y-%m-%d",
                                "date": "$created_at",
                                "timezone": "UTC",
                            }
                        },
                        "count": {"$sum": 1},
                    }
                }
            ]
        )
        daily_map = {
            str(row.get("_id")): int(row.get("count") or 0) for row in daily_rows
        }

        top = self._chat.aggregate(
            [
                {"$group": {"_id": "$question", "count": {"$sum": 1}}},
                {"$sort": {"count": -1, "_id": 1}},
                {"$limit": 10},
            ]
        )
        top_rows = [
            {"question": str(row.get("_id") or ""), "count": int(row.get("count") or 0)}
            for row in top
        ]
        return {
            "categories": category_rows,
            "daily": fill_daily_counts(daily_map),
            "top_questions": top_rows,
        }

    def log_admin_event(self, event: str, username: str = "") -> None:
        try:
            self._logs.insert_one(
                {
                    "event": str(event)[:48],
                    "username": str(username)[:128],
                    "created_at": utc_now(),
                }
            )
        except Exception as exc:  # noqa: BLE001 - auditing must never break login
            self._last_error = type(exc).__name__
            LOGGER.warning("Admin audit event could not be written: %s", type(exc).__name__)

    def status(self) -> Dict[str, Any]:
        return {
            "backend": self.backend_name,
            "configured": True,
            "connected": self._ready,
            "database": self._database_name,
            "collection": "chat_history",
            "message": "MongoDB Atlas is connected."
            if self._ready
            else "MongoDB Atlas is not reachable.",
        }


# ---------------------------------------------------------------------------
# Local JSON fallback backend
# ---------------------------------------------------------------------------


class LocalStore:
    """Thread-safe JSON-file store used when Atlas is absent or unreachable.

    The data is real chat history (never sample data), but it lives on this
    machine only and is not a cloud backup. The dashboard labels it clearly.
    """

    backend_name = "local-json"

    def __init__(self, fallback_reason: str = "") -> None:
        self._lock = threading.RLock()
        self._fallback_reason = str(fallback_reason or "").strip()
        self._records: List[Dict[str, Any]] = []
        self._logs: List[Dict[str, Any]] = []
        self._load()

    # -- file IO ----------------------------------------------------------

    @staticmethod
    def _read_json(path: Path) -> List[Dict[str, Any]]:
        if not path.is_file():
            return []
        try:
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            records = payload.get("records", []) if isinstance(payload, dict) else []
            return [row for row in records if isinstance(row, dict)] if isinstance(records, list) else []
        except (OSError, ValueError) as exc:
            LOGGER.warning("Could not read %s: %s", path.name, type(exc).__name__)
            return []

    @staticmethod
    def _write_json(path: Path, records: Sequence[Dict[str, Any]]) -> None:
        try:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(
                    {"version": 1, "records": list(records)},
                    handle,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    default=str,
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(str(temporary), str(path))
        except OSError as exc:
            LOGGER.warning("Could not write %s: %s", path.name, type(exc).__name__)
            raise

    def _load(self) -> None:
        with self._lock:
            self._records = self._read_json(LOCAL_HISTORY_FILE)
            self._logs = self._read_json(LOCAL_LOG_FILE)

    # -- filtering --------------------------------------------------------

    @staticmethod
    def _matches(record: Dict[str, Any], query: HistoryQuery) -> bool:
        if query.q:
            needle = query.q.lower()
            if needle not in str(record.get("question", "")).lower():
                if needle not in str(record.get("answer", "")).lower():
                    return False
        if query.category and str(record.get("category", "")) != query.category:
            return False
        if query.session_id and str(record.get("session_id", "")) != query.session_id:
            return False
        created = parse_iso(record.get("created_at"))
        start, end = make_date_range(query.date_from, query.date_to)
        if start is not None and created < start:
            return False
        if end is not None and created >= end:
            return False
        return True

    def _filtered(self, query: HistoryQuery) -> List[Dict[str, Any]]:
        rows = [row for row in self._records if self._matches(row, query)]
        rows.sort(
            key=lambda row: (
                parse_iso(row.get("created_at")),
                str(row.get("message_id") or ""),
            ),
            reverse=True,
        )
        return rows

    # -- interface --------------------------------------------------------

    def save_interaction(self, payload: Dict[str, Any]) -> bool:
        doc = build_record(payload)
        stored = {key: doc[key] for key in FIELDS}
        stored["created_at"] = iso_utc(doc["created_at"])
        with self._lock:
            if any(
                str(row.get("message_id")) == stored["message_id"]
                for row in self._records
            ):
                return True
            self._records.append(stored)
            if len(self._records) > MAX_LOCAL_RECORDS:
                self._records = self._records[-MAX_LOCAL_RECORDS:]
            self._write_json(LOCAL_HISTORY_FILE, self._records)
        return True

    def get_by_id(self, record_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            for row in self._records:
                if str(row.get("message_id")) == str(record_id):
                    return dict(row)
        return None

    def query(self, query: HistoryQuery) -> Dict[str, Any]:
        with self._lock:
            rows = self._filtered(query)
            total = len(rows)
            page_rows = rows[query.offset : query.offset + query.limit]
            return {
                "total": total,
                "records": [serialize_record(row, full=False) for row in page_rows],
            }

    def export_rows(self, query: HistoryQuery) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._filtered(query)[:MAX_EXPORT_ROWS]
            return [serialize_record(row, full=True) for row in rows]

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            today = utc_now().date().isoformat()
            return {
                "total_questions": len(self._records),
                "total_sessions": len(
                    {str(row.get("session_id") or "") for row in self._records}
                ),
                "today_questions": sum(
                    1
                    for row in self._records
                    if iso_utc(parse_iso(row.get("created_at")))[:10] == today
                ),
            }

    def analytics(self) -> Dict[str, Any]:
        with self._lock:
            categories = Counter(
                normalise_category(row.get("category")) for row in self._records
            )
            daily = Counter(
                iso_utc(parse_iso(row.get("created_at")))[:10]
                for row in self._records
            )
            questions = Counter(str(row.get("question") or "") for row in self._records)
        return {
            "categories": [
                {"category": name, "count": count}
                for name, count in sorted(
                    categories.items(), key=lambda item: (-item[1], item[0])
                )
            ],
            "daily": fill_daily_counts(dict(daily)),
            "top_questions": [
                {"question": name, "count": count}
                for name, count in sorted(
                    questions.items(), key=lambda item: (-item[1], item[0])
                )[:10]
            ],
        }

    def log_admin_event(self, event: str, username: str = "") -> None:
        entry = {
            "event": str(event)[:48],
            "username": str(username)[:128],
            "created_at": iso_utc(utc_now()),
        }
        with self._lock:
            self._logs.append(entry)
            if len(self._logs) > 2000:
                self._logs = self._logs[-2000:]
            try:
                self._write_json(LOCAL_LOG_FILE, self._logs)
            except OSError:
                pass

    def status(self) -> Dict[str, Any]:
        message = (
            self._fallback_reason
            if self._fallback_reason
            else "MONGODB_URI is not set; using local JSON storage."
        )
        return {
            "backend": self.backend_name,
            "configured": False,
            "connected": True,
            "database": "",
            "collection": "chat_history.json",
            "message": message,
        }


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_chat_store(mongo_uri: str, mongo_database: str):
    """Return a ready store, falling back to local JSON on connection errors."""
    if mongo_uri and mongo_uri.strip():
        store: Optional[MongoStore] = None
        try:
            store = MongoStore(mongo_uri.strip(), mongo_database)
            store.connect()
            LOGGER.info("MongoDB Atlas connected (database: %s).", mongo_database)
            return store
        except Exception as exc:  # noqa: BLE001 - Atlas must never break the chatbot
            LOGGER.warning(
                "MongoDB Atlas connection failed (%s); using local JSON storage.",
                type(exc).__name__,
            )
            if store is not None:
                try:
                    store.close()
                except Exception:  # noqa: BLE001
                    pass
            fallback = (
                "MongoDB Atlas is configured but unreachable; using local JSON "
                "storage until the connection is restored."
            )
            return LocalStore(fallback_reason=fallback)
    LOGGER.info("MONGODB_URI is not set; using local JSON chat storage.")
    return LocalStore()
