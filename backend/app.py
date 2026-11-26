"""
Flask REST API for the Smart Legal Advice Chatbot.

Run from the backend directory (recommended):

    cd backend
    python app.py

The same server also hosts the frontend, so http://127.0.0.1:5000/ works
without a second web server. The API can still be used by opening
frontend/index.html directly, thanks to Flask-CORS.
"""

from __future__ import annotations

import csv
import io
import logging
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    request,
    send_from_directory,
    session,
)
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

# Make sibling modules importable no matter which directory Python was started
# from. The project intentionally keeps a flat backend/ folder.
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from auth import (  # noqa: E402
    SESSION_AUTH_KEY,
    SESSION_USER_KEY,
    admin_required,
    csrf_is_valid,
    get_csrf_token,
    safe_username,
    set_admin_session,
    verify_admin,
)
from chatbot import (  # noqa: E402  (path setup must happen first)
    MAX_MESSAGE_LENGTH,
    MAX_SESSION_ID_LENGTH,
    ChatbotEngine,
    ChatbotError,
    ChatbotNotReady,
)
from config import AppConfig, load_config  # noqa: E402
from storage import (  # noqa: E402
    MAX_EXPORT_ROWS,
    HistoryQuery,
    create_chat_store,
    serialize_record,
)

LOGGER = logging.getLogger(__name__)

JSON_LIMIT_BYTES = 64 * 1024  # request bodies are tiny; reject anything unusual
ADMIN_MAX_LOGIN_FIELD = 256


# ---------------------------------------------------------------------------
# API error handling
# ---------------------------------------------------------------------------

class APIError(Exception):
    """A deliberate, client-facing API error."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        code: str = "BAD_REQUEST",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.details = details


def error_response(
    message: str,
    status_code: int = 400,
    code: str = "BAD_REQUEST",
    details: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, int]:
    body: Dict[str, Any] = {
        "status": "error",
        "error": {
            "code": code,
            "message": message,
        },
    }
    if details:
        body["error"]["details"] = details
    return jsonify(body), status_code


# ---------------------------------------------------------------------------
# Request parsing helpers
# ---------------------------------------------------------------------------

def json_body() -> Dict[str, Any]:
    """Return a JSON object body or raise a clear API error."""
    if not request.is_json:
        raise APIError(
            "Content-Type must be application/json.",
            status_code=415,
            code="UNSUPPORTED_MEDIA_TYPE",
        )
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise APIError(
            "The request body must be a valid JSON object.",
            status_code=400,
            code="INVALID_JSON",
        )
    return payload


def parse_limit(default: int, maximum: int) -> int:
    """Read ?limit= as a bounded integer."""
    raw = request.args.get("limit")
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise APIError(
            "The 'limit' parameter must be an integer.",
            status_code=400,
            code="INVALID_PARAMETER",
            details={"parameter": "limit"},
        ) from None
    if value < 1 or value > maximum:
        raise APIError(
            f"The 'limit' parameter must be between 1 and {maximum}.",
            status_code=400,
            code="INVALID_PARAMETER",
            details={"parameter": "limit", "minimum": 1, "maximum": maximum},
        )
    return value


def optional_category(engine: ChatbotEngine) -> Optional[str]:
    """Return a validated category name, or None when no filter was supplied."""
    raw = request.args.get("category")
    if raw is None or raw.strip() == "":
        return None
    if not engine.category_exists(raw):
        raise APIError(
            "Unknown legal category requested.",
            status_code=400,
            code="INVALID_CATEGORY",
            details={
                "category": raw,
                "available": [category["id"] for category in engine.get_categories()],
            },
        )
    return engine.resolve_category_name(raw)


def parse_positive_int(name: str, default: int, maximum: int) -> int:
    """Read a bounded positive integer query argument."""
    raw = request.args.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise APIError(
            f"The '{name}' parameter must be an integer.",
            status_code=400,
            code="INVALID_PARAMETER",
            details={"parameter": name},
        ) from None
    if value < 1 or value > maximum:
        raise APIError(
            f"The '{name}' parameter must be between 1 and {maximum}.",
            status_code=400,
            code="INVALID_PARAMETER",
            details={"parameter": name, "minimum": 1, "maximum": maximum},
        )
    return value


def parse_date_parameter(name: str) -> Optional[date]:
    """Parse an inclusive UTC calendar date (YYYY-MM-DD)."""
    raw = (request.args.get(name) or "").strip()
    if not raw:
        return None
    try:
        return datetime.strptime(raw, "%Y-%m-%d").date()
    except ValueError:
        raise APIError(
            f"The '{name}' parameter must be a valid date in YYYY-MM-DD format.",
            status_code=400,
            code="INVALID_PARAMETER",
            details={"parameter": name},
        ) from None


def parse_history_query(
    engine: ChatbotEngine, paging: bool = True
) -> HistoryQuery:
    """Validate the shared filters used by history, analytics export and CSV."""
    date_from = parse_date_parameter("from")
    date_to = parse_date_parameter("to")
    if date_from and date_to and date_from > date_to:
        raise APIError(
            "The 'from' date must be on or before the 'to' date.",
            status_code=400,
            code="INVALID_PARAMETER",
            details={"parameter": "from"},
        )

    q = (request.args.get("q") or "").strip()[:200]
    session_id = (request.args.get("session_id") or "").strip()[:128]
    return HistoryQuery(
        page=parse_positive_int("page", 1, 100000) if paging else 1,
        limit=parse_limit(default=20, maximum=100) if paging else MAX_EXPORT_ROWS,
        q=q,
        category=optional_category(engine) or "",
        session_id=session_id,
        date_from=date_from,
        date_to=date_to,
    )


def safe_csv_value(value: Any) -> str:
    """Prevent spreadsheet formula injection in downloaded CSV files."""
    text = "" if value is None else str(value)
    text = text.replace("\x00", "").strip()
    if text[:1] in {"=", "+", "-", "@", "\t", "\r"}:
        return "'" + text
    return text


def build_csv_response(rows: List[Dict[str, Any]]) -> Response:
    """Serialise history records as an UTF-8 CSV attachment."""
    columns = (
        ("id", "Message ID"),
        ("created_at", "Timestamp (UTC)"),
        ("session_id", "Session ID"),
        ("category", "Category"),
        ("question", "Question"),
        ("answer", "Answer"),
        ("intent", "Intent"),
        ("confidence", "Confidence"),
        ("fallback", "Fallback"),
        ("matched_question", "Matched KB Question"),
        ("act_name", "Act Name"),
        ("source_url", "Source URL"),
    )
    output = io.StringIO(newline="")
    writer = csv.writer(output, quoting=csv.QUOTE_MINIMAL)
    writer.writerow([label for _, label in columns])
    for row in rows:
        writer.writerow([safe_csv_value(row.get(key)) for key, _ in columns])

    filename = "slac_chat_history_{0}.csv".format(
        datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    )
    response = Response(output.getvalue(), mimetype="text/csv; charset=utf-8")
    response.headers["Content-Disposition"] = 'attachment; filename="{0}"'.format(
        filename
    )
    return response


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

def create_app(
    engine: Optional[ChatbotEngine] = None, config: Optional[AppConfig] = None
) -> Flask:
    app = Flask(__name__, static_folder=None)
    settings = config if config is not None else load_config()
    app.config["MAX_CONTENT_LENGTH"] = JSON_LIMIT_BYTES
    app.config["SECRET_KEY"] = settings.secret_key
    app.config["SESSION_COOKIE_NAME"] = "slac_admin_session"
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
    app.config["SESSION_COOKIE_SECURE"] = settings.cookie_secure
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(
        hours=settings.session_lifetime_hours
    )
    app.json.sort_keys = False

    # The public chatbot API may be opened from file:// (Origin: null) or any
    # local development port. Admin APIs are same-origin only; their CORS
    # headers are removed in the after_request hook below.
    CORS(
        app,
        resources={
            r"/api/*": {
                "origins": "*",
                "methods": ["GET", "POST", "OPTIONS"],
                "allow_headers": ["Content-Type", "Accept", "X-CSRF-Token"],
            }
        },
        supports_credentials=False,
    )

    chatbot = engine if engine is not None else ChatbotEngine()
    chatbot.initialize()
    app.extensions["chatbot_engine"] = chatbot
    app.extensions["app_config"] = settings

    chat_store = create_chat_store(settings.mongo_uri, settings.mongo_database)
    app.extensions["chat_store"] = chat_store

    # -- error handlers ---------------------------------------------------

    @app.errorhandler(APIError)
    def handle_api_error(exc: APIError):
        return error_response(exc.message, exc.status_code, exc.code, exc.details)

    @app.errorhandler(ChatbotNotReady)
    def handle_not_ready(exc: ChatbotNotReady):
        return error_response(
            str(exc),
            status_code=503,
            code="CHATBOT_NOT_READY",
            details={"health_endpoint": "/api/health"},
        )

    @app.errorhandler(ChatbotError)
    def handle_chatbot_error(exc: ChatbotError):
        LOGGER.error("Chatbot error: %s", exc)
        return error_response(
            str(exc),
            status_code=500,
            code="CHATBOT_ERROR",
        )

    @app.errorhandler(HTTPException)
    def handle_http_error(exc: HTTPException):
        code = (exc.name or "HTTP_ERROR").upper().replace(" ", "_")
        return error_response(
            exc.description or "The requested resource could not be served.",
            status_code=exc.code or 500,
            code=code,
        )

    @app.errorhandler(Exception)
    def handle_unexpected_error(exc: Exception):
        LOGGER.exception("Unhandled server error: %s", exc)
        return error_response(
            "An unexpected server error occurred. Please try again.",
            status_code=500,
            code="INTERNAL_SERVER_ERROR",
        )

    # -- security headers -------------------------------------------------

    @app.after_request
    def add_response_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.path.startswith("/api/") or request.path.startswith("/admin/"):
            response.headers["Cache-Control"] = "no-store"
        if request.path.startswith("/api/admin/"):
            # Never let another origin call the authenticated admin API.
            for header in (
                "Access-Control-Allow-Origin",
                "Access-Control-Allow-Credentials",
                "Access-Control-Allow-Methods",
                "Access-Control-Allow-Headers",
                "Access-Control-Max-Age",
            ):
                response.headers.pop(header, None)
        return response

    # -- API: health ------------------------------------------------------

    @app.get("/api/health")
    def health():
        payload = chatbot.get_health()
        # Health always returns 200 so the frontend can distinguish "server
        # reachable but degraded" from "server not running at all".
        payload["chat_storage"] = chat_store.status()
        payload["admin_login_configured"] = settings.admin_configured
        return jsonify(payload), 200

    # -- API: legal categories -------------------------------------------

    @app.get("/api/legal/categories")
    def legal_categories():
        categories = chatbot.get_categories()
        return jsonify(
            {
                "status": "success",
                "count": len(categories),
                "categories": categories,
            }
        )

    # -- API: sample questions -------------------------------------------

    @app.get("/api/legal/questions")
    def legal_questions():
        category = optional_category(chatbot)
        limit = parse_limit(default=30, maximum=100)
        questions = chatbot.get_sample_questions(category=category, limit=limit)
        return jsonify(
            {
                "status": "success",
                "count": len(questions),
                "category": category,
                "questions": questions,
            }
        )

    # -- API: knowledge-base search --------------------------------------

    @app.get("/api/legal/search")
    def legal_search():
        query = (request.args.get("q") or "").strip()
        if len(query) < 2:
            raise APIError(
                "Provide a search query with at least two characters using ?q=.",
                status_code=400,
                code="MISSING_QUERY",
                details={"parameter": "q"},
            )
        if len(query) > 300:
            raise APIError(
                "The search query must be 300 characters or fewer.",
                status_code=400,
                code="INVALID_PARAMETER",
                details={"parameter": "q", "maximum": 300},
            )
        category = optional_category(chatbot)
        limit = parse_limit(default=10, maximum=50)
        results = chatbot.search(query, category=category, limit=limit)
        return jsonify(
            {
                "status": "success",
                "query": query,
                "count": len(results),
                "category": category,
                "results": results,
            }
        )

    # -- API: chat --------------------------------------------------------

    @app.post("/api/chat")
    def chat():
        payload = json_body()

        message = payload.get("message")
        if not isinstance(message, str):
            raise APIError(
                "The 'message' field is required and must be a string.",
                status_code=400,
                code="INVALID_INPUT",
                details={"field": "message"},
            )

        message = message.strip()
        if not message:
            raise APIError(
                "The 'message' field must not be empty.",
                status_code=400,
                code="INVALID_INPUT",
                details={"field": "message"},
            )
        if len(message) > MAX_MESSAGE_LENGTH:
            raise APIError(
                f"The message must be {MAX_MESSAGE_LENGTH} characters or fewer.",
                status_code=400,
                code="MESSAGE_TOO_LONG",
                details={"field": "message", "maximum": MAX_MESSAGE_LENGTH},
            )

        session_id = payload.get("session_id")
        if session_id is not None:
            if not isinstance(session_id, str):
                raise APIError(
                    "The 'session_id' field must be a string when provided.",
                    status_code=400,
                    code="INVALID_SESSION",
                    details={"field": "session_id"},
                )
            if len(session_id.strip()) > MAX_SESSION_ID_LENGTH:
                raise APIError(
                    f"session_id must be {MAX_SESSION_ID_LENGTH} characters or fewer.",
                    status_code=400,
                    code="INVALID_SESSION",
                    details={"field": "session_id", "maximum": MAX_SESSION_ID_LENGTH},
                )

        result = chatbot.answer(message, session_id=session_id)

        # Persistence must never change the user's answer. If Atlas (or the
        # local fallback) is temporarily unavailable, log the failure safely
        # and still return the response produced by the AI pipeline.
        try:
            chat_store.save_interaction(
                {
                    "session_id": result.get("session_id", ""),
                    "question": message,
                    "answer": result.get("reply", ""),
                    "category": result.get("category", ""),
                    "intent": result.get("intent", "unknown"),
                    "confidence": result.get("confidence"),
                    "similarity": result.get("similarity"),
                    "fallback": result.get("fallback", True),
                    "matched_question": result.get("matched_question", ""),
                    "act_name": result.get("act_name", ""),
                    "source_url": result.get("source_url", ""),
                    "timestamp": result.get("timestamp", ""),
                }
            )
        except Exception as exc:  # noqa: BLE001 - storage is best-effort by design
            LOGGER.warning("Chat history could not be saved: %s", type(exc).__name__)

        response = {"status": "success"}
        response.update(result)
        return jsonify(response), 200

    # -- admin: pages, authentication and session -------------------------

    def storage_unavailable(exc: Exception) -> None:
        """Log a storage error without leaking connection details to clients."""
        LOGGER.warning("Admin storage read failed: %s", type(exc).__name__)
        raise APIError(
            "Chat history storage is temporarily unavailable.",
            status_code=503,
            code="STORAGE_UNAVAILABLE",
        )

    @app.get("/api/admin/csrf")
    def admin_csrf():
        # Public by design: it establishes the anonymous session cookie and
        # returns the token needed for the login POST. It reveals no data.
        return jsonify(
            {
                "status": "success",
                "csrf_token": get_csrf_token(),
                "admin_configured": settings.admin_configured,
            }
        ), 200

    @app.get("/admin/login")
    def admin_login_page():
        if session.get(SESSION_AUTH_KEY) is True:
            return redirect("/admin/dashboard")
        return send_from_directory(str(FRONTEND_DIR), "admin-login.html")

    @app.post("/api/admin/login")
    def admin_login():
        if not csrf_is_valid():
            raise APIError(
                "The security token is missing or invalid. Please reload the page.",
                status_code=403,
                code="CSRF_INVALID",
            )
        payload = json_body()
        username = payload.get("username")
        password = payload.get("password")
        if not isinstance(username, str) or not isinstance(password, str):
            raise APIError(
                "Username and password are required and must be strings.",
                status_code=400,
                code="INVALID_INPUT",
            )
        username = username.strip()
        if not username or not password or len(username) > ADMIN_MAX_LOGIN_FIELD:
            raise APIError(
                "Enter a valid username and password.",
                status_code=400,
                code="INVALID_INPUT",
            )
        if len(password) > ADMIN_MAX_LOGIN_FIELD:
            raise APIError(
                "Incorrect username or password.",
                status_code=401,
                code="INVALID_CREDENTIALS",
            )

        if not settings.admin_configured:
            raise APIError(
                settings.public_admin_issue,
                status_code=503,
                code="ADMIN_NOT_CONFIGURED",
                details={"hint": "Run backend/create_admin.py and set the .env values."},
            )

        attempted = safe_username(username)
        if not verify_admin(settings, username, password):
            chat_store.log_admin_event("login_failed", attempted)
            raise APIError(
                "Incorrect username or password.",
                status_code=401,
                code="INVALID_CREDENTIALS",
            )

        csrf_token = set_admin_session(settings)
        chat_store.log_admin_event("login_success", settings.admin_username)
        return jsonify(
            {
                "status": "success",
                "username": settings.admin_username,
                "csrf_token": csrf_token,
                "storage": chat_store.status(),
            }
        ), 200

    @app.post("/api/admin/logout")
    @admin_required
    def admin_logout():
        if not csrf_is_valid():
            raise APIError(
                "The security token is missing or invalid. Please reload the page.",
                status_code=403,
                code="CSRF_INVALID",
            )
        chat_store.log_admin_event(
            "logout", safe_username(session.get(SESSION_USER_KEY, ""))
        )
        session.clear()
        return jsonify({"status": "success", "message": "Signed out."}), 200

    @app.get("/admin/dashboard")
    @admin_required
    def admin_dashboard_page():
        return send_from_directory(str(FRONTEND_DIR), "admin-dashboard.html")

    @app.get("/api/admin/session")
    @admin_required
    def admin_session():
        return jsonify(
            {
                "status": "success",
                "authenticated": True,
                "username": safe_username(session.get(SESSION_USER_KEY, "")),
                "csrf_token": get_csrf_token(),
                "storage": chat_store.status(),
                "session_hours": settings.session_lifetime_hours,
            }
        ), 200

    # -- admin: dashboard data --------------------------------------------

    @app.get("/api/admin/stats")
    @admin_required
    def admin_stats():
        try:
            payload = chat_store.stats()
        except Exception as exc:  # noqa: BLE001
            storage_unavailable(exc)
        payload.update(
            {
                "status": "success",
                "total_categories": len(chatbot.get_categories()),
                "storage": chat_store.status(),
            }
        )
        return jsonify(payload), 200

    @app.get("/api/admin/chat-history")
    @admin_required
    def admin_chat_history():
        query = parse_history_query(chatbot, paging=True)
        try:
            result = chat_store.query(query)
        except Exception as exc:  # noqa: BLE001
            storage_unavailable(exc)
        total = int(result["total"])
        total_pages = max(1, (total + query.limit - 1) // query.limit)
        return jsonify(
            {
                "status": "success",
                "page": query.page,
                "limit": query.limit,
                "total": total,
                "total_pages": total_pages,
                "has_more": query.page < total_pages,
                "filters": {
                    "q": query.q,
                    "category": query.category,
                    "session_id": query.session_id,
                    "from": query.date_from.isoformat() if query.date_from else "",
                    "to": query.date_to.isoformat() if query.date_to else "",
                },
                "records": result["records"],
            }
        ), 200

    @app.get("/api/admin/chat-history/<record_id>")
    @admin_required
    def admin_chat_history_detail(record_id: str):
        if len(record_id) > 128:
            raise APIError("Invalid record id.", status_code=400, code="INVALID_PARAMETER")
        try:
            document = chat_store.get_by_id(record_id)
        except Exception as exc:  # noqa: BLE001
            storage_unavailable(exc)
        if not document:
            raise APIError("Chat record not found.", status_code=404, code="NOT_FOUND")
        return jsonify(
            {"status": "success", "record": serialize_record(document, full=True)}
        ), 200

    @app.get("/api/admin/analytics")
    @admin_required
    def admin_analytics():
        try:
            payload = chat_store.analytics()
        except Exception as exc:  # noqa: BLE001
            storage_unavailable(exc)
        payload["status"] = "success"
        payload["total_questions"] = int(chat_store.stats().get("total_questions", 0))
        return jsonify(payload), 200

    @app.get("/api/admin/export")
    @admin_required
    def admin_export():
        query = parse_history_query(chatbot, paging=False)
        try:
            rows = chat_store.export_rows(query)
        except Exception as exc:  # noqa: BLE001
            storage_unavailable(exc)
        response = build_csv_response(rows)
        # Session cookies must not travel to another origin via CORS.
        response.headers.pop("Access-Control-Allow-Origin", None)
        return response

    # -- static frontend --------------------------------------------------

    @app.get("/")
    def serve_index():
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.is_file():
            raise APIError(
                "Frontend files were not found. Expected frontend/index.html.",
                status_code=404,
                code="FRONTEND_NOT_FOUND",
                details={"expected_path": str(index_path)},
            )
        return send_from_directory(str(FRONTEND_DIR), "index.html")

    @app.get("/<path:filename>")
    def serve_frontend_file(filename: str):
        if filename.startswith("api/"):
            # The catch-all must not disguise a wrong-method request as a
            # missing endpoint. If a rule exists for this path, answer 405.
            requested = "/" + filename
            if any(rule.rule == requested for rule in app.url_map.iter_rules()):
                raise APIError(
                    f"The {request.method} method is not allowed for {requested}.",
                    status_code=405,
                    code="METHOD_NOT_ALLOWED",
                    details={"path": requested, "method": request.method},
                )
            raise APIError("API endpoint not found.", status_code=404, code="NOT_FOUND")
        # Admin HTML must only be reachable through the authenticated routes
        # above, never through the public static catch-all.
        if filename in {"admin-login.html", "admin-dashboard.html"}:
            return redirect("/admin/login")
        target = (FRONTEND_DIR / filename).resolve()
        try:
            target.relative_to(FRONTEND_DIR.resolve())
        except ValueError:
            raise APIError("File not found.", status_code=404, code="NOT_FOUND") from None
        if not target.is_file():
            raise APIError("File not found.", status_code=404, code="NOT_FOUND")
        return send_from_directory(str(FRONTEND_DIR), filename)

    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

app = create_app()


def _print_startup_banner(engine: ChatbotEngine, host: str, port: int) -> None:
    settings: AppConfig = app.extensions["app_config"]
    store = app.extensions["chat_store"]
    storage_status = store.status()
    print("")
    print("=" * 66)
    print("  SMART LEGAL ADVICE CHATBOT - FLASK BACKEND")
    print("=" * 66)
    print(f"  API      : http://{host}:{port}/api")
    print(f"  Frontend : http://{host}:{port}/")
    print(f"  Health   : http://{host}:{port}/api/health")
    print(f"  Admin    : http://{host}:{port}/admin/login")
    if engine.ready:
        print(f"  AI engine: READY ({len(engine.records)} knowledge-base records)")
    else:
        print("  AI engine: DEGRADED")
        print(f"  Reason   : {engine.init_error}")
    print(
        "  Storage  : {0} ({1})".format(
            storage_status["backend"].upper(),
            "connected" if storage_status["connected"] else "unavailable",
        )
    )
    if storage_status["backend"] == "local-json":
        print(f"             {storage_status['message']}")
    print(
        "  Admin    : {0}".format(
            "configured" if settings.admin_configured else settings.public_admin_issue
        )
    )
    if not settings.secret_key_from_env:
        print("  Warning  : SECRET_KEY is not set; sessions reset on restart.")
    print("  Stop     : press Ctrl+C")
    print("=" * 66)
    print("")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG if os.environ.get("SLAC_DEBUG") == "1" else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    host = os.environ.get("SLAC_HOST", "127.0.0.1")
    try:
        port = int(os.environ.get("SLAC_PORT", "5000"))
    except ValueError:
        port = 5000

    debug = os.environ.get("SLAC_DEBUG") == "1"

    _print_startup_banner(app.extensions["chatbot_engine"], host, port)
    app.run(host=host, port=port, debug=debug, use_reloader=False)
