"""Session-based administrator authentication and CSRF helpers.

The chatbot stays completely anonymous. Only the separate admin area uses
Flask's signed session cookie, and every state-changing admin POST requires a
CSRF token that is stored *inside* that HttpOnly session.
"""

from __future__ import annotations

import hmac
import re
import secrets
from functools import wraps
from typing import Any, Callable, Optional

import bcrypt
from flask import jsonify, redirect, request, session

from config import AppConfig

SESSION_AUTH_KEY = "admin_authenticated"
SESSION_USER_KEY = "admin_username"
SESSION_CSRF_KEY = "admin_csrf_token"

# Used only to keep timing similar when admin credentials are not configured
# or a password exceeds bcrypt's 72-byte input limit. It is not a credential.
_DUMMY_HASH = bcrypt.hashpw(secrets.token_bytes(16), bcrypt.gensalt(rounds=10))


def get_csrf_token() -> str:
    """Return the session CSRF token, creating one if necessary."""
    token = session.get(SESSION_CSRF_KEY)
    if not isinstance(token, str) or len(token) < 24:
        token = secrets.token_urlsafe(32)
        session[SESSION_CSRF_KEY] = token
    return token


def csrf_is_valid() -> bool:
    """Validate the X-CSRF-Token header against the signed session."""
    supplied = request.headers.get("X-CSRF-Token", "")
    expected = session.get(SESSION_CSRF_KEY, "")
    if not supplied or not isinstance(expected, str):
        return False
    if len(supplied) > 128 or len(expected) > 128:
        return False
    return hmac.compare_digest(supplied, expected)


def safe_username(value: Any) -> str:
    """Reduce an untrusted username to a short, log-safe string."""
    text = str(value or "")
    text = re.sub(r"[\x00-\x1f\x7f]", "", text).strip()
    return text[:128]


def verify_password(password: str, password_hash: str) -> bool:
    """Constant-time bcrypt password verification with safe failure handling."""
    try:
        raw = str(password).encode("utf-8")
        stored = str(password_hash).encode("ascii")
    except (TypeError, UnicodeError, ValueError):
        bcrypt.checkpw(b"invalid", _DUMMY_HASH)
        return False
    if len(raw) > 72:
        bcrypt.checkpw(b"too-long", _DUMMY_HASH)
        return False
    try:
        return bool(bcrypt.checkpw(raw, stored))
    except (ValueError, TypeError):
        return False


def verify_admin(config: AppConfig, username: str, password: str) -> bool:
    """Check username and password without revealing which one failed."""
    if not config.admin_configured:
        bcrypt.checkpw(b"not-configured", _DUMMY_HASH)
        return False

    expected = config.admin_username.encode("utf-8")
    supplied = str(username or "").encode("utf-8")
    username_ok = hmac.compare_digest(expected, supplied)
    password_ok = verify_password(password, config.admin_password_hash)
    return username_ok and password_ok


def admin_required(view: Callable[..., Any]) -> Callable[..., Any]:
    """Guard both admin HTML pages and admin JSON APIs."""

    @wraps(view)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if session.get(SESSION_AUTH_KEY) is not True:
            if request.path.startswith("/api/"):
                return (
                    jsonify(
                        {
                            "status": "error",
                            "error": {
                                "code": "ADMIN_AUTH_REQUIRED",
                                "message": "Administrator sign-in is required.",
                            },
                        }
                    ),
                    401,
                )
            return redirect("/admin/login")
        return view(*args, **kwargs)

    return wrapped


def set_admin_session(config: AppConfig) -> str:
    """Create a fresh authenticated session and return its new CSRF token."""
    session.clear()
    session[SESSION_AUTH_KEY] = True
    session[SESSION_USER_KEY] = config.admin_username
    session.permanent = True
    return get_csrf_token()
