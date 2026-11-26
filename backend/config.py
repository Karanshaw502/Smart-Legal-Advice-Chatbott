"""Environment-driven configuration for the admin and storage features.

No credential is ever written in source code. ``.env`` is loaded from the
project root when python-dotenv is installed; real environment variables take
precedence over values in that file.
"""

from __future__ import annotations

import logging
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

LOGGER = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent


def _load_dotenv_file() -> None:
    """Load the optional .env file without making it a hard dependency."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - requirements.txt installs dotenv
        LOGGER.warning(
            "python-dotenv is not installed; %s will be ignored. Set real "
            "environment variables or install the requirements file.",
            env_path.name,
        )
        return
    load_dotenv(dotenv_path=str(env_path), override=False)


def _env(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return default if value is None else value


def _env_bool(name: str, default: bool = False) -> bool:
    raw = _env(name, "1" if default else "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AppConfig:
    """Validated settings used by ``app.py``."""

    mongo_uri: str
    mongo_database: str
    secret_key: str
    secret_key_from_env: bool
    admin_username: str
    admin_password_hash: str
    cookie_secure: bool
    session_lifetime_hours: int
    admin_configured: bool
    admin_config_issue: str

    @property
    def storage_configured(self) -> bool:
        return bool(self.mongo_uri.strip())

    @property
    def public_admin_issue(self) -> str:
        """A safe, non-sensitive explanation for a misconfigured admin login."""
        return self.admin_config_issue


def load_config() -> AppConfig:
    """Read and validate configuration from the environment."""
    _load_dotenv_file()

    mongo_uri = _env("MONGODB_URI", "").strip()
    mongo_database = _env("MONGODB_DATABASE", "smart_legal_chatbot").strip()
    if not mongo_database:
        mongo_database = "smart_legal_chatbot"

    secret_key = _env("SECRET_KEY", "").strip()
    secret_key_from_env = bool(secret_key)
    if not secret_key:
        # Ephemeral key: sessions work until the process restarts, but a real
        # SECRET_KEY must be configured for a stable/production deployment.
        secret_key = secrets.token_urlsafe(48)
        LOGGER.warning(
            "SECRET_KEY is not set. An ephemeral key was generated; admin "
            "sessions will be invalidated when the server restarts."
        )

    admin_username = _env("ADMIN_USERNAME", "").strip()
    admin_password_hash = _env("ADMIN_PASSWORD_HASH", "").strip()

    admin_config_issue = ""
    if not admin_username and not admin_password_hash:
        admin_config_issue = (
            "Admin login is not configured. Set ADMIN_USERNAME and "
            "ADMIN_PASSWORD_HASH, then restart the server."
        )
    elif not admin_username:
        admin_config_issue = "ADMIN_USERNAME is missing."
    elif not admin_password_hash:
        admin_config_issue = "ADMIN_PASSWORD_HASH is missing."
    elif not admin_password_hash.startswith(("$2a$", "$2b$", "$2y$")):
        admin_config_issue = (
            "ADMIN_PASSWORD_HASH is not a bcrypt hash. Generate one with "
            "python create_admin.py."
        )
    elif len(admin_password_hash) < 50:
        admin_config_issue = "ADMIN_PASSWORD_HASH is incomplete."

    admin_configured = not admin_config_issue

    try:
        session_lifetime_hours = int(_env("ADMIN_SESSION_HOURS", "8"))
    except ValueError:
        session_lifetime_hours = 8
    session_lifetime_hours = max(1, min(168, session_lifetime_hours))

    return AppConfig(
        mongo_uri=mongo_uri,
        mongo_database=mongo_database,
        secret_key=secret_key,
        secret_key_from_env=secret_key_from_env,
        admin_username=admin_username,
        admin_password_hash=admin_password_hash,
        cookie_secure=_env_bool("SESSION_COOKIE_SECURE", False),
        session_lifetime_hours=session_lifetime_hours,
        admin_configured=admin_configured,
        admin_config_issue=admin_config_issue,
    )
