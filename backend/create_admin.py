"""Create (or verify) administrator credentials without ever storing plaintext.

Run from the backend directory::

    python create_admin.py

The script asks for a username and password, hashes the password with bcrypt
(cost 12) and prints the two environment variables to copy into ``.env``.
It never prints or saves the password itself.
"""

from __future__ import annotations

import argparse
import getpass
import os
import re
import sys

import bcrypt

USERNAME_RE = re.compile(r"^[A-Za-z0-9._-]{3,64}$")
MIN_PASSWORD_LENGTH = 12


def _prompt_username() -> str:
    while True:
        username = input("Admin username (3-64 letters, digits, . _ -): ").strip()
        if USERNAME_RE.match(username):
            return username
        print("  Invalid username. Use 3-64 characters: letters, digits, ., _ or -.")


def _prompt_password() -> str:
    while True:
        password = getpass.getpass("New admin password (minimum 12 characters): ")
        if len(password) < MIN_PASSWORD_LENGTH:
            print("  Password is too short. Use at least 12 characters.")
            continue
        if "\x00" in password:
            print("  Password contains an invalid character.")
            continue
        confirmation = getpass.getpass("Repeat the password: ")
        if password != confirmation:
            print("  Passwords did not match. Try again.")
            continue
        return password


def create_credentials() -> int:
    print("")
    print("=== Create administrator credentials ===")
    username = _prompt_username()
    password = _prompt_password()
    if username.lower() in password.lower():
        print("  Warning: the password contains the username; choose something stronger.")

    password_hash = bcrypt.hashpw(
        password.encode("utf-8"), bcrypt.gensalt(rounds=12)
    ).decode("ascii")
    del password

    print("")
    print("Add these lines to the .env file in the project root:")
    print("")
    print("ADMIN_USERNAME={0}".format(username))
    print("ADMIN_PASSWORD_HASH={0}".format(password_hash))
    print("")
    print("Keep .env private. Never commit it, share it or paste it into a chat.")
    print("Restart Flask after changing these values.")
    print("")
    return 0


def verify_credentials() -> int:
    """Check a password against credentials already present in the environment."""
    username = os.environ.get("ADMIN_USERNAME", "").strip()
    password_hash = os.environ.get("ADMIN_PASSWORD_HASH", "").strip()
    if not username or not password_hash:
        print("ADMIN_USERNAME and ADMIN_PASSWORD_HASH are not set in this shell.")
        return 1
    password = getpass.getpass("Password to verify: ")
    try:
        matches = bcrypt.checkpw(
            password.encode("utf-8"), password_hash.encode("ascii")
        )
    except (ValueError, TypeError):
        matches = False
    print("Credential check:", "OK" if matches else "FAILED")
    return 0 if matches else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="verify a password against the current environment variables",
    )
    args = parser.parse_args()
    return verify_credentials() if args.verify else create_credentials()


if __name__ == "__main__":
    sys.exit(main())
