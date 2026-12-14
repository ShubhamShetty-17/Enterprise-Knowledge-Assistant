"""Employee accounts: passwords are stored only as salted PBKDF2 hashes (standard library)."""
import functools
import hashlib
import hmac
import json
import os
from pathlib import Path

from contextiq.access.policy import DEPARTMENTS, ROLES, UserContext

USERS_FILE = Path("data/users.json")
ITERATIONS = 600_000
MIN_PASSWORD_LENGTH = 8


def hash_password(password: str, salt: bytes | None = None, iterations: int = ITERATIONS) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, iterations, salt_hex, digest_hex = stored.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac(
            "sha256", password.encode(), bytes.fromhex(salt_hex), int(iterations)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(candidate.hex(), digest_hex)


def load_users() -> dict:
    path = Path(USERS_FILE)
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _save_users(users: dict) -> None:
    path = Path(USERS_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(users, indent=2))


def create_user(
    username: str,
    name: str,
    role: str,
    department: str,
    password: str,
    iterations: int = ITERATIONS,
) -> None:
    username = username.strip().lower()
    if not username:
        raise ValueError("Username must not be empty")
    if role not in ROLES or role == "customer":
        raise ValueError(f"Accounts must have one of the roles {[r for r in ROLES if r != 'customer']}")
    if role in ("employee", "hr") and department not in DEPARTMENTS:
        raise ValueError(f"department must be one of {DEPARTMENTS}")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters")

    users = load_users()
    if username in users:
        raise ValueError(f"User {username!r} already exists")
    users[username] = {
        "name": name,
        "role": role,
        "department": department,
        "password_hash": hash_password(password, iterations=iterations),
    }
    _save_users(users)


@functools.cache
def _dummy_hash() -> str:
    # Checked when the username does not exist, so a wrong username and a wrong
    # password take the same time and an attacker cannot tell which one was wrong.
    return hash_password("not-a-real-password")


def authenticate(username: str, password: str) -> dict | None:
    """Return {"user": UserContext, "name": str} on success, otherwise None."""
    key = (username or "").strip().lower()
    record = load_users().get(key)
    stored = record["password_hash"] if record else _dummy_hash()
    password_ok = verify_password(password or "", stored)

    if not record or not password_ok:
        return None
    role = record.get("role")
    if role not in ROLES or role == "customer":  # a tampered file must not grant access
        return None
    return {
        "user": UserContext(role=role, department=record.get("department", ""), username=key),
        "name": record.get("name", key),
    }
