"""Email + password authentication helpers using bcrypt and SQLite."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bcrypt

from src.database import DB_PATH, get_connection, log_activity

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def validate_email(email: str) -> bool:
    """Validate email format."""
    return bool(email and EMAIL_REGEX.match(email.strip()))


def validate_password(password: str) -> tuple[bool, str]:
    """Validate password requirements for account registration."""
    if not password or len(password) < 6:
        return False, "Password must be at least 6 characters long."
    if not any(ch.isalpha() for ch in password) or not any(ch.isdigit() for ch in password):
        return False, "Password must include at least one letter and one number."
    return True, ""


def register_user(
    email: str,
    password: str,
    full_name: str,
    company: str = "My Workspace",
    role: str = "Data Analyst",
    db_path: str | Path = DB_PATH,
) -> tuple[bool, str]:
    """Create a new user account with a bcrypt-hashed password."""
    clean_email = email.strip().lower()
    clean_name = full_name.strip() or clean_email.split("@")[0].replace(".", " ").title()

    if not validate_email(clean_email):
        return False, "Please enter a valid email address."

    ok, msg = validate_password(password)
    if not ok:
        return False, msg

    pw_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO users (email, full_name, company, role, password_hash, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (clean_email, clean_name, company.strip() or "My Workspace", role.strip() or "Data Analyst", pw_hash, created_at),
        )
        conn.commit()
    except Exception as exc:
        conn.close()
        if "UNIQUE" in str(exc).upper():
            return False, "An account with this email already exists. Please sign in."
        return False, f"Could not create account: {exc}"
    conn.close()

    log_activity(clean_email, "USER_REGISTERED", f"New workspace user: {clean_name}", db_path=db_path)
    return True, "Account created successfully! You can now sign in."


def authenticate_user(
    email: str,
    password: str,
    db_path: str | Path = DB_PATH,
) -> tuple[bool, dict[str, Any] | None, str]:
    """Verify email and password against stored bcrypt hash."""
    clean_email = email.strip().lower()
    if not validate_email(clean_email):
        return False, None, "Please enter a valid email address."
    if not password:
        return False, None, "Please enter your password."

    conn = get_connection(db_path)
    row = conn.execute(
        "SELECT id, email, full_name, company, role, password_hash, created_at FROM users WHERE LOWER(email) = ?",
        (clean_email,),
    ).fetchone()
    conn.close()

    if row is None:
        return False, None, "Invalid email or password."

    stored_hash = row["password_hash"].encode("utf-8")
    if not bcrypt.checkpw(password.encode("utf-8"), stored_hash):
        return False, None, "Invalid email or password."

    user_info = {
        "id": row["id"],
        "email": row["email"],
        "full_name": row["full_name"],
        "company": row["company"],
        "role": row["role"],
        "created_at": row["created_at"],
    }
    log_activity(user_info["email"], "USER_LOGIN", "Authenticated via email/password", db_path=db_path)
    return True, user_info, "Welcome back!"
