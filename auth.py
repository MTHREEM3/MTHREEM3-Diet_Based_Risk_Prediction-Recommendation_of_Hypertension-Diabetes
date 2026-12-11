"""
auth.py — password hashing, JWT tokens and FastAPI auth dependencies.

Uses only packages already available in the environment (bcrypt + PyJWT).

Environment variables
---------------------
    DR_JWT_SECRET            signing secret (CHANGE THIS in production)
    DR_JWT_EXPIRE_MINUTES    token lifetime, default 10080 (7 days)
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import bcrypt
import jwt
from fastapi import HTTPException, Request

from env_loader import load_dotenv
load_dotenv()

import db

JWT_SECRET = os.environ.get("DR_JWT_SECRET", "dev-insecure-secret-change-me")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_MINUTES = int(os.environ.get("DR_JWT_EXPIRE_MINUTES", str(60 * 24 * 7)))


# ── Passwords ────────────────────────────────────────────────────────────────
def hash_password(password: str) -> str:
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


# ── Tokens ───────────────────────────────────────────────────────────────────
def create_access_token(user_id: int, email: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(int(user_id)),
        "email": email,
        "iat": now,
        "exp": now + timedelta(minutes=JWT_EXPIRE_MINUTES),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> Optional[Dict[str, Any]]:
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.PyJWTError:
        return None


def _bearer(request: Request) -> Optional[str]:
    header = request.headers.get("Authorization") or request.headers.get("authorization")
    if not header:
        return None
    parts = header.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1].strip()


# ── FastAPI dependencies ─────────────────────────────────────────────────────
def optional_user(request: Request) -> Optional[Dict[str, Any]]:
    """Return the signed-in user, or None. Never raises for anonymous requests."""
    token = _bearer(request)
    if not token:
        return None
    payload = decode_token(token)
    if not payload:
        return None
    try:
        user_id = int(payload.get("sub"))
    except (TypeError, ValueError):
        return None
    try:
        row = db.get_user_by_id(user_id)
    except db.DBUnavailable:
        # Auth is unavailable, but predictions should still work anonymously.
        return None
    return db.public_user(row) if row else None


def current_user(request: Request) -> Dict[str, Any]:
    """Require a valid bearer token; raise 401 otherwise."""
    token = _bearer(request)
    if not token:
        raise HTTPException(401, "Sign in required (missing bearer token).",
                            headers={"WWW-Authenticate": "Bearer"})
    payload = decode_token(token)
    if not payload:
        raise HTTPException(401, "Session expired or invalid. Please sign in again.",
                            headers={"WWW-Authenticate": "Bearer"})
    try:
        user_id = int(payload.get("sub"))
    except (TypeError, ValueError):
        raise HTTPException(401, "Invalid token.")
    try:
        row = db.get_user_by_id(user_id)
    except db.DBUnavailable as exc:
        raise HTTPException(503, str(exc))
    if not row:
        raise HTTPException(401, "Account not found. Please sign in again.")
    return db.public_user(row)
