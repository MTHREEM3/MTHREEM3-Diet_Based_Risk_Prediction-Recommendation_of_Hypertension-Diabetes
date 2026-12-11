"""
db.py — MySQL persistence for the Diet Risk Predictor.

Responsibilities
----------------
* A lazily-created MySQL connection pool (mysql-connector-python).
* User accounts: create / fetch / update language / touch last login.
* Screening history: insert / list / get / delete per user.

The app must keep working even when MySQL is down: every public function
raises :class:`DBUnavailable` (or :class:`DuplicateEmail`) and the API layer
turns that into a clean HTTP error instead of crashing at startup.

Configuration (environment variables)
-------------------------------------
    DR_DB_HOST       default 127.0.0.1
    DR_DB_PORT       default 3306
    DR_DB_USER       default root
    DR_DB_PASSWORD   default "" (empty)
    DR_DB_NAME       default diet_risk
    DR_DB_POOL_SIZE  default 5
"""
from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional

import mysql.connector
from mysql.connector import Error as MySQLError
from mysql.connector import pooling

from env_loader import load_dotenv
load_dotenv()

DB_HOST = os.environ.get("DR_DB_HOST", "127.0.0.1")
DB_PORT = int(os.environ.get("DR_DB_PORT", "3306"))
DB_USER = os.environ.get("DR_DB_USER", "root")
DB_PASSWORD = os.environ.get("DR_DB_PASSWORD", "")
DB_NAME = os.environ.get("DR_DB_NAME", "diet_risk")
DB_POOL_SIZE = int(os.environ.get("DR_DB_POOL_SIZE", "5"))

_POOL: Optional[pooling.MySQLConnectionPool] = None
_POOL_ERROR: Optional[str] = None
_INIT_LOCK = threading.Lock()


class DBUnavailable(RuntimeError):
    """Raised when MySQL cannot be reached or the schema is missing."""


class DuplicateEmail(ValueError):
    """Raised when a registration email already exists."""


# ──────────────────────────────────────────────────────────────────────────────
#  Connection pool
# ──────────────────────────────────────────────────────────────────────────────
def _ensure_pool() -> pooling.MySQLConnectionPool:
    global _POOL, _POOL_ERROR
    if _POOL is not None:
        return _POOL
    with _INIT_LOCK:
        if _POOL is not None:
            return _POOL
        try:
            _POOL = pooling.MySQLConnectionPool(
                pool_name="diet_risk_pool",
                pool_size=DB_POOL_SIZE,
                pool_reset_session=True,
                host=DB_HOST,
                port=DB_PORT,
                user=DB_USER,
                password=DB_PASSWORD,
                database=DB_NAME,
                charset="utf8mb4",
                autocommit=False,
                connection_timeout=5,
            )
            _POOL_ERROR = None
        except MySQLError as exc:                       # pragma: no cover - env dependent
            _POOL = None
            _POOL_ERROR = f"{type(exc).__name__}: {exc}"
    if _POOL is None:
        raise DBUnavailable(
            "MySQL is not available. Start the server and run sql/schema.sql "
            f"({_POOL_ERROR}).")
    return _POOL


_STATUS_CACHE: Dict[str, Any] = {"at": 0.0, "value": None}


def status() -> Dict[str, Any]:
    """Best-effort health probe used by /health (cached for 30 s)."""
    import time as _time
    now = _time.time()
    if _STATUS_CACHE["value"] is not None and now - _STATUS_CACHE["at"] < 30:
        return _STATUS_CACHE["value"]
    try:
        with _cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
        value = {"connected": True, "host": DB_HOST, "database": DB_NAME, "error": None}
    except Exception as exc:                             # noqa: BLE001
        value = {"connected": False, "host": DB_HOST, "database": DB_NAME,
                 "error": _POOL_ERROR or f"{type(exc).__name__}: {exc}"}
    _STATUS_CACHE["at"] = now
    _STATUS_CACHE["value"] = value
    return value


@contextmanager
def _cursor(dictionary: bool = True, commit: bool = False):
    """Yield a cursor from the pool, closing (and optionally committing) cleanly."""
    pool = _ensure_pool()
    conn = None
    cur = None
    try:
        conn = pool.get_connection()
        if not conn.is_connected():                     # pragma: no cover
            conn.reconnect(attempts=1, delay=0)
        cur = conn.cursor(dictionary=dictionary)
        yield cur
        if commit:
            conn.commit()
    except MySQLError as exc:
        if conn is not None:
            try:
                conn.rollback()
            except Exception:                           # noqa: BLE001
                pass
        raise DBUnavailable(f"MySQL error: {exc}") from exc
    finally:
        if cur is not None:
            try:
                cur.close()
            except Exception:                           # noqa: BLE001
                pass
        if conn is not None:
            try:
                conn.close()
            except Exception:                           # noqa: BLE001
                pass


def _json(value: Any) -> Optional[str]:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, default=str)


def _loads(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


# ──────────────────────────────────────────────────────────────────────────────
#  Users
# ──────────────────────────────────────────────────────────────────────────────
def init_schema() -> bool:
    """Create tables if the database exists but tables are missing. Returns True if ready."""
    try:
        with _cursor() as cur:
            cur.execute("SELECT 1 FROM users LIMIT 1")
            cur.fetchone()
        return True
    except Exception:                                   # noqa: BLE001
        return False


def create_user(email: str, full_name: str, password_hash: str, language: str = "en") -> int:
    email = email.strip().lower()
    try:
        with _cursor(commit=True) as cur:
            cur.execute(
                "INSERT INTO users (email, full_name, password_hash, language) "
                "VALUES (%s, %s, %s, %s)",
                (email, (full_name or "").strip(), password_hash, _lang(language)),
            )
            return int(cur.lastrowid)
    except DBUnavailable as exc:
        if "Duplicate entry" in str(exc) or "uq_users_email" in str(exc):
            raise DuplicateEmail(email) from exc
        raise


def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    with _cursor() as cur:
        cur.execute("SELECT * FROM users WHERE email = %s", (email.strip().lower(),))
        return cur.fetchone()


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    with _cursor() as cur:
        cur.execute("SELECT * FROM users WHERE id = %s", (int(user_id),))
        return cur.fetchone()


def update_user_language(user_id: int, language: str) -> None:
    with _cursor(commit=True) as cur:
        cur.execute("UPDATE users SET language = %s WHERE id = %s",
                    (_lang(language), int(user_id)))


def touch_last_login(user_id: int) -> None:
    with _cursor(commit=True) as cur:
        cur.execute("UPDATE users SET last_login_at = %s WHERE id = %s",
                    (datetime.now(), int(user_id)))


def _lang(value: Optional[str]) -> str:
    return "my" if str(value or "").lower().startswith("my") else "en"


def public_user(row: Dict[str, Any]) -> Dict[str, Any]:
    """Strip the password hash before sending a user to the client."""
    return {
        "id": int(row["id"]),
        "email": row["email"],
        "full_name": row.get("full_name") or "",
        "language": row.get("language") or "en",
        "created_at": row.get("created_at").isoformat() if row.get("created_at") else None,
        "last_login_at": row.get("last_login_at").isoformat() if row.get("last_login_at") else None,
    }


# ──────────────────────────────────────────────────────────────────────────────
#  Screening history
# ──────────────────────────────────────────────────────────────────────────────
def add_screening(
    user_id: int,
    *,
    mode: str,
    model: str,
    language: str,
    demographics: Any,
    daily_nutrients: Any,
    weekly_log: Any,
    response: Any,
    recommendations: Any,
    inference_ms: Optional[float],
) -> int:
    dm = (response or {}).get("diabetes") or {}
    htn = (response or {}).get("hypertension") or {}
    try:
        with _cursor(commit=True) as cur:
            cur.execute(
                """INSERT INTO screening_history
                   (user_id, mode, model, language,
                    diabetes_probability, diabetes_threshold, diabetes_risk,
                    hypertension_probability, hypertension_threshold, hypertension_risk,
                    demographics, daily_nutrients, weekly_log, response, recommendations,
                    inference_ms)
                   VALUES (%s,%s,%s,%s, %s,%s,%s, %s,%s,%s, %s,%s,%s,%s,%s, %s)""",
                (
                    int(user_id), mode, model, _lang(language),
                    dm.get("probability"), dm.get("threshold"), dm.get("risk_level"),
                    htn.get("probability"), htn.get("threshold"), htn.get("risk_level"),
                    _json(demographics), _json(daily_nutrients), _json(weekly_log),
                    _json(response), _json(recommendations),
                    inference_ms,
                ),
            )
            return int(cur.lastrowid)
    except DBUnavailable:
        raise


def list_screenings(user_id: int, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
    limit = max(1, min(int(limit), 100))
    offset = max(0, int(offset))
    with _cursor() as cur:
        cur.execute("SELECT COUNT(*) AS n FROM screening_history WHERE user_id = %s",
                    (int(user_id),))
        total = int((cur.fetchone() or {}).get("n") or 0)
        cur.execute(
            """SELECT id, mode, model, language,
                      diabetes_probability, diabetes_risk,
                      hypertension_probability, hypertension_risk,
                      inference_ms, created_at
               FROM screening_history
               WHERE user_id = %s
               ORDER BY created_at DESC, id DESC
               LIMIT %s OFFSET %s""",
            (int(user_id), limit, offset),
        )
        rows = cur.fetchall()
    items = []
    for r in rows:
        items.append({
            "id": int(r["id"]),
            "mode": r["mode"],
            "model": r["model"],
            "language": r["language"],
            "diabetes": {
                "probability": _dec(r.get("diabetes_probability")),
                "risk_level": r.get("diabetes_risk"),
            },
            "hypertension": {
                "probability": _dec(r.get("hypertension_probability")),
                "risk_level": r.get("hypertension_risk"),
            },
            "inference_ms": _dec(r.get("inference_ms")),
            "created_at": r["created_at"].isoformat() if r.get("created_at") else None,
        })
    return {"items": items, "total": total, "limit": limit, "offset": offset}


def get_screening(user_id: int, history_id: int) -> Optional[Dict[str, Any]]:
    with _cursor() as cur:
        cur.execute(
            "SELECT * FROM screening_history WHERE id = %s AND user_id = %s",
            (int(history_id), int(user_id)),
        )
        row = cur.fetchone()
    if not row:
        return None
    return {
        "id": int(row["id"]),
        "mode": row["mode"],
        "model": row["model"],
        "language": row["language"],
        "created_at": row["created_at"].isoformat() if row.get("created_at") else None,
        "demographics": _loads(row.get("demographics")),
        "daily_nutrients": _loads(row.get("daily_nutrients")),
        "weekly_log": _loads(row.get("weekly_log")),
        "response": _loads(row.get("response")),
        "recommendations": _loads(row.get("recommendations")),
    }


def delete_screening(user_id: int, history_id: int) -> bool:
    with _cursor(commit=True) as cur:
        cur.execute(
            "DELETE FROM screening_history WHERE id = %s AND user_id = %s",
            (int(history_id), int(user_id)),
        )
        return cur.rowcount > 0


def _dec(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
