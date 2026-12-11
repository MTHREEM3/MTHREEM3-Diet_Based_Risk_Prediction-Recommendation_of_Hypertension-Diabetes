"""
env_loader.py — tiny dependency-free `.env` reader.

Why not python-dotenv? It is not in requirements, and the project should run
without extra installs. This reader is intentionally small:

  * one KEY=VALUE per line
  * `#` comments and blank lines ignored
  * optional surrounding single/double quotes stripped
  * existing environment variables are NEVER overridden

Call :func:`load_dotenv` once, before modules that read environment variables
at import time (dr_core, db, auth).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def load_dotenv(path: Optional[str] = None, override: bool = False) -> bool:
    """Load a .env file if it exists. Returns True if a file was read."""
    env_path = Path(path) if path else Path(__file__).resolve().parent / ".env"
    if not env_path.is_file():
        return False
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return False
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if override or key not in os.environ:
            os.environ[key] = value
    return True
