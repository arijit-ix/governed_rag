"""Minimal `.env` loader (KEY=VALUE) for local development.

Lets the API, Alembic and CLIs pick up `DATABASE_URL` pointing at an existing PostgreSQL
server plus provider keys, without adding a dependency. Existing environment variables always
win unless `override=True` is passed.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: str | Path | None = None, *, override: bool = False) -> Path | None:
    """Load `KEY=VALUE` pairs from `.env` into `os.environ`.

    Missing files are ignored. Supports blank lines, `#` comments, an optional `export `
    prefix, quoted values, and trailing `# comments` on unquoted values. Returns the path
    that was loaded, or `None` if no file existed.
    """
    env_path = Path(path) if path is not None else Path.cwd() / ".env"
    if not env_path.is_file():
        return None
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if override or key not in os.environ:
            os.environ[key] = value
    return env_path
