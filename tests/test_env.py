from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.config.env import load_dotenv


def test_load_dotenv_parses_and_does_not_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# local overrides\n"
        "DATABASE_URL=postgresql+asyncpg://user:pass@db.example:5432/app\n"
        "export GCP_PROJECT_ID='proj-123'\n"
        'NVIDIA_NIM_API_KEY="nvapi-secret"\n'
        "API_KEY=from-file # inline comment\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("GCP_PROJECT_ID", "already-set")
    monkeypatch.delenv("NVIDIA_NIM_API_KEY", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)

    loaded = load_dotenv(env_file)

    assert loaded == env_file
    assert os.environ["DATABASE_URL"] == "postgresql+asyncpg://user:pass@db.example:5432/app"
    assert os.environ["GCP_PROJECT_ID"] == "already-set"  # existing env wins
    assert os.environ["NVIDIA_NIM_API_KEY"] == "nvapi-secret"
    assert os.environ["API_KEY"] == "from-file"


def test_load_dotenv_missing_file_is_noop(tmp_path: Path) -> None:
    assert load_dotenv(tmp_path / "missing.env") is None
