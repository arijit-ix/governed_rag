"""Shared dependencies and prompt rendering for query pipeline nodes (specs/03)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from src.adapters.decision.base import DecisionClient
from src.adapters.llm.litellm_client import LiteLLMClient
from src.adapters.observability.scores import ScoreSink
from src.adapters.search.base import SearchBackend
from src.config.models import DomainConfig


@lru_cache(maxsize=16)
def _template_env(directory: str, filename: str) -> Any:
    env = Environment(loader=FileSystemLoader(directory), autoescape=False)
    return env.get_template(filename)


@dataclass
class QueryContext:
    config: DomainConfig
    search: SearchBackend
    decision: DecisionClient
    llm: LiteLLMClient
    score_sink: ScoreSink | None = None

    def render_prompt(self, path: str, **kwargs: Any) -> str:
        prompt_path = Path(path)
        directory = str(prompt_path.parent or Path("."))
        template = _template_env(directory, prompt_path.name)
        return template.render(**kwargs)
