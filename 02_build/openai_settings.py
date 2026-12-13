"""Shared OpenAI settings for build-time parsers.

Reads OPENAI_API_KEY (and optional overrides) from 02_build/config.py,
root config.py, or the OPENAI_API_KEY environment variable.
"""
from __future__ import annotations

import os
from pathlib import Path
from runpy import run_path
from typing import Any

from openai import AsyncOpenAI


DEFAULT_MODEL = "gpt-5.4-2026-03-05"
DEFAULT_REASONING_EFFORT = "medium"
DEFAULT_CONCURRENCY = 6
VALID_REASONING_EFFORTS = {"none", "low", "medium", "high", "xhigh", "max"}


def _load_config() -> dict[str, Any]:
    try:
        import config  # type: ignore[import-not-found]
        return {k: getattr(config, k) for k in dir(config) if k.isupper()}
    except ImportError:
        pass
    for candidate in (
        Path(__file__).resolve().parent / "config.py",
        Path(__file__).resolve().parents[1] / "config.py",
    ):
        if candidate.is_file():
            return run_path(str(candidate))
    return {}


def make_async_client() -> AsyncOpenAI:
    cfg = _load_config()
    api_key = cfg.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    if not isinstance(api_key, str) or not api_key.strip():
        raise RuntimeError(
            "Set OPENAI_API_KEY in the environment or in config.py "
            "(root config.py or 02_build/config.py)."
        )
    return AsyncOpenAI(api_key=api_key.strip())


def model_name() -> str:
    cfg = _load_config()
    return str(cfg.get("OPENAI_MODEL") or os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL)


def reasoning_config() -> dict[str, str]:
    cfg = _load_config()
    effort = cfg.get("OPENAI_REASONING_EFFORT") or os.environ.get("OPENAI_REASONING_EFFORT") or DEFAULT_REASONING_EFFORT
    if effort not in VALID_REASONING_EFFORTS:
        raise ValueError(
            "OPENAI_REASONING_EFFORT must be one of "
            f"{sorted(VALID_REASONING_EFFORTS)}, got {effort!r}"
        )
    return {"effort": effort}


def openai_concurrency() -> int:
    cfg = _load_config()
    value = cfg.get("OPENAI_CONCURRENCY", DEFAULT_CONCURRENCY)
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 16:
        raise ValueError("OPENAI_CONCURRENCY must be an integer between 1 and 16")
    return value
