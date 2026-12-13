"""Immutable identity checks for resumable experiment outputs."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


IDENTITY_KEYS = (
    "provider", "model", "setting", "prompt_version",
    "answer_format_version", "reasoning_effort", "source",
    "frozen_items_sha256", "frozen_pdf_mapping_sha256", "selected_ids",
    "max_output_tokens", "base_url", "served_model_ids", "server_manifest_sha256",
)


def model_slug(model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_")
    if not slug:
        raise ValueError("Model identifier contains no usable path characters")
    return slug


def ensure_resume_compatible(
    config_path: Path,
    current: dict[str, Any],
    *,
    resume: bool,
    outputs_exist: bool,
) -> None:
    if not resume or not outputs_exist:
        return
    if not config_path.exists():
        raise ValueError(
            f"Cannot safely resume without {config_path}; use --no-resume "
            "or a new output directory."
        )
    previous = json.loads(config_path.read_text(encoding="utf-8"))
    changed = [key for key in IDENTITY_KEYS if previous.get(key) != current.get(key)]
    if changed:
        raise ValueError(
            f"Refusing to mix incompatible resumed outputs in {config_path.parent}; "
            f"changed={changed}. Use --no-resume or a new output directory."
        )
