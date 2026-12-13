"""Read-only checks for a vLLM OpenAI-compatible server."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sweeval.storage import sha256_file


def load_server_manifest(path: Path | None, provider: str) -> tuple[dict[str, Any] | None, str | None]:
    if path is None:
        return None, None
    if provider != "vllm":
        raise ValueError("--server-manifest applies only to --provider vllm")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("--server-manifest must contain a JSON object")
    return manifest, sha256_file(path)


async def check_served_model(client: Any, model: str) -> list[str]:
    try:
        response = await client.models.list()
    except Exception as exc:
        raise RuntimeError("Cannot reach the vLLM /v1/models endpoint") from exc
    served = sorted(str(entry.id) for entry in response.data)
    if model not in served:
        raise ValueError(f"Model {model!r} is not served by vLLM; available={served}")
    return served
