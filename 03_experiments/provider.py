"""The only API-specific request adapter used by evaluation experiments."""
from __future__ import annotations

import base64
import os
from pathlib import Path
from runpy import run_path
from typing import Any

from openai import AsyncOpenAI, BadRequestError

API_REASONING_EFFORT = "none"


def requested_reasoning_effort(provider: str, model: str) -> str | None:
    """Return the effort explicitly sent to the API, if any."""
    if provider == "openai" and not (model == "gpt-4.1" or model.startswith("gpt-4.1-")):
        return API_REASONING_EFFORT
    return None


def _config_api_key() -> str:
    path = Path(__file__).resolve().parents[1] / "config.py"
    try:
        key = run_path(str(path)).get("OPENAI_API_KEY")
    except FileNotFoundError as exc:
        env_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if env_key:
            return env_key
        raise RuntimeError(
            f"Set OPENAI_API_KEY in the environment or create {path} with OPENAI_API_KEY = '...'"
        ) from exc
    if not isinstance(key, str) or not key.strip():
        raise RuntimeError(f"OPENAI_API_KEY is empty or missing in {path}")
    return key


def make_client(provider: str, api_key: str | None, base_url: str) -> AsyncOpenAI:
    if provider == "openai":
        key = api_key if api_key is not None else _config_api_key()
        if not key:
            raise RuntimeError("OpenAI API key is empty")
        return AsyncOpenAI(api_key=key)
    if provider == "vllm":
        return AsyncOpenAI(api_key=api_key or "EMPTY", base_url=base_url)
    raise ValueError(f"Unknown provider: {provider}")


def _image_data_url(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


async def generate(
    client: AsyncOpenAI,
    *,
    provider: str,
    model: str,
    prompt: str,
    images: list[Path],
    max_output_tokens: int,
) -> str:
    if provider == "openai":
        content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
        content.extend(
            {"type": "input_image", "image_url": _image_data_url(image), "detail": "high"}
            for image in images
        )
        kwargs = {
            "model": model,
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": max_output_tokens,
            "store": False,
            "temperature": 0,
        }
        # GPT-4.1 does not have a reasoning mode or accept reasoning.effort.
        # GPT-5.4 must request "none" explicitly to avoid a model default.
        effort = requested_reasoning_effort(provider, model)
        if effort is not None:
            kwargs["reasoning"] = {"effort": effort}
        try:
            response = await client.responses.create(**kwargs)
        except BadRequestError as exc:
            if "temperature" not in str(exc).lower():
                raise
            kwargs.pop("temperature")
            response = await client.responses.create(**kwargs)
        return response.output_text
    if provider == "vllm":
        if images:
            content = [{"type": "text", "text": prompt}]
            content.extend(
                {"type": "image_url", "image_url": {"url": _image_data_url(image)}}
                for image in images
            )
        else:
            content = prompt
        kwargs = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_output_tokens,
            "temperature": 0,
        }
        response = await client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""
    raise ValueError(f"Unknown provider: {provider}")
