#!/usr/bin/env python3
"""Run SweSpecQA text/PDF experiments from a frozen snapshot only."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from openai import APIError, AsyncOpenAI
from tqdm import tqdm

from provider import generate, make_client, requested_reasoning_effort
from run_state import ensure_resume_compatible, model_slug
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vllm import check_served_model, load_server_manifest
from sweeval.frozen import load_pdf_assets, load_snapshot
from sweeval.items import item_pages
from sweeval.prompts import ANSWER_FORMAT_VERSION, PROMPT_VERSION, format_pdf_prompt, format_text_prompt
from sweeval.scoring import SCORING_VERSION, score_response
from sweeval.storage import append_jsonl, index_jsonl

SETTINGS = ("text_direct", "text_reasoning", "pdf_direct", "pdf_reasoning")
TEXT_SETTINGS = {"text_direct", "text_reasoning"}
PDF_SETTINGS = {"pdf_direct", "pdf_reasoning"}
REASONING_SETTINGS = {"text_reasoning", "pdf_reasoning"}


async def run_source(
    *,
    source: str,
    items: list[dict[str, Any]],
    setting: str,
    provider: str,
    client: AsyncOpenAI,
    model: str,
    out_dir: Path,
    pdf_assets: dict[tuple[str, int], Path] | None,
    workers: int,
    max_output_tokens: int,
    resume: bool,
    limit: int | None,
    frozen_items_sha256: str,
    frozen_pdf_mapping_sha256: str | None,
    base_url: str | None,
    served_model_ids: list[str] | None,
    server_manifest: dict[str, Any] | None,
    server_manifest_sha256: str | None,
) -> None:
    run_dir = out_dir / provider / model_slug(model) / source / setting
    predictions_path = run_dir / "predictions.jsonl"
    errors_path = run_dir / "errors.jsonl"
    config_path = run_dir / "run_config.json"
    run_dir.mkdir(parents=True, exist_ok=True)

    selected = (
        [item for item in items if not item["needs_visual"]]
        if setting in TEXT_SETTINGS
        else list(items)
    )
    if limit is not None:
        selected = selected[:limit]

    selected_ids = [str(item["id"]) for item in selected]
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError(f"Duplicate selected IDs for {source} {setting}")
    if setting in PDF_SETTINGS:
        assert pdf_assets is not None
        for item in selected:
            for page in item_pages(item):
                key = (str(item["source_file"]), page)
                if key not in pdf_assets:
                    raise KeyError(f"{item['id']}: missing frozen PDF asset for {key}")

    config = {
        "provider": provider,
        "model": model,
        "setting": setting,
        "prompt_version": PROMPT_VERSION,
        "answer_format_version": ANSWER_FORMAT_VERSION,
        "source": source,
        "frozen_only": True,
        "frozen_items_sha256": frozen_items_sha256,
        "frozen_pdf_mapping_sha256": frozen_pdf_mapping_sha256,
        "selected_ids": selected_ids,
        "selected_items": len(selected),
        "workers": workers,
        "max_output_tokens": max_output_tokens,
        "base_url": base_url,
        "served_model_ids": served_model_ids,
        "server_manifest": server_manifest,
        "server_manifest_sha256": server_manifest_sha256,
        "scoring_version": SCORING_VERSION,
        "reasoning_effort": requested_reasoning_effort(provider, model),
    }
    ensure_resume_compatible(
        config_path,
        config,
        resume=resume,
        outputs_exist=predictions_path.exists() or errors_path.exists(),
    )
    if not resume:
        predictions_path.unlink(missing_ok=True)
        errors_path.unlink(missing_ok=True)
    completed = (
        index_jsonl(predictions_path, allowed_ids=set(selected_ids))
        if resume and predictions_path.exists() else {}
    )
    done_set = set(completed)
    pending = [item for item in selected if item["id"] not in done_set]
    config["already_completed"] = len(completed)
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    semaphore = asyncio.Semaphore(workers)
    write_lock = asyncio.Lock()
    failures = 0

    async def one(item: dict[str, Any], progress: tqdm) -> None:
        nonlocal failures
        images: list[Path] = []
        if setting in PDF_SETTINGS:
            assert pdf_assets is not None
            for page in item_pages(item):
                key = (str(item["source_file"]), page)
                images.append(pdf_assets[key])

        prompt = (
            format_text_prompt(item, setting)
            if setting in TEXT_SETTINGS
            else format_pdf_prompt(item, setting)
        )
        try:
            try:
                async with semaphore:
                    started = time.perf_counter()
                    raw = await generate(
                        client,
                        provider=provider,
                        model=model,
                        prompt=prompt,
                        images=images,
                        max_output_tokens=max_output_tokens,
                    )
                    latency = time.perf_counter() - started
            except APIError as exc:
                async with write_lock:
                    failures += 1
                    append_jsonl(
                        errors_path,
                        {
                            "id": item["id"],
                            "source": item["source"],
                            "setting": setting,
                            "model": model,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                return

            scored = score_response(raw, item)
            row = {
                "id": item["id"],
                "source": item["source"],
                "group": item["group"],
                "question_no": item["question_no"],
                "question_type": item["question_type"],
                "needs_visual": item["needs_visual"],
                "setting": setting,
                "model": model,
                **scored,
                "correct": scored["task_correct"],
                "raw_output": raw,
                "latency_seconds": round(latency, 3),
                "prompt_version": PROMPT_VERSION,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            }
            async with write_lock:
                append_jsonl(predictions_path, row)
        finally:
            progress.update(1)

    with tqdm(total=len(pending), desc=f"{source} {setting}", unit="item") as progress:
        async with asyncio.TaskGroup() as group:
            for item in pending:
                group.create_task(one(item, progress))

    if failures:
        raise RuntimeError(
            f"{source} {setting}: {failures}/{len(pending)} pending model calls failed; "
            f"see {errors_path} and resume after fixing the cause"
        )


async def main_async(args: argparse.Namespace) -> int:
    settings = SETTINGS if args.setting == "all" else (args.setting,)
    needs_pdf = any(setting in PDF_SETTINGS for setting in settings)
    manifest, by_id = load_snapshot(args.frozen_dir, require_pdf=needs_pdf)
    items = list(by_id.values())
    frozen_items_sha256 = str(manifest["items_sha256"])
    frozen_pdf_mapping_sha256 = (
        str(manifest["pdf_track"]["mapping_sha256"])
        if needs_pdf else None
    )

    sources = sorted({str(item["source"]) for item in items})
    wanted = sources if args.sources == ["all"] else args.sources
    if len(wanted) != len(set(wanted)):
        raise ValueError("Duplicate source names in --sources")
    unknown = sorted(set(wanted) - set(sources))
    if unknown:
        raise ValueError(f"Unknown source(s): {unknown}")

    pdf_assets = load_pdf_assets(args.frozen_dir, manifest) if needs_pdf else None
    server_manifest, server_manifest_sha256 = load_server_manifest(
        args.server_manifest, args.provider
    )

    if needs_pdf:
        selected = [item for item in items if item["source"] in wanted]
        max_images = max((len(item_pages(item)) for item in selected), default=0)
        print(
            f"[preflight] PDF track needs up to {max_images} image(s) per request; "
            "configure the vLLM multimodal limit accordingly."
        )
    if args.snapshot_only or (args.preflight_only and args.provider == "openai"):
        print("[preflight] frozen snapshot checks passed; no API or model calls made")
        return 0

    client = make_client(args.provider, args.api_key, args.base_url)
    try:
        served_model_ids = (
            await check_served_model(client, args.model)
            if args.provider == "vllm" else None
        )
        if args.preflight_only:
            print("[preflight] frozen snapshot and server checks passed; no model calls made")
            return 0
        for setting in settings:
            max_output_tokens = args.max_output_tokens or (
                8192 if setting in REASONING_SETTINGS else 50
            )
            for source in wanted:
                await run_source(
                    source=source,
                    items=[item for item in items if item["source"] == source],
                    setting=setting,
                    provider=args.provider,
                    client=client,
                    model=args.model,
                    out_dir=args.out,
                    pdf_assets=pdf_assets,
                    workers=args.workers,
                    max_output_tokens=max_output_tokens,
                    resume=not args.no_resume,
                    limit=args.limit,
                    frozen_items_sha256=frozen_items_sha256,
                    frozen_pdf_mapping_sha256=(
                        frozen_pdf_mapping_sha256 if setting in PDF_SETTINGS else None
                    ),
                    base_url=args.base_url if args.provider == "vllm" else None,
                    served_model_ids=served_model_ids,
                    server_manifest=server_manifest,
                    server_manifest_sha256=server_manifest_sha256,
                )
    finally:
        await client.close()
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provider", choices=["openai", "vllm"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--setting", choices=[*SETTINGS, "all"], required=True)
    parser.add_argument("--sources", nargs="+", default=["all"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--snapshot-only", action="store_true")
    parser.add_argument("--api-key")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--server-manifest", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.max_output_tokens is not None and args.max_output_tokens < 1:
        parser.error("--max-output-tokens must be >= 1")
    return args


def main() -> int:
    return asyncio.run(main_async(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
