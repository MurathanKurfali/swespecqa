"""Validate and score saved runs against their frozen item universe."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from sweeval.frozen import load_snapshot
from sweeval.scoring import SCORING_VERSION, gold_answer, score_response
from sweeval.storage import index_jsonl, read_jsonl


SETTINGS = {"text_direct", "text_reasoning", "pdf_direct", "pdf_reasoning"}


def _run_scores(
    config_path: Path,
    config: dict[str, Any],
    manifest: dict[str, Any],
    by_id: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    source = str(config["source"])
    setting = str(config["setting"])
    if config.get("frozen_items_sha256") != manifest["items_sha256"]:
        raise ValueError(f"Run uses a different frozen snapshot: {config_path}")
    if setting.startswith("pdf_"):
        expected = (manifest.get("pdf_track") or {}).get("mapping_sha256")
        if not expected or config.get("frozen_pdf_mapping_sha256") != expected:
            raise ValueError(f"Run uses a different PDF mapping: {config_path}")

    selected = config.get("selected_ids")
    if not isinstance(selected, list) or any(not isinstance(value, str) for value in selected):
        raise ValueError(f"Run lacks selected_ids; cannot determine denominator: {config_path}")
    if len(selected) != len(set(selected)) or len(selected) != config.get("selected_items"):
        raise ValueError(f"Invalid selected_ids in {config_path}")
    selected_set = set(selected)
    eligible_ids = {
        str(item["id"]) for item in by_id.values()
        if item["source"] == source
        and (not setting.startswith("text_") or not item["needs_visual"])
    }
    if not selected_set <= eligible_ids:
        raise ValueError(f"Run selected ineligible or unknown IDs: {config_path}")
    full_selection = selected_set == eligible_ids

    predictions_path = config_path.with_name("predictions.jsonl")
    predictions = index_jsonl(predictions_path, allowed_ids=selected_set) if predictions_path.exists() else {}
    errors_path = config_path.with_name("errors.jsonl")
    errors = read_jsonl(errors_path) if errors_path.exists() else []
    last_error: dict[str, dict[str, Any]] = {}
    for error in errors:
        item_id = str(error["id"])
        if item_id not in selected_set:
            raise ValueError(f"Unexpected error ID {item_id} in {errors_path}")
        last_error[item_id] = error

    scores = []
    for item_id in selected:
        item = by_id[item_id]
        prediction = predictions.get(item_id)
        error = last_error.get(item_id) if prediction is None else None
        if prediction is not None:
            for key, expected in (("source", source), ("setting", setting), ("model", config["model"])):
                if prediction.get(key) != expected:
                    raise ValueError(f"Prediction {item_id} has inconsistent {key}: {config_path}")
            if config.get("prompt_version") is not None and prediction.get("prompt_version") != config["prompt_version"]:
                raise ValueError(f"Prediction {item_id} has inconsistent prompt_version: {config_path}")
            raw = prediction.get("raw_output")
            if not isinstance(raw, str):
                raise ValueError(f"Prediction {item_id} lacks raw_output: {config_path}")
            if prediction.get("gold") != gold_answer(item):
                raise ValueError(f"Prediction {item_id} has altered gold: {config_path}")
            scored = score_response(raw, item)
            status = "predicted"
        else:
            scored = {
                "gold": gold_answer(item), "prediction": None, "parse_ok": False,
                "json_ok": False, "schema_ok": False, "task_correct": False,
                "strict_correct": False, "option_text_recovered": False,
                "answer_source": "missing", "scoring_version": SCORING_VERSION,
            }
            status = "api_error" if error is not None else "missing"
        scores.append({
            "provider": config["provider"],
            "model": config["model"],
            "source": source,
            "setting": setting,
            "id": item_id,
            "group": item.get("group"),
            "question_type": item["question_type"],
            "needs_visual": bool(item["needs_visual"]),
            "status": status,
            **scored,
            "latency_seconds": prediction.get("latency_seconds") if prediction else None,
            "error_type": error.get("error_type") if error else None,
            "prompt_sha256": prediction.get("prompt_sha256") if prediction else None,
        })
    return scores, full_selection


def _summary(
    rows: list[dict[str, Any]],
    *,
    source: str,
    subset: str,
    full_selection: bool,
    source_runs: int,
    expected_sources: int,
) -> dict[str, Any]:
    n = len(rows)
    predicted = sum(row["status"] == "predicted" for row in rows)
    correct = sum(row["task_correct"] for row in rows)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_source[row["source"]].append(row)
    latencies = [float(row["latency_seconds"]) for row in rows if row["latency_seconds"] is not None]
    return {
        "provider": rows[0]["provider"],
        "model": rows[0]["model"],
        "setting": rows[0]["setting"],
        "source": source,
        "subset": subset,
        "n": n,
        "predicted_n": predicted,
        "missing_n": sum(row["status"] == "missing" for row in rows),
        "api_error_n": sum(row["status"] == "api_error" for row in rows),
        "correct": correct,
        "accuracy": correct / n,
        "macro_accuracy": sum(
            sum(row["task_correct"] for row in source_rows) / len(source_rows)
            for source_rows in by_source.values()
        ) / len(by_source),
        "strict_accuracy": sum(row["strict_correct"] for row in rows) / n,
        "parse_rate": sum(row["parse_ok"] for row in rows) / n,
        "json_rate": sum(row["json_ok"] for row in rows) / n,
        "schema_rate": sum(row["schema_ok"] for row in rows) / n,
        "option_text_rate": sum(row["option_text_recovered"] for row in rows) / n,
        "avg_latency_seconds": sum(latencies) / len(latencies) if latencies else None,
        "full_selection": full_selection,
        "complete": full_selection and predicted == n and (
            source != "ALL" or source_runs == expected_sources
        ),
        "source_runs": source_runs,
    }


def analyze(
    results_root: Path,
    frozen_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifest, by_id = load_snapshot(frozen_dir)
    runs: dict[tuple[str, str, str, str], tuple[list[dict[str, Any]], bool]] = {}
    for config_path in sorted(results_root.rglob("run_config.json")):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("setting") not in SETTINGS:
            raise ValueError(f"Unsupported setting in {config_path}")
        key = (
            str(config["provider"]), str(config["model"]),
            str(config["source"]), str(config["setting"]),
        )
        if key in runs:
            raise ValueError(f"Duplicate run identity {key}; keep runs in separate result roots")
        runs[key] = _run_scores(config_path, config, manifest, by_id)
    if not runs:
        return [], []

    all_scores: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    aggregate: dict[tuple[str, str, str], list[tuple[list[dict[str, Any]], bool]]] = defaultdict(list)
    expected_sources = len(manifest["sources"])
    for (provider, model, source, setting), (scores, full) in sorted(runs.items()):
        all_scores.extend(scores)
        if not scores:
            raise ValueError(f"Empty selected item universe for {provider}/{model}/{source}/{setting}")
        aggregate[(provider, model, setting)].append((scores, full))
        for subset, rows in (
            ("all", scores),
            ("textual", [row for row in scores if not row["needs_visual"]]),
            ("visual", [row for row in scores if row["needs_visual"]]),
        ):
            if rows:
                summaries.append(_summary(
                    rows, source=source, subset=subset, full_selection=full,
                    source_runs=1, expected_sources=expected_sources,
                ))
    for _key, source_runs in sorted(aggregate.items()):
        rows = [row for scores, _ in source_runs for row in scores]
        full = all(is_full for _, is_full in source_runs)
        for subset, selected in (
            ("all", rows),
            ("textual", [row for row in rows if not row["needs_visual"]]),
            ("visual", [row for row in rows if row["needs_visual"]]),
        ):
            if selected:
                summaries.append(_summary(
                    selected, source="ALL", subset=subset, full_selection=full,
                    source_runs=len(source_runs), expected_sources=expected_sources,
                ))
    return all_scores, summaries
