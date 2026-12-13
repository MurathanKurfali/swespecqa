from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .storage import index_jsonl, sha256_file


ANSWER_MARK_COUNT_CHECK = "one_detected_mark_per_frozen_umu_uu_item_primary_page"
RENDERED_REDACTION_CHECK = "zero_green_pixels_in_redacted_regions"


def _require_hash(path: Path, expected: object, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing frozen {label}: {path}")
    if not isinstance(expected, str) or not expected:
        raise ValueError(f"Frozen manifest lacks hash for {label}")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"Frozen {label} hash mismatch for {path}: expected {expected}, got {actual}"
        )


def _validate_pdf_redaction_manifest(pdf: dict[str, Any]) -> None:
    """Require PDF assets produced by the answer-leakage-checked renderer."""
    if pdf.get("answer_mark_count_check") != ANSWER_MARK_COUNT_CHECK:
        raise ValueError(
            "Frozen PDF assets lack the current UMU/UU answer-mark count check; "
            "rerun 02_build/render_pdf_pages.py"
        )
    if pdf.get("rendered_redaction_check") != RENDERED_REDACTION_CHECK:
        raise ValueError(
            "Frozen PDF assets lack the current rendered answer-mark leakage check; "
            "rerun 02_build/render_pdf_pages.py"
        )
    expected = pdf.get("expected_answer_marks")
    redacted = pdf.get("green_tick_redactions")
    residual = pdf.get("residual_green_pixels")
    if not isinstance(expected, int) or not isinstance(redacted, int) or expected != redacted:
        raise ValueError(
            f"Frozen PDF answer-mark counts are inconsistent: expected={expected}, "
            f"redacted={redacted}"
        )
    if residual != 0:
        raise ValueError(
            f"Frozen PDF assets report {residual!r} residual green answer-mark pixels"
        )


def load_snapshot(
    frozen_dir: Path,
    *,
    require_pdf: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    manifest_path = frozen_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing frozen manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Frozen manifest must be a JSON object: {manifest_path}")

    items_path = frozen_dir / "items.jsonl"
    pages_path = frozen_dir / "question_pages.tsv"
    _require_hash(items_path, manifest.get("items_sha256"), "items")
    _require_hash(pages_path, manifest.get("question_pages_sha256"), "question-page mapping")

    by_id = index_jsonl(items_path)
    expected_items = manifest.get("items")
    if isinstance(expected_items, int) and len(by_id) != expected_items:
        raise ValueError(
            f"Frozen item count mismatch: manifest={expected_items}, items.jsonl={len(by_id)}"
        )

    expected_sources = manifest.get("sources")
    if isinstance(expected_sources, dict):
        actual: dict[str, int] = {}
        for item in by_id.values():
            source = str(item.get("source"))
            actual[source] = actual.get(source, 0) + 1
        normalized = {str(key): int(value) for key, value in expected_sources.items()}
        if actual != normalized:
            raise ValueError(
                f"Frozen source counts differ from manifest: expected={normalized}, actual={actual}"
            )

    if require_pdf:
        pdf = manifest.get("pdf_track")
        if not isinstance(pdf, dict):
            raise ValueError("Frozen manifest has no pdf_track")
        _validate_pdf_redaction_manifest(pdf)
        mapping_path = frozen_dir / str(pdf.get("mapping") or "pdf_pages.tsv")
        _require_hash(mapping_path, pdf.get("mapping_sha256"), "PDF mapping")

    return manifest, by_id


def load_pdf_assets(
    frozen_dir: Path,
    manifest: dict[str, Any],
) -> dict[tuple[str, int], Path]:
    """Load page assets from a manifest already validated by load_snapshot()."""
    pdf = manifest.get("pdf_track")
    if not isinstance(pdf, dict):
        raise ValueError("Frozen manifest has no pdf_track")
    raw_hashes = manifest.get("raw_source_sha256")
    if not isinstance(raw_hashes, dict):
        raise ValueError("Frozen manifest lacks raw-source PDF hashes")
    mapping_path = frozen_dir / str(pdf.get("mapping") or "pdf_pages.tsv")

    mapping: dict[tuple[str, int], Path] = {}
    with mapping_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"source_file", "source_sha256", "page", "image", "image_sha256"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{mapping_path}: missing columns {sorted(missing)}")
        for line_no, row in enumerate(reader, start=2):
            source_file = row["source_file"]
            if not raw_hashes.get(source_file) or row["source_sha256"] != raw_hashes[source_file]:
                raise ValueError(
                    f"Frozen PDF mapping source hash differs from freeze for {source_file} "
                    f"at {mapping_path}:{line_no}"
                )
            image = frozen_dir / row["image"]
            if not image.exists():
                raise FileNotFoundError(f"Missing frozen PDF page asset: {image}")
            expected = row.get("image_sha256")
            if not expected or sha256_file(image) != expected:
                raise ValueError(f"Frozen PDF image hash mismatch: {image}")
            key = (source_file, int(row["page"]))
            if key in mapping:
                raise ValueError(f"Duplicate frozen PDF mapping {key} at {mapping_path}:{line_no}")
            mapping[key] = image
    return mapping
