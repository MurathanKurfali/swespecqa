#!/usr/bin/env python3
"""Assemble validated per-source builds into one frozen SweSpecQA snapshot."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sweeval.items import item_pages, write_question_pages
from sweeval.naming import slug, source_directory
from sweeval.storage import read_jsonl, sha256_file, write_jsonl


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_SOURCE_MANIFEST = REPO_ROOT / "01_download" / "sources.tsv"

EXPECTED_COUNTS = {
    "eu_mcq_se": 113,
    "forarintyg_se": 57,
    "strama_se": 200,
    "tolkprov_se": 120,
    "umu_lakare_se": 505,
    "uu_apotekare_se": 505,
}
EXPECTED_TYPE_COUNTS = {
    "eu_mcq_se": {"mcq_single": 113},
    "forarintyg_se": {
        "mcq_single": 44,
        "multi_select": 4,
        "true_false": 8,
        "matching": 1,
    },
    "strama_se": {"mcq_single": 200},
    "tolkprov_se": {"mcq_single": 60, "cloze_mcq": 60},
    "umu_lakare_se": {"mcq_single": 505},
    "uu_apotekare_se": {"mcq_single": 505},
}
EXPECTED_TOTAL = sum(EXPECTED_COUNTS.values())
BENCHMARK_SOURCE_ROLES = {"question", "question_answer_key"}

REQUIRED_FIELDS = {
    "id",
    "source",
    "group",
    "question_no",
    "question_type",
    "question",
    "options",
    "answer",
    "needs_visual",
    "source_file",
    "page",
}
REMOVED_FIELDS = {"needs_review", "notes"}
CHOICE_TYPES = {"mcq_single", "cloze_mcq", "multi_select"}
QUESTION_TYPES = CHOICE_TYPES | {"true_false", "matching"}


def load_source_provenance(path: Path) -> dict[str, dict[str, str]]:
    """Map every benchmark-bearing raw PDF path to its curated manifest row."""
    if not path.exists():
        raise FileNotFoundError(f"Missing source manifest: {path}")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"source_id", "subset", "year_or_group", "role", "url"}
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"{path}: missing source-manifest columns {missing}")

        provenance: dict[str, dict[str, str]] = {}
        for line_no, raw in enumerate(reader, start=2):
            row = {key: (value or "").strip() for key, value in raw.items()}
            if row["role"] not in BENCHMARK_SOURCE_ROLES:
                continue
            base = source_directory(row["subset"], row["year_or_group"], row["role"])
            rel = (base / f"{slug(row['source_id'])}.pdf").as_posix()
            if rel in provenance:
                raise ValueError(f"{path}:{line_no}: duplicate expected raw path {rel}")
            provenance[rel] = row
    if not provenance:
        raise ValueError(f"{path}: no benchmark-bearing source rows")
    return provenance


def _validated_responses(item_id: str, answers: object) -> list[dict[str, Any]]:
    if not isinstance(answers, list) or not answers:
        raise ValueError(f"{item_id}: answer must be a non-empty list")

    normalized: list[dict[str, Any]] = []
    for index, response in enumerate(answers, start=1):
        if not isinstance(response, dict):
            raise ValueError(f"{item_id}: answer {index} must be an object")
        missing = sorted({"label", "value", "text"} - set(response))
        if missing:
            raise ValueError(f"{item_id}: answer {index} missing fields {missing}")
        label = response["label"]
        value = response["value"]
        text = response["text"]
        if not isinstance(label, str) or not label:
            raise ValueError(f"{item_id}: answer {index} label must be a non-empty string")
        if not isinstance(value, str) or not value:
            raise ValueError(f"{item_id}: answer {index} value must be a non-empty string")
        if text is not None and not isinstance(text, str):
            raise ValueError(f"{item_id}: answer {index} text must be string or null")
        normalized.append({"label": label, "value": value, "text": text})

    labels = [response["label"] for response in normalized]
    if len(labels) != len(set(labels)):
        raise ValueError(f"{item_id}: duplicate answer labels")
    return normalized


def _validate_choice_answer(
    item_id: str,
    qtype: str,
    options: dict[str, str],
    responses: list[dict[str, Any]],
    *,
    needs_visual: bool,
) -> None:
    if qtype in {"mcq_single", "cloze_mcq"} and len(responses) != 1:
        raise ValueError(f"{item_id}: {qtype} must have exactly one gold response")
    if not options and not needs_visual:
        raise ValueError(f"{item_id}: textual {qtype} item has no options")

    for response in responses:
        label = response["label"]
        if response["value"] != label:
            raise ValueError(f"{item_id}: {qtype} gold value must equal its option label")
        if not options:
            if response["text"] is not None:
                raise ValueError(f"{item_id}: visual-only unlabeled options require null gold text")
            continue
        if label not in options:
            raise ValueError(f"{item_id}: gold label {label!r} is not an option")
        if response["text"] != (options[label] or None):
            raise ValueError(f"{item_id}: gold text does not match option {label}")


def _validate_true_false_answer(
    item_id: str,
    options: dict[str, str],
    responses: list[dict[str, Any]],
) -> None:
    labels = {response["label"] for response in responses}
    if labels != set(options):
        raise ValueError(f"{item_id}: true_false gold labels must cover every statement")
    for response in responses:
        if response["value"] not in {"S", "F"}:
            raise ValueError(f"{item_id}: true_false values must be S or F")
        if response["text"] != options[response["label"]]:
            raise ValueError(f"{item_id}: true_false gold text does not match its statement")


def _validate_matching_answer(
    item: dict[str, Any],
    options: dict[str, str],
    responses: list[dict[str, Any]],
) -> None:
    item_id = str(item["id"])
    targets = item.get("matching_targets")
    if not isinstance(targets, list) or not targets or any(
        not isinstance(target, str) or not target for target in targets
    ):
        raise ValueError(f"{item_id}: matching item requires non-empty matching_targets")
    if len(targets) != len(set(targets)):
        raise ValueError(f"{item_id}: matching_targets must be unique")
    if {response["label"] for response in responses} != set(options):
        raise ValueError(f"{item_id}: matching gold labels must cover every source option")
    for response in responses:
        if response["value"] not in targets:
            raise ValueError(
                f"{item_id}: matching target {response['value']!r} is not in matching_targets"
            )
        if response["text"] != response["value"]:
            raise ValueError(f"{item_id}: matching gold text must equal its target value")


def validate_answer(item: dict[str, Any]) -> None:
    item_id = str(item["id"])
    qtype = str(item["question_type"])
    options = item["options"]

    if qtype not in QUESTION_TYPES:
        raise ValueError(f"{item_id}: unsupported question_type={qtype!r}")
    if not isinstance(options, dict):
        raise ValueError(f"{item_id}: options must be an object")
    if any(not isinstance(label, str) or not label for label in options):
        raise ValueError(f"{item_id}: option labels must be non-empty strings")
    if any(not isinstance(text, str) for text in options.values()):
        raise ValueError(f"{item_id}: option text values must be strings")
    if not item["needs_visual"] and any(not text.strip() for text in options.values()):
        raise ValueError(f"{item_id}: non-visual item has an empty option text")

    responses = _validated_responses(item_id, item["answer"])
    if qtype in CHOICE_TYPES:
        _validate_choice_answer(
            item_id,
            qtype,
            options,
            responses,
            needs_visual=bool(item["needs_visual"]),
        )
        return
    if not options:
        raise ValueError(f"{item_id}: {qtype} requires options")
    if qtype == "true_false":
        _validate_true_false_answer(item_id, options, responses)
        return
    _validate_matching_answer(item, options, responses)


def validate_item(item: dict[str, Any], *, source: str) -> None:
    missing = sorted(REQUIRED_FIELDS - set(item))
    if missing:
        raise ValueError(f"{item.get('id', '<unknown>')}: missing fields {missing}")

    legacy = sorted(REMOVED_FIELDS & set(item))
    if legacy:
        raise ValueError(f"{item['id']}: removed legacy fields still present: {legacy}")

    if item["source"] != source:
        raise ValueError(
            f"{item['id']}: source={item['source']!r}, expected {source!r}"
        )
    if not str(item["id"]).startswith(f"{source}_"):
        raise ValueError(f"{item['id']}: ID does not start with {source}_")
    if not str(item["group"]).strip():
        raise ValueError(f"{item['id']}: empty group")
    if not str(item["question_no"]).strip():
        raise ValueError(f"{item['id']}: empty question number")
    if not isinstance(item["needs_visual"], bool):
        raise ValueError(f"{item['id']}: needs_visual must be boolean")
    if not isinstance(item["question"], str):
        raise ValueError(f"{item['id']}: question must be a string")
    if not item["question"].strip() and not item["needs_visual"]:
        raise ValueError(f"{item['id']}: non-visual item has an empty question")
    if not str(item["source_file"]).lower().endswith(".pdf"):
        raise ValueError(f"{item['id']}: benchmark source is not PDF-backed")

    validate_answer(item)

    pages = item_pages(item)
    if not pages:
        raise ValueError(f"{item['id']}: missing source page mapping")
    if pages != sorted(set(pages)) or pages[0] < 1:
        raise ValueError(f"{item['id']}: invalid pages={pages}")
    if int(item["page"]) != pages[0]:
        raise ValueError(
            f"{item['id']}: page={item['page']} must equal first pages entry {pages[0]}"
        )


def validate_source_file(
    item: dict[str, Any],
    *,
    source: str,
    raw_dir: Path,
    provenance: dict[str, dict[str, str]],
    raw_hashes: dict[str, str],
) -> None:
    item_id = str(item["id"])
    source_file = str(item["source_file"])
    manifest_row = provenance.get(source_file)
    if manifest_row is None:
        raise ValueError(
            f"{item_id}: source_file is not a benchmark-bearing entry in the curated manifest: "
            f"{source_file}"
        )
    if manifest_row["subset"] != source:
        raise ValueError(
            f"{item_id}: source_file provenance belongs to {manifest_row['subset']!r}, not {source!r}"
        )

    raw_root = raw_dir.resolve()
    raw_path = (raw_dir / source_file).resolve()
    if not raw_path.is_relative_to(raw_root):
        raise ValueError(f"{item_id}: source_file escapes raw directory")
    if not raw_path.is_file():
        raise FileNotFoundError(f"{item_id}: missing raw source PDF {raw_path}")
    with raw_path.open("rb") as stream:
        if stream.read(4) != b"%PDF":
            raise ValueError(f"{item_id}: raw source is not a PDF: {raw_path}")
    if source_file not in raw_hashes:
        raw_hashes[source_file] = sha256_file(raw_path)


def load_sources(
    built_dir: Path,
    *,
    raw_dir: Path,
    provenance: dict[str, dict[str, str]],
    sources: list[str] | None = None,
    strict_counts: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, str]]:
    selected = list(EXPECTED_COUNTS) if sources is None else sources
    all_items: list[dict[str, Any]] = []
    source_hashes: dict[str, str] = {}
    raw_hashes: dict[str, str] = {}

    for source in selected:
        expected = EXPECTED_COUNTS[source]
        path = built_dir / source / "items.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing built source: {path}. Build and validate {source} first."
            )

        rows = read_jsonl(path)
        if not rows:
            raise ValueError(f"{source}: built file has no items: {path}")
        if len(rows) != expected:
            msg = f"{source}: paper reference has {expected} items, found {len(rows)} in {path}"
            if strict_counts:
                raise ValueError(msg)
            print(f"[WARNING] {msg}", file=sys.stderr)

        for item in rows:
            validate_item(item, source=source)
            validate_source_file(
                item,
                source=source,
                raw_dir=raw_dir,
                provenance=provenance,
                raw_hashes=raw_hashes,
            )

        type_counts = Counter(str(item["question_type"]) for item in rows)
        if dict(type_counts) != EXPECTED_TYPE_COUNTS[source]:
            msg = (
                f"{source}: question-type counts differ from paper reference; "
                f"expected={EXPECTED_TYPE_COUNTS[source]}, actual={dict(type_counts)}"
            )
            if strict_counts:
                raise ValueError(msg)
            print(f"[WARNING] {msg}", file=sys.stderr)

        all_items.extend(rows)
        source_hashes[source] = sha256_file(path)

    expected_total = sum(EXPECTED_COUNTS[source] for source in selected)
    if len(all_items) != expected_total:
        msg = f"SweSpecQA: paper reference has {expected_total} items, found {len(all_items)}"
        if strict_counts:
            raise ValueError(msg)
        print(f"[WARNING] {msg}", file=sys.stderr)

    ids = [str(item["id"]) for item in all_items]
    duplicates = sorted(item_id for item_id, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate benchmark IDs: {duplicates[:10]}")

    return sorted(all_items, key=lambda item: item["id"]), source_hashes, raw_hashes


def write_manifest(
    path: Path,
    *,
    items: list[dict[str, Any]],
    source_hashes: dict[str, str],
    raw_hashes: dict[str, str],
    source_manifest_path: Path,
    items_path: Path,
    pages_path: Path,
    sources: list[str] | None = None,
) -> None:
    selected = list(EXPECTED_COUNTS) if sources is None else sources
    source_counts = Counter(str(item["source"]) for item in items)
    type_counts_by_source: dict[str, dict[str, int]] = {}
    for source in selected:
        counts = Counter(
            str(item["question_type"])
            for item in items
            if str(item["source"]) == source
        )
        type_counts_by_source[source] = dict(sorted(counts.items()))
    manifest = {
        "benchmark": "SweSpecQA",
        "items": len(items),
        "sources": {source: source_counts[source] for source in selected},
        "question_types": type_counts_by_source,
        "needs_visual": sum(bool(item["needs_visual"]) for item in items),
        "multi_page_items": sum(len(item_pages(item)) > 1 for item in items),
        "source_manifest_sha256": sha256_file(source_manifest_path),
        "source_items_sha256": source_hashes,
        "raw_source_sha256": {key: raw_hashes[key] for key in sorted(raw_hashes)},
        "items_sha256": sha256_file(items_path),
        "question_pages_sha256": sha256_file(pages_path),
    }
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--built-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--sources-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    parser.add_argument("--sources", nargs="+", default=["all"])
    parser.add_argument(
        "--strict-counts",
        action="store_true",
        help="Fail instead of warning when item or question-type counts differ from the paper reference",
    )
    args = parser.parse_args()

    if args.sources == ["all"]:
        selected_sources = list(EXPECTED_COUNTS)
    else:
        if len(args.sources) != len(set(args.sources)):
            parser.error("Duplicate source names in --sources")
        unknown = sorted(set(args.sources) - set(EXPECTED_COUNTS))
        if unknown:
            parser.error(f"Unknown source(s): {unknown}")
        selected_sources = list(args.sources)

    provenance = load_source_provenance(args.sources_manifest)
    items, source_hashes, raw_hashes = load_sources(
        args.built_dir,
        raw_dir=args.raw_dir,
        provenance=provenance,
        sources=selected_sources,
        strict_counts=args.strict_counts,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    items_path = args.out_dir / "items.jsonl"
    pages_path = args.out_dir / "question_pages.tsv"
    manifest_path = args.out_dir / "manifest.json"

    write_jsonl(items_path, items)
    write_question_pages(pages_path, items)
    write_manifest(
        manifest_path,
        items=items,
        source_hashes=source_hashes,
        raw_hashes=raw_hashes,
        source_manifest_path=args.sources_manifest,
        items_path=items_path,
        pages_path=pages_path,
        sources=selected_sources,
    )

    print(
        f"[SweSpecQA] items={len(items)} "
        f"needs_visual={sum(bool(item['needs_visual']) for item in items)} "
        f"multi_page={sum(len(item_pages(item)) > 1 for item in items)} "
        f"raw_sources={len(raw_hashes)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
