#!/usr/bin/env python3
"""Run one or more source parsers and write their dataset files."""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sweeval.items import item_pages, write_question_pages
from sweeval.storage import write_jsonl


CHECKPOINTED_SOURCES = {"eu_mcq_se", "forarintyg_se", "umu_lakare_se", "uu_apotekare_se"}

PARSERS = {
    "eu_mcq_se": "eu_mcq",
    "forarintyg_se": "forarintyg",
    "strama_se": "strama",
    "tolkprov_se": "tolkprov",
    "umu_lakare_se": "umu_lakare",
    "uu_apotekare_se": "uu_apotekare",
}


def parse_source(name: str, raw_dir: Path, source_dir: Path) -> list[dict]:
    module = importlib.import_module(f"parsers.{PARSERS[name]}")
    if name in CHECKPOINTED_SOURCES:
        return module.parse(raw_dir, checkpoint_dir=source_dir / "_parts")
    return module.parse(raw_dir)


def validate_items(name: str, items: list[dict]) -> None:
    if not items:
        raise ValueError(f"{name}: parser returned no items")

    ids = [item.get("id") for item in items]
    if None in ids or len(ids) != len(set(ids)):
        raise ValueError(f"{name}: missing or duplicate item IDs")

    missing_answers = [item["id"] for item in items if not item.get("answer")]
    if missing_answers:
        raise ValueError(f"{name}: items without gold responses: {missing_answers[:10]}")

    pdf_items = [
        item
        for item in items
        if str(item.get("source_file", "")).lower().endswith(".pdf")
    ]
    missing_pages = [item["id"] for item in pdf_items if not item_pages(item)]
    if missing_pages:
        raise ValueError(f"{name}: PDF items without page mappings: {missing_pages[:10]}")

    invalid_pages = []
    for item in pdf_items:
        pages = item_pages(item)
        if any(page < 1 for page in pages) or len(pages) != len(set(pages)):
            invalid_pages.append(item["id"])
            continue
        if item.get("page") is not None and int(item["page"]) != pages[0]:
            invalid_pages.append(item["id"])
    if invalid_pages:
        raise ValueError(f"{name}: invalid PDF page mappings: {invalid_pages[:10]}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--source", choices=[*PARSERS, "all"], default="all")
    args = parser.parse_args()

    names = list(PARSERS) if args.source == "all" else [args.source]
    for name in names:
        source_dir = args.out_dir / name
        items = parse_source(name, args.raw_dir, source_dir)
        validate_items(name, items)
        write_jsonl(source_dir / "items.jsonl", items)
        write_question_pages(source_dir / "question_pages.tsv", items)
        print(f"[{name}] items={len(items)} mapped_pages={sum(item.get('page') is not None for item in items)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
