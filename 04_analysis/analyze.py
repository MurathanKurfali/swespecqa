#!/usr/bin/env python3
"""Re-score saved predictions and summarize them against frozen item IDs."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from results import analyze
from sweeval.storage import write_jsonl


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.unlink(missing_ok=True)
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--frozen-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    scores, summaries = analyze(args.results_root, args.frozen_dir)
    if not scores:
        raise ValueError(f"No experiment runs found under {args.results_root}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "item_scores.jsonl", scores)
    (args.out_dir / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(args.out_dir / "summary.csv", summaries)
    print(f"[analysis] scored={len(scores)} rows={len(summaries)} -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
