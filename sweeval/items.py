from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable


def item_pages(item: dict[str, Any]) -> list[int]:
    pages = item.get("pages")
    if pages is None:
        page = item.get("page")
        return [] if page is None else [int(page)]
    return [int(page) for page in pages]


def write_question_pages(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    mapped = [row for row in rows if item_pages(row)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["id", "source_file", "page", "pages"],
            delimiter="\t",
        )
        writer.writeheader()
        for row in sorted(mapped, key=lambda item: str(item["id"])):
            pages = item_pages(row)
            writer.writerow(
                {
                    "id": row["id"],
                    "source_file": row["source_file"],
                    "page": row.get("page", pages[0]),
                    "pages": ",".join(str(page) for page in pages),
                }
            )
