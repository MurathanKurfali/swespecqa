#!/usr/bin/env python3
"""Render canonical PDF-track page images for a frozen SweSpecQA snapshot.

This is the only post-freeze step that reads data/raw. Experiments consume the
rendered assets under data/frozen and never reopen source PDFs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sweeval.frozen import (
    ANSWER_MARK_COUNT_CHECK, RENDERED_REDACTION_CHECK, load_snapshot,
)
from sweeval.items import item_pages
from sweeval.storage import sha256_file


GREEN_TICK_SOURCES = {"umu_lakare_se", "uu_apotekare_se"}


def visible_text(text: str) -> str:
    """Ignore extraction-only format characters when checking redaction safety."""
    return "".join(char for char in text if unicodedata.category(char) != "Cf")


def is_green(color: object, tolerance: float = 0.15) -> bool:
    if not isinstance(color, (list, tuple)) or len(color) != 3:
        return False
    r, g, b = color
    return g > 0.25 and g > r + tolerance and g > b + tolerance


def merge_overlapping_rects(rects: list[pymupdf.Rect]) -> list[pymupdf.Rect]:
    """Merge drawing fragments that belong to the same small check mark."""
    merged: list[pymupdf.Rect] = []
    for candidate in sorted(rects, key=lambda rect: (rect.y0, rect.x0)):
        current = pymupdf.Rect(candidate)
        changed = True
        while changed:
            changed = False
            remaining: list[pymupdf.Rect] = []
            for existing in merged:
                if current.intersects(existing):
                    current |= existing
                    changed = True
                else:
                    remaining.append(existing)
            merged = remaining
        merged.append(current)
    return sorted(merged, key=lambda rect: (rect.y0, rect.x0))


def green_tick_rects(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Find the small right-side green answer ticks used by UMU/UU PDFs."""
    min_x = page.rect.width * 0.45
    rects: list[pymupdf.Rect] = []
    for drawing in page.get_drawings():
        if not (is_green(drawing.get("fill")) or is_green(drawing.get("color"))):
            continue
        rect = pymupdf.Rect(drawing["rect"])
        area = rect.width * rect.height
        if rect.x0 < min_x:
            continue
        if not (2.0 <= rect.width <= 25.0 and 2.0 <= rect.height <= 25.0):
            continue
        if area > 400.0:
            continue
        padded = pymupdf.Rect(
            rect.x0 - 1.5,
            rect.y0 - 1.5,
            rect.x1 + 1.5,
            rect.y1 + 1.5,
        )
        padded &= page.rect
        rects.append(padded)
    return merge_overlapping_rects(rects)


def redact_green_ticks(page: pymupdf.Page) -> list[pymupdf.Rect]:
    rects = green_tick_rects(page)
    for rect in rects:
        page.add_redact_annot(rect, fill=(1, 1, 1))
    if rects:
        page.apply_redactions(
            images=pymupdf.PDF_REDACT_IMAGE_NONE,
            graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
            text=pymupdf.PDF_REDACT_TEXT_NONE,
        )
    return rects


def rendered_green_pixels(
    pix: pymupdf.Pixmap,
    rects: list[pymupdf.Rect],
    *,
    scale: float,
) -> int:
    """Count green-dominant pixels in regions that contained answer ticks.

    The expected-mark count catches missed/non-vector ticks before rendering.
    This second check operates on the exact raster sent to models, so a rendering
    or redaction failure cannot silently leave a visible green answer mark behind.
    """
    if not rects or pix.n < 3:
        return 0

    samples = memoryview(pix.samples)
    channels = pix.n
    matrix = pymupdf.Matrix(scale, scale)
    count = 0
    for rect in rects:
        image_rect = rect * matrix
        x0 = max(0, math.floor(image_rect.x0))
        y0 = max(0, math.floor(image_rect.y0))
        x1 = min(pix.width, math.ceil(image_rect.x1))
        y1 = min(pix.height, math.ceil(image_rect.y1))
        for y in range(y0, y1):
            row = y * pix.stride
            for x in range(x0, x1):
                offset = row + x * channels
                r = samples[offset]
                g = samples[offset + 1]
                b = samples[offset + 2]
                if g >= 60 and g >= r + 20 and g >= b + 20:
                    count += 1
    return count


def asset_name(source: str, source_sha256: str, page: int) -> str:
    key = source_sha256[:16]
    return f"pdf_pages/{source}/{key}_p{page:03d}.png"


def render_source(
    *,
    raw_dir: Path,
    frozen_dir: Path,
    source: str,
    source_file: str,
    pages: list[int],
    expected_source_sha256: str,
    expected_green_ticks: dict[int, int],
    scale: float,
) -> list[dict[str, Any]]:
    pdf = raw_dir / source_file
    if not pdf.exists():
        raise FileNotFoundError(f"Missing source PDF: {pdf}")

    source_sha256 = sha256_file(pdf)
    if source_sha256 != expected_source_sha256:
        raise ValueError(
            f"{source_file}: raw PDF changed after freeze; "
            f"expected {expected_source_sha256}, found {source_sha256}"
        )
    rows: list[dict[str, Any]] = []
    with pymupdf.open(pdf) as doc:
        for page_no in pages:
            if not 1 <= page_no <= doc.page_count:
                raise ValueError(
                    f"{source_file}: page {page_no} outside PDF range 1-{doc.page_count}"
                )

            page = doc[page_no - 1]
            before_text = page.get_text("text")
            redaction_rects: list[pymupdf.Rect] = []
            expected_marks = expected_green_ticks.get(page_no, 0)
            if source in GREEN_TICK_SOURCES:
                redaction_rects = redact_green_ticks(page)
                if len(redaction_rects) != expected_marks:
                    raise RuntimeError(
                        f"{source_file} page {page_no}: expected {expected_marks} green "
                        f"answer mark(s) from frozen primary-page mappings, found "
                        f"{len(redaction_rects)}; refusing to render a potentially leaky page"
                    )
                if visible_text(page.get_text("text")) != visible_text(before_text):
                    raise RuntimeError(
                        f"{source_file} page {page_no}: green-tick redaction changed text"
                    )
                if green_tick_rects(page):
                    raise RuntimeError(
                        f"{source_file} page {page_no}: green vector remains after redaction"
                    )

            rel = asset_name(source, source_sha256, page_no)
            out = frozen_dir / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale),
                alpha=False,
            )
            residual_green = (
                rendered_green_pixels(pix, redaction_rects, scale=scale)
                if source in GREEN_TICK_SOURCES
                else 0
            )
            if residual_green:
                raise RuntimeError(
                    f"{source_file} page {page_no}: rendered image still contains "
                    f"{residual_green} green answer-mark pixel(s) in redacted regions"
                )
            pix.save(out)

            rows.append(
                {
                    "source": source,
                    "source_file": source_file,
                    "source_sha256": source_sha256,
                    "page": page_no,
                    "image": rel,
                    "image_sha256": sha256_file(out),
                    "expected_answer_marks": expected_marks,
                    "redactions": len(redaction_rects),
                    "residual_green_pixels": residual_green,
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--frozen-dir", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=2.2)
    args = parser.parse_args()
    if args.scale <= 0:
        parser.error("--scale must be positive")

    manifest_path = args.frozen_dir / "manifest.json"
    manifest, by_id = load_snapshot(args.frozen_dir)
    raw_hashes = manifest.get("raw_source_sha256")
    if not isinstance(raw_hashes, dict):
        raise ValueError("Frozen manifest lacks raw-source PDF hashes; rerun freeze")
    needed: dict[tuple[str, str], set[int]] = defaultdict(set)
    primary_marks: dict[tuple[str, str], dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for item in by_id.values():
        source = str(item["source"])
        source_file = str(item["source_file"])
        for page in item_pages(item):
            needed[(source, source_file)].add(page)
        if source in GREEN_TICK_SOURCES:
            primary_marks[(source, source_file)][int(item["page"])] += 1

    asset_rows: list[dict[str, Any]] = []
    for (source, source_file), pages in sorted(needed.items()):
        expected_hash = raw_hashes.get(source_file)
        if not isinstance(expected_hash, str) or not expected_hash:
            raise ValueError(f"Frozen manifest lacks raw PDF hash for {source_file}")
        rendered = render_source(
            raw_dir=args.raw_dir,
            frozen_dir=args.frozen_dir,
            source=source,
            source_file=source_file,
            pages=sorted(pages),
            expected_source_sha256=expected_hash,
            expected_green_ticks=dict(primary_marks.get((source, source_file), {})),
            scale=args.scale,
        )
        asset_rows.extend(rendered)
        print(
            f"[{source}] {Path(source_file).name}: "
            f"pages={len(rendered)} redactions={sum(row['redactions'] for row in rendered)}"
        )

    mapping_path = args.frozen_dir / "pdf_pages.tsv"
    with mapping_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "source",
                "source_file",
                "source_sha256",
                "page",
                "image",
                "image_sha256",
                "expected_answer_marks",
                "redactions",
                "residual_green_pixels",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(
            sorted(asset_rows, key=lambda row: (row["source_file"], int(row["page"])))
        )

    manifest["pdf_track"] = {
        "pages": len(asset_rows),
        "scale": args.scale,
        "format": "PNG",
        "page_scope": "full_page",
        "answer_mark_redaction": "green_vector_graphics",
        "answer_mark_count_check": ANSWER_MARK_COUNT_CHECK,
        "rendered_redaction_check": RENDERED_REDACTION_CHECK,
        "mapping": "pdf_pages.tsv",
        "mapping_sha256": sha256_file(mapping_path),
        "expected_answer_marks": sum(int(row["expected_answer_marks"]) for row in asset_rows),
        "green_tick_redactions": sum(int(row["redactions"]) for row in asset_rows),
        "residual_green_pixels": sum(
            int(row["residual_green_pixels"]) for row in asset_rows
        ),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"[pdf-track] unique_pages={len(asset_rows)} "
        f"green_tick_redactions={sum(int(row['redactions']) for row in asset_rows)} "
        f"residual_green_pixels={sum(int(row['residual_green_pixels']) for row in asset_rows)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
