from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pymupdf


@dataclass
class PdfLine:
    page: int
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    is_bold: bool


def norm_ws(text: str | None) -> str:
    if text is None:
        return ""
    text = str(text).replace("\u00a0", " ").replace("\ufeff", "").replace("\u2028", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def pdf_lines(path: Path) -> list[PdfLine]:
    rows: list[PdfLine] = []
    with pymupdf.open(path) as doc:
        for page_no, page in enumerate(doc, start=1):
            for block in page.get_text("dict").get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    text = norm_ws("".join(span.get("text", "") for span in spans))
                    if not text:
                        continue
                    x0, y0, x1, y1 = line.get("bbox", [0, 0, 0, 0])
                    is_bold = any(
                        "bold" in str(span.get("font", "")).lower() or (int(span.get("flags", 0)) & 16)
                        for span in spans
                    )
                    rows.append(PdfLine(page_no, text, x0, y0, x1, y1, is_bold))
    return sorted(rows, key=lambda row: (row.page, round(row.y0, 1), round(row.x0, 1)))


def pdf_text(path: Path) -> str:
    parts: list[str] = []
    with pymupdf.open(path) as doc:
        for page in doc:
            blocks = sorted(page.get_text("blocks"), key=lambda block: (round(block[1], 1), round(block[0], 1)))
            parts.extend(norm_ws(block[4]) for block in blocks if norm_ws(block[4]))
    return norm_ws("\n".join(parts))


def relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def infer_exam_date(path: Path) -> str:
    text = " ".join([path.name, *[parent.name for parent in path.parents[:5]]])
    match = re.search(r"(20\d{2})[-_ ]+(\d{2})[-_ ]+(\d{2})", text)
    if not match:
        match = re.search(r"\b(20\d{2})(\d{2})(\d{2})\b", text)
    if not match:
        raise ValueError(f"Could not infer exam date from {path}")
    return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"


def answer_entry(label: str | None, value: str, text: str | None) -> dict[str, Any]:
    """One consistent gold-response representation used by every parser."""
    return {"label": label, "value": value, "text": text}


def page_mapping(target_page: int, requires_previous_page: bool) -> dict[str, Any]:
    """Map all pages needed for a question; page is the first mapped page."""
    if target_page < 1 or (requires_previous_page and target_page == 1):
        raise ValueError(f"Invalid previous-page dependency for page {target_page}")
    if requires_previous_page:
        return {"page": target_page - 1, "pages": [target_page - 1, target_page]}
    return {"page": target_page}


def source_fingerprint(
    paths: Iterable[Path],
    *,
    parser_version: str,
    settings: dict[str, Any] | None = None,
) -> str:
    """Fingerprint source bytes plus parser/model settings for resumable checkpoints."""
    digest = hashlib.sha256()
    digest.update(parser_version.encode("utf-8"))
    if settings:
        digest.update(
            json.dumps(settings, ensure_ascii=False, sort_keys=True).encode("utf-8")
        )
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(path: Path, fingerprint: str) -> Any | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("fingerprint") != fingerprint:
        return None
    return payload.get("data")


def write_checkpoint(path: Path, fingerprint: str, data: Any) -> None:
    """Atomically write a fingerprinted parser checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"fingerprint": fingerprint, "data": data}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
