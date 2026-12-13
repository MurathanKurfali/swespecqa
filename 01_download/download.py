#!/usr/bin/env python3
"""Download the curated source files listed in sources.tsv.

Downloading is intentionally independent from parsing and experiments.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import mimetypes
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sweeval.naming import slug, source_directory


HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "sources.tsv"

REQUIRED_COLUMNS = ["source_id", "subset", "source_title", "year_or_group", "role", "url"]
PDF_ROLES = {"question", "answer_key", "answer_key_summary", "question_answer_key"}

BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

REFERERS = {
    "strama_se": "https://www.vgregion.se/halsa-och-vard/vardgivarwebben/vardriktlinjer/strama/utbildning/strama-quiz/",
    "eu_mcq_se": "https://www.uhr.se/internationella-mojligheter/arbete-och-praktik-inom-eus-institutioner/infor-EU-uttagningsprov/Ovningsmaterial/",
    "forarintyg_se": "https://batlivsutbildning.se/product/forarintyg/",
    "tolkprov_se": "https://www.kammarkollegiet.se/vara-tjanster/tolk/tolkproven/tolkprovets-upplagg-at/forbered-dig-infor-auktorisationsprovet-for-tolkar-at",
    "umu_lakare_se": "https://www.umu.se/utbildning/anmalan-och-antagning/du-som-har-utlandsk-utbildning/kunskapsprov-for-lakare/teoretiskt-delprov/",
    "uu_apotekare_se": "https://www.uu.se/utbildning/anmalan-och-antagning/utlandsk-utbildning/arbeta-som-farmaceut-i-sverige/kunskapsprov/forberedelser-till-det-teoretiska-kunskapsprovet",
}


@dataclass(frozen=True)
class Source:
    source_id: str
    subset: str
    source_title: str
    year_or_group: str
    role: str
    url: str


@dataclass
class Result:
    source_id: str
    subset: str
    year_or_group: str
    role: str
    url: str
    status: str
    path: str = ""
    http_status: str = ""
    content_type: str = ""
    bytes: int = 0
    sha256: str = ""
    attempts: int = 0
    error: str = ""


def read_manifest(path: Path) -> list[Source]:
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    rows: list[Source] = []
    seen: set[str] = set()
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        missing = [name for name in REQUIRED_COLUMNS if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"manifest missing columns: {missing}")
        for line_no, row in enumerate(reader, start=2):
            values = {name: (row.get(name) or "").strip() for name in REQUIRED_COLUMNS}
            if not values["source_id"]:
                raise ValueError(f"line {line_no}: empty source_id")
            if values["source_id"] in seen:
                raise ValueError(f"line {line_no}: duplicate source_id {values['source_id']}")
            if not values["url"].startswith(("http://", "https://")):
                raise ValueError(f"line {line_no}: invalid URL")
            seen.add(values["source_id"])
            rows.append(Source(**values))
    return rows


def headers(source: Source) -> dict[str, str]:
    out = {
        "User-Agent": BROWSER_UA,
        "Accept": "application/pdf,application/octet-stream,text/html,application/xhtml+xml,*/*;q=0.8",
        "Accept-Language": "sv-SE,sv;q=0.9,en-US;q=0.6,en;q=0.5",
        "Connection": "close",
    }
    if source.subset in REFERERS:
        out["Referer"] = REFERERS[source.subset]
    return out


def expects_pdf(source: Source) -> bool:
    if source.role in PDF_ROLES:
        return True
    suffix = Path(urllib.parse.unquote(urllib.parse.urlparse(source.url).path)).suffix.lower()
    return suffix == ".pdf"


def validate_payload(source: Source, data: bytes, content_type: str) -> None:
    if not data:
        raise RuntimeError("downloaded zero bytes")
    if expects_pdf(source) and not data.startswith(b"%PDF"):
        head = data.lstrip().lower()[:4096]
        if b"sgcaptcha" in head:
            raise RuntimeError("SiteGround CAPTCHA returned instead of PDF")
        kind = content_type or "unknown content type"
        raise RuntimeError(f"expected PDF but received {kind}")


def extension(url: str, content_type: str, data: bytes) -> str:
    content_type = content_type.lower().split(";", 1)[0].strip()
    if data.startswith(b"%PDF") or content_type == "application/pdf":
        return ".pdf"
    head = data.lstrip().lower()[:200]
    if head.startswith((b"<!doctype html", b"<html")) or content_type in {"text/html", "application/xhtml+xml"}:
        return ".html"
    suffix = Path(urllib.parse.unquote(urllib.parse.urlparse(url).path)).suffix.lower()
    if suffix in {".pdf", ".html", ".htm", ".doc", ".docx", ".txt"}:
        return ".html" if suffix == ".htm" else suffix
    return mimetypes.guess_extension(content_type) or ".bin"


def directory(source: Source, out_dir: Path) -> Path:
    return out_dir / source_directory(source.subset, source.year_or_group, source.role)


def existing_file(source: Source, out_dir: Path) -> Path | None:
    folder = directory(source, out_dir)
    if not folder.exists():
        return None
    matches = sorted(folder.glob(slug(source.source_id) + ".*"))
    if not expects_pdf(source):
        return matches[0] if matches else None
    for path in matches:
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            if stream.read(4) == b"%PDF":
                return path
    return None


def save(source: Source, out_dir: Path, data: bytes, content_type: str, http_status: str) -> Result:
    folder = directory(source, out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{slug(source.source_id)}{extension(source.url, content_type, data[:4096])}"
    with tempfile.NamedTemporaryFile(delete=False, dir=folder, prefix=path.name + ".tmp.") as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)
    for stale in folder.glob(slug(source.source_id) + ".*"):
        if stale != path and stale.is_file():
            stale.unlink()
    return Result(
        source_id=source.source_id,
        subset=source.subset,
        year_or_group=source.year_or_group,
        role=source.role,
        url=source.url,
        status="downloaded",
        path=str(path),
        http_status=http_status,
        content_type=content_type,
        bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
    )


def fetch_requests(source: Source, timeout: int) -> tuple[bytes, str, str]:
    with requests.Session() as session:
        response = session.get(source.url, headers=headers(source), timeout=timeout, allow_redirects=True)
        if response.status_code in {429, 500, 502, 503, 504}:
            raise RuntimeError(f"HTTP {response.status_code}")
        response.raise_for_status()
        return response.content, response.headers.get("Content-Type", ""), str(response.status_code)


def fetch_curl(source: Source, timeout: int, retries: int) -> tuple[bytes, str, str]:
    """Fallback for sources where curl succeeds but the requests client does not."""
    if not shutil.which("curl"):
        raise RuntimeError("curl is not installed")
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            "curl", "--location", "--fail", "--silent", "--show-error", "--http1.1", "--compressed",
            "--max-time", str(timeout), "--retry", str(max(retries - 1, 0)), "--retry-all-errors",
            "--output", str(tmp_path),
        ]
        # SiteGround can challenge browser-like headers or a product-page
        # Referer. Its native headers sometimes let curl fetch these PDFs.
        if source.subset != "forarintyg_se":
            for key, value in headers(source).items():
                cmd.extend(["--header", f"{key}: {value}"])
        cmd.append(source.url)
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=max(timeout * retries + 30, 120))
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout).strip())
        data = tmp_path.read_bytes()
        if not data:
            raise RuntimeError("curl downloaded zero bytes")
        return data, "", "curl"
    finally:
        tmp_path.unlink(missing_ok=True)


def download(source: Source, out_dir: Path, timeout: int, retries: int, refresh: bool) -> Result:
    old = existing_file(source, out_dir)
    if old is not None and not refresh:
        data = old.read_bytes()
        return Result(
            source_id=source.source_id, subset=source.subset, year_or_group=source.year_or_group,
            role=source.role, url=source.url, status="skipped_exists", path=str(old),
            bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
        )

    last_error = ""
    request_attempts = 0
    for attempt in range(1, retries + 1):
        request_attempts = attempt
        try:
            data, content_type, status = fetch_requests(source, timeout)
            validate_payload(source, data, content_type)
            result = save(source, out_dir, data, content_type, status)
            result.attempts = attempt
            return result
        except Exception as exc:
            last_error = repr(exc)
            if source.subset == "forarintyg_se" and "SiteGround CAPTCHA" in str(exc):
                # Repeating the identical browser-like request cannot clear
                # SiteGround's challenge; proceed directly to the curl fallback.
                break
            else:
                time.sleep(min(30.0, 1.2 * 2 ** (attempt - 1)) + random.uniform(0, 0.4))

    if source.subset in {"strama_se", "forarintyg_se"}:
        try:
            data, content_type, status = fetch_curl(source, timeout, retries)
            validate_payload(source, data, content_type)
            result = save(source, out_dir, data, content_type, status)
            result.attempts = request_attempts + 1
            return result
        except Exception as exc:
            last_error = f"requests: {last_error}; curl: {exc!r}"

    return Result(
        source_id=source.source_id, subset=source.subset, year_or_group=source.year_or_group,
        role=source.role, url=source.url, status="error", attempts=request_attempts, error=last_error,
    )


def write_report(rows: list[Result], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [field.name for field in fields(Result)]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--only", help="comma-separated subset names")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--delay", type=float, default=0.25)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    sources = read_manifest(args.manifest)
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        sources = [s for s in sources if s.subset in wanted]
    if args.limit is not None:
        sources = sources[: args.limit]

    if args.dry_run:
        for source in sources:
            print(f"{source.source_id}\t{directory(source, args.out_dir)}")
        return 0

    results: list[Result] = []
    for source in sources:
        result = download(source, args.out_dir, args.timeout, args.retries, args.refresh)
        results.append(result)
        print(f"[{result.status}] {source.source_id}")
        if args.delay:
            time.sleep(args.delay)

    if args.report:
        write_report(results, args.report)
    return 1 if any(row.status == "error" for row in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
