"""Parser for the UHR/EU multiple-choice PDFs.

Question transcription uses OpenAI Structured Outputs. Official answers are read
deterministically from the facit PDFs: combined answer tables, explicit
"Svar: X" lines, or green-marked option labels, depending on the source layout.
"""
from __future__ import annotations

import asyncio
import base64
import re
from pathlib import Path
from typing import Any

import pymupdf
from openai import AsyncOpenAI
from pydantic import BaseModel
from tqdm import tqdm

from common import (
    answer_entry,
    load_checkpoint,
    norm_ws,
    relative_path,
    source_fingerprint,
    write_checkpoint,
)
from openai_settings import make_async_client, model_name, openai_concurrency, reasoning_config

CHECKPOINT_VERSION = "eu_mcq_v4"

# Verified against all four source PDFs: every logical and numerical item
# depends on visual/layout-based source material. Reading items keep the model tag.
VISUAL_TASKS = {"logical", "numerical"}

MULTI_PAGE_QUESTIONS = {
    ("2016", "logical", "4"): [1, 2],
    ("2016", "logical", "5"): [1, 2],
    ("2016", "logical", "6"): [1, 2],
    ("2017", "numerical", "7"): [2, 3],
    ("2017", "reading", "7"): [2, 3],
    ("2017", "reading", "10"): [3, 4],
}

EXPECTED_COUNTS = {
    ("2016", "reading"): 5,
    ("2016", "numerical"): 6,
    ("2016", "logical"): 6,
    ("2017", "reading"): 13,
    ("2017", "numerical"): 15,
    ("2017", "logical"): 8,
    ("2021", "reading"): 6,
    ("2021", "numerical"): 10,
    ("2021", "logical"): 12,
    ("2024", "reading"): 10,
    ("2024", "numerical"): 10,
    ("2024", "logical"): 12,
}


class ExtractedOption(BaseModel):
    label: str
    text: str


class ExtractedQuestion(BaseModel):
    question_no: str
    page: int
    context: str | None
    question: str
    options: list[ExtractedOption]
    needs_visual: bool


class QuestionExtraction(BaseModel):
    questions: list[ExtractedQuestion]



def pdf_part(path: Path) -> dict[str, str]:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {
        "type": "input_file",
        "filename": path.name,
        "file_data": f"data:application/pdf;base64,{data}",
    }


def task_kind(path: Path) -> str:
    name = path.stem.lower()
    if "lasforstaelse" in name or "läsförståelse" in name:
        return "reading"
    if "siffer" in name or "matematisk" in name or "numer" in name:
        return "numerical"
    if "logisk" in name or "logiskt" in name or "abstract" in name:
        return "logical"
    raise ValueError(f"Could not determine UHR task type from {path.name}")


def matching_answer_files(question_pdf: Path, answer_files: list[Path]) -> list[Path]:
    if len(answer_files) == 1:
        return answer_files

    task = task_kind(question_pdf)
    matches: list[Path] = []

    for path in answer_files:
        name = path.stem.lower()
        if task == "reading" and ("lasforstaelse" in name or "läsförståelse" in name):
            matches.append(path)
        elif task == "numerical" and ("siffer" in name or "matematisk" in name or "numer" in name):
            matches.append(path)
        elif task == "logical" and ("logisk" in name or "logiskt" in name or "abstract" in name):
            matches.append(path)

    return matches


def question_prompt(filename: str, expected: int) -> str:
    return f"""
Extract every Swedish multiple-choice question from {filename}.

This sub-exam contains exactly {expected} benchmark questions, numbered 1
through {expected}. In the older exercise PDFs, "Övning N" is question N.

Do not solve the questions and do not infer answers.

For every question return:
- question_no: the visible question number
- page: the 1-indexed PDF page on which that question starts
- context: only ordinary running-text background/passage needed to answer the
  question; otherwise null. Never transcribe, summarize, flatten, or convert a
  table, chart, graph, figure, map, diagram, symbol sequence, geometric pattern,
  or other layout-based source element into context.
- question: the question stem without answer options
- options: a list of objects with label and text for each visible textual option
- needs_visual: true whenever the question depends on a table, chart, graph,
  figure, map, diagram, symbol sequence, geometric pattern, or other visual or
  layout-based source element. This is true even when its values or labels are
  perfectly readable as text.

Rules:
1. Return exactly questions 1 through {expected}, each once.
2. A number inside prose, a table/chart, a date, a percentage, or a hyphenated
   expression such as "EU-15" is not a question number.
3. Preserve Swedish wording and numbers; do not paraphrase.
4. If answering requires reading, comparing, locating, or calculating from a
   table/chart/graph/figure/map/diagram or other layout-based element, set
   needs_visual=true.
5. Never set needs_visual=false merely because the visual element could be
   converted into text.
6. Do not put table/chart/graph/figure/map/diagram contents into context. Keep
   context only for ordinary prose passages or textual background outside those
   visual elements.
7. For any visual question, still transcribe the question stem and any ordinary
   textual option labels/text that are visible. Do not invent descriptions of
   visual answer options.
8. Preserve option labels exactly as A, B, C, D, E, F when present; each option
   entry has label and text.
9. Remove headers, footers, page numbers, dates, and unrelated instructions.
10. page must refer to the actual PDF page containing the start of the question.
""".strip()


async def extract_questions(
    api: AsyncOpenAI,
    question_pdf: Path,
    expected: int,
) -> list[ExtractedQuestion]:
    response = await api.responses.parse(
        model=model_name(),
        input=[
            {
                "role": "system",
                "content": "You are a meticulous dataset transcription system. Extract source content; never solve questions.",
            },
            {
                "role": "user",
                "content": [
                    pdf_part(question_pdf),
                    {"type": "input_text", "text": question_prompt(question_pdf.name, expected)},
                ],
            },
        ],
        text_format=QuestionExtraction,
        reasoning=reasoning_config(),
        store=False,
    )
    if response.output_parsed is None:
        raise RuntimeError(f"No structured question output for {question_pdf.name}")
    return response.output_parsed.questions



SECTION_HEADERS = {
    "reading": {"verbal", "läsförståelse"},
    "numerical": {"numerical", "siffertolkning"},
    "logical": {"abstract", "abstrakt problemlösning"},
}
ALL_SECTION_HEADERS = set().union(*SECTION_HEADERS.values()) | {"sjt"}


def green_option_labels(pdf: Path) -> list[str]:
    """Read green A-F option labels in source order."""
    labels: list[str] = []
    with pymupdf.open(pdf) as doc:
        for page in doc:
            for block in page.get_text("dict").get("blocks", []):
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = str(span.get("text", "")).strip().upper().rstrip(").")
                        if not re.fullmatch(r"[A-F]", text):
                            continue
                        red, green, blue = pymupdf.sRGB_to_rgb(int(span.get("color", 0)))
                        if green >= 140 and green > red + 60 and green > blue + 40:
                            labels.append(text)
    return labels


def explicit_svar_labels(pdf: Path) -> list[str]:
    labels: list[str] = []
    with pymupdf.open(pdf) as doc:
        for page in doc:
            labels.extend(
                match.group(1).upper()
                for match in re.finditer(
                    r"\bSvar\s*:\s*([A-F])\b",
                    page.get_text("text"),
                    flags=re.IGNORECASE,
                )
            )
    return labels


def section_name(line: str) -> str | None:
    text = norm_ws(line).lower()
    text = re.sub(r"^\d+\.\s*", "", text)
    return text if text in ALL_SECTION_HEADERS else None


def combined_section_answers(pdf: Path, task: str) -> dict[str, str]:
    target_headers = SECTION_HEADERS[task]
    active = False
    answers: dict[str, str] = {}

    with pymupdf.open(pdf) as doc:
        lines = [
            line.strip()
            for page in doc
            for line in page.get_text("text").splitlines()
            if line.strip()
        ]

    for line in lines:
        header = section_name(line)
        if header is not None:
            if active and header not in target_headers:
                break
            active = header in target_headers
            continue
        if not active:
            continue

        match = re.fullmatch(r"(\d+)\s*[.\-–—]\s*([A-F])", line, flags=re.IGNORECASE)
        if not match:
            continue
        qno = str(int(match.group(1)))
        label = match.group(2).upper()
        if qno in answers and answers[qno] != label:
            raise ValueError(f"{pdf.name}: conflicting combined-facit answer for question {qno}")
        answers[qno] = label

    return answers


def parse_answer_file(pdf: Path, task: str, expected: int) -> dict[str, str] | None:
    expected_numbers = {str(i) for i in range(1, expected + 1)}

    combined = combined_section_answers(pdf, task)
    if set(combined) == expected_numbers:
        return combined

    explicit = explicit_svar_labels(pdf)
    if len(explicit) == expected:
        return {str(i): label for i, label in enumerate(explicit, start=1)}

    green = green_option_labels(pdf)
    if len(green) == expected:
        return {str(i): label for i, label in enumerate(green, start=1)}

    return None


def parse_official_answers(
    answer_files: list[Path],
    *,
    task: str,
    expected: int,
) -> dict[str, str]:
    matches: list[tuple[Path, dict[str, str]]] = []
    for pdf in answer_files:
        answers = parse_answer_file(pdf, task, expected)
        if answers is not None:
            matches.append((pdf, answers))

    if not matches:
        names = ", ".join(path.name for path in answer_files)
        raise ValueError(
            f"Could not deterministically parse {expected} {task} answers from: {names}"
        )

    first_pdf, first_answers = matches[0]
    for pdf, answers in matches[1:]:
        if answers != first_answers:
            raise ValueError(
                f"Conflicting deterministic answer keys: {first_pdf.name} vs {pdf.name}"
            )
    return first_answers

def normalize_question_no(value: str) -> str:
    match = re.search(r"\d+", str(value))
    if not match:
        raise ValueError(f"Question number is not numeric: {value!r}")
    return str(int(match.group(0)))


def clean_options(options: list[ExtractedOption]) -> dict[str, str]:
    clean: dict[str, str] = {}
    for option in options:
        label = option.label.strip().upper().rstrip(").:")
        text = norm_ws(option.text)
        if re.fullmatch(r"[A-F]", label) and text:
            clean[label] = text
    return clean


def validate_questions(
    questions: list[ExtractedQuestion],
    *,
    year: str,
    task: str,
    pdf: Path,
) -> list[dict[str, Any]]:
    expected = EXPECTED_COUNTS[(year, task)]
    expected_numbers = {str(i) for i in range(1, expected + 1)}

    with pymupdf.open(pdf) as doc:
        page_count = doc.page_count

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    ignored: list[str] = []

    for question in questions:
        qno = normalize_question_no(question.question_no)
        if qno not in expected_numbers:
            ignored.append(qno)
            continue
        if qno in seen:
            raise ValueError(f"{pdf.name}: duplicate question {qno}")
        seen.add(qno)

        if not 1 <= question.page <= page_count:
            raise ValueError(
                f"{pdf.name}: question {qno} has invalid page {question.page}; PDF has {page_count} pages"
            )

        options = clean_options(question.options)
        if not question.needs_visual and len(options) < 2:
            raise ValueError(
                f"{pdf.name}: non-visual question {qno} has fewer than two textual options"
            )

        pages = MULTI_PAGE_QUESTIONS.get((year, task, qno), [question.page])
        if any(not 1 <= page <= page_count for page in pages):
            raise ValueError(
                f"{pdf.name}: question {qno} has invalid pages {pages}; "
                f"PDF has {page_count} pages"
            )
        if len(pages) > 1 and question.page not in pages:
            raise ValueError(
                f"{pdf.name}: question {qno} was assigned page {question.page}, "
                f"outside verified pages {pages}"
            )

        rows.append(
            {
                "question_no": qno,
                "page": pages[0],
                "pages": pages,
                "context": norm_ws(question.context) or None,
                "question": norm_ws(question.question),
                "options": options,
                "needs_visual": True if task in VISUAL_TASKS else bool(question.needs_visual),
            }
        )

    if seen != expected_numbers:
        missing = sorted(expected_numbers - seen, key=int)
        raise ValueError(
            f"{pdf.name}: expected questions 1-{expected}; "
            f"missing={missing}, ignored_out_of_range={ignored}"
        )

    if ignored:
        print(
            f"{pdf.name}: ignored out-of-range pseudo-question numbers "
            f"{sorted(set(ignored), key=int)}"
        )

    return sorted(rows, key=lambda row: int(row["question_no"]))


def validate_answers(
    rows: list[dict[str, Any]],
    answers: dict[str, str],
    *,
    pdf: Path,
) -> None:
    expected_numbers = {row["question_no"] for row in rows}
    if set(answers) != expected_numbers:
        missing = sorted(expected_numbers - set(answers), key=int)
        extra = sorted(set(answers) - expected_numbers, key=int)
        raise ValueError(
            f"{pdf.name}: answer-key mismatch; missing={missing}, extra={extra}"
        )

    for row in rows:
        answer = answers[row["question_no"]]
        if not row["needs_visual"] and answer not in row["options"]:
            raise ValueError(
                f"{pdf.name}: answer {answer} is absent from options for question {row['question_no']}"
            )


async def parse_async(
    raw_root: Path,
    checkpoint_dir: Path | None = None,
) -> list[dict[str, Any]]:
    root = raw_root / "eu_mcq_se"
    if not root.exists():
        return []

    jobs: list[tuple[str, Path, list[Path]]] = []
    for year_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        year = year_dir.name
        question_dir = year_dir / "question"
        answer_dir = year_dir / "answer_key"
        question_files = sorted(question_dir.glob("*.pdf")) if question_dir.exists() else []
        answer_files = sorted(answer_dir.glob("*.pdf")) if answer_dir.exists() else []

        for question_pdf in question_files:
            key_files = matching_answer_files(question_pdf, answer_files)
            if not key_files:
                raise FileNotFoundError(f"No matching answer key found for {question_pdf}")
            jobs.append((year, question_pdf, key_files))

    api = make_async_client()
    semaphore = asyncio.Semaphore(openai_concurrency())

    settings = {"model": model_name(), "reasoning": reasoning_config()}

    async def run_pdf(
        year: str,
        question_pdf: Path,
        key_files: list[Path],
        progress: tqdm,
    ) -> list[dict[str, Any]]:
        task = task_kind(question_pdf)
        expected = EXPECTED_COUNTS[(year, task)]
        checkpoint_path = (
            checkpoint_dir / f"{year}_{task}.json"
            if checkpoint_dir is not None
            else None
        )
        fingerprint = source_fingerprint(
            [question_pdf, *key_files],
            parser_version=CHECKPOINT_VERSION,
            settings=settings,
        )
        cached = (
            load_checkpoint(checkpoint_path, fingerprint)
            if checkpoint_path is not None
            else None
        )
        if cached is not None:
            expected_numbers = {str(i) for i in range(1, expected + 1)}
            cached_numbers = {str(item.get("question_no")) for item in cached}
            if len(cached) == expected and cached_numbers == expected_numbers:
                for item in cached:
                    item.pop("needs_review", None)
                    item.pop("notes", None)
                    if task in VISUAL_TASKS:
                        item["needs_visual"] = True
                    qno = str(item["question_no"])
                    pages = MULTI_PAGE_QUESTIONS.get(
                        (year, task, qno),
                        [int(item["page"])],
                    )
                    item["page"] = pages[0]
                    item["pages"] = pages
                progress.update(1)
                return cached
            cached = None

        answers = parse_official_answers(
            key_files,
            task=task,
            expected=expected,
        )
        async with semaphore:
            extracted = await extract_questions(api, question_pdf, expected)
        rows = validate_questions(extracted, year=year, task=task, pdf=question_pdf)
        validate_answers(rows, answers, pdf=question_pdf)

        items: list[dict[str, Any]] = []
        for row in rows:
            label = answers[row["question_no"]]
            items.append(
                {
                    "id": f"eu_mcq_se_{year}_{task}_q{int(row['question_no']):03d}",
                    "source": "eu_mcq_se",
                    "group": f"{year}_{task}",
                    "question_no": row["question_no"],
                    "question_type": "mcq_single",
                    "context": row["context"],
                    "question": row["question"],
                    "options": row["options"],
                    "answer": [answer_entry(label, label, row["options"].get(label))],
                    "needs_visual": row["needs_visual"],
                    "source_file": relative_path(question_pdf, raw_root),
                    "page": row["page"],
                    "pages": row["pages"],
                }
            )

        if checkpoint_path is not None:
            write_checkpoint(checkpoint_path, fingerprint, items)
        progress.update(1)
        return items

    try:
        with tqdm(total=len(jobs), desc="EU", unit="pdf") as progress:
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(run_pdf(year, question_pdf, key_files, progress))
                    for year, question_pdf, key_files in jobs
                ]
            groups = [task.result() for task in tasks]
    finally:
        await api.close()

    items = [item for group_items in groups for item in group_items]
    return sorted(items, key=lambda item: item["id"])


def parse(
    raw_root: Path,
    checkpoint_dir: Path | None = None,
) -> list[dict[str, Any]]:
    return asyncio.run(parse_async(raw_root, checkpoint_dir))
