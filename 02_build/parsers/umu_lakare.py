"""OpenAI page parser for Umeå läkare clinical-case and MCQ140 exams."""
from __future__ import annotations

import asyncio
from pathlib import Path

from openai import AsyncOpenAI
from pydantic import BaseModel

from common import (
    answer_entry,
    infer_exam_date,
    load_checkpoint,
    norm_ws,
    page_mapping,
    relative_path,
    source_fingerprint,
    write_checkpoint,
)
from openai_settings import make_async_client, model_name, openai_concurrency, reasoning_config
from vision import extract_pdf_pages, image_part


CHECKPOINT_VERSION = "umu_lakare_v3"

EXPECTED = {
    "2025-09-23": {"kliniska_case": 28, "mcq140": 140},
    "2025-11-27": {"kliniska_case": 30, "mcq140": 140},
    "2026-02-24": {"kliniska_case": 27, "mcq140": 140},
}


class ExtractedOption(BaseModel):
    label: str
    text: str


class ExtractedQuestion(BaseModel):
    question_no: int
    context: str | None
    question: str
    options: list[ExtractedOption]
    answer: str | None
    needs_visual: bool
    requires_previous_page: bool


class PageExtraction(BaseModel):
    questions: list[ExtractedQuestion]


def infer_part(path: Path) -> str:
    name = path.name.lower()
    if "kliniska" in name or "case" in name:
        return "kliniska_case"
    if "mcq140" in name or "mcq_140" in name or "mcq-140" in name:
        return "mcq140"
    raise ValueError(f"Could not infer UMU benchmark part from {path.name}")


def prompt(page: int, date: str, part: str) -> str:
    return f"""
Extract benchmark questions finalized on TARGET PAGE {page} from this Swedish
Umeå physician knowledge exam.

Exam date: {date}
Part: {part}

PREVIOUS PAGE, when supplied, is context only. Use it when a clinical case,
figure, question stem or other relevant material begins there, but return a
question only when its answer options and green answer check are on TARGET PAGE.

Source layout:
- The PDF contains the questions and the official marking key together.
- The correct option is marked by a small GREEN check to the right of the
  correct answer.
- Grey/black radio circles are option markers, not answers.
- Options normally follow "Välj bäst svar:".
- "Totalpoäng" closes a question block and is not part of question text.

For every question:
- question_no is the visible exam question number.
- context contains only ordinary running-text clinical/background material
  and non-layout-dependent inline/list lab values needed for the question. Use
  null when unnecessary. Do not transcribe, summarize, flatten or convert a
  table, chart, graph, figure, image, diagram, ECG/EKG, radiology panel or other
  layout-based source element into context.
- question is the question phrase itself.
- options is a list of label/text entries for A-D or A-E.
- answer is ONLY the option label selected by the green check. Never infer an
  answer from medical knowledge. If the check is not unambiguous, return null.
- needs_visual=true whenever answering depends on a table, chart, graph, figure,
  map, diagram, ECG/EKG, radiology image, photograph, pathology/microscopy,
  anatomical image or any other visual/layout-based source element. This remains
  true even when all labels or numerical values in that element are readable as
  text. Set needs_visual=false only when the required information is ordinary
  running text or non-layout-dependent textual values.
- requires_previous_page=true only when the target page alone omits question
  text, needed background, a figure, or other information used to answer this
  question that appears on PREVIOUS PAGE. Otherwise set it to false.

Preserve Swedish wording and medical notation closely. Keep å/ä/ö, subscripts,
superscripts, units, percentages and signs. Remove headers, footers, page numbers,
radio buttons, green checks and Totalpoäng from text fields. Red struck-through
source text is a correction and should not be retained when replacement text is
visible.

Do not translate, solve, summarize or invent missing text.
""".strip()


async def extract_page(
    api: AsyncOpenAI,
    pdf: Path,
    page: int,
    date: str,
    part: str,
    previous_image: str | None,
    target_image: str,
) -> list[ExtractedQuestion]:
    content: list[dict] = [{"type": "input_text", "text": prompt(page, date, part)}]
    if previous_image is not None:
        content.extend(
            [
                {"type": "input_text", "text": "PREVIOUS PAGE (context only):"},
                image_part(previous_image),
            ]
        )
    content.extend(
        [
            {"type": "input_text", "text": "TARGET PAGE:"},
            image_part(target_image),
        ]
    )

    response = await api.responses.parse(
        model=model_name(),
        input=[
            {
                "role": "system",
                "content": (
                    "You are a meticulous Swedish medical-exam transcription "
                    "system. Extract source data; never solve the questions."
                ),
            },
            {"role": "user", "content": content},
        ],
        text_format=PageExtraction,
        reasoning=reasoning_config(),
        store=False,
    )
    if response.output_parsed is None:
        raise RuntimeError(f"No structured output for {pdf.name} page {page}")
    return response.output_parsed.questions


def clean_options(options: list[ExtractedOption]) -> dict[str, str]:
    out: dict[str, str] = {}
    for option in options:
        label = option.label.strip().upper().rstrip(").:")
        text = norm_ws(option.text)
        if label in {"A", "B", "C", "D", "E"} and text:
            out[label] = text
    return out


async def parse_pdf(
    pdf: Path,
    raw_root: Path,
    api: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
) -> list[dict]:
    date = infer_exam_date(pdf)
    part = infer_part(pdf)
    expected = EXPECTED.get(date, {}).get(part)
    if expected is None:
        raise ValueError(f"Unexpected UMU benchmark PDF: {date} {part}")

    async def extract_target(
        page: int,
        previous_image: str | None,
        target_image: str,
    ) -> list[ExtractedQuestion]:
        return await extract_page(
            api, pdf, page, date, part, previous_image, target_image
        )

    page_results = await extract_pdf_pages(
        pdf,
        semaphore,
        extract_target,
        description=f"UMU {date} {part}",
    )

    by_question: dict[int, dict] = {}
    for page, rows in page_results:
        for row in rows:
            qno = int(row.question_no)
            if qno in by_question:
                raise ValueError(
                    f"{pdf.name}: question {qno} emitted on both "
                    f"page {by_question[qno]['page']} and page {page}"
                )

            options = clean_options(row.options)
            if len(options) not in {4, 5}:
                raise ValueError(
                    f"{pdf.name} question {qno}: expected 4 or 5 options, got {len(options)}"
                )

            answer = row.answer.strip().upper() if row.answer else None
            if answer not in options:
                raise ValueError(
                    f"{pdf.name} question {qno}: missing or invalid green-check answer {answer!r}"
                )

            question = norm_ws(row.question)
            if not question:
                raise ValueError(f"{pdf.name} question {qno}: empty question text")

            by_question[qno] = {
                "id": f"umu_lakare_se_{date.replace('-', '')}_{part}_q{qno:03d}",
                "source": "umu_lakare_se",
                "group": f"{date}_{part}",
                "question_no": str(qno),
                "question_type": "mcq_single",
                "context": norm_ws(row.context) or None,
                "question": question,
                "options": options,
                "answer": [answer_entry(answer, answer, options[answer])],
                "needs_visual": bool(row.needs_visual),
                "source_file": relative_path(pdf, raw_root),
                **page_mapping(page, row.requires_previous_page),
            }

    if len(by_question) != expected:
        raise ValueError(f"{pdf.name}: expected {expected} questions, parsed {len(by_question)}")
    if sorted(by_question) != list(range(1, expected + 1)):
        missing = sorted(set(range(1, expected + 1)) - set(by_question))
        extra = sorted(set(by_question) - set(range(1, expected + 1)))
        raise ValueError(f"{pdf.name}: question numbering mismatch; missing={missing}, extra={extra}")

    return [by_question[qno] for qno in range(1, expected + 1)]


async def parse_async(
    raw_root: Path,
    checkpoint_dir: Path | None = None,
) -> list[dict]:
    root = raw_root / "umu_lakare_se"
    if not root.exists():
        return []

    selected: list[Path] = []
    for pdf in sorted(root.rglob("*.pdf")):
        try:
            date = infer_exam_date(pdf)
            part = infer_part(pdf)
        except ValueError:
            continue
        if date in EXPECTED and part in EXPECTED[date]:
            selected.append(pdf)

    expected_pairs = {
        (date, part)
        for date, parts in EXPECTED.items()
        for part in parts
    }
    seen_pairs = {(infer_exam_date(pdf), infer_part(pdf)) for pdf in selected}
    if seen_pairs != expected_pairs or len(selected) != len(expected_pairs):
        raise ValueError(
            f"UMU PDF set mismatch: missing={sorted(expected_pairs - seen_pairs)}, "
            f"extra={sorted(seen_pairs - expected_pairs)}"
        )

    settings = {"model": model_name(), "reasoning": reasoning_config()}
    api = make_async_client()
    semaphore = asyncio.Semaphore(openai_concurrency())
    try:
        items: list[dict] = []
        for pdf in selected:
            date = infer_exam_date(pdf)
            part = infer_part(pdf)
            expected = EXPECTED[date][part]
            checkpoint_path = (
                checkpoint_dir / f"{date}_{part}.json"
                if checkpoint_dir is not None
                else None
            )
            fingerprint = source_fingerprint(
                [pdf],
                parser_version=CHECKPOINT_VERSION,
                settings=settings,
            )

            cached = (
                load_checkpoint(checkpoint_path, fingerprint)
                if checkpoint_path is not None
                else None
            )
            if cached is not None:
                numbers = sorted(int(item["question_no"]) for item in cached)
                if len(cached) != expected or numbers != list(range(1, expected + 1)):
                    raise ValueError(
                        f"{checkpoint_path}: invalid UMU checkpoint; delete it and rerun"
                    )
                for item in cached:
                    item.pop("needs_review", None)
                    item.pop("notes", None)
                print(f"UMU {date} {part}: using validated checkpoint ({len(cached)} items)")
                items.extend(cached)
                continue

            parsed = await parse_pdf(pdf, raw_root, api, semaphore)
            if checkpoint_path is not None:
                write_checkpoint(checkpoint_path, fingerprint, parsed)
                print(f"UMU {date} {part}: saved checkpoint ({len(parsed)} items)")
            items.extend(parsed)
    finally:
        await api.close()

    if len(items) != 505:
        raise ValueError(f"UMU Läkare: expected 505 questions, parsed {len(items)}")
    return sorted(items, key=lambda item: item["id"])


def parse(
    raw_root: Path,
    checkpoint_dir: Path | None = None,
) -> list[dict]:
    return asyncio.run(parse_async(raw_root, checkpoint_dir))
