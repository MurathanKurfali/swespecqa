"""OpenAI page parser for Uppsala pharmacist knowledge exams."""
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


CHECKPOINT_VERSION = "uu_apotekare_v4"

OPTION_LABELS = frozenset({"A", "B", "C", "D", "E"})

EXPECTED = {
    "2024-09-26": {"del_a": 61, "del_b": 40},
    "2025-01-23": {"del_a": 61, "del_b": 40},
    "2025-05-20": {"del_a": 61, "del_b": 40},
    "2025-09-25": {"del_a": 61, "del_b": 40},
    "2026-01-22": {"del_a": 61, "del_b": 40},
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
    if "del_a" in name or "del-a" in name or "del a" in name:
        return "del_a"
    if "del_b" in name or "del-b" in name or "del b" in name:
        return "del_b"
    raise ValueError(f"Could not infer Del A/B from {path.name}")


def prompt(page: int, date: str, part: str) -> str:
    return f"""
Extract benchmark questions finalized on TARGET PAGE {page} from this Swedish
Uppsala pharmacist knowledge exam.

Exam date: {date}
Part: {part}

PREVIOUS PAGE, when supplied, is context only. Use it when a question, table,
figure, image, or background text starts there. Return a question only when its
answer options and official green answer check are on TARGET PAGE.

Source layout:
- The PDF contains both questions and the official marking key.
- The correct option is indicated by a GREEN check next to that option.
- Empty/grey option markers are not answers.
- A red-struck question must still be returned when its answer options and green
  answer check are on TARGET PAGE.
- "Välj ett alternativ" introduces the options.
- "Totalpoäng" ends a question block and is not part of the question text.

For every returned question:
- question_no: the visible exam question number.
- context: only ordinary running-text background/case material, formulas and
  non-layout-dependent inline/list lab values needed for the question; null when
  unnecessary. Do not transcribe, summarize, flatten or convert tables, charts,
  graphs, figures, chemical structures, diagrams, images or other layout-based
  source elements into context.
- question: the actual question phrase.
- options: one label/text entry for every answer choice, labelled A, B, C, D,
  or E in displayed order. Put only ordinary textual answer content in text.
  If a choice's substantive content is purely visual/layout-based (for example
  a chemical structure, diagram, graph or image) and it has no ordinary text
  beyond its option label, return text="" for that choice. Never invent a
  textual description of a visual option, and never omit the choice merely
  because its text is empty.
- answer: only the option label selected by the green check. Never solve the
  question yourself. Return null if the check is genuinely ambiguous. The
  answer label is still required when the selected option is visual-only.
- needs_visual: true whenever answering depends on a table, chart, graph, figure,
  map, chemical structure, diagram, photograph, plot, ECG/EKG or any other
  visual/layout-based source element, including graphical answer choices. This
  remains true even when all labels or numerical values in that element are
  readable as text. Set needs_visual=false only when the required information
  and all answer choices are ordinary running text or non-layout-dependent
  textual values.
- requires_previous_page: true only when the target page alone omits question
  text, needed background, a table, figure, or other information used to answer
  this question that appears on PREVIOUS PAGE. Otherwise false.

Transcribe source text exactly as visibly written. Do not correct spelling,
grammar, abbreviations, medical terminology, or apparent typos. Preserve
negations, prefixes, suffixes, hyphens, symbols, units, decimal separators,
formulas, å/ä/ö, superscripts, subscripts, Greek letters and scientific notation.

Do not infer unclear text from medical or grammatical context. Preserve the best
visible transcription. Remove headers, footers, page numbers, option markers,
green checks, red strike-through graphics and Totalpoäng from text fields.

Do not translate, solve, summarize, normalize, autocorrect or reconstruct text
from expected medical meaning.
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
                    "You are a meticulous Swedish exam transcription system. "
                    "Extract source data and official markings; never solve questions."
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
    """Normalize option labels while preserving visual-only choices.

    An empty text value is meaningful here: it represents a labelled answer
    choice whose substantive content is graphical and therefore must not be
    flattened into text.
    """
    out: dict[str, str] = {}
    for option in options:
        label = option.label.strip().upper().rstrip(").:")
        if label not in OPTION_LABELS:
            continue
        out[label] = norm_ws(option.text)
    return out


def validate_choices(
    *,
    pdf_name: str,
    qno: int,
    options: dict[str, str],
    answer: str | None,
    needs_visual: bool,
) -> None:
    if len(options) not in {4, 5}:
        raise ValueError(
            f"{pdf_name} question {qno}: expected 4 or 5 options, got {len(options)}"
        )

    empty_text = sorted(label for label, text in options.items() if not text)
    if empty_text and not needs_visual:
        raise ValueError(
            f"{pdf_name} question {qno}: non-visual question has options without "
            f"text: {empty_text}"
        )

    if answer not in options:
        raise ValueError(
            f"{pdf_name} question {qno}: missing or invalid green-check answer "
            f"{answer!r}"
        )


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
        raise ValueError(f"Unexpected UU Apotekare PDF: {date} {part}")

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
        description=f"UU {date} {part}",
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
            answer = row.answer.strip().upper() if row.answer else None
            validate_choices(
                pdf_name=pdf.name,
                qno=qno,
                options=options,
                answer=answer,
                needs_visual=bool(row.needs_visual),
            )

            question = norm_ws(row.question)
            if not question:
                raise ValueError(f"{pdf.name} question {qno}: empty question text")

            by_question[qno] = {
                "id": f"uu_apotekare_se_{date.replace('-', '')}_{part}_q{qno:03d}",
                "source": "uu_apotekare_se",
                "group": f"{date}_{part}",
                "question_no": str(qno),
                "question_type": "mcq_single",
                "context": norm_ws(row.context) or None,
                "question": question,
                "options": options,
                "answer": [answer_entry(answer, answer, options[answer] or None)],
                "needs_visual": bool(row.needs_visual),
                "source_file": relative_path(pdf, raw_root),
                **page_mapping(page, row.requires_previous_page),
            }

    if len(by_question) != expected:
        missing = sorted(set(range(1, expected + 1)) - set(by_question))
        raise ValueError(
            f"{pdf.name}: expected {expected} questions, parsed {len(by_question)}; "
            f"missing={missing}"
        )
    if sorted(by_question) != list(range(1, expected + 1)):
        extra = sorted(set(by_question) - set(range(1, expected + 1)))
        raise ValueError(f"{pdf.name}: unexpected question numbers: {extra}")

    return [by_question[qno] for qno in range(1, expected + 1)]


async def parse_async(
    raw_root: Path,
    checkpoint_dir: Path | None = None,
) -> list[dict]:
    root = raw_root / "uu_apotekare_se"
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
            f"UU Apotekare PDF set mismatch: missing={sorted(expected_pairs - seen_pairs)}, "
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
                        f"{checkpoint_path}: invalid UU checkpoint; delete it and rerun"
                    )
                for item in cached:
                    item.pop("needs_review", None)
                    item.pop("notes", None)
                print(f"UU {date} {part}: using validated checkpoint ({len(cached)} items)")
                items.extend(cached)
                continue

            parsed = await parse_pdf(pdf, raw_root, api, semaphore)
            if checkpoint_path is not None:
                write_checkpoint(checkpoint_path, fingerprint, parsed)
                print(f"UU {date} {part}: saved checkpoint ({len(parsed)} items)")
            items.extend(parsed)
    finally:
        await api.close()

    if len(items) != 505:
        raise ValueError(f"UU Apotekare: expected 505 questions, parsed {len(items)}")
    return sorted(items, key=lambda item: item["id"])


def parse(
    raw_root: Path,
    checkpoint_dir: Path | None = None,
) -> list[dict]:
    return asyncio.run(parse_async(raw_root, checkpoint_dir))
