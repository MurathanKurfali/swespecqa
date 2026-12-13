"""OpenAI-based parser for the 57-question Förarintyg benchmark PDF."""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Literal

import pymupdf
from openai import AsyncOpenAI
from pydantic import BaseModel

from common import (
    answer_entry,
    load_checkpoint,
    norm_ws,
    page_mapping,
    relative_path,
    source_fingerprint,
    write_checkpoint,
)
from openai_settings import make_async_client, model_name, openai_concurrency, reasoning_config
from vision import extract_pdf_pages, image_part, render_page_data_url

QUESTION_CHECKPOINT_VERSION = "forarintyg_questions_v6"
ANSWER_CHECKPOINT_VERSION = "forarintyg_answers_v3"
QUESTION_EXTRACTION_VERSION = "forarintyg_question_extraction_v2"
ANSWER_EXTRACTION_VERSION = "forarintyg_answer_extraction_v1"
VISUAL_RESOLUTION_VERSION = "forarintyg_visual_resolution_v1"

EXPECTED_QUESTIONS = 57
EXPECTED_TYPES = {"mcq_single": 44, "multi_select": 4, "true_false": 8, "matching": 1}
VISUAL_ONLY_QUESTION = "[Ingen separat frågetext; se det visuella underlaget på källsidan.]"


class ExtractedOption(BaseModel):
    label: str
    text: str


class ExtractedQuestion(BaseModel):
    question_no: str
    question_type: Literal["mcq_single", "multi_select", "true_false"]
    context: str | None
    question: str
    options: list[ExtractedOption]
    needs_visual: bool
    requires_previous_page: bool


class QuestionPage(BaseModel):
    questions: list[ExtractedQuestion]


class ExtractedResponse(BaseModel):
    label: str | None
    value: str


class ExtractedAnswer(BaseModel):
    question_no: str
    responses: list[ExtractedResponse]


class AnswerPage(BaseModel):
    answers: list[ExtractedAnswer]


class VisualResolution(BaseModel):
    question_no: str
    question_type: Literal["mcq_single", "multi_select", "true_false", "matching"]
    options: list[ExtractedOption]
    matching_targets: list[str]
    responses: list[ExtractedResponse]


def normalize_qno(value: str) -> str:
    match = re.search(r"\d+", str(value))
    if not match:
        raise ValueError(f"Question number is not numeric: {value!r}")
    return str(int(match.group(0)))


def normalize_option_label(value: str) -> str | None:
    label = norm_ws(value).upper()
    single = re.fullmatch(r"([A-F])[\s.):]*", label)
    if single:
        return single.group(1)
    multipart = re.fullmatch(r"(?:UPPGIFT\s*)?(\d+)[\s.):\-]*([A-F])[\s.):]*", label)
    if multipart:
        return f"{int(multipart.group(1))}{multipart.group(2)}"
    return None


def normalize_options(options: list[ExtractedOption]) -> dict[str, str]:
    out: dict[str, str] = {}
    for option in options:
        label = normalize_option_label(option.label)
        text = norm_ws(option.text)
        if label and text:
            if label in out:
                raise ValueError(f"Duplicate option label {label}; number repeated subpart labels")
            out[label] = text
    return out


def normalize_matching_options(options: list[ExtractedOption]) -> dict[str, str]:
    out: dict[str, str] = {}
    for option in options:
        text = norm_ws(option.text)
        label = norm_ws(option.label or text).upper()
        if not label or not text:
            raise ValueError("Matching source items need nonempty labels and text")
        if label in out:
            raise ValueError(f"Duplicate matching source label {label!r}")
        out[label] = text
    return out


def question_prompt(page: int) -> str:
    return f"""
Extract all benchmark questions whose main question block is on TARGET PAGE {page}
of this Swedish Förarintyg multiple-choice practice exam.

PREVIOUS PAGE, when supplied, is context only. Never return a question solely
because it appears on PREVIOUS PAGE.

Return each top-level question number exactly once.

Question types:
- mcq_single: one correct option. This includes questions whose answer choices
  are graphical/symbolic rather than text; in that case options may be empty.
- multi_select: several correct lettered options, including one correct choice
  in each numbered subpart of a compound question.
- true_false: one question containing several statements. Put each statement in
  options as label/text entries with labels A, B, C ... in visual order.
Text rules:
- Preserve Swedish wording, numbers, coordinates and abbreviations.
- Extract every textual answer choice even when a nearby symbol or diagram is
  needed to answer. For numbered subparts that each reuse letter labels, prefix every
  option label with its subpart number (1A, 1B, ..., 2A, 2B, ...). Never merge
  choices from different subparts under the same label.
- context contains only ordinary running-text/background information needed for
  the question. Do not transcribe, summarize, flatten or convert tables, charts,
  graphs, nautical charts, maps, diagrams, figures, drawings, symbol layouts or
  other layout-based source elements into context.
- Remove headers, footers, page numbers, scoring boxes and blank answer lines.
- If a numbered question has a visual element and answer choices but no written stem,
  leave question empty and set needs_visual=true. Do not invent a question stem.
- Do not solve anything.
- Set needs_visual=true whenever answering depends on a table, chart, graph,
  nautical chart, map, symbol, buoy, light, diagram, plotter image, drawing,
  figure or other visual/layout-based source element. This remains true even if
  its labels or numerical values are readable as text.
- Set needs_visual=false only when all information needed to answer is ordinary
  running text or non-layout-dependent textual values.
- Set requires_previous_page=true only when the target page alone omits question
  text, needed background, a figure, or other information used to answer this
  question that appears on PREVIOUS PAGE. Otherwise set it to false.
""".strip()


def answer_prompt(page: int) -> str:
    return f"""
Extract all official answers visible on TARGET PAGE {page} of this Förarintyg
answer key. Do not solve questions yourself.

Use responses as follows:
- mcq_single: one response with label=<option letter>, value=<same option letter>.
- multi_select: one response for each correct option; label and value are that
  option letter. If numbered subparts each reuse letter labels, combine subpart number
  and letter in both fields (1C, 2D, ...), one response per subpart.
- true_false: one response per statement; label is A/B/C/... and value is S or F.
- If a visual MCQ has graphical answer choices, still return its official option
  letter even though no option text is available.

Return each top-level question number once and group all of its responses
together. Omit explanations. If an official response is genuinely unreadable,
leave that question out rather than guessing.
""".strip()


async def extract_question_page(
    api: AsyncOpenAI,
    pdf: Path,
    page: int,
    previous_image: str | None,
    target_image: str,
) -> list[ExtractedQuestion]:
    content: list[dict] = [{"type": "input_text", "text": question_prompt(page)}]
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
                    "You are a meticulous dataset transcription system. "
                    "Transcribe the source; never answer the exam questions."
                ),
            },
            {"role": "user", "content": content},
        ],
        text_format=QuestionPage,
        reasoning=reasoning_config(),
        store=False,
    )
    if response.output_parsed is None:
        raise RuntimeError(f"No structured question output for page {page}")
    return response.output_parsed.questions


async def extract_answer_page(
    api: AsyncOpenAI,
    pdf: Path,
    page: int,
    target_image: str,
) -> list[ExtractedAnswer]:
    response = await api.responses.parse(
        model=model_name(),
        input=[
            {
                "role": "system",
                "content": (
                    "You are a meticulous answer-key transcription system. "
                    "Extract official answers only; never solve the questions."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": answer_prompt(page)},
                    image_part(target_image),
                ],
            },
        ],
        text_format=AnswerPage,
        reasoning=reasoning_config(),
        store=False,
    )
    if response.output_parsed is None:
        raise RuntimeError(f"No structured answer output for page {page}")
    return response.output_parsed.answers


def find_answer_page(pdf: Path, qno: str) -> int:
    marker = re.compile(rf"(?m)^\s*{re.escape(qno)}\s*[.):]")
    with pymupdf.open(pdf) as doc:
        matches = [page_no for page_no, page in enumerate(doc, start=1) if marker.search(page.get_text())]
    if len(matches) != 1:
        raise ValueError(
            f"Förarintyg question {qno}: expected one answer-key page marker, found {matches}"
        )
    return matches[0]


async def extract_visual_resolution(
    api: AsyncOpenAI,
    question_pdf: Path,
    question_page: int,
    answer_pdf: Path,
    answer_page: int,
    qno: str,
) -> VisualResolution:
    question_image, answer_image = await asyncio.gather(
        asyncio.to_thread(render_page_data_url, question_pdf, question_page),
        asyncio.to_thread(render_page_data_url, answer_pdf, answer_page),
    )
    response = await api.responses.parse(
        model=model_name(),
        input=[
            {
                "role": "system",
                "content": (
                    "You are a meticulous exam and official-key transcription system. "
                    "Never solve the question yourself."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            f"Resolve only question {qno} using its QUESTION PAGE and "
                            "official ANSWER-KEY PAGE. Classify it by the form of its "
                            "official answer: mcq_single for one letter, multi_select "
                            "for several letters, true_false for statement-wise S/F, "
                            "or matching for arrows/pairs between two sets. "
                            "For matching, put each source/left item in options. Use "
                            "its printed label as the option label; if it has none, "
                            "use its exact printed text as both label and text. "
                            "Put all possible destination/right items in matching_targets. "
                            "For each visible official arrow/pair, return a response "
                            "whose label exactly matches a source option label and "
                            "whose value is the exact printed destination text. "
                            "For non-matching, return lettered options/statements "
                            "and official responses using the ordinary extraction "
                            "conventions, with matching_targets empty. "
                            "Transcribe only what the pages show; "
                            "do not infer an answer from subject knowledge."
                        ),
                    },
                    {"type": "input_text", "text": "QUESTION PAGE:"},
                    image_part(question_image),
                    {"type": "input_text", "text": "OFFICIAL ANSWER-KEY PAGE:"},
                    image_part(answer_image),
                ],
            },
        ],
        text_format=VisualResolution,
        reasoning=reasoning_config(),
        store=False,
    )
    if response.output_parsed is None:
        raise RuntimeError(f"No visual resolution for question {qno}")
    return response.output_parsed


def find_pdf(root: Path, role: str) -> Path:
    folder = root / "forarintyg_se" / "ost_flerval" / role
    if not folder.exists():
        raise FileNotFoundError(f"Missing Förarintyg folder: {folder}")
    files = sorted(folder.glob("*.pdf"))
    if len(files) != 1:
        raise ValueError(f"Expected exactly one PDF in {folder}, found {len(files)}")
    return files[0]


def validation_error(issues: list[str]) -> ValueError:
    details = "\n".join(f"  - {issue}" for issue in issues)
    return ValueError(f"Förarintyg validation found {len(issues)} issue(s):\n{details}")


def normalize_questions(
    pages: list[tuple[int, list[ExtractedQuestion]]],
    issues: list[str] | None = None,
    *,
    validate: bool = True,
) -> dict[str, dict]:
    own_issues = issues is None
    if issues is None:
        issues = []
    questions: dict[str, dict] = {}

    for page, extracted in pages:
        for row in extracted:
            try:
                qno = normalize_qno(row.question_no)
            except ValueError as exc:
                issues.append(f"question page {page}: {exc}")
                continue
            if qno in questions:
                issues.append(
                    f"Förarintyg: question {qno} was emitted more than once "
                    f"(pages {questions[qno]['page']} and {page})"
                )
                continue
            if row.requires_previous_page and page == 1:
                issues.append(f"Förarintyg question {qno}: page 1 has no previous page")
                continue
            question = norm_ws(row.question)
            needs_visual = bool(row.needs_visual)
            if not question and needs_visual:
                # The visual source element can be the entire question.
                # Keep that distinction explicit without inventing source text.
                question = VISUAL_ONLY_QUESTION
            try:
                options = normalize_options(row.options)
            except ValueError as exc:
                issues.append(f"Förarintyg question {qno} (page {page}): {exc}")
                continue
            subparts = {
                re.match(r"\d+", label).group()
                for label in options
                if re.fullmatch(r"\d+[A-F]", label)
            }
            # Several numbered choice sets cannot be one single-choice item.
            question_type = "multi_select" if len(subparts) > 1 else row.question_type
            questions[qno] = {
                "question_no": qno,
                "page": page,
                "question_type": question_type,
                "context": norm_ws(row.context) or None,
                "question": question,
                "options": options,
                "needs_visual": needs_visual,
                "requires_previous_page": row.requires_previous_page,
            }

    if validate:
        validate_normalized_questions(questions, issues)

    if own_issues and issues:
        raise validation_error(issues)
    return questions


def validate_normalized_questions(questions: dict[str, dict], issues: list[str]) -> None:
    expected = {str(i) for i in range(1, EXPECTED_QUESTIONS + 1)}
    if set(questions) != expected:
        missing = sorted(expected - set(questions), key=int)
        extra = sorted(set(questions) - expected, key=int)
        issues.append(f"Förarintyg question mismatch: missing={missing}, extra={extra}")

    for qno, row in questions.items():
        if not row["question"]:
            issues.append(f"Förarintyg question {qno} has empty text")
        kind = row["question_type"]
        if kind in {"multi_select", "true_false"} and not row["options"]:
            issues.append(f"Förarintyg question {qno} is missing textual options/statements")
        if kind == "mcq_single" and not row["needs_visual"] and len(row["options"]) < 2:
            issues.append(f"Förarintyg text MCQ {qno} has fewer than two options")
        if kind == "matching":
            if len(row["options"]) < 2 or len(row.get("matching_targets", [])) < 2:
                issues.append(f"Förarintyg matching question {qno} is missing source or target items")
            if not row["needs_visual"]:
                issues.append(f"Förarintyg matching question {qno} must preserve its visual page")

    counts = {
        kind: sum(1 for row in questions.values() if row["question_type"] == kind)
        for kind in EXPECTED_TYPES
    }
    if counts != EXPECTED_TYPES:
        issues.append(
            f"Förarintyg question-type mismatch: expected={EXPECTED_TYPES}, got={counts}"
        )


def normalize_answers(
    pages: list[list[ExtractedAnswer]],
    issues: list[str] | None = None,
    *,
    validate: bool = True,
) -> dict[str, list[dict]]:
    own_issues = issues is None
    if issues is None:
        issues = []
    answers: dict[str, list[dict]] = {}

    for extracted in pages:
        for row in extracted:
            try:
                qno = normalize_qno(row.question_no)
            except ValueError as exc:
                issues.append(f"answer: {exc}")
                continue
            if qno in answers:
                issues.append(f"Förarintyg: answer {qno} was emitted more than once")
                continue

            responses: list[dict] = []
            for response in row.responses:
                label = norm_ws(response.label).upper() if response.label else None
                value = norm_ws(response.value).upper()
                if not value:
                    continue
                responses.append({"label": label, "value": value})

            if responses:
                answers[qno] = responses

    if validate:
        validate_normalized_answers(answers, issues)

    if own_issues and issues:
        raise validation_error(issues)
    return answers


def validate_normalized_answers(answers: dict[str, list[dict]], issues: list[str]) -> None:
    expected = {str(i) for i in range(1, EXPECTED_QUESTIONS + 1)}
    if set(answers) != expected:
        missing = sorted(expected - set(answers), key=int)
        extra = sorted(set(answers) - expected, key=int)
        issues.append(f"Förarintyg answer mismatch: missing={missing}, extra={extra}")


def needs_visual_resolution(question: dict, answers: dict[str, list[dict]]) -> bool:
    return bool(question["needs_visual"] and not question["options"]) and (
        question["question_type"] in {"multi_select", "true_false"}
        or question["question_no"] not in answers
    )


def apply_visual_resolution(
    question: dict,
    answers: dict[str, list[dict]],
    resolution: VisualResolution,
) -> None:
    qno = question["question_no"]
    if normalize_qno(resolution.question_no) != qno:
        raise ValueError(f"Förarintyg question {qno}: visual resolution returned another question")
    if resolution.question_type == "matching":
        options = normalize_matching_options(resolution.options)
        targets = [norm_ws(value) for value in resolution.matching_targets]
        if any(not value for value in targets) or len({value.upper() for value in targets}) != len(targets):
            raise ValueError(f"Förarintyg question {qno}: invalid matching destinations")
        question["matching_targets"] = targets
    else:
        options = normalize_options(resolution.options)
        question.pop("matching_targets", None)
    question["question_type"] = resolution.question_type
    question["options"] = options
    resolved_answers = normalize_answers(
        [[ExtractedAnswer(question_no=qno, responses=resolution.responses)]],
        validate=False,
    )
    if qno not in resolved_answers:
        raise ValueError(f"Förarintyg question {qno}: no official visual response was transcribed")
    answers[qno] = resolved_answers[qno]


def reconcile_answer_cardinality(
    questions: dict[str, dict], answers: dict[str, list[dict]]
) -> None:
    for qno, question in questions.items():
        responses = answers.get(qno, [])
        if question["question_type"] != "mcq_single" or len(responses) < 2:
            continue
        # The official key, not a guessed interpretation of the stem, determines
        # whether several lettered choices are correct.
        if all(
            re.fullmatch(r"[A-F]", response["value"])
            and response["value"] in question["options"]
            for response in responses
        ):
            question["question_type"] = "multi_select"


def add_text(
    question: dict,
    response: dict,
) -> dict:
    label = response["label"]
    value = response["value"]
    qtype = question["question_type"]
    options = question["options"]

    text: str | None = None
    if qtype in {"mcq_single", "multi_select"}:
        text = options.get(value)
    elif qtype == "true_false" and label:
        text = options.get(label)

    return answer_entry(label, value, text)


def validate_responses(question: dict, responses: list[dict]) -> list[dict]:
    qno = question["question_no"]
    qtype = question["question_type"]
    options = question["options"]

    if qtype == "mcq_single":
        if len(responses) != 1:
            raise ValueError(f"Förarintyg question {qno}: expected one MCQ response")
        value = responses[0]["value"]
        if not re.fullmatch(r"[A-F]", value):
            raise ValueError(f"Förarintyg question {qno}: invalid MCQ label {value!r}")

    elif qtype == "multi_select":
        if not responses:
            raise ValueError(f"Förarintyg question {qno}: empty multi-select response")
        multipart_labels = [label for label in options if re.fullmatch(r"\d+[A-F]", label)]
        if multipart_labels:
            if len(multipart_labels) != len(options):
                raise ValueError(f"Förarintyg question {qno}: mixed option label formats")
            expected_parts = {re.match(r"\d+", label).group() for label in multipart_labels}
            checked: list[dict] = []
            seen_parts: set[str] = set()
            for response in responses:
                value = normalize_option_label(response["value"]) or response["value"]
                label = response["label"] or ""
                part = re.search(r"\d+", label)
                if re.fullmatch(r"[A-F]", value) and part:
                    value = f"{int(part.group())}{value}"
                selected = re.fullmatch(r"(\d+)[A-F]", value)
                if not selected or value not in options:
                    raise ValueError(f"Förarintyg question {qno}: invalid subpart response {response!r}")
                subpart = selected.group(1)
                if (part and str(int(part.group())) != subpart) or subpart in seen_parts:
                    raise ValueError(f"Förarintyg question {qno}: conflicting subpart response {response!r}")
                seen_parts.add(subpart)
                checked.append({"label": value, "value": value})
            if seen_parts != expected_parts:
                raise ValueError(
                    f"Förarintyg question {qno}: subpart answers missing "
                    f"{sorted(expected_parts - seen_parts, key=int)}"
                )
            return [add_text(question, row) for row in checked]

        values = [normalize_option_label(row["value"]) for row in responses]
        if any(value not in options or not re.fullmatch(r"[A-F]", value or "") for value in values):
            raise ValueError(f"Förarintyg question {qno}: invalid multi-select response")
        if len(set(values)) != len(values):
            raise ValueError(f"Förarintyg question {qno}: duplicate multi-select response")
        return [add_text(question, {"label": value, "value": value}) for value in values]

    elif qtype == "true_false":
        if len(responses) != len(question["options"]):
            raise ValueError(
                f"Förarintyg question {qno}: expected {len(question['options'])} "
                f"true/false responses, got {len(responses)}"
            )
        if any(row["value"] not in {"S", "F"} for row in responses):
            raise ValueError(f"Förarintyg question {qno}: invalid S/F response")
        labels = {row["label"] for row in responses}
        if labels != set(question["options"]):
            raise ValueError(f"Förarintyg question {qno}: S/F statement labels do not match")

    elif qtype == "matching":
        labels = [row["label"] for row in responses]
        if len(responses) != len(options) or len(set(labels)) != len(labels) or set(labels) != set(options):
            raise ValueError(f"Förarintyg question {qno}: matching responses do not cover each source once")
        targets = {value.upper(): value for value in question["matching_targets"]}
        if any(row["value"] not in targets for row in responses):
            raise ValueError(f"Förarintyg question {qno}: matching response is not a displayed target")
        return [
            answer_entry(row["label"], targets[row["value"]], targets[row["value"]])
            for row in responses
        ]

    return [add_text(question, row) for row in responses]


def restore_question_pages(data: object, page_count: int) -> list[tuple[int, list[ExtractedQuestion]]]:
    if not isinstance(data, list) or len(data) != page_count:
        raise ValueError("Invalid Förarintyg raw question checkpoint page count")
    return [
        (page, QuestionPage.model_validate({"questions": rows}).questions)
        for page, rows in enumerate(data, start=1)
    ]


def restore_answer_pages(data: object, page_count: int) -> list[list[ExtractedAnswer]]:
    if not isinstance(data, list) or len(data) != page_count:
        raise ValueError("Invalid Förarintyg raw answer checkpoint page count")
    return [AnswerPage.model_validate({"answers": rows}).answers for rows in data]


async def parse_async(
    raw_root: Path,
    checkpoint_dir: Path | None = None,
) -> list[dict]:
    question_pdf = find_pdf(raw_root, "question")
    answer_pdf = find_pdf(raw_root, "answer_key")

    with pymupdf.open(question_pdf) as doc:
        question_pages = doc.page_count
    with pymupdf.open(answer_pdf) as doc:
        answer_pages = doc.page_count

    settings = {"model": model_name(), "reasoning": reasoning_config()}
    question_checkpoint = (
        checkpoint_dir / "questions.json" if checkpoint_dir is not None else None
    )
    answer_checkpoint = (
        checkpoint_dir / "answers.json" if checkpoint_dir is not None else None
    )
    raw_question_checkpoint = (
        checkpoint_dir / "questions_extracted.json" if checkpoint_dir is not None else None
    )
    raw_answer_checkpoint = (
        checkpoint_dir / "answers_extracted.json" if checkpoint_dir is not None else None
    )
    visual_checkpoint = (
        checkpoint_dir / "visual_resolutions.json" if checkpoint_dir is not None else None
    )
    question_fingerprint = source_fingerprint(
        [question_pdf, answer_pdf],
        parser_version=QUESTION_CHECKPOINT_VERSION,
        settings=settings,
    )
    answer_fingerprint = source_fingerprint(
        [question_pdf, answer_pdf],
        parser_version=ANSWER_CHECKPOINT_VERSION,
        settings=settings,
    )
    raw_question_fingerprint = source_fingerprint(
        [question_pdf],
        parser_version=QUESTION_EXTRACTION_VERSION,
        settings=settings,
    )
    raw_answer_fingerprint = source_fingerprint(
        [answer_pdf],
        parser_version=ANSWER_EXTRACTION_VERSION,
        settings=settings,
    )
    visual_fingerprint = source_fingerprint(
        [question_pdf, answer_pdf],
        parser_version=VISUAL_RESOLUTION_VERSION,
        settings=settings,
    )

    questions = (
        load_checkpoint(question_checkpoint, question_fingerprint)
        if question_checkpoint is not None
        else None
    )
    answers = (
        load_checkpoint(answer_checkpoint, answer_fingerprint)
        if answer_checkpoint is not None
        else None
    )

    expected_numbers = {str(i) for i in range(1, EXPECTED_QUESTIONS + 1)}
    if questions is not None and set(questions) != expected_numbers:
        raise ValueError(
            f"{question_checkpoint}: invalid Förarintyg question checkpoint; "
            "delete it and rerun"
        )
    if answers is not None and set(answers) != expected_numbers:
        raise ValueError(
            f"{answer_checkpoint}: invalid Förarintyg answer checkpoint; "
            "delete it and rerun"
        )

    api = make_async_client()
    semaphore = asyncio.Semaphore(openai_concurrency())
    issues: list[str] = []

    async def run_question_page(
        page: int, previous_image: str | None, target_image: str
    ) -> list[ExtractedQuestion]:
        return await extract_question_page(
            api, question_pdf, page, previous_image, target_image
        )

    async def run_answer_page(
        page: int, _previous_image: str | None, target_image: str
    ) -> list[ExtractedAnswer]:
        return await extract_answer_page(api, answer_pdf, page, target_image)

    try:
        if questions is None:
            raw_questions = (
                load_checkpoint(raw_question_checkpoint, raw_question_fingerprint)
                if raw_question_checkpoint is not None
                else None
            )
            if raw_questions is None:
                extracted_questions = await extract_pdf_pages(
                    question_pdf,
                    semaphore,
                    run_question_page,
                    description="Förarintyg questions",
                )
                if raw_question_checkpoint is not None:
                    write_checkpoint(
                        raw_question_checkpoint,
                        raw_question_fingerprint,
                        [
                            [row.model_dump(mode="json") for row in rows]
                            for _, rows in extracted_questions
                        ],
                    )
                    print("Förarintyg questions: saved raw extraction checkpoint")
            else:
                extracted_questions = restore_question_pages(raw_questions, question_pages)
                print("Förarintyg questions: using raw extraction checkpoint")
            question_issues: list[str] = []
            questions = normalize_questions(extracted_questions, question_issues, validate=False)
            issues.extend(question_issues)
        else:
            print("Förarintyg questions: using validated checkpoint")

        if answers is None:
            raw_answers = (
                load_checkpoint(raw_answer_checkpoint, raw_answer_fingerprint)
                if raw_answer_checkpoint is not None
                else None
            )
            if raw_answers is None:
                answer_results = await extract_pdf_pages(
                    answer_pdf,
                    semaphore,
                    run_answer_page,
                    description="Förarintyg answers",
                    include_previous=False,
                )
                extracted_answers = [rows for _, rows in answer_results]
                if raw_answer_checkpoint is not None:
                    write_checkpoint(
                        raw_answer_checkpoint,
                        raw_answer_fingerprint,
                        [
                            [row.model_dump(mode="json") for row in rows]
                            for rows in extracted_answers
                        ],
                    )
                    print("Förarintyg answers: saved raw extraction checkpoint")
            else:
                extracted_answers = restore_answer_pages(raw_answers, answer_pages)
                print("Förarintyg answers: using raw extraction checkpoint")
            answer_issues: list[str] = []
            answers = normalize_answers(extracted_answers, answer_issues, validate=False)
            issues.extend(answer_issues)
        else:
            print("Förarintyg answers: using validated checkpoint")

        visual_resolutions = (
            load_checkpoint(visual_checkpoint, visual_fingerprint)
            if visual_checkpoint is not None
            else None
        )
        if visual_resolutions is None:
            visual_resolutions = {}
        if not isinstance(visual_resolutions, dict):
            raise ValueError(f"{visual_checkpoint}: invalid visual-resolution checkpoint")
        for qno, question in questions.items():
            if not needs_visual_resolution(question, answers):
                continue
            try:
                if qno in visual_resolutions:
                    resolution = VisualResolution.model_validate(visual_resolutions[qno])
                    print(f"Förarintyg question {qno}: using visual-resolution checkpoint")
                else:
                    answer_page = find_answer_page(answer_pdf, qno)
                    async with semaphore:
                        resolution = await extract_visual_resolution(
                            api, question_pdf, question["page"], answer_pdf, answer_page, qno
                        )
                    if visual_checkpoint is not None:
                        visual_resolutions[qno] = resolution.model_dump(mode="json")
                        write_checkpoint(visual_checkpoint, visual_fingerprint, visual_resolutions)
                        print(f"Förarintyg question {qno}: saved visual-resolution checkpoint")
                apply_visual_resolution(question, answers, resolution)
            except ValueError as exc:
                issues.append(str(exc))

        reconcile_answer_cardinality(questions, answers)
        validate_normalized_questions(questions, issues)
        validate_normalized_answers(answers, issues)
    finally:
        await api.close()

    items: list[dict] = []
    for qno in sorted(questions, key=int):
        question = questions[qno]
        if qno not in answers:
            continue  # The missing answer was already reported by normalize_answers.
        try:
            answer = validate_responses(question, answers[qno])
        except ValueError as exc:
            issues.append(str(exc))
            continue
        item = {
                "id": f"forarintyg_se_ost_flerval_q{int(qno):03d}",
                "source": "forarintyg_se",
                "group": "ost_flerval",
                "question_no": qno,
                "question_type": question["question_type"],
                "context": question["context"],
                "question": question["question"],
                "options": question["options"],
                "answer": answer,
                "needs_visual": question["needs_visual"],
                "source_file": relative_path(question_pdf, raw_root),
                **page_mapping(question["page"], question["requires_previous_page"]),
            }
        if question["question_type"] == "matching":
            item["matching_targets"] = question["matching_targets"]
        items.append(item)

    if issues:
        raise validation_error(issues)
    if question_checkpoint is not None:
        write_checkpoint(question_checkpoint, question_fingerprint, questions)
        print("Förarintyg questions: saved validated checkpoint")
    if answer_checkpoint is not None:
        write_checkpoint(answer_checkpoint, answer_fingerprint, answers)
        print("Förarintyg answers: saved validated checkpoint")
    return items


def parse(
    raw_root: Path,
    checkpoint_dir: Path | None = None,
) -> list[dict]:
    return asyncio.run(parse_async(raw_root, checkpoint_dir))
