"""Deterministic Strama parser.

Uses PDF layout information and official answer keys; no model calls are made.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from common import answer_entry, norm_ws, pdf_lines, pdf_text, relative_path


CHOICES = {"1", "X", "2"}
BENCHMARK_YEARS = {str(year) for year in range(2017, 2027)}
TITLE_RE = re.compile(r"\bStrama\s*[- ]\s*quiz\s+\d{4}\b", re.I)
ANSWER_PAIR_RE = re.compile(r"(?:Fråga\s*)?(\d{1,2})\s*[:.\-–]\s*([1X2])", re.I)


def clean_artifacts(text: str, year: str | None = None) -> str:
    text = norm_ws(text)
    if not text:
        return ""
    text = TITLE_RE.sub(" ", text)
    if year:
        text = re.sub(rf"\bStrama\s*[- ]\s*quiz\s+{re.escape(year)}\b", " ", text, flags=re.I)
    text = re.sub(r"\s*\b1\s+X\s+2\b\s*$", "", text)
    text = re.sub(r"\bUppdaterat(?:ad)?\s+\d{4}-\d{2}-\d{2}\b", "", text, flags=re.I)
    # Known PyMuPDF span-boundary joins in the source PDFs.
    text = text.replace("Fickdå", "Fick då")
    text = text.replace("nagelrandenhöger", "nagelranden höger")
    return norm_ws(text)


def noncontent(text: str) -> bool:
    text = norm_ws(text)
    return (
        not text
        or text == "1 X 2"
        or bool(TITLE_RE.fullmatch(text))
        or bool(re.fullmatch(r"sida\s+\d+", text, re.I))
    )


def needs_visual(text: str) -> bool:
    low = norm_ws(text).lower()
    return bool(
        re.search(
            r"\b(figur|foto|tabell|diagram|graf|kurva|karta|ekg)\b|"
            r"\b(se|visas|syns)\s+(på\s+)?bild(en)?\b|"
            r"\bbild(en)?\s+(ovan|nedan)\b",
            low,
        )
    )


def looks_like_next_context(text: str) -> bool:
    text = norm_ws(text)
    low = text.lower()
    return bool(
        text.endswith(":")
        or low.startswith(("allmän fråga", "allmänna frågor", "bakgrund", "information", "patientfall"))
        or re.match(r"^Fall\s+[A-ZÅÄÖ][:.]?", text, re.I)
    )


def item_id(year: str, question_no: str) -> str:
    return f"strama_se_{year}_q{int(question_no):03d}"


def parse_pdf_questions(path: Path, year: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    case_context: list[str] = []
    floating_context: list[str] = []
    current: dict[str, Any] | None = None
    current_option: str | None = None
    seen_option = False

    question_re = re.compile(r"^(\d{1,2})\.\s*(.+)")
    option_re = re.compile(r"^(1|X|2)[:.]\s*(.*)")
    case_re = re.compile(r"^Fall\s+([A-ZÅÄÖ])[:.]?\s*(.*)", re.I)

    def finish() -> None:
        nonlocal current
        if current and current.get("question") and len(current.get("options", {})) >= 2:
            items.append(current)
        current = None

    for line in pdf_lines(path):
        text = clean_artifacts(line.text, year)
        if noncontent(text):
            continue

        if case_re.match(text):
            finish()
            current_option = None
            seen_option = False
            case_context = [text]
            floating_context = []
            continue

        question_match = question_re.match(text)
        option_match = option_re.match(text)

        if question_match and line.is_bold:
            finish()
            context = norm_ws("\n".join(floating_context)) or norm_ws("\n".join(case_context))
            current = {
                "question_no": question_match.group(1),
                "page": line.page,
                "context": context or None,
                "question": question_match.group(2).strip(),
                "options": {},
            }
            floating_context = []
            current_option = None
            seen_option = False
            continue

        if current is None:
            if case_context:
                case_context.append(text)
            elif floating_context:
                floating_context.append(text)
            continue

        if option_match:
            seen_option = True
            current_option = option_match.group(1).upper()
            current["options"][current_option] = norm_ws(option_match.group(2))
            continue

        if seen_option and set(current["options"]) >= CHOICES and looks_like_next_context(text):
            finish()
            current_option = None
            seen_option = False
            floating_context = [text]
            continue

        if not seen_option:
            current["question"] = norm_ws(current["question"] + " " + text)
        elif current_option:
            current["options"][current_option] = norm_ws(
                current["options"].get(current_option, "") + " " + text
            )

    finish()
    return items


def parse_detailed_answer_key(path: Path) -> dict[str, str]:
    text = pdf_text(path)
    return {str(int(question)): label.upper() for question, label in ANSWER_PAIR_RE.findall(text)}


def parse_summary_answer_key_pdf(path: Path) -> dict[str, str]:
    answer_positions: list[tuple[int, float, str]] = []

    for line in pdf_lines(path):
        text = norm_ws(line.text)
        if text in CHOICES and line.x0 >= 420:
            answer_positions.append((line.page, (line.y0 + line.y1) / 2, text))

    # Ignore the "1 X 2" column header, which appears as several labels sharing y.
    grouped: dict[tuple[int, int], list[tuple[int, float, str]]] = {}
    for page, y, label in answer_positions:
        grouped.setdefault((page, round(y)), []).append((page, y, label))
    answer_positions = [
        row
        for rows in grouped.values()
        if len({row[2] for row in rows}) < 2
        for row in rows
    ]

    # The snabbfacit contains exactly one marked answer per question and lists
    # questions in numeric order. Mapping the marks sequentially is more robust
    # than matching them to nearby question baselines, because long questions
    # can put the mark closer to the next question heading.
    answer_positions.sort(key=lambda row: (row[0], row[1]))
    if len(answer_positions) != 20:
        raise ValueError(
            f"{path.name}: expected 20 marked answers in snabbfacit, "
            f"found {len(answer_positions)}"
        )
    return {
        str(index): label
        for index, (_, _, label) in enumerate(answer_positions, start=1)
    }


def find_role_pdf(group: Path, role: str) -> Path | None:
    marker = f"_{role}_"
    hits = sorted(
        path for path in group.glob("*.pdf")
        if marker in path.stem
        and not (role == "answer_key" and "_answer_key_summary_" in path.stem)
    )
    if len(hits) > 1:
        raise ValueError(f"Strama {group.name}: multiple PDFs for {role}: {hits}")
    return hits[0] if hits else None


def parse(raw_root: Path) -> list[dict[str, Any]]:
    root = raw_root / "strama_se"
    if not root.exists():
        return []

    output: list[dict[str, Any]] = []
    available = {path.name: path for path in root.iterdir() if path.is_dir()}
    missing = sorted(BENCHMARK_YEARS - set(available))
    if missing:
        raise FileNotFoundError(f"Missing Strama benchmark years: {missing}")

    for year in sorted(BENCHMARK_YEARS):
        group = available[year]
        question_file = find_role_pdf(group, "question")
        detailed_key = find_role_pdf(group, "answer_key")
        summary_key = find_role_pdf(group, "answer_key_summary")
        if not question_file:
            raise FileNotFoundError(f"Strama {year}: missing question PDF")

        questions = parse_pdf_questions(question_file, year)

        if len(questions) != 20:
            raise ValueError(f"Strama {year}: expected 20 questions, parsed {len(questions)}")

        question_numbers = {str(item["question_no"]) for item in questions}

        # The dedicated snabbfacit is the authoritative compact answer key.
        # Detailed facit PDFs contain explanatory prose with number/choice
        # patterns that can look like answers, so use them only as a fallback
        # for questions missing from the summary key.
        answers: dict[str, str] = {}
        if summary_key:
            summary_answers = parse_summary_answer_key_pdf(summary_key)
            answers.update(
                {
                    question_no: label
                    for question_no, label in summary_answers.items()
                    if question_no in question_numbers
                }
            )

        missing_answers = question_numbers - set(answers)
        if missing_answers and detailed_key:
            detailed_answers = parse_detailed_answer_key(detailed_key)
            for question_no in missing_answers:
                if question_no in detailed_answers:
                    answers[question_no] = detailed_answers[question_no]

        missing_answers = sorted(question_numbers - set(answers), key=int)
        if missing_answers:
            raise ValueError(
                f"Strama {year}: missing official answers for questions {missing_answers}"
            )

        for parsed in questions:
            question_no = str(parsed["question_no"])
            options = {
                label: clean_artifacts(text, year)
                for label, text in parsed["options"].items()
            }
            label = answers.get(question_no)
            if set(options) != CHOICES:
                raise ValueError(
                    f"Strama {year} question {question_no}: "
                    f"expected options 1/X/2, got {sorted(options)}"
                )
            if label is None:
                raise ValueError(
                    f"Strama {year} question {question_no}: no official answer extracted"
                )
            if label not in options:
                raise ValueError(
                    f"Strama {year} question {question_no}: "
                    f"answer {label!r} is not present in options"
                )

            text = " ".join(
                [parsed.get("context") or "", parsed.get("question") or "", *options.values()]
            )
            output.append(
                {
                    "id": item_id(year, question_no),
                    "source": "strama_se",
                    "group": year,
                    "question_no": question_no,
                    "question_type": "mcq_single",
                    "context": clean_artifacts(parsed.get("context") or "", year) or None,
                    "question": clean_artifacts(parsed.get("question") or "", year),
                    "options": options,
                    "answer": [answer_entry(label, label, options[label])],
                    "needs_visual": needs_visual(text),
                    "source_file": relative_path(question_file, raw_root),
                    "page": parsed.get("page"),
                }
            )

    return sorted(
        output,
        key=lambda item: (
            item["group"],
            int(item["question_no"]),
        ),
    )
