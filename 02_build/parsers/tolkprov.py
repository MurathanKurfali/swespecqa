"""Deterministic parser for the two Kammarkollegiet Tolkprov PDFs.

The source PDFs contain regular text/layout plus red-highlighted answer-key cells.
No model calls are needed.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

import pymupdf

from common import answer_entry, norm_ws, pdf_lines, relative_path


SECTION_NAMES = {
    "Sociala och samhällsfrågor",
    "Arbetsmarknad och utbildning",
    "Vård och omsorg",
    "Juridik och migration",
    "Tolketik och tolkningsteknik",
}

BLANK = "___[{qno}]___"


def clean_text(text: str) -> str:
    return norm_ws(text.replace("\ufffe", "- ").replace("\u00ad", "-").replace("\ufeff", ""))


def all_pages(pdf: Path) -> range:
    with pymupdf.open(pdf) as doc:
        return range(1, doc.page_count + 1)


def red_answer_map(pdf: Path, pages: Iterable[int]) -> dict[str, str]:
    """Read the red-highlighted correct option in the facit table."""
    answers: dict[str, str] = {}
    lines = pdf_lines(pdf)

    with pymupdf.open(pdf) as doc:
        for page_no in pages:
            if not 1 <= page_no <= doc.page_count:
                continue

            page = doc[page_no - 1]
            pix = page.get_pixmap(matrix=pymupdf.Matrix(1, 1), alpha=False)
            page_lines = [line for line in lines if line.page == page_no]

            questions = []
            options = []
            for line in page_lines:
                text = line.text.strip()
                match = re.match(r"^(\d{1,2})\.$", text)
                if match:
                    questions.append((match.group(1), line.x0, (line.y0 + line.y1) / 2))
                if text.lower() in {"a", "b", "c", "d"}:
                    options.append((text.upper(), line.x0, (line.y0 + line.y1) / 2, line))

            for qno, qx, qy in questions:
                same_row = [
                    option
                    for option in options
                    if abs(option[2] - qy) < 7 and qx < option[1] < qx + 190
                ]
                scored: list[tuple[int, str]] = []
                for label, _, _, line in same_row:
                    cx = int((line.x0 + line.x1) / 2)
                    cy = int((line.y0 + line.y1) / 2)
                    red_pixels = 0
                    for dx in range(-12, 13):
                        for dy in range(-9, 10):
                            x = max(0, min(pix.width - 1, cx + dx))
                            y = max(0, min(pix.height - 1, cy + dy))
                            r, g, b = pix.pixel(x, y)[:3]
                            if r > 170 and g < 155 and b < 155:
                                red_pixels += 1
                    scored.append((red_pixels, label))

                if scored:
                    red_pixels, label = max(scored)
                    if red_pixels >= 20:
                        answers[qno] = label

    return answers


def visual_rows(pdf: Path, pages: Iterable[int]) -> list[dict[str, Any]]:
    page_set = set(pages)
    lines = [line for line in pdf_lines(pdf) if line.page in page_set]
    rows: list[dict[str, Any]] = []

    for page_no in sorted({line.page for line in lines}):
        groups: list[dict[str, Any]] = []
        page_lines = sorted(
            [line for line in lines if line.page == page_no],
            key=lambda line: (line.y0, line.x0),
        )

        for line in page_lines:
            cy = (line.y0 + line.y1) / 2
            for group in groups:
                if abs(group["cy"] - cy) <= 4:
                    group["lines"].append(line)
                    group["cy"] = sum((x.y0 + x.y1) / 2 for x in group["lines"]) / len(group["lines"])
                    break
            else:
                groups.append({"cy": cy, "lines": [line]})

        for group in sorted(groups, key=lambda row: row["cy"]):
            parts = sorted(group["lines"], key=lambda line: line.x0)
            text = clean_text(" ".join(part.text for part in parts))
            if text:
                rows.append({"page": page_no, "text": text})

    return rows


def is_noise(text: str) -> bool:
    text = text.strip()
    return (
        not text
        or text == "ÖVNINGSPROV"
        or text.startswith(("Frågehäfte Sida", "Svarshäfte Sida", "Facit Sida"))
        or bool(re.match(r"^Sida\s+\d+\s+av\s+\d+$", text))
        or text in {"Frågehäfte", "Svarshäfte", "Facit"}
    )


def is_item_code(text: str) -> bool:
    if text.startswith("KK:"):
        return True
    # Source-internal item codes printed below Del 1 questions, e.g.
    # SaSJ, SeUT, Aa19, Vb7, Jd15, TaUT.
    return bool(re.fullmatch(r"[A-Z][a-z](?:SJ|UT|[0-9]{1,2})", text))


def parse_options(lines: list[str]) -> dict[str, str]:
    options: dict[str, str] = {}
    current: str | None = None
    for raw in lines:
        line = clean_text(raw)
        match = re.match(r"^([a-d])\)\s*(.*)$", line, re.I)
        if match:
            current = match.group(1).upper()
            options[current] = match.group(2).strip()
        elif current:
            options[current] = norm_ws(options[current] + " " + line)
    return options


def parse_del1(pdf: Path) -> list[dict[str, Any]]:
    rows = visual_rows(pdf, range(1, 19))
    items: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    current_option: str | None = None
    section = ""

    def finish() -> None:
        nonlocal current
        if current is None:
            return
        if current["question"] and len(current["options"]) == 4:
            items.append(current)
        current = None

    for row in rows:
        text = clean_text(row["text"])
        if is_noise(text):
            continue
        if text in SECTION_NAMES:
            section = text
            continue

        question_match = re.match(r"^(\d{1,2})\.\s*(.*)$", text)
        if question_match:
            finish()
            current = {
                "question_no": question_match.group(1),
                "page": row["page"],
                "context": section or None,
                "question": question_match.group(2),
                "options": {},
            }
            current_option = None
            continue

        if current is None:
            continue

        option_match = re.match(r"^([a-d])\)\s*(.*)$", text, re.I)
        if option_match:
            current_option = option_match.group(1).upper()
            current["options"][current_option] = option_match.group(2).strip()
            continue

        if is_item_code(text):
            continue

        if current_option:
            current["options"][current_option] = norm_ws(
                current["options"][current_option] + " " + text
            )
        else:
            current["question"] = norm_ws(current["question"] + " " + text)

    finish()
    return items


def page_text(pdf: Path, page_no: int) -> str:
    with pymupdf.open(pdf) as doc:
        return doc[page_no - 1].get_text("text")


def page_sections(pdf: Path, page_no: int) -> tuple[list[str], list[str]]:
    lines: list[str] = []
    for raw in page_text(pdf, page_no).splitlines():
        line = clean_text(raw)
        if is_noise(line):
            continue
        if line.startswith(("Provnummer:", "Fyll i ditt", "Skriftligt prov", "Svarshäfte", "Frågehäfte –")):
            continue
        lines.append(line)

    story: list[str] = []
    option_lines: list[str] = []
    in_options = False
    for line in lines:
        if line == "Svarsalternativ":
            in_options = True
            continue
        (option_lines if in_options else story).append(line)
    return story, option_lines


def replace_blank_markers(text: str) -> str:
    return re.sub(
        r"\[\s*(\d{1,2})\s*\]",
        lambda match: BLANK.format(qno=match.group(1)),
        text,
    )


def clean_story(lines: list[str]) -> list[str]:
    cleaned: list[str] = []
    for line in lines:
        if not line:
            continue
        if re.match(r"^Del\s+2\.[13]", line):
            continue
        if re.match(r"^S[kc][de]-\d{4}$", line):
            continue
        if re.match(r"^\[\s*\d{1,2}\s*\]\s*KK:", line):
            continue
        cleaned.append(replace_blank_markers(line))
    return cleaned


def text_options(lines: list[str]) -> dict[str, dict[str, str]]:
    chunks: dict[str, list[str]] = {}
    current: str | None = None
    for line in lines:
        match = re.match(r"^\[\s*(\d{1,2})\s*\]\s*KK:[^\s]+\s*$", line)
        if match:
            current = match.group(1)
            chunks[current] = []
        elif current:
            chunks[current].append(line)
    return {qno: parse_options(chunk) for qno, chunk in chunks.items()}


def parse_del2_text(pdf: Path, pages: range, title: str) -> list[dict[str, Any]]:
    story_lines: list[str] = []
    options: dict[str, dict[str, str]] = {}
    option_pages: dict[str, int] = {}

    for page_no in pages:
        story, raw_options = page_sections(pdf, page_no)
        story_lines.extend(clean_story(story))
        page_options = text_options(raw_options)
        options.update(page_options)
        for qno in page_options:
            option_pages[qno] = page_no

    passage = norm_ws("\n".join(story_lines))
    items: list[dict[str, Any]] = []
    for qno in sorted(options, key=int):
        marker = BLANK.format(qno=qno)
        items.append(
            {
                "question_no": qno,
                "page": option_pages[qno],
                "context": passage,
                "question": (
                    f"Välj det alternativ som bäst passar i lucka {marker} i texten. "
                    f"Luckan är markerad som {marker} i kontexten."
                ),
                "options": options[qno],
                "question_type": "cloze_mcq",
                "section": title,
            }
        )
    return items


def join_reading_order(lines: list[Any]) -> str:
    return norm_ws(
        " ".join(
            replace_blank_markers(line.text)
            for line in sorted(lines, key=lambda line: (line.y0, line.x0))
        )
    )


def parse_del2_grammar(pdf: Path) -> list[dict[str, Any]]:
    lines = [line for line in pdf_lines(pdf) if 5 <= line.page <= 11]
    items: list[dict[str, Any]] = []

    for page_no in range(5, 12):
        page_lines = [line for line in lines if line.page == page_no]
        markers: list[tuple[int, float]] = []
        for line in page_lines:
            match = re.match(r"^\[\s*(\d{2})\s*\]\s*KK:", line.text.strip())
            if match and 21 <= int(match.group(1)) <= 40:
                markers.append((int(match.group(1)), line.y0))
        markers.sort(key=lambda row: row[1])

        for index, (qno, y_start) in enumerate(markers):
            y_end = markers[index + 1][1] if index + 1 < len(markers) else 760
            block = [
                line
                for line in page_lines
                if y_start < line.y0 < y_end
                and not is_noise(line.text)
                and not re.match(r"^\[\s*\d{2}\s*\]\s*KK:", line.text.strip())
            ]

            option_label_lines = [
                line for line in block if re.match(r"^[a-d]\)$", line.text.strip(), re.I)
            ]
            option_rows = [((line.y0 + line.y1) / 2, line) for line in option_label_lines]
            options: dict[str, str] = {}
            for cy, label_line in option_rows:
                label = label_line.text.strip()[0].upper()
                same_row = [
                    line
                    for line in block
                    if line is not label_line
                    and abs(((line.y0 + line.y1) / 2) - cy) <= 4
                    and line.x0 > label_line.x0
                ]
                options[label] = norm_ws(
                    " ".join(line.text for line in sorted(same_row, key=lambda line: line.x0))
                )

            option_y = [cy for cy, _ in option_rows]
            non_options = [
                line
                for line in block
                if not any(abs(((line.y0 + line.y1) / 2) - y) <= 4 for y in option_y)
            ]
            left = [line for line in non_options if 60 <= line.x0 < 285]
            right = [line for line in non_options if 285 <= line.x0 < 535]
            left_text = join_reading_order(left)
            right_text = join_reading_order(right)
            marker = BLANK.format(qno=qno)

            if len(options) != 4 or marker not in left_text + right_text:
                continue

            items.append(
                {
                    "question_no": str(qno),
                    "page": page_no,
                    "context": (
                        "Varje fråga är en separat dialog. Välj det svarsalternativ "
                        "som bäst passar i repliken med markerad lucka."
                    ),
                    "question": norm_ws(
                        f"Välj det alternativ som bäst passar i lucka {marker} i dialogen. "
                        f"Luckan är markerad som {marker}.\n"
                        f"Person A: {left_text}\nPerson B: {right_text}"
                    ),
                    "options": options,
                    "question_type": "cloze_mcq",
                    "section": "Del 2.2. Grammatik",
                }
            )

    return sorted(items, key=lambda item: int(item["question_no"]))


def parse_del2(pdf: Path) -> list[dict[str, Any]]:
    items = [
        *parse_del2_text(pdf, range(2, 5), "Del 2.1. Text 1"),
        *parse_del2_grammar(pdf),
        *parse_del2_text(pdf, range(12, 15), "Del 2.3. Text 2"),
    ]
    return sorted(items, key=lambda item: int(item["question_no"]))


def validate(questions: list[dict[str, Any]], answers: dict[str, str], name: str) -> None:
    if len(questions) != 60:
        raise ValueError(f"{name}: expected 60 questions, parsed {len(questions)}")
    if len(answers) != 60:
        raise ValueError(f"{name}: expected 60 answers, parsed {len(answers)}")

    seen: set[str] = set()
    for question in questions:
        qno = str(question["question_no"])
        if qno in seen:
            raise ValueError(f"{name}: duplicate question {qno}")
        seen.add(qno)
        if set(question["options"]) != {"A", "B", "C", "D"}:
            raise ValueError(f"{name}: question {qno} does not have A/B/C/D options")
        if answers.get(qno) not in question["options"]:
            raise ValueError(f"{name}: missing/invalid gold answer for question {qno}")
        if question.get("page") is None:
            raise ValueError(f"{name}: missing page for question {qno}")


def emit(
    *,
    group: str,
    source_file: Path,
    raw_root: Path,
    question: dict[str, Any],
    gold: str,
) -> dict[str, Any]:
    options = question["options"]
    qno = str(question["question_no"])
    return {
        "id": f"tolkprov_se_{group}_q{int(qno):03d}",
        "source": "tolkprov_se",
        "group": group,
        "question_no": qno,
        "question_type": question.get("question_type", "mcq_single"),
        "context": question.get("context"),
        "question": question["question"],
        "options": options,
        "answer": [answer_entry(gold, gold, options[gold])],
        "needs_visual": False,
        "source_file": relative_path(source_file, raw_root),
        "page": question["page"],
    }


def parse(raw_root: Path) -> list[dict[str, Any]]:
    root = raw_root / "tolkprov_se" / "current" / "question_answer_key"
    if not root.exists():
        return []

    del1 = next(root.glob("*del_1*realia*.pdf"), None)
    del2 = (
        next(root.glob("*del_2*sprak*.pdf"), None)
        or next(root.glob("*del_2*språk*.pdf"), None)
    )
    if del1 is None or del2 is None:
        raise FileNotFoundError("Could not find both Tolkprov source PDFs")

    del1_questions = parse_del1(del1)
    del1_answers = red_answer_map(del1, all_pages(del1))
    validate(del1_questions, del1_answers, "Tolkprov Del 1")

    del2_questions = parse_del2(del2)
    del2_answers = red_answer_map(del2, all_pages(del2))
    validate(del2_questions, del2_answers, "Tolkprov Del 2")

    return [
        *[
            emit(
                group="del1_realia",
                source_file=del1,
                raw_root=raw_root,
                question=question,
                gold=del1_answers[str(question["question_no"])],
            )
            for question in del1_questions
        ],
        *[
            emit(
                group="del2_sprakfardighet",
                source_file=del2,
                raw_root=raw_root,
                question=question,
                gold=del2_answers[str(question["question_no"])],
            )
            for question in del2_questions
        ],
    ]
