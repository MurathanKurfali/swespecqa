from __future__ import annotations

import json
import re
import unicodedata
from typing import Any


SCORING_VERSION = "sweeval_scoring_v5"


def gold_answer(item: dict[str, Any]) -> Any:
    answers = item["answer"]
    qtype = item["question_type"]
    if qtype in {"mcq_single", "cloze_mcq"}:
        return answers[0]["value"]
    if qtype == "multi_select":
        return [row["value"] for row in answers]
    if qtype in {"true_false", "matching"}:
        return {str(row["label"]): row["value"] for row in answers}
    raise ValueError(f"Unsupported question type: {qtype!r}")


def normalize_answer(value: Any) -> Any:
    if isinstance(value, str):
        text = re.sub(r"\s+", " ", value).strip()
        return text.upper() if re.fullmatch(r"[A-Za-zÅÄÖåäö0-9Xx]+", text) else text
    if isinstance(value, list):
        return sorted((normalize_answer(item) for item in value), key=str)
    if isinstance(value, dict):
        return {
            str(key).strip().upper(): normalize_answer(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    return value


def _norm_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).strip().lower()
    text = re.sub(r"^[\s\"'`´“”‘’]+|[\s\"'`´“”‘’]+$", "", text)
    text = re.sub(r"^(?:alternativ|svar)\s*[:\-.]?\s*", "", text, flags=re.I)
    text = re.sub(r"^(?:[a-zåäö]|[0-9]+|x)\s*[\).:\-]\s*", "", text, flags=re.I)
    text = text.replace("…", "...")
    text = re.sub(r"[^\wåäö]+", " ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def _norm_label(value: Any) -> str:
    return str(value or "").strip().strip("\"'`´“”‘’").upper()


def _fenced_blocks(text: str) -> list[str]:
    return [
        match.group(1).strip()
        for match in re.finditer(r"```(?:json|JSON)?\s*(.*?)\s*```", text or "", flags=re.S)
    ]


def _json_objects(text: str) -> list[dict[str, Any]]:
    """Return recoverable JSON objects in response order."""
    text = text or ""
    objects: list[dict[str, Any]] = []
    for block in _fenced_blocks(text):
        try:
            parsed = json.loads(block)
        except Exception:
            continue
        if isinstance(parsed, dict):
            objects.append(parsed)

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            parsed, _ = decoder.raw_decode(text[match.start():])
        except Exception:
            continue
        if isinstance(parsed, dict):
            objects.append(parsed)
    return objects


def _answer_key(key: Any) -> str | None:
    folded = str(key).strip().casefold()
    compact = re.sub(r"[_\s-]+", "", folded)
    if folded in {"ratt_svar", "rätt_svar"} or compact in {"rattsvar", "rättsvar"}:
        return "ratt_svar"
    if folded == "answer":
        return "answer"
    return None


def _answer_from_object(obj: dict[str, Any]) -> tuple[Any | None, str | None]:
    for key, value in obj.items():
        if str(key) == "ratt_svar":
            return value, "ratt_svar"
    for key, value in obj.items():
        alias = _answer_key(key)
        if alias is not None:
            return value, alias

    svar = next((value for key, value in obj.items() if str(key).casefold() == "svar"), None)
    if isinstance(svar, dict):
        direct, source = _answer_from_object(svar)
        if source is not None:
            return direct, "nested_svar"
        if len(svar) == 1:
            only = next(iter(svar.values()))
            if isinstance(only, dict):
                nested, source = _answer_from_object(only)
                if source is not None:
                    return nested, "nested_svar"
    return None, None


def _recover_key_value_fragment(text: str) -> tuple[Any | None, str | None]:
    aliases = r"(?:ratt_svar|rätt_svar|rattSvar|answer)"
    matches = list(re.finditer(rf"[\"']?({aliases})[\"']?\s*[:=]\s*", text or "", flags=re.I))
    decoder = json.JSONDecoder()
    for match in reversed(matches):
        rest = text[match.end():].lstrip()
        try:
            value, _ = decoder.raw_decode(rest)
            return value, "embedded"
        except Exception:
            line = rest.splitlines()[0] if rest else ""
            line = line.strip().strip('`"\' ,;')
            if line:
                return line, "embedded"
    return None, None


def _simple_non_json_answer(text: str) -> Any | None:
    value = (text or "").strip()
    value = re.sub(
        r"^(?:rätt\s+svar|svar|alternativ)\s*[:：\-.]?\s*",
        "",
        value,
        flags=re.I,
    ).strip()
    value = value.strip().strip('`"\' ')
    if re.fullmatch(r"[A-Za-zÅÄÖåäö0-9Xx]+", value):
        return value
    if re.fullmatch(
        r"[A-Za-zÅÄÖåäö0-9Xx]+(?:\s*(?:[,;/+&]|\boch\b)\s*[A-Za-zÅÄÖåäö0-9Xx]+)+",
        value,
        flags=re.I,
    ):
        return value
    return None


def _parse_answer(raw: str) -> tuple[Any | None, bool, bool, bool, str]:
    text = (raw or "").strip()
    if not text:
        return None, False, False, False, "missing"

    try:
        whole = json.loads(text)
    except Exception:
        whole = None
    if isinstance(whole, dict):
        value, source = _answer_from_object(whole)
        if source is not None:
            schema_ok = set(whole) == {"ratt_svar"} and source == "ratt_svar"
            return value, True, True, schema_ok, source
    if isinstance(whole, list):
        return whole, True, False, False, "bare_json_list"

    for obj in reversed(_json_objects(text)):
        value, source = _answer_from_object(obj)
        if source is not None:
            return value, True, False, False, source

    value, source = _recover_key_value_fragment(text)
    if source is not None:
        return value, True, False, False, source

    value = _simple_non_json_answer(text)
    if value is not None:
        return value, True, False, False, "plain"
    return None, False, False, False, "unparsed"


def _option_labels(options: dict[str, str]) -> set[str]:
    return {_norm_label(label) for label in options if str(label).strip()}


def _extract_label(value: Any, options: dict[str, str]) -> str | None:
    text = str(value or "").strip().strip("\"'`´“”‘’")
    if not text:
        return None
    labels = _option_labels(options)
    upper = _norm_label(text)
    if len(text) <= 6:
        if labels and upper in labels:
            return upper
        if re.fullmatch(r"[A-ZÅÄÖ]|\d+|X", upper):
            return upper
    match = re.search(
        r"\b(?:alternativ|svar)\s*[:\-.]?\s*([A-Za-zÅÄÖåäö]|\d+|X|x)\b",
        text,
        flags=re.I,
    )
    if match:
        label = _norm_label(match.group(1))
        if not labels or label in labels:
            return label
    match = re.match(r"^\s*([A-Za-zÅÄÖåäö]|\d+|X|x)\s*[\).:\-]\s+", text, flags=re.I)
    if match:
        label = _norm_label(match.group(1))
        if not labels or label in labels:
            return label
    return None


def _map_option_text(value: Any, options: dict[str, str]) -> tuple[str | None, bool]:
    if value is None or not options:
        return None, False
    text = _norm_text(value)
    if not text:
        return None, False
    matches: list[tuple[float, str]] = []
    for label, option_text in options.items():
        option = _norm_text(option_text)
        if not option:
            continue
        if text == option:
            matches.append((1.0, _norm_label(label)))
        elif len(text) >= 16 and len(option) >= 16:
            shorter, longer = (text, option) if len(text) <= len(option) else (option, text)
            if shorter in longer and len(shorter) / len(longer) >= 0.75:
                matches.append((0.94, _norm_label(label)))
    if not matches:
        return None, False
    best = max(score for score, _ in matches)
    labels = {label for score, label in matches if score == best}
    if len(labels) != 1:
        return None, False
    return next(iter(labels)), True


def _split_multi(value: str) -> list[str]:
    text = str(value or "").strip()
    if not text:
        return []
    if re.search(r"[,;/+&]|\boch\b", text, flags=re.I):
        return [
            part for part in re.split(r"\s*(?:[,;/+&]|\boch\b)\s*", text, flags=re.I)
            if part
        ]
    labels = re.findall(
        r"\b(?:alternativ\s*)?([A-Za-zÅÄÖåäö]|\d+|X|x)\b",
        text,
        flags=re.I,
    )
    if len(labels) > 1 and len(text) <= 40:
        return labels
    return [text]


def _normalize_sf(value: Any) -> str:
    label = _norm_label(value)
    if label in {"TRUE", "SANT", "T"}:
        return "S"
    if label in {"FALSE", "FALSKT"}:
        return "F"
    return label


def _canonical_single(value: Any, options: dict[str, str]) -> tuple[Any, bool]:
    if value is None:
        return None, False
    if isinstance(value, list):
        if len(value) != 1:
            return normalize_answer(value), False
        value = value[0]
    if isinstance(value, dict):
        if len(value) == 1:
            return _norm_label(next(iter(value))), False
        return normalize_answer(value), False
    label = _extract_label(value, options)
    if label is not None:
        return label, False
    mapped, used_text = _map_option_text(value, options)
    if mapped is not None:
        return mapped, used_text
    return _norm_text(value), False


def _canonical_multi(value: Any, options: dict[str, str]) -> tuple[Any, bool]:
    if value is None:
        return None, False
    if isinstance(value, dict):
        values = list(value)
    elif isinstance(value, list):
        values = value
    elif isinstance(value, str):
        mapped, used_text = _map_option_text(value, options)
        if mapped is not None:
            return [mapped], used_text
        values = _split_multi(value)
    else:
        values = [value]

    labels: list[str] = []
    used_text = False
    for entry in values:
        label = _extract_label(entry, options)
        if label is None:
            mapped, used = _map_option_text(entry, options)
            if mapped is not None:
                label = mapped
                used_text = used_text or used
        labels.append(label if label is not None else _norm_label(entry))
    return sorted(set(labels)), used_text


def _canonical_true_false(value: Any, options: dict[str, str]) -> tuple[Any, bool]:
    if not isinstance(value, dict):
        return None, False
    rows: dict[str, str] = {}
    used_text = False
    for key, answer in value.items():
        label = _extract_label(key, options)
        if label is None:
            mapped, used = _map_option_text(key, options)
            if mapped is not None:
                label = mapped
                used_text = used_text or used
        rows[label if label is not None else _norm_label(key)] = _normalize_sf(answer)
    return rows, used_text


def _canonical_matching(value: Any) -> tuple[Any, bool]:
    if not isinstance(value, dict):
        return normalize_answer(value), False
    return {
        _norm_label(key): normalize_answer(answer)
        for key, answer in value.items()
    }, False


def _canonical_answer(value: Any, item: dict[str, Any]) -> tuple[Any, bool]:
    qtype = str(item.get("question_type") or "")
    options = item.get("options") or {}
    if not isinstance(options, dict):
        options = {}
    if qtype in {"mcq_single", "cloze_mcq"}:
        return _canonical_single(value, options)
    if qtype == "multi_select":
        return _canonical_multi(value, options)
    if qtype == "true_false":
        return _canonical_true_false(value, options)
    if qtype == "matching":
        return _canonical_matching(value)
    return normalize_answer(value), False


def score_response(raw: str, item: dict[str, Any]) -> dict[str, Any]:
    prediction, parse_ok, json_ok, schema_ok, answer_source = _parse_answer(raw)
    if not parse_ok and isinstance(item.get("options"), dict):
        _, matched = _map_option_text(raw, item["options"])
        if matched:
            prediction, parse_ok, answer_source = raw, True, "option_text"
    gold = gold_answer(item)

    task_prediction, option_text_recovered = (
        _canonical_answer(prediction, item) if parse_ok else (None, False)
    )
    canonical_gold, _ = _canonical_answer(gold, item)
    task_correct = bool(parse_ok and task_prediction == canonical_gold)

    # Strict answer-label accuracy excludes answers recovered from
    # option text, without requiring whole-response JSON/schema compliance.
    strict_correct = bool(task_correct and not option_text_recovered)

    if option_text_recovered:
        answer_source = "option_text"
    return {
        "gold": gold,
        "prediction": task_prediction if parse_ok else None,
        "parse_ok": bool(parse_ok),
        "json_ok": bool(json_ok),
        "schema_ok": bool(schema_ok),
        "task_correct": task_correct,
        "strict_correct": strict_correct,
        "option_text_recovered": bool(option_text_recovered),
        "answer_source": answer_source,
        "scoring_version": SCORING_VERSION,
    }
