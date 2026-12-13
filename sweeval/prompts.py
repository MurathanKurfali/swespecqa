from __future__ import annotations

import re
from typing import Any


PROMPT_VERSION = "swe_specqa_v5"
ANSWER_FORMAT_VERSION = "json_ratt_svar_v1"

EXPERT_PROMPTS = {
    "eu_mcq_se": "Du är expert på svenska EU-kunskapsfrågor och praktisk samhällskunskap.",
    "forarintyg_se": "Du är expert på Förarintyg, navigation, sjövägsregler och svenskt båtliv.",
    "strama_se": "Du är expert på svenska Strama-riktlinjer, antibiotikabehandling och infektionsmedicin.",
    "tolkprov_se": "Du är expert på svensk auktorisationstolkning, tolketik och samhällsterminologi.",
    "umu_lakare_se": "Du är expert på svenska läkarlegitimationsfrågor, klinisk medicin och evidensbaserad vård.",
    "uu_apotekare_se": "Du är expert på svenska apotekarfrågor, farmakologi, farmaci och läkemedelsvetenskap.",
}


def format_options(options: dict[str, str]) -> str:
    return "\n".join(f"{label}. {text}" for label, text in options.items())


def text_answer_instruction(item: dict[str, Any]) -> str:
    qtype = item["question_type"]
    labels = ", ".join(str(label) for label in item.get("options", {}))
    base = 'JSON-objektet ska ha exakt en nyckel: "ratt_svar".'
    if qtype in {"mcq_single", "cloze_mcq"}:
        return f'{base} Värdet för "ratt_svar" ska vara exakt en alternativetikett: {labels}.'
    if qtype == "multi_select":
        if any(re.fullmatch(r"\d+[A-F]", str(label)) for label in item.get("options", {})):
            return (
                f'{base} Värdet för "ratt_svar" ska vara en JSON-lista med exakt '
                f'en sammansatt alternativetikett per numrerad deluppgift. '
                f'Möjliga etiketter: {labels}.'
            )
        return f'{base} Värdet för "ratt_svar" ska vara en JSON-lista med alla korrekta alternativetiketter. Möjliga etiketter: {labels}.'
    if qtype == "true_false":
        return f'{base} Värdet för "ratt_svar" ska vara ett JSON-objekt där varje påståendeetikett mappas till "S" eller "F".'
    if qtype == "matching":
        return f'{base} Värdet för "ratt_svar" ska vara ett JSON-objekt som mappar varje källobjekt till rätt målobjekt.'
    raise ValueError(f"Unsupported question type: {qtype!r}")


def format_text_prompt(item: dict[str, Any], setting: str) -> str:
    blocks = [EXPERT_PROMPTS[item["source"]], "Besvara följande svenska examensfråga."]
    context = str(item.get("context") or "").strip()
    if context:
        blocks.append("kontext:\n" + context)
    blocks.append("fråga:\n" + str(item["question"]).strip())
    if item.get("options"):
        blocks.append("alternativ:\n" + format_options(item["options"]))
    if setting == "text_direct":
        blocks.append(
            "Svara endast med ett giltigt JSON-objekt. Skriv ingen förklaring. "
            + text_answer_instruction(item)
        )
    else:
        blocks.append(
            "Resonera steg för steg innan du svarar. Avsluta alltid med ett "
            "giltigt JSON-objekt på sista raden och skriv inget efter det. "
            + text_answer_instruction(item)
        )
    return "\n\n".join(blocks)


def format_pdf_prompt(item: dict[str, Any], setting: str) -> str:
    blocks = [
        EXPERT_PROMPTS[item["source"]],
        "Läs de bifogade examenssidorna och besvara endast den angivna frågan.",
        f'Synligt frågenummer: {item["question_no"]}',
    ]
    if setting == "pdf_direct":
        blocks.append("Svara endast med ett giltigt JSON-objekt. Skriv ingen förklaring.")
    else:
        blocks.append(
            "Identifiera först den angivna frågan och läs eventuella "
            "svarsalternativ. Resonera sedan steg för steg. Avsluta med ett "
            "giltigt JSON-objekt på sista raden och skriv inget efter det."
        )
    blocks.append(
        'JSON-objektet ska ha exakt en nyckel: "ratt_svar". Använd endast '
        "beteckningar som syns på examenssidan. För en fråga med ett rätt "
        "svar, ange alternativetiketten; om visuella alternativ saknar "
        "etiketter, anta A, B, C, D, E i visuell ordning. För flera rätta "
        "alternativ, ange en JSON-lista med etiketterna. För numrerade "
        "deluppgifter, behåll deluppgiftsnumret i varje etikett, till exempel "
        '["1C", "2D"]. För Sant/Falskt, ange ett JSON-objekt som mappar '
        'varje påståendeetikett till "S" eller "F". För parning, ange ett '
        "JSON-objekt som mappar varje synligt källobjekt till dess målobjekt."
    )
    return "\n\n".join(blocks)
