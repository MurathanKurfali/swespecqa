from __future__ import annotations

import re
from pathlib import Path


_TRANSLATION = str.maketrans({"å": "a", "ä": "a", "ö": "o", "é": "e", "ü": "u"})


def slug(text: str) -> str:
    text = text.lower().translate(_TRANSLATION)
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", text)).strip("_") or "untitled"


def source_directory(subset: str, year_or_group: str, role: str) -> Path:
    base = Path(slug(subset)) / slug(year_or_group)
    return base if subset == "strama_se" else base / slug(role)
