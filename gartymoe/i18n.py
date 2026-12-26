"""Language of the texts shown to the user. Both versions of a text stand where it is used: tr(French, English)."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

LANGUAGES = {"fr": "Français", "en": "English"}
SETTINGS = "reglages.json"
_current = ""


def system_language() -> str:
    """French on a French system, English everywhere else."""
    if os.name == "nt":
        try:
            return "fr" if ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 0x0C else "en"
        except (AttributeError, OSError):
            return "en"
    name = next((v for k in ("LC_ALL", "LC_MESSAGES", "LANG") if (v := os.environ.get(k))), "")
    return "fr" if name.lower().startswith("fr") else "en"


def set_language(name: str) -> None:
    global _current
    _current = name if name in LANGUAGES else system_language()


def load(folder: str | Path) -> None:
    """GARTYMOE_LANG first, then the choice of the user, then the language of the system."""
    try:
        saved = json.loads((Path(folder) / SETTINGS).read_text(encoding="utf-8")).get("language", "")
    except (OSError, ValueError, AttributeError):
        saved = ""
    set_language(os.environ.get("GARTYMOE_LANG") or saved)


def language() -> str:
    if not _current:
        set_language(os.environ.get("GARTYMOE_LANG", ""))
    return _current


def tr(french: str, english: str) -> str:
    return french if language() == "fr" else english


def number(x: float, digits: int = 1) -> str:
    text = f"{x:.{digits}f}"
    return text.replace(".", ",") if language() == "fr" else text


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", tr(" ", ","))
