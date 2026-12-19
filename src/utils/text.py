"""Text utilities shared across the project: PII masking, normalisation, tokens."""
from __future__ import annotations

import html
import re
import unicodedata

# ------------------------------------------------------------------ PII
_PII_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(?<!\d)(\+?91[-\s]?)?([6-9]\d{4})\d{5}(?!\d)"), r"\1\2XXXXX"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<EMAIL>"),
    (re.compile(r"https?://\S+|www\.\S+"), "<URL>"),
    (re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)"), "<ID-12DIGIT>"),
]


def mask_pii(text: str) -> str:
    """Mask phone numbers, e-mails, URLs and 12-digit ID-like strings."""
    if not isinstance(text, str):
        return ""
    for pat, rep in _PII_PATTERNS:
        text = pat.sub(rep, text)
    return text


def has_pii(text: str) -> bool:
    if not isinstance(text, str):
        return False
    return any(p.search(text) for p, _ in _PII_PATTERNS)


# ------------------------------------------------------------------ normalise
_WS = re.compile(r"[\s\u00a0\u200b]+")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_whitespace(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = _CTRL.sub(" ", text)
    text = text.replace("\t", " ").replace("\r", " ").replace("\n", " ")
    return _WS.sub(" ", text).strip()


def clean_text(text: str) -> str:
    """Full surface clean: HTML entities, unicode form, whitespace."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)                      # &#2332; -> ज
    text = unicodedata.normalize("NFKC", text)      # width/compat forms
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2026", "...")
    return clean_whitespace(text)


_PUNCT_KEEP = re.compile(r"[^a-z0-9\u0900-\u097f\u0a80-\u0aff\u0b80-\u0bff"
                         r"\u0c00-\u0c7f\u0c80-\u0cff\u0d00-\u0d7f"
                         r"\u0980-\u09ff\u0a00-\u0a7f\s%/.]")


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation (keep %, /, . for doses), collapse space."""
    text = clean_text(text).lower()
    text = _PUNCT_KEEP.sub(" ", text)
    return clean_whitespace(text)


_WORD = re.compile(r"[a-z]+")
_ALNUM = re.compile(r"[a-z0-9]+")


def word_tokens(text: str) -> list[str]:
    return _WORD.findall(text or "")


def alnum_tokens(text: str) -> list[str]:
    return _ALNUM.findall((text or "").lower())


def truncate(text: str, n: int = 240) -> str:
    if not isinstance(text, str):
        return ""
    text = clean_whitespace(text)
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def script_of(text: str) -> str:
    """Coarse script label for a string (used for language/script display)."""
    ranges = {
        "Devanagari": (0x0900, 0x097F),
        "Bengali": (0x0980, 0x09FF),
        "Gurmukhi": (0x0A00, 0x0A7F),
        "Gujarati": (0x0A80, 0x0AFF),
        "Odia": (0x0B00, 0x0B7F),
        "Tamil": (0x0B80, 0x0BFF),
        "Telugu": (0x0C00, 0x0C7F),
        "Kannada": (0x0C80, 0x0CFF),
        "Malayalam": (0x0D00, 0x0D7F),
    }
    counts: dict[str, int] = {}
    latin = 0
    for ch in text or "":
        cp = ord(ch)
        if 0x41 <= cp <= 0x7A or 0xC0 <= cp <= 0x24F:
            latin += 1
            continue
        for name, (lo, hi) in ranges.items():
            if lo <= cp <= hi:
                counts[name] = counts.get(name, 0) + 1
                break
    if not counts:
        return "Latin" if latin else "None"
    dominant = max(counts, key=counts.get)
    if latin > counts[dominant]:
        return f"Latin+{dominant}"
    return dominant


HINGLISH_MARKERS = {
    "kya", "hai", "hain", "kaise", "kaisa", "kab", "kahan", "ke", "ki", "ka",
    "karna", "krna", "kare", "kar", "aur", "nahi", "nahin", "batao", "bataye",
    "jankari", "mausam", "kheti", "fasal", "rog", "keet", "khad", "beej",
    "sinchai", "upchar", "upay", "labh", "yojana", "mandi", "bhav",
}


def looks_hinglish(text: str) -> bool:
    toks = set(word_tokens(normalize_text(text)))
    return len(toks & HINGLISH_MARKERS) > 0
