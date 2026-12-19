"""Curated spelling normalisation.

Every entry here was observed in the dataset during the audit
(see reports/DATASET_AUDIT.md §5.6). Ambiguous edit-distance-1 pairs
(drip/drop, apply/apple, post/pest) are deliberately NOT corrected.
"""
from __future__ import annotations

import re

# ------------------------------------------------------------------ tokens
# Observed misspellings -> canonical form. Applied on whole tokens only.
SPELLING_MAP: dict[str, str] = {
    # query-domain typos
    "informetion": "information",
    "infarmetion": "information",
    "informtion": "information",
    "informaton": "information",
    "informaion": "information",
    "forecast": "forecast",
    "forcast": "forecast",
    "forcasting": "forecasting",
    "weathr": "weather",
    "wether": "weather",
    "wheather": "weather",
    "wheather": "weather",
    "wether": "weather",
    "vareity": "variety",
    "varity": "variety",
    "varities": "varieties",
    "controle": "control",
    "controll": "control",
    "managment": "management",
    "fertiliser": "fertilizer",
    "fertilisers": "fertilizers",
    "nutient": "nutrient",
    "nutrients": "nutrients",
    "irigation": "irrigation",
    "irrigaton": "irrigation",
    "sugestion": "suggestion",
    "suggetion": "suggestion",
    "precausion": "precaution",
    "precaution": "precaution",
    # pests
    "thirips": "thrips",
    "caterpiller": "caterpillar",
    "catterpiller": "caterpillar",
    "whitefly": "white fly",
    "whiteflies": "white fly",
    "mealybug": "mealy bug",
    "stem_borer": "stem borer",
    "stemborer": "stem borer",
    "leafhopper": "leaf hopper",
    # crops / romanised
    "kisaan": "kisan",
    "kisann": "kisan",
    "jankari": "jankari",
    "janakari": "jankari",
    "jankaree": "jankari",
    "genhu": "gehu",
    "gehun": "gehu",
    "gwar": "guar",
    "sarso": "sarson",
    "mausum": "mausam",
    "fasal": "fasal",
    "keet": "keet",
    "rog": "rog",
    # places / units
    "distt": "district",
    "dist": "district",
    "govt": "government",
    "acer": "acre",
    "ltr": "litre",
    "litle": "litre",
    "lit": "litre",
    "gm": "gram",
    "grm": "gram",
    "kg": "kg",
}

# Multi-word / phrase level normalisations (applied before token map).
PHRASE_MAP: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bwhite\s+fly\b"), "white fly"),
    (re.compile(r"\bstem\s+borer\b"), "stem borer"),
    (re.compile(r"\bfruit\s+fly\b"), "fruit fly"),
    (re.compile(r"\bleaf\s+spot\b"), "leaf spot"),
    (re.compile(r"\bdamping\s+off\b"), "damping off"),
    (re.compile(r"\bpowdery\s+mildew\b"), "powdery mildew"),
    (re.compile(r"\bdowny\s+mildew\b"), "downy mildew"),
    (re.compile(r"\bpm\s+kisan\b"), "pm kisan"),
    (re.compile(r"\bkisan\s+samman\s+nidhi\b"), "kisan samman nidhi"),
]

# Romanised-Hindi -> English glossary used to make queries retrievable
# across the English/transliteration divide. Deliberately conservative.
TRANSLIT_GLOSS: dict[str, str] = {
    "mausam": "weather",
    "jankari": "information",
    "kheti": "farming",
    "fasal": "crop",
    "rog": "disease",
    "keet": "insect",
    "khad": "fertilizer",
    "beej": "seed",
    "sinchai": "irrigation",
    "upchar": "treatment",
    "upay": "remedy",
    "labh": "benefit",
    "yojana": "scheme",
    "mandi": "market",
    "bhav": "price",
    "gehu": "wheat",
    "dhan": "paddy",
    "makka": "maize",
    "sarson": "mustard",
    "kapas": "cotton",
    "ganna": "sugarcane",
    "moong": "green gram",
    "chana": "gram",
    "arhar": "pigeon pea",
    "bajra": "pearl millet",
    "jwar": "sorghum",
    "batao": "tell",
    "bataye": "tell",
    "kaise": "how",
    "kya": "what",
    "kab": "when",
    "kahan": "where",
}

_TOKEN_RE = re.compile(r"[a-z]+")


def normalize_spelling(text: str) -> str:
    """Apply phrase then token spelling normalisation to lowercased text."""
    if not isinstance(text, str):
        return ""
    out = text.lower()
    for pat, rep in PHRASE_MAP:
        out = pat.sub(rep, out)

    def _fix(m: re.Match) -> str:
        w = m.group(0)
        return SPELLING_MAP.get(w, w)

    return _TOKEN_RE.sub(_fix, out)


def expand_translit(text: str) -> str:
    """Append English glosses for recognised romanised-Hindi tokens."""
    if not isinstance(text, str):
        return ""
    toks = _TOKEN_RE.findall(text.lower())
    extra = [TRANSLIT_GLOSS[t] for t in toks if t in TRANSLIT_GLOSS]
    if not extra:
        return text
    return text + " " + " ".join(extra)


def spelling_fixes_applied(raw: str, cleaned: str) -> list[tuple[str, str]]:
    """Report which spelling rules actually fired (for UI explanation)."""
    if not isinstance(raw, str) or not isinstance(cleaned, str):
        return []
    raw_toks = set(_TOKEN_RE.findall(raw.lower()))
    fixed = set(_TOKEN_RE.findall(cleaned.lower()))
    hits = []
    for w in raw_toks:
        canon = SPELLING_MAP.get(w)
        if canon and canon != w and canon in fixed:
            hits.append((w, canon))
    return sorted(set(hits))
