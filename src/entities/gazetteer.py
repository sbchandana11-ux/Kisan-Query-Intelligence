"""Agricultural gazetteers.

Crop vocabulary is derived from the dataset's own `Crop` column (so it reflects
what the corpus actually talks about). Pest / disease / fertilizer / symptom
vocabularies are curated, because the dataset has no such structured column.

All extraction built on this is KEYWORD-BASED, not a supervised NER model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

# ------------------------------------------------------------------ pests
PESTS: dict[str, list[str]] = {
    "Aphid": ["aphid", "aphids", "lice", "louse", "mahu", "chepa"],
    "Thrips": ["thrips", "thirips", "thrip"],
    "Whitefly": ["whitefly", "white fly", "safed makkhi"],
    "Jassid": ["jassid", "leafhopper", "leaf hopper", "hopper"],
    "Bollworm": ["bollworm", "boll worm", "sundi", "pink bollworm", "american bollworm"],
    "Armyworm": ["armyworm", "army worm", "fall armyworm", "laskya"],
    "Cutworm": ["cutworm", "cut worm", "katar"],
    "Stem borer": ["stem borer", "stemborer", "tana borer", "shoot borer", "dead heart"],
    "Fruit borer": ["fruit borer", "pod borer", "phal borer"],
    "Leaf folder": ["leaf folder", "leaf roller", "leaf webber"],
    "Caterpillar": ["caterpillar", "caterpiller", "catterpiller", "larva", "larvae", "sundi"],
    "Mite": ["mite", "mites", "mite attack", "red spider", "spider mite"],
    "Mealybug": ["mealybug", "mealy bug", "mealy bugs"],
    "Termite": ["termite", "termites", "deemak", "white ant"],
    "Locust": ["locust", "tiddi", "grasshopper", "grass hopper"],
    "Weevil": ["weevil", "ghun", "snout beetle"],
    "Nematode": ["nematode", "nematodes", "root knot", "sunn hemp"],
    "Rodent": ["rat", "rats", "rodent", "mouse", "mice", "chuha"],
    "Sucking pest": ["sucking pest", "sucking pests", "sucking insect", "ras chusak"],
    "Scale insect": ["scale insect", "scales"],
    "Beetle": ["beetle", "beetles", "bettle", "grub", "grubs"],
    "Bug": ["bug", "bugs", "stink bug", "mirid"],
}

# ------------------------------------------------------------------ diseases
DISEASES: dict[str, list[str]] = {
    "Blight": ["blight", "bacterial blight", "late blight", "early blight", "jhulsa"],
    "Rust": ["rust", "rusts", "gerua", "leaf rust", "yellow rust", "brown rust"],
    "Wilt": ["wilt", "wilting", "wilted", "murjhana", "fusarium wilt"],
    "Rot": ["rot", "rots", "root rot", "stem rot", "fruit rot", "bud rot", "sad"],
    "Powdery mildew": ["powdery mildew", "mildew", "safed phaphundi", "chhain"],
    "Downy mildew": ["downy mildew"],
    "Smut": ["smut", "kandua", "loose smut", "covered smut"],
    "Mosaic": ["mosaic", "mosaic virus", "tobacco mosaic"],
    "Leaf spot": ["leaf spot", "leaf spots", "tikka", "blotch", "alternaria"],
    "Anthracnose": ["anthracnose"],
    "Canker": ["canker"],
    "Damping off": ["damping off", "damping"],
    "Yellowing": ["yellowing", "yellow leaves", "leaf yellowing", "peela", "pili"],
    "Chlorosis": ["chlorosis", "chlorotic"],
    "Dieback": ["dieback", "die back", "sookh"],
    "Virus": ["virus", "viral", "viroid"],
    "Fungal": ["fungus", "fungal", "fungi"],
    "Bacterial": ["bacterial", "bacteria"],
    "Nematode damage": ["root knot nematode", "nematode damage"],
}

# ------------------------------------------------------------------ inputs
FERTILIZERS: dict[str, list[str]] = {
    "Urea": ["urea", "yurea"],
    "DAP": ["dap", "di ammonium phosphate", "diammonium phosphate"],
    "MOP": ["mop", "muriate of potash", "potash", "potassium chloride"],
    "SSP": ["ssp", "single super phosphate"],
    "NPK": ["npk", "npk 19 19 19", "19:19:19"],
    "Zinc sulphate": ["zinc sulphate", "zinc sulfate", "zinc"],
    "Boron": ["boron", "borax"],
    "Vermicompost": ["vermicompost", "vermi compost", "vermiculture"],
    "FYM": ["fym", "farm yard manure", "cow dung", "gobar"],
    "Bio-fertilizer": ["bio fertilizer", "bio-fertilizer", "azotobacter", "rhizobium", "psb"],
    "Micronutrient": ["micronutrient", "micronutrients", "micro nutrient"],
    "Gypsum": ["gypsum"],
}

# ------------------------------------------------------------------ symptoms
SYMPTOMS: dict[str, list[str]] = {
    "Yellow leaves": ["yellow leaves", "yellowing", "leaves turning yellow", "peela patta"],
    "Leaf curling": ["leaf curl", "leaf curling", "curling", "mudna", "murhna"],
    "Wilting": ["wilting", "wilted", "drooping", "murjha"],
    "Holes in leaves": ["holes in leaves", "holes", "chewed leaves", "eaten leaves"],
    "Spots on leaves": ["spots", "spot", "leaf spot", "black spots", "brown spots"],
    "Stunted growth": ["stunted", "stunted growth", "slow growth", "poor growth", "nanha"],
    "White powder": ["white powder", "white layer", "powder on leaves"],
    "Drying": ["drying", "dried", "dry leaves", "sukha"],
    "Fruit drop": ["fruit drop", "dropping", "flower drop", "girna"],
    "Stem damage": ["stem damage", "stem cut", "bore in stem"],
}

# ------------------------------------------------------------------ stages
STAGES: dict[str, list[str]] = {
    "Sowing": ["sowing", "sow", "buvai", "boai", "planting", "transplanting", "nursery"],
    "Germination": ["germination", "germinate", "ankur", "sprout"],
    "Vegetative": ["vegetative", "growth stage", "tillering", "branching"],
    "Flowering": ["flowering", "flower", "blossom", "phool"],
    "Fruiting": ["fruiting", "pod formation", "fruit setting", "grain filling"],
    "Harvest": ["harvest", "harvesting", "katayi", "cutting"],
}

SEASON_WORDS = {
    "KHARIF": ["kharif", "kharif season", "monsoon crop"],
    "RABI": ["rabi", "rabi season", "winter crop"],
    "JAYAD": ["jayad", "zaid", "summer crop"],
}

# Crop aliases that the dataset labels do not spell out.
CROP_ALIASES: dict[str, list[str]] = {
    "Paddy (Dhan)": ["paddy", "dhan", "rice", "chawal", "dhana"],
    "Wheat": ["wheat", "gehu", "gehun", "genhu", "kanak"],
    "Cotton (Kapas)": ["cotton", "kapas", "narma"],
    "Maize (Makka)": ["maize", "makka", "corn", "makai", "bhutta"],
    "Sugarcane (Noble Cane)": ["sugarcane", "ganna", "cane"],
    "Mustard": ["mustard", "sarson", "sarso", "rai"],
    "Groundnut (pea nut/mung phalli)": ["groundnut", "peanut", "mung phalli", "moongphali"],
    "Green Gram (Moong Bean/ Moong)": ["green gram", "moong", "mung", "mung bean"],
    "Black Gram (urd bean)": ["black gram", "urad", "urd", "urad dal"],
    "Bengal Gram (Gram/Chick Pea/Kabuli/Chana)": ["bengal gram", "chana", "gram", "chickpea", "chick pea"],
    "Pigeon pea (red gram/arhar/tur)": ["pigeon pea", "arhar", "tur", "toor", "red gram"],
    "Pearl Millet (Bajra/Bulrush Millet/Spiked Millet)": ["bajra", "pearl millet", "bajara"],
    "Sorghum (Jowar/Great Millet)": ["jowar", "sorghum", "jwar"],
    "Onion": ["onion", "pyaz", "kanda"],
    "Potato": ["potato", "aloo", "aalu"],
    "Tomato": ["tomato", "tamatar"],
    "Brinjal": ["brinjal", "eggplant", "baingan", "bhanta"],
    "Chillies": ["chilli", "chili", "chilly", "mirch", "mirchi"],
    "Bhindi(Okra/Ladysfinger)": ["bhindi", "okra", "lady finger", "ladyfinger"],
    "Soybean (bhat)": ["soybean", "soya", "soyabean", "bhat"],
    "Mango": ["mango", "aam"],
    "Banana": ["banana", "kela"],
    "Coconut": ["coconut", "nariyal", "copra"],
    "Guar": ["guar", "gwar", "cluster bean"],
    "Sesame (Gingelly/Til)/Sesamum": ["sesame", "til", "gingelly"],
    "Cucumber": ["cucumber", "kheera", "khira"],
    "Bovine(Cow,Buffalo)": ["cow", "buffalo", "cattle", "bovine", "gai", "bhains"],
}

_ALL_GROUPS: dict[str, dict[str, list[str]]] = {
    "pest": PESTS,
    "disease": DISEASES,
    "fertilizer": FERTILIZERS,
    "symptom": SYMPTOMS,
    "stage": STAGES,
}


def _compile(terms: list[str]) -> re.Pattern:
    # longest first so "white fly" wins over "fly"
    ordered = sorted({t.lower() for t in terms}, key=len, reverse=True)
    return re.compile(r"(?<![a-z])(" + "|".join(map(re.escape, ordered)) + r")(?![a-z])")


_COMPILED = {
    group: {canon: _compile(terms) for canon, terms in table.items()}
    for group, table in _ALL_GROUPS.items()
}


def build_crop_gazetteer(crop_values) -> dict[str, re.Pattern]:
    """Build crop matcher from dataset Crop labels + curated aliases."""
    out: dict[str, re.Pattern] = {}
    labels = {str(c) for c in pd.Series(crop_values).dropna().unique()}
    for label in labels:
        if label.lower() in {"others", "other"}:
            continue
        aliases = list(CROP_ALIASES.get(label, []))
        head = re.split(r"[\(\[]", label)[0].strip()
        if head:
            aliases.append(head.lower())
        aliases.append(label.lower())
        pat = _compile([a for a in aliases if len(a) > 2])
        out[label] = pat
    # curated aliases whose canonical label may not exist verbatim
    for label, aliases in CROP_ALIASES.items():
        if label not in out and any(label == l for l in labels):
            out[label] = _compile(aliases)
    return out


@dataclass
class Entity:
    text: str
    canonical: str
    kind: str
    start: int
    end: int


def extract_entities(text: str, crop_patterns: dict[str, re.Pattern] | None = None,
                     max_per_kind: int = 6) -> list[Entity]:
    """Keyword/phrase extraction. Returns non-overlapping matches per kind."""
    if not isinstance(text, str) or not text.strip():
        return []
    low = text.lower()
    found: list[Entity] = []

    for label, pat in (crop_patterns or {}).items():
        m = pat.search(low)
        if m:
            found.append(Entity(m.group(0), label, "crop", m.start(), m.end()))

    for group, table in _COMPILED.items():
        hits: list[Entity] = []
        for canon, pat in table.items():
            for m in pat.finditer(low):
                hits.append(Entity(m.group(0), canon, group, m.start(), m.end()))
        # keep longest match per span to avoid nested duplicates
        hits.sort(key=lambda e: (-(e.end - e.start), e.start))
        taken: list[Entity] = []
        for h in hits:
            if any(not (h.end <= t.start or h.start >= t.end) for t in taken):
                continue
            taken.append(h)
            if len(taken) >= max_per_kind:
                break
        found.extend(taken)

    # de-duplicate crops by canonical label
    seen: set[tuple[str, str]] = set()
    uniq: list[Entity] = []
    for e in sorted(found, key=lambda x: x.start):
        key = (e.kind, e.canonical)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(e)
    return uniq


def entity_summary(entities: list[Entity]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for e in entities:
        out.setdefault(e.kind, [])
        if e.canonical not in out[e.kind]:
            out[e.kind].append(e.canonical)
    return out
