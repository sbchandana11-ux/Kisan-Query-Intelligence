"""Word sense disambiguation demo: Lesk-style overlap vs contextual similarity.

The dataset has no sense-annotated gold data, so this module never reports
"WSD accuracy" from the corpus. It compares two methods and exposes their
scores; any accuracy number must come from a hand-annotated sample (see
data/samples/wsd_annotated.csv, author-annotated, small, indicative only).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from src.preprocessing.pipeline import STOPWORDS
from src.utils.text import word_tokens


@dataclass
class Sense:
    label: str
    gloss: str
    domain: str  # "agriculture" | "general"


LEXICON: dict[str, list[Sense]] = {
    "blast": [
        Sense("blast_disease",
              "fungal disease of rice and other cereals causing grey green lesions "
              "on leaves and neck, treated with fungicide spray", "agriculture"),
        Sense("blast_explosion",
              "a sudden explosion or loud destructive burst of air or heat", "general"),
    ],
    "rust": [
        Sense("rust_disease",
              "fungal plant disease producing orange brown powdery pustules on "
              "leaves and stems of wheat and other crops", "agriculture"),
        Sense("rust_metal",
              "corrosion of iron and steel forming a reddish brown flaky coating", "general"),
        Sense("rust_colour",
              "a reddish brown colour like iron oxide", "general"),
    ],
    "wilt": [
        Sense("wilt_disease",
              "plant disease where leaves droop and stems lose rigidity because "
              "roots or vascular tissue are damaged by fungus", "agriculture"),
        Sense("wilt_heat",
              "to become limp or drooping because of heat or lack of water", "general"),
    ],
    "borer": [
        Sense("borer_pest",
              "insect larva such as stem borer or fruit borer that tunnels into "
              "plant stems shoots or fruits", "agriculture"),
        Sense("borer_tool",
              "a tool or machine used to make holes in wood or metal", "general"),
    ],
    "rot": [
        Sense("rot_disease",
              "decay of plant tissue such as root rot or fruit rot caused by "
              "fungi or bacteria", "agriculture"),
        Sense("rot_general",
              "organic matter decomposing and becoming soft and decayed", "general"),
    ],
    "smut": [
        Sense("smut_disease",
              "fungal disease of cereals replacing grain with black powdery spore "
              "masses, seed treatment recommended", "agriculture"),
        Sense("smut_dirt",
              "soot or dirt smudge, or obscene language", "general"),
    ],
    "mildew": [
        Sense("mildew_disease",
              "fungal growth appearing as white or grey powder on plant leaves, "
              "powdery mildew or downy mildew", "agriculture"),
        Sense("mildew_damp",
              "a damp stain or mould growth on walls fabric or paper", "general"),
    ],
    "scale": [
        Sense("scale_insect",
              "small sap sucking insect with a shell that clings to plant stems "
              "and leaves and damages crops", "agriculture"),
        Sense("scale_measure",
              "an instrument or system for measuring size weight or amount", "general"),
    ],
    "mite": [
        Sense("mite_pest",
              "tiny eight legged arachnid pest that sucks sap and causes stippling "
              "on crop leaves", "agriculture"),
        Sense("mite_amount",
              "a very small amount or a small coin", "general"),
    ],
    "mosaic": [
        Sense("mosaic_virus",
              "viral plant disease producing mottled light and dark patches on "
              "leaves and stunted growth", "agriculture"),
        Sense("mosaic_art",
              "a picture or pattern made from small coloured pieces of stone glass", "general"),
    ],
    "blight": [
        Sense("blight_disease",
              "plant disease causing rapid browning and death of leaves such as "
              "late blight of potato or bacterial blight", "agriculture"),
        Sense("blight_urban",
              "urban decay or a thing that spoils the quality of an area", "general"),
    ],
    "canker": [
        Sense("canker_disease",
              "necrotic sunken lesion on bark or stem of a tree caused by fungus "
              "or bacteria", "agriculture"),
        Sense("canker_sore",
              "an ulcerous sore in the mouth or ear of an animal", "general"),
    ],
}

AGRI_HINT = {
    "crop", "plant", "leaf", "leaves", "field", "farmer", "spray", "fungicide",
    "pesticide", "dose", "acre", "yield", "grain", "stem", "root", "fruit",
    "soil", "seed", "harvest", "irrigation", "kheti", "fasal", "rog", "upchar",
    "paddy", "wheat", "rice", "cotton", "tomato", "potato", "sugarcane", "mango",
}


def _content(text: str) -> list[str]:
    return [w for w in word_tokens(text.lower())
            if w not in STOPWORDS and len(w) > 2]


def lesk_scores(context: str) -> dict[str, list[dict]]:
    """Classic Lesk: overlap between context words and sense gloss words.

    Scores are normalised by sqrt(gloss length) to avoid favouring long glosses.
    An agricultural-context bonus is added when the context contains farm terms,
    which is the domain-aware variant of Lesk.
    """
    ctx = set(_content(context))
    agri_ctx = bool(ctx & AGRI_HINT)
    out: dict[str, list[dict]] = {}
    for term, senses in LEXICON.items():
        if term not in context.lower():
            continue
        rows = []
        for s in senses:
            g = set(_content(s.gloss))
            overlap = ctx & g
            base = len(overlap) / math.sqrt(max(len(g), 1))
            bonus = 0.0
            if agri_ctx and s.domain == "agriculture":
                bonus = 0.15
            rows.append({
                "sense": s.label,
                "gloss": s.gloss,
                "domain": s.domain,
                "overlap": sorted(overlap),
                "score": round(base + bonus, 4),
            })
        rows.sort(key=lambda r: -r["score"])
        out[term] = rows
    return out


def contextual_scores(context: str) -> dict[str, list[dict]]:
    """Cosine similarity between context and each sense gloss.

    Uses the multilingual sentence-transformer when available; falls back to
    TF-IDF character n-gram cosine so the feature still works offline.
    """
    from src.retrieval import semantic_index

    terms = [t for t in LEXICON if t in context.lower()]
    if not terms:
        return {}

    model = semantic_index.load_model()
    out: dict[str, list[dict]] = {}

    if model is not None:
        glosses = [s.gloss for t in terms for s in LEXICON[t]]
        vecs = model.encode([context] + glosses, normalize_embeddings=True,
                            show_progress_bar=False, convert_to_numpy=True)
        q = vecs[0]
        sims = vecs[1:] @ q
        i = 0
        for term in terms:
            rows = []
            for s in LEXICON[term]:
                rows.append({
                    "sense": s.label, "gloss": s.gloss, "domain": s.domain,
                    "score": round(float(sims[i]), 4),
                })
                i += 1
            rows.sort(key=lambda r: -r["score"])
            out[term] = rows
        out["_method"] = "sentence-transformer cosine"  # type: ignore[assignment]
        return out

    # ---- fallback: char TF-IDF cosine
    from sklearn.feature_extraction.text import TfidfVectorizer
    glosses, index = [], []
    for term in terms:
        for s in LEXICON[term]:
            glosses.append(s.gloss)
            index.append((term, s))
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    M = vec.fit_transform(glosses + [context])
    from sklearn.metrics.pairwise import cosine_similarity
    sims = cosine_similarity(M[-1], M[:-1]).ravel()
    for (term, s), sc in zip(index, sims):
        out.setdefault(term, []).append({
            "sense": s.label, "gloss": s.gloss, "domain": s.domain,
            "score": round(float(sc), 4),
        })
    for term in terms:
        out[term].sort(key=lambda r: -r["score"])
    out["_method"] = "char TF-IDF cosine (fallback)"  # type: ignore[assignment]
    return out


def disambiguate(context: str) -> dict:
    """Run both methods and report agreement."""
    lesk = lesk_scores(context)
    ctx = contextual_scores(context)
    method = ctx.pop("_method", "unknown") if "_method" in ctx else "unknown"

    terms = sorted(set(lesk) | set(ctx))
    comparison = []
    for t in terms:
        l = lesk.get(t, [])
        c = ctx.get(t, [])
        comparison.append({
            "term": t,
            "lesk_best": l[0]["sense"] if l else None,
            "lesk_score": l[0]["score"] if l else None,
            "contextual_best": c[0]["sense"] if c else None,
            "contextual_score": c[0]["score"] if c else None,
            "agree": bool(l and c and l[0]["sense"] == c[0]["sense"]),
            "lesk_ranking": l,
            "contextual_ranking": c,
        })
    return {
        "context": context,
        "contextual_method": method,
        "terms": comparison,
        "agreement": (sum(x["agree"] for x in comparison) / len(comparison)
                      if comparison else None),
    }


def ambiguous_terms_in(text: str) -> list[str]:
    low = text.lower()
    return [t for t in LEXICON if re.search(rf"(?<![a-z]){t}(?![a-z])", low)]
