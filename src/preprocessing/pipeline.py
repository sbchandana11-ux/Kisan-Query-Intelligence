"""Reusable preprocessing pipeline.

Produces three views of every query and never mutates the original:
    original  -> untouched input
    cleaned   -> HTML-unescaped, unicode-normalised, whitespace-collapsed
    normalised-> lowercased, punctuation-light, spelling-corrected, templated
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.data.loader import mask_template
from src.preprocessing.spelling import (expand_translit, normalize_spelling,
                                        spelling_fixes_applied)
from src.utils.text import (clean_text, looks_hinglish, normalize_text,
                            script_of, word_tokens)

STOPWORDS = set("""
a an the is are was were be been being of in on at to for from by with about
regarding and or not no do does did can could will would should may might
please plz tell me my i we you your what which how when where why info
information query asked asking ask farmer sir madam kindly give need want
know any some this that these those it its as if then than there here also
""".split())


@dataclass
class ProcessedQuery:
    original: str
    cleaned: str
    normalised: str
    model_text: str
    template_value: str | None = None
    is_template: bool = False
    is_corrupt: bool = False
    is_hinglish: bool = False
    script: str = "Latin"
    tokens: list[str] = field(default_factory=list)
    spelling_fixes: list[tuple[str, str]] = field(default_factory=list)

    @property
    def length(self) -> int:
        return len(self.normalised)


def preprocess(text: str, expand_gloss: bool = True,
               keep_template_value: bool = True) -> ProcessedQuery:
    """Full cleaning pipeline for a single query.

    keep_template_value=False is required for classification, because the
    template payload ("Farmer asked query on Weather") is a direct leak of
    the QueryType target.
    """
    original = text if isinstance(text, str) else ""

    cleaned = clean_text(original)
    masked, tpl = mask_template(cleaned)
    if tpl is not None and not keep_template_value:
        masked = "template"

    # destroyed non-ASCII shows up as runs of '?'
    qmarks = cleaned.count("?")
    letters = len(re.sub(r"[^A-Za-z0-9]", "", cleaned))
    corrupt = (qmarks / max(qmarks + letters, 1)) > 0.5 or len(cleaned.strip()) < 3

    normalised = normalize_text(masked)
    normalised = normalize_spelling(normalised)

    model_text = expand_translit(normalised) if expand_gloss else normalised

    return ProcessedQuery(
        original=original,
        cleaned=cleaned,
        normalised=normalised,
        model_text=model_text,
        template_value=tpl,
        is_template=tpl is not None,
        is_corrupt=corrupt,
        is_hinglish=looks_hinglish(normalised),
        script=script_of(cleaned),
        tokens=word_tokens(model_text),
        spelling_fixes=spelling_fixes_applied(cleaned, normalised),
    )


def content_tokens(text: str) -> list[str]:
    """Tokens minus stopwords, for topic modelling and keyword display."""
    return [t for t in word_tokens(text) if t not in STOPWORDS and len(t) > 2]


def batch_model_text(series, keep_template_value: bool = False) -> list[str]:
    """Vectorised equivalent of preprocess(...).model_text for a column.

    keep_template_value=False (default) removes the template payload, which
    would otherwise leak the QueryType label into the features.
    """
    out = []
    for t in series:
        c = clean_text(t)
        m, tpl = mask_template(c)
        if tpl is not None and not keep_template_value:
            m = "__template__"
        n = normalize_spelling(normalize_text(m))
        out.append(expand_translit(n))
    return out
