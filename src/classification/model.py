"""QueryType classification: TF-IDF (word + char) + linear model.

Trained on TRAIN only. The template payload is stripped because it leaks the
label (see reports/DATASET_AUDIT.md Â§6.4).
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.preprocessing.pipeline import batch_model_text
from src.utils.config import MIN_CLASS_SUPPORT, MODELS, RANDOM_STATE

OTHER_LABEL = "Other"
MODEL_PATH = MODELS / "classifier.joblib"
VECTORIZER_PATH = MODELS / "classifier_vectorizers.joblib"
META_PATH = MODELS / "classifier_meta.json"


NUMERIC_LABEL = re.compile(r"^\d+$")


def prepare_labels(df: pd.DataFrame) -> tuple[pd.Series, list[str]]:
    """Build the classification target.

    Steps, all documented and reversible:
      1. Purely numeric QueryType values ("187", "3", "5"...) are data-entry
         codes, not semantic classes -> excluded from the label set.
      2. Classes with fewer than MIN_CLASS_SUPPORT rows collapse into "Other".
    """
    raw = df["QueryType_clean"].astype("object")
    valid = raw.notna() & ~raw.astype(str).str.strip().str.match(NUMERIC_LABEL)
    y = raw.where(valid)
    counts = y.dropna().value_counts()
    keep = sorted(counts[counts >= MIN_CLASS_SUPPORT].index)
    y2 = y.where(y.isin(keep), OTHER_LABEL)
    return y2, keep


def labelled_rows(df: pd.DataFrame) -> pd.Series:
    """Boolean mask of rows with a usable (non-numeric, non-null) QueryType."""
    raw = df["QueryType_clean"].astype("object")
    return raw.notna() & ~raw.astype(str).str.strip().str.match(NUMERIC_LABEL)


def build_vectorizers() -> tuple[TfidfVectorizer, TfidfVectorizer]:
    word = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_df=0.6, sublinear_tf=True,
        strip_accents=None, lowercase=False, token_pattern=r"(?u)\b\w+\b",
        max_features=60_000,
    )
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
        lowercase=False, max_features=60_000,
    )
    return word, char


def fit_transform_texts(word, char, texts) -> "np.ndarray":
    return hstack([word.fit_transform(texts), char.fit_transform(texts)]).tocsr()


def transform_texts(word, char, texts):
    return hstack([word.transform(texts), char.transform(texts)]).tocsr()


def train(df: pd.DataFrame, test_size: float = 0.15, verbose: bool = True) -> dict:
    t0 = time.time()
    # Only rows with a usable QueryType label are trainable.
    df = df[labelled_rows(df)].reset_index(drop=True)
    y, keep = prepare_labels(df)

    # Group-aware split: a normalised query must never appear in both sides.
    groups = df["query_norm"].astype(str)
    uniq = pd.Series(groups.unique())
    g_train, g_val = train_test_split(uniq, test_size=test_size,
                                      random_state=RANDOM_STATE)
    tr_mask = groups.isin(set(g_train)).to_numpy()
    va_mask = groups.isin(set(g_val)).to_numpy()

    texts = pd.Series(batch_model_text(df["query_clean"]))
    X_tr_txt, X_va_txt = texts[tr_mask], texts[va_mask]
    y_tr, y_va = y[tr_mask], y[va_mask]

    word, char = build_vectorizers()
    X_tr = fit_transform_texts(word, char, X_tr_txt)
    X_va = transform_texts(word, char, X_va_txt)
    if verbose:
        print(f"[clf] X_tr={X_tr.shape} X_va={X_va.shape} classes={y_tr.nunique()} "
              f"({time.time()-t0:.1f}s)")

    svc = LinearSVC(C=1.0, class_weight="balanced", max_iter=3000,
                    random_state=RANDOM_STATE)
    t1 = time.time()
    svc.fit(X_tr, y_tr)
    if verbose:
        print(f"[clf] LinearSVC fit {time.time()-t1:.1f}s", flush=True)

    # SGD with modified_huber gives genuine predict_proba and trains in seconds.
    # (Multinomial LogisticRegression on 130k features x 31 classes is far too
    #  slow on CPU, so it is deliberately not used here.)
    t1 = time.time()
    sgd = SGDClassifier(
        loss="modified_huber", alpha=1e-6, max_iter=30, tol=1e-4,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
    )
    sgd.fit(X_tr, y_tr)
    if verbose:
        print(f"[clf] SGD fit {time.time()-t1:.1f}s", flush=True)

    from sklearn.metrics import accuracy_score, f1_score
    res = {}
    for name, m in (("linear_svc", svc), ("sgd", sgd)):
        pred = m.predict(X_va)
        res[name] = {
            "accuracy": float(accuracy_score(y_va, pred)),
            "macro_f1": float(f1_score(y_va, pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_va, pred, average="weighted", zero_division=0)),
        }
        if verbose:
            print(f"[clf] {name}: acc={res[name]['accuracy']:.4f} "
                  f"macroF1={res[name]['macro_f1']:.4f} "
                  f"wF1={res[name]['weighted_f1']:.4f}", flush=True)

    best_name = max(res, key=lambda k: res[k]["macro_f1"])

    joblib.dump({"linear_svc": svc, "sgd": sgd}, MODEL_PATH)
    joblib.dump({"word": word, "char": char}, VECTORIZER_PATH)

    meta = {
        "classes": sorted(pd.Series(y_tr).unique().tolist()),
        "n_train": int(tr_mask.sum()),
        "n_val": int(va_mask.sum()),
        "n_features": int(X_tr.shape[1]),
        "min_class_support": MIN_CLASS_SUPPORT,
        "best_model": best_name,
        "validation": res,
        "train_seconds": round(time.time() - t0, 1),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if verbose:
        print(f"[clf] saved -> {MODEL_PATH.name} (best={best_name})")
    return meta


# ------------------------------------------------------------------ inference
_CACHE: dict = {}


def load_models():
    if "clf" in _CACHE:
        return _CACHE["clf"], _CACHE["vec"], _CACHE["meta"]
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Classifier not trained. Run: python -m src.pipelines.train_all")
    clf = joblib.load(MODEL_PATH)
    vec = joblib.load(VECTORIZER_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    _CACHE.update({"clf": clf, "vec": vec, "meta": meta})
    return clf, vec, meta


def predict(text: str, top_k: int = 3) -> dict:
    """Predict QueryType from raw query text. Returns ranked classes + scores."""
    from src.preprocessing.pipeline import preprocess

    clf, vec, meta = load_models()
    p = preprocess(text, keep_template_value=False)
    X = transform_texts(vec["word"], vec["char"], [p.model_text])

    model = clf[meta["best_model"]]
    classes = np.asarray(model.classes_)

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)[0]
        calibrated = True
    else:
        d = model.decision_function(X)
        d = np.atleast_2d(d)[0]
        e = np.exp(d - d.max())
        scores = e / e.sum()
        calibrated = False

    order = np.argsort(-scores)[:top_k]
    return {
        "label": str(classes[order[0]]),
        "confidence": float(scores[order[0]]),
        "calibrated": calibrated,
        "top": [{"label": str(classes[i]), "score": float(scores[i])} for i in order],
        "model_text": p.model_text,
        "is_template": p.is_template,
    }

