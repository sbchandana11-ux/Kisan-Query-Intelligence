"""Classical vs embedding-based classification comparison.

Reuses the precomputed multilingual MiniLM embeddings (no new model download).
Each training row is mapped to its query's embedding via the deduplicated index.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import ensure_processed, ensure_query_index
from src.classification.model import labelled_rows
from src.utils.config import METRICS, RANDOM_STATE

MODEL_PATH = ROOT / "models" / "embedding_classifier.joblib"
META_PATH = METRICS / "classification_comparison.json"


def main():
    t0 = time.time()
    train = ensure_processed("train")
    train = train[labelled_rows(train)].reset_index(drop=True)
    train = train.sample(min(5000, len(train)), random_state=RANDOM_STATE)
    idx = ensure_query_index(train)
    norm2pos = {n: i for i, n in enumerate(idx["query_norm"])}
    E = np.load(ROOT / "models" / "embeddings.npy")  # (n_index, 384)

    # map each training row to its embedding
    positions = train["query_norm"].map(norm2pos)
    valid = positions.notna()
    train = train[valid].reset_index(drop=True)
    positions = positions[valid].astype(int).to_numpy()
    X = E[positions].astype("float32")
    y = train["QueryType_clean"].astype(str).to_numpy()

    print(f"[emb-clf] X={X.shape} classes={len(set(y))}")

    groups = train["query_norm"].astype(str).to_numpy()
    uniq = np.unique(groups)
    g_tr, g_va = train_test_split(uniq, test_size=0.15, random_state=RANDOM_STATE)
    tr_mask = np.isin(groups, g_tr)
    va_mask = np.isin(groups, g_va)

    Xtr, Xva = X[tr_mask], X[va_mask]
    ytr, yva = y[tr_mask], y[va_mask]

    t1 = time.time()
    clf = SGDClassifier(loss="modified_huber", alpha=1e-5, max_iter=3, tol=1e-2,
                        class_weight="balanced", random_state=RANDOM_STATE)
    clf.fit(Xtr, ytr)
    print(f"[emb-clf] fit {time.time()-t1:.1f}s")

    pred = clf.predict(Xva)
    res = {
        "model": "Embeddings (multilingual MiniLM) + Logistic Regression",
        "accuracy": float(accuracy_score(yva, pred)),
        "macro_f1": float(f1_score(yva, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(yva, pred, average="weighted", zero_division=0)),
        "n_train": int(tr_mask.sum()),
        "n_val": int(va_mask.sum()),
        "n_features": int(X.shape[1]),
        "train_seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(res, indent=2))

    # classical numbers from the existing meta
    clf_meta = json.loads((ROOT / "models" / "classifier_meta.json").read_text(encoding="utf-8"))
    classical = clf_meta["validation"][clf_meta["best_model"]]
    comparison = {
        "classical": {
            "model": "TF-IDF + Linear SVM",
            "accuracy": classical["accuracy"],
            "macro_f1": classical["macro_f1"],
            "weighted_f1": classical["weighted_f1"],
        },
        "embedding": res,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    joblib.dump(clf, MODEL_PATH)
    META_PATH.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(f"\nSaved {META_PATH}")


if __name__ == "__main__":
    main()
