# BUILD STATUS — Kisan Query Intelligence

Last updated: 2026-11-29

## Phase status

- [x] 0. Dataset audit (`reports/DATASET_AUDIT.md`)
- [x] 1. Project scaffolding (`src/`, `scripts/`, `tests/`, `assets/`)
- [x] 2. Dataset validation (`src/data/validate.py`)
- [x] 3. Cleaning pipeline (`src/preprocessing/pipeline.py`, `spelling.py`)
- [x] 4. Entity gazetteer + extractor (`src/entities/gazetteer.py`)
- [x] 5. Group-aware split (inside classifier training)
- [x] 6. QueryType classifier (`src/classification/model.py`) — LinearSVC, 78.0% acc
- [x] 7. TF-IDF retrieval index (`src/retrieval/tfidf_index.py`) — 42,022 docs
- [x] 8. Multilingual semantic embeddings (`src/retrieval/semantic_index.py`) — 42,022 × 384
- [x] 9. Hybrid retrieval engine (`src/retrieval/engine.py`)
- [x] 10. LDA topics (`src/topics/lda_model.py`) — 12 topics, 61.2s fit
- [x] 11. Analytics aggregates (`src/analytics/aggregate.py`)
- [x] 12. Evaluation runner (`src/evaluation/run_eval.py`) — metrics saved
- [x] 13. WSD demo (`src/wsd/disambiguate.py`) + eval (Lesk 0.68 / contextual 0.92)
- [x] 14. Streamlit app (`app.py` + 8 pages) — design system applied
- [x] 15. README, requirements, .gitignore
- [x] 16. Smoke tests (`tests/test_smoke.py`) — 11/11 pass
- [x] 17. Final app launch verification
- [x] 18. All artifacts verified

## Artifacts present

- models/classifier.joblib (16.43 MB)
- models/classifier_vectorizers.joblib (1.64 MB)
- models/tfidf_index.joblib (47.68 MB)
- models/lda.joblib (0.43 MB)
- models/embeddings.npy (61.56 MB) — multilingual MiniLM, 42,022 × 384
- models/embeddings_meta.json
- reports/metrics/evaluation.json (with semantic metrics)
- reports/metrics/dataset_validation.json
- reports/metrics/wsd_eval.json

## Final measured metrics

- Classification (Linear SVM): accuracy 0.7803, weighted F1 0.7853, macro F1 0.5412 (23 classes, 88,263 train / 12,639 val)
- Retrieval regime A (seen query, exact match): Hit@1 0.9983, MRR 0.9987 (duplicate-detection proxy, 1,198 queries)
- Retrieval regime B (unseen query, same QueryType): TF-IDF P@1 0.55, Hit@5 0.78, MRR 0.6467; Semantic P@1 0.5617, Hit@5 0.755, MRR 0.6444 (600 queries)
- LDA: 12 topics, NPMI coherence -0.1865, fit 61.2s, 60,000 docs
- WSD: Lesk 0.68, contextual 0.92 (25 author-annotated contexts)
- Retrieval latency: 1.42 ms/query (TF-IDF)

## Launch

```bash
python -m streamlit run app.py
```

Open http://localhost:8501. App is currently running with semantic retrieval live.

## Tests

```bash
python -m pytest tests/ -q   # 11 passed
```
