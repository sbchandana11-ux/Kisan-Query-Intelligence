# Kisan Query Intelligence

**AI-powered agricultural query understanding and knowledge discovery**
*Multilingual NLP for farmer query understanding, knowledge retrieval and agricultural trend discovery *

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikit-learn&logoColor=white)
![CPU only](https://img.shields.io/badge/CPU--only-ARM64-1F7A5C)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---
  ## 📸 Project Screenshots
### System Dashboard
![Kisan-Query-Intelligence Dashboard](dashboard(2).png)
## 1. Overview

Kisan Query Intelligence turns 109,500 **real Kisan Call Centre (KCC) records** into a multilingual NLP system that:

- understands a farmer's query (English or romanised Hindi),
- classifies its topic,
- extracts crops, pests, diseases, fertilizers and symptoms,
- retrieves similar past queries and their historical answers,
- discovers topics with LDA,
- surfaces agricultural trends from call metadata.

It is built entirely on free, open-source tooling and runs on a normal student laptop (CPU only, no GPU, no paid API).

## 2. Problem statement

Farmer queries arrive at KCCs in free text, in mixed languages, with inconsistent spelling and missing labels. District officers and researchers need to (a) find what farmers actually ask about, (b) retrieve proven answers quickly, and (c) spot emerging agricultural trends — without a paid AI service.

## 3. Solution

A single Streamlit application with eight pages:

| Page | What it does |
|---|---|
| **Overview** | Executive dashboard: 109,500 queries, 41,326 unique, 32 states, time span 2009–2025 |
| **Query Intelligence** | Clean → classify → extract entities → hybrid retrieve similar queries + answers |
| **Classification** | TF-IDF (word + char) → Linear SVM, real metrics on a group-aware split |
| **Semantic Search** | TF-IDF vs multilingual MiniLM vs hybrid, side by side, with scores and ranks |
| **Topics** | LDA topic modelling with keyword chips, prevalence, trends over time |
| **Analytics** | Interactive filters: state, district, crop, type, season, year; maps of volume |
| **Evaluation Lab** | Honest metrics, two retrieval regimes, leakage documentation |
| **Word Sense** | Lesk vs contextual embeddings on genuinely ambiguous farm terms |

## 4. NLP techniques used

- **Cleaning**: HTML-unescape, Unicode NFKC, whitespace normalisation, tab-padded label repair, curated spelling dictionary (30+ confirmed variants), romanised-Hindi glossing.
- **Leakage control**: template payload (`Farmer asked query on <X>`, 90.2% = QueryType) is masked; group-aware train/validation split by normalised query; the supplied 500-row test set is never touched for fitting.
- **Classification**: TF-IDF (word 1–2 + char_wb 3–5, 46,814 features) → LinearSVC, class-weighted.
- **Retrieval**: TF-IDF cosine + `paraphrase-multilingual-MiniLM-L12-v2` embeddings + weighted hybrid, over 42,022 deduplicated queries.
- **Entities**: gazetteer over 359 dataset crops + curated pest (22), disease (19), fertilizer (12), symptom (10), stage (6) lexicons.
- **Topics**: sklearn LDA, 12 components, 60,000 docs, 2,012-token vocabulary.
- **WSD**: domain-aware Lesk vs contextual cosine, 12 ambiguous agricultural terms.
- **Evaluation**: accuracy, macro/weighted F1, precision/recall, Hit@K, MRR, latency, NPMI coherence.

## 5. Dataset

Source files (do **not** modify):

```
data/raw/train-00000-of-00001.parquet   # 109,500 rows, 16 columns
data/raw/test-00000-of-00001.parquet    # 500 rows, 16 columns
```

Columns: `BlockName, Category, CreatedOn, Crop, DistrictName, KCCCallID, KccAns, QueryText, QueryType, Season, Sector, StateName, day, month, year, KccAns_eng`.

Key observations (all measured, see `reports/DATASET_AUDIT.md`):

- `QueryText` is 99.86% Latin script (English + romanised Hindi); `KccAns` is multilingual (Devanagari, Gujarati, Tamil, Telugu, Bengali, Gurmukhi).
- 62.26% duplicate queries; 11.46% are the boilerplate template.
- 42.4% of the supplied test set's (query, answer) pairs already exist in train → the test set is **not** a clean held-out set.
- `Season` is `NA` for 62.68%; `Crop` is `Others` for 42.95%.
- No pest/disease column exists; location exists in metadata, not in text.

## 6. Results (measured)

| Task | Metric | Value |
|---|---|---|
| QueryType classification | Accuracy | **0.7803** |
| QueryType classification | Weighted F1 | **0.7853** |
| QueryType classification | Macro F1 | **0.5412** |
| Retrieval (unseen query, same-QueryType proxy) | P@1 | see Evaluation Lab |
| Retrieval (unseen query, same-QueryType proxy) | P@5 | see Evaluation Lab |
| Retrieval latency | mean | **~1.4 ms** |
| LDA coherence | NPMI | see Evaluation Lab |
| LDA fit time | CPU | **61.2 s** (60,000 docs, 12 topics) |

Full numbers in `reports/metrics/evaluation.json`.

## 7. Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

The semantic retriever needs `sentence-transformers` + `torch` (CPU) and downloads
`paraphrase-multilingual-MiniLM-L12-v2` (~470 MB) on first use. The app runs
without it in TF-IDF-only mode.

## 8. Build the models

```bash
python scripts/build_all.py --force              # core: validate, clean, train, index, topics, evaluate
python scripts/build_all.py --with-embeddings    # also encode 42,022 queries (~11 min on CPU)
python scripts/eval_wsd.py                      # WSD sanity check
```

## 9. Run the application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501.

> Note: on this machine `streamlit.exe` is not on `PATH`; use `python -m streamlit run app.py`.

## 10. Run the tests

```bash
python -m pytest tests/ -q
```

## 11. Demo queries

- `My tomato plants have yellow leaves and insects. What should I do?`
- `white fly attack in cotton, leaves turning yellow`
- `gehu me rust rog ka upchar batao`
- `paddy stem borer control dose per acre`
- `pm kisan samman nidhi beneficiary status kaise check kare`
- `weather forecast for my block next 5 days`

## 12. Project structure

```
Kisan_Query_Intelligence/
├── app.py                    # Streamlit entry
├── requirements.txt
├── BUILD_STATUS.md
├── .gitignore
├── data/
│   ├── raw/                  # original parquet (never modified)
│   ├── processed/            # cleaned caches
│   └── samples/              # sanitized sample + WSD annotations
├── src/
│   ├── data/                 # loading, validation, indexing
│   ├── preprocessing/        # cleaning, spelling, pipeline
│   ├── classification/       # TF-IDF + LinearSVC/SGD
│   ├── retrieval/            # TF-IDF, semantic, hybrid, engine
│   ├── entities/             # gazetteers + extractor
│   ├── topics/               # LDA
│   ├── analytics/            # aggregates
│   ├── evaluation/           # metrics, runner
│   ├── wsd/                  # disambiguation
│   └── ui/                   # theme, components, pages
├── models/                   # trained artifacts (regenerated)
├── reports/
│   ├── DATASET_AUDIT.md
│   ├── metrics/              # evaluation.json, validation
│   └── figures/
├── scripts/                  # build_all, eval_wsd, train_all
└── tests/
```

## 13. Limitations (stated honestly)

- The supplied 500-row test set is contaminated (66.8% query overlap, 42.4% exact pair overlap); all primary metrics use a group-aware split of the training data.
- `Crop` is 43% `Others` and `Season` 62.7% `NA` — scoped claims only.
- Location is extracted from metadata, not from query text (district appears in text for only 4.3% of queries).
- Pest/disease extraction is keyword/gazetteer-based; no supervised NER exists.
- WSD accuracy is not reported from the corpus (no sense labels); only method agreement on 25 author-annotated contexts.
- Retrieval metrics use proxy relevance (exact query match / same QueryType), not human judgements.
- TF-IDF + linear models are strong here because queries are short (median 5 words); a transformer fine-tune was not attempted on CPU.

## 14. Future scope

- Larger, clean test set with human relevance labels.
- Indic-script queries (currently only romanised forms).
- Retrieval re-ranking with a cross-encoder.
- Real-time KCC call ingestion and trend alerting.
- Crop-specific advisory templates with source citations.

## 15. Credits

Built for the PS4 NLP Hackathon. Dataset: Kisan Call Centre records (Parquet export).
All code and metrics in this repository are original and reproducible from the
commands in §8.
