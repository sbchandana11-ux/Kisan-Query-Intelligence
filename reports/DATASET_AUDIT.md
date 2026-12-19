# Kisan Query Intelligence — Dataset Audit

**Project:** PS4 — NLP system over farmer query data
**Audit date:** 2026-11-29
**Scope:** read-only audit of the two supplied Parquet files. No application code, no model training, no index building on test data.
**Status:** complete — findings below are measured, not assumed.

---

## 1. Executive summary

| Item | Train | Test |
|---|---|---|
| Rows | **109,500** | **500** |
| Columns | **16** | **16** (identical schema) |
| File size | 15,878,609 B (15.1 MB) | 91,510 B (89 KB) |
| Row groups | 1 | 1 |
| Compression | SNAPPY | SNAPPY |

Headline findings:

1. **The schema is richer than expected.** There are already structured label columns for `Crop`, `Category`, `QueryType`, `Season`, `Sector`, `StateName`, `DistrictName`, `BlockName`. This makes supervised classification and topic work directly feasible.
2. **There is no `pest` or `disease` column.** Those entities must be extracted from text with a gazetteer, or manually annotated. Only 13.61% of queries contain a pest/disease keyword.
3. **Queries are almost entirely Latin script (99.86%)** — i.e. English and romanized Hindi ("Hinglish"), not native-script Hindi. **Answers are multilingual** (18.67% Devanagari, plus Gujarati, Tamil, Telugu, Bengali, Gurmukhi). Any semantic model must be multilingual.
4. **Severe query repetition.** Only 41,326 distinct normalized queries exist across 109,500 rows; 62.26% of rows are duplicate queries. 11.4% of rows are a single boilerplate template.
5. **The supplied test set is not clean.** 66.8% of test queries appear verbatim (normalized) in train, and **42.4% of test rows have their exact (query, answer) pair present in train**. Naive metrics on this test set will be inflated.
6. **The test set is tiny: 500 rows (0.455%), a 219:1 ratio.** This gives very wide confidence intervals. It must not be the only evaluation set.
7. **`KccAns_eng` is 98.64% null** (1,490 usable rows). It is a genuine English translation of the regional-language answer, not a duplicate column — usable as a small gold translation set, not as a main field.
8. **Real encoding defects exist but are small and fixable:** 1,239 answers (1.13%) are HTML-entity-encoded (`&#2332;...`), and ~128 queries have non-ASCII text destroyed into `?` runs.

---

## 2. Files verified and how they were read

Both files exist and were read without modification:

```
data/raw/train-00000-of-00001.parquet   15,878,609 bytes
data/raw/test-00000-of-00001.parquet        91,510 bytes
```

Parquet metadata (`created_by: parquet-cpp-arrow version 24.0.0`) carries HuggingFace schema metadata, i.e. these are HuggingFace dataset exports. The content is consistent with Kisan Call Centre (KCC) farmer-query records: call-level metadata, a farmer query, and an agent answer.

**Environment notes that affect the plan:**

- Python **3.14.3**, pandas **3.0.2** (Arrow-backed string dtype by default), numpy 2.4.3, scikit-learn 1.9.0, pyarrow 26.0.1 (installed during this audit), torch 2.11.0+cpu, transformers 5.21.0, spaCy 3.8.11, matplotlib 3.10.8.
- **Not installed:** gensim, sentence-transformers, nltk.
- Machine is **ARM64** (Snapdragon X Plus, 8 cores, 15.6 GB RAM), Windows 11. `polars` is installed but **crashes on this CPU** (`RuntimeError: unknown feature flag: 'sse3'`) — do not depend on it. `torch` CPU works (verified).
- Because pandas 3.0 uses Arrow-backed strings, `str.replace` runs on **RE2**, which rejects `\uXXXX` escapes in patterns. Use literal characters.

---

## 3. Actual schema

Both splits have exactly this schema (Arrow types):

| # | Column | Arrow type | Meaning (inferred from values) |
|---|---|---|---|
| 0 | `BlockName` | string | Administrative block of the caller |
| 1 | `Category` | string | Crop commodity category (Cereals, Pulses, …) |
| 2 | `CreatedOn` | string | Call timestamp (ISO-8601-like, 4 format variants) |
| 3 | `Crop` | string | Crop the query is about |
| 4 | `DistrictName` | string | District |
| 5 | `KCCCallID` | int64 | Call identifier — **not unique** (see §5.2) |
| 6 | `KccAns` | string | Agent answer (multilingual) |
| 7 | `QueryText` | string | Farmer query (Latin script / Hinglish) |
| 8 | `QueryType` | string | Query topic label (121 raw values) |
| 9 | `Season` | string | KHARIF / RABI / JAYAD / NA |
| 10 | `Sector` | string | AGRICULTURE / HORTICULTURE / … |
| 11 | `StateName` | string | State |
| 12 | `day` | int64 | Day, redundant with `CreatedOn` |
| 13 | `month` | int64 | Month, redundant with `CreatedOn` |
| 14 | `year` | int64 | Year, redundant with `CreatedOn` |
| 15 | `KccAns_eng` | string | English translation of `KccAns` (1.36% populated) |

**Structure of a record:** one row = one answered farmer query, with call metadata (who/where/when), a short free-text question, and a free-text answer. It is a *retrieval + classification* corpus, not a multi-turn dialogue corpus.

---

## 4. Sample records (sanitized)

Phone numbers, emails, URLs and 12-digit ID-like strings were masked. These rows come from `data/samples/sample_train_sanitized.csv`.

**Example 1 — English query, Hindi answer (regional-language answer is normal):**
```
state/district/block : MADHYA PRADESH | DHAR | DHARAMPURI
crop/category/qtype : Others | Others | Government Schemes
query_text          : "Farmer wants to know information about Mukhya Mantri Kisan Kalyan Yojana ?"
answer              : "किसान भाई मुख्यमंत्री किसान कल्याण योजना के 5 अक्टूबर को माननीय मुख्यमंत्री के द्वारा ..."
```

**Example 2 — short, telegraphic query; variety list answer:**
```
state/district/block : UTTAR PRADESH | BAREILLY | DAMKHAUDA
crop/category/qtype : Wheat | Cereals | Varieties
query_text          : "Wheat varieties.....?"
answer              : "D.V.W-17,P.V.W-343,U.P-2382, narendra gehu-1012 ki buai kare"
```

**Example 3 — romanized Hindi query, Tamil answer:**
```
state/district/block : TAMILNADU | SALEM | IDAPPADI
crop/category/qtype : Caleus | Medicinal and Aromatic Plants | Cultural Practices | KHARIF
query_text          : "coleus Planting season"
answer              : "கோலியஸ் நடவு செய்யப் பரிந்துரைக்கப்படும் பருவம்: ஜூன் – ஜூலை"
```

**Example 4 — HTML-entity-encoded answer (encoding defect, §5.5):**
```
state/district/block : UTTAR PRADESH | MATHURA | RAYA
crop/category/qtype : Others | Others | 0 | KHARIF
query_text          : "mausam kee jankari chahiye"
answer (raw)        : "18 &#2332;&#2344;&#2357;&#2352;&#2368; &#2325;&#2379; &#2349;&#2366;&#2352;&#2368; ..."
                      ^ must be html.unescape()d
answer (decoded)    : "18 जनवरी को भारी वर्षा की सम्भावना है"
```

**Example 5 — pure boilerplate query (11.4% of the corpus looks like this):**
```
state/district/block : WEST BENGAL | WEST MEDINIPUR | CHANDRAKONA-II
crop/category/qtype : Others | Others | Market Information
query_text          : "Farmer asked query on Mandi details"
answer              : (empty in this row — 820 such rows exist)
```

---

## 5. Data quality report

### 5.1 Completeness

| Column | Train nulls | Train null % | Test nulls | Test null % |
|---|---|---|---|---|
| `BlockName` | 0 | 0.00% | 0 | 0.00% |
| `Category` | 0 | 0.00% | 0 | 0.00% |
| `CreatedOn` | 0 | 0.00% | 0 | 0.00% |
| `Crop` | 0 | 0.00% | 0 | 0.00% |
| `DistrictName` | 0 | 0.00% | 0 | 0.00% |
| `KCCCallID` | 0 | 0.00% | 0 | 0.00% |
| `KccAns` | 0 | 0.00% | 0 | 0.00% |
| `QueryText` | 0 | 0.00% | 0 | 0.00% |
| `QueryType` | 0 | 0.00% | 0 | 0.00% |
| `Season` | 0 | 0.00% | 0 | 0.00% |
| `Sector` | 0 | 0.00% | 0 | 0.00% |
| `StateName` | 0 | 0.00% | 0 | 0.00% |
| `day` / `month` / `year` | 0 | 0.00% | 0 | 0.00% |
| **`KccAns_eng`** | **108,010** | **98.64%** | **490** | **98.00%** |

**There are no NULLs anywhere except `KccAns_eng`.** Missingness is instead encoded as *sentinel strings*, which is far more dangerous because `isna()` will not catch it:

| Column | Sentinel values found (train) |
|---|---|
| `Season` | `NA` × 68,640 (62.68%) |
| `Crop` | `Others` × 47,033 (42.95%), `9999` × 1,439, `0` × 1,025, `NA` × 18 |
| `Category` | `Others` × 47,617 (43.49%), `0` × 3,219, `418` × 36, `NA` × 18 |
| `QueryType` | `0` × 2,886, `9999` × 1,439, `NA` × 18, plus numeric junk `187`, `3`, `2`, `29`, `5`, `76` |
| `Sector` | `9999` × 1,439, `NA` × 18, `256` × 36, `825` × 8, `11163`, `10709` |
| `DistrictName` | `0` × 196, `9999` × 449, `NA` × 55, `NULL` × 1 |
| `BlockName` | `"0   "` × 5,540 (5.06%), `null` × 176, `NA` × 62, `9999` × 2 |
| `StateName` | `NA` × 55 |

**Empty strings (distinct from NULL):**

| Field | Train empty/whitespace | Test empty/whitespace |
|---|---|---|
| `KccAns` | 820 (0.75%) | 3 |
| `QueryText` | 9 | 0 |
| `BlockName` | 1 | 0 |

Additionally, `KccAns` contains the literal string `NA` 730 times (0.67%), which is a non-answer.

### 5.2 Duplicates and key integrity

| Metric | Train | Test |
|---|---|---|
| Exact full-row duplicates | 0 | 0 |
| Duplicate `QueryText` (raw) | 58,354 (53.29%) | 109 (21.80%) |
| Duplicate `QueryText` (normalized) | **68,174 (62.26%)** | 142 (28.40%) |
| Duplicate `(QueryText, KccAns)` raw | 29,443 | 10 |
| Duplicate `(QueryText, KccAns)` normalized | **38,927** | 22 |
| Duplicate `KCCCallID` | 129 | 0 |
| Distinct normalized queries | **41,326** | 358 |

**`KCCCallID` is not a primary key.** 129 IDs repeat, and for 128 of them the `QueryText` differs, and for all 129 the `KccAns` differs — e.g. ID `3145616` appears with both a wheat-varieties query and a citrus-blight query. These are genuine ID collisions, not accidental row duplication. Do not use `KCCCallID` as a join key or grouping unit without de-duplicating first.

### 5.3 Text length distribution (train)

| Field | mean chars | p50 | p90 | p99 | max | mean words | p50 words | max words |
|---|---|---|---|---|---|---|---|---|
| `QueryText` | 37.2 | 32 | 65 | 99 | 2,822 | 5.8 | 5 | 94 |
| `KccAns` | 111.4 | 69 | 263 | 472 | 7,165 | 18.9 | 12 | 1,179 |
| `KccAns_eng` (n=1,490) | 85.6 | 65 | 141 | 377 | 2,061 | 14.6 | 11 | 324 |

Queries are **short** (median 5 words) — good for TF-IDF and embeddings, bad for deep contextual models that need long context. Answers are 2–3× longer. There are 814 zero-length answers and 7 zero-length queries.

### 5.4 Language / script distribution

Script detection was done by Unicode block analysis (reliable), **not** a trained language-ID model, so the labels below are *scripts*, not languages.

`QueryText` (train, n=109,500):

| Script | Rows | % |
|---|---|---|
| Latin only | 109,346 | **99.86%** |
| No letters (digits/punctuation only) | 154 | 0.14% |

**There is no native-script Indic text in `QueryText` at all.** Only 7 distinct non-ASCII characters occur in the whole column (ellipsis ×440, NBSP ×71, en-dash ×57, degree ×34, ® ×20, right single quote ×15, bullet ×6). Queries are English + romanized Hindi ("Hinglish"). 8,827 rows (8.06%) contain at least one romanized-Hindi marker (`ki`, `hai`, `jankari`, `mausam`, `yojana`, `fasal`, …), and 34 of 35 probe markers were found.

`KccAns` (train, n=109,500) is **multilingual**:

| Script | Rows | % |
|---|---|---|
| Latin only | 73,006 | 66.67% |
| Devanagari (+Latin) | 20,442 | **18.67%** |
| Gujarati | 3,075 | 2.81% |
| No letters | 2,954 | 2.70% |
| Tamil | 2,607 | 2.38% |
| Gujarati + Latin | 2,539 | 2.32% |
| Gurmukhi | 698 | 0.64% |
| Gurmukhi + Latin | 653 | 0.60% |
| Latin + Tamil | 648 | 0.59% |
| Latin + Telugu | 593 | 0.54% |
| Telugu | 516 | 0.47% |
| Bengali | 469 | 0.43% |

Answer language tracks geography, e.g. Devanagari share of answers: Madhya Pradesh 81.6%, Bihar 53.4%, Haryana 27.9%, Rajasthan 11.8%, Punjab 2.2%, Gujarat 0.2%, Tamil Nadu 0.0%. This is **query-language ≠ answer-language**: the query is in English/Hinglish while the answer is in the farmer's state language. Any query↔answer similarity model must handle cross-lingual matching.

### 5.5 Encoding issues

Good news: **no mojibake and no U+FFFD replacement characters** in either file. The Parquet UTF-8 is clean.

Real defects found:

1. **HTML numeric character entities in answers** — 1,239 train answers (1.13%), 6 test answers (1.20%), and 93 train queries (0.08%). Example raw: `&#2346;&#2381;&#2352;&#2379;&#2347;&#2375;&#2325;&#2381;&#2360;`. Fix: `html.unescape()`. Content is Marathi/Hindi.
2. **Non-ASCII destroyed into `?` runs in queries** — 128 rows have ≥5 consecutive `?`, 72 rows have a `?`-ratio > 0.50, 107 rows > 0.30. Example: `Powdery(?????,????,????)`. This is unrecoverable text loss (~0.12% of rows). Drop or flag them; do not try to repair.
3. **Whitespace damage (large, easy to fix):**

| Column | Rows with leading/trailing whitespace | Rows with tabs | Rows with NBSP | Rows with double spaces |
|---|---|---|---|---|
| `QueryType` | **23,165 (21.2%)** | 23,165 | 0 | 8 |
| `KccAns` | 27,601 (25.2%) | 2,341 | 2,831 | 26,056 |
| `QueryText` | 22,734 (20.8%) | 3,136 | 71 | 9,241 |
| `BlockName` | 5,561 (5.1%) | 20 | 0 | 5,736 |
| `Crop` | 807 | 0 | 0 | 159 |
| `DistrictName` | 399 | 0 | 0 | 196 |

`QueryType` values are literally tab-padded (`"\tPlant Protection\t"` — 21,778 rows). This alone creates 1 phantom duplicate class.
4. **No control characters** (`\x00`–`\x1f` excluding tab/CR/LF) in any column. Line breaks are legitimate: `KccAns` contains 42,341 LFs and 9,252 CRs (multi-line answers).

### 5.6 Inconsistent spelling / normalization

The corpus is **internally consistent but non-standard**. It uses one romanization convention throughout, which means internal cleanup finds very little, but matching to official names needs an external gazetteer.

Confirmed **internal** inconsistencies (both forms coexist):

| Column | Variant A | Variant B | Note |
|---|---|---|---|
| `DistrictName` | `BALRAMPUR` (106) | `Balrampur` (15) | case variant |
| `Crop` | `Others` (47,033) | `Other` (28) | same concept |
| `QueryType` | `Seeds` (1,024) | `Seeds and Planting Material` (1,033) | duplicate concept |
| `QueryType` | `Plant Protection` | `"\tPlant Protection\t"` | whitespace variant |
| `BlockName` | 50 case-variant groups (e.g. `AMANPUR`/`Amanpur`) | | 5,365 → 5,315 after canonicalization |

Confirmed **non-standard but consistent** romanizations (only one form present, so a fix needs external knowledge):

| Present in data | Official / common form | Count |
|---|---|---|
| `TAMILNADU` | TAMIL NADU | 5,407 |
| `JHARKAND` | JHARKHAND | 8 |
| `HISSAR` | HISAR | 984 |
| `NASIK` | NASHIK | 807 |
| `BULDANA` | BULDHANA | 750 |
| `YEVATMAL` | YAVATMAL | 573 |
| `VILLUPPURAM` | VILUPPURAM | 592 |
| `AHMADNAGAR` | AHMEDNAGAR | 1,010 |
| `JAYAD` (season) | ZAID | 7,370 |

**Query-text spelling variance** is real and measurable:

| Variant | Count | Canonical | Count |
|---|---|---|---|
| `informetion` | 243 | `information` | 36,097 |
| `vareity` | 89 | `variety` | — |
| `kisaan` | 85 | `kisan` | 4,879 |
| `caterpiller` | 79 | `caterpillar` | 814 |
| `janakari` | 76 | `jankari` | 1,793 |
| `forcast` | 75 | `forecast` | 1,890 |
| `thirips` | 74 | `thrips` | 560 |
| `controle` | 69 | `control` | 11,138 |
| `wether` / `wheather` | 38 / 18 | `weather` | — |
| `genhu` / `gehun` | 87 / 61 | `gehu` | 634 |

An automated edit-distance-1 scan found **732 rare tokens with a distance-1 frequent neighbour** (~1.46% of token mass). Caveat: this method produces many **false positives** — e.g. `drip→drop`, `apply→apple`, `post→pest`, `acre→are`, `fodder→folder`, `goat→govt` are all distinct real words. Treat the list as *candidates for a curated dictionary*, never as auto-corrections.

### 5.7 Categorical distributions

**`QueryType`** — 121 raw values (120 after canonicalization), the main classification target:

| Value | Rows | % |
|---|---|---|
| Weather | 41,030 | 37.47% |
| `\tPlant Protection\t` | 21,778 | 19.89% |
| Government Schemes | 10,643 | 9.72% |
| Nutrient Management | 4,013 | 3.66% |
| Fertilizer Use and Availability | 3,705 | 3.38% |
| Cultural Practices | 3,441 | 3.14% |
| Market Information | 3,264 | 2.98% |
| `0` (missing) | 2,886 | 2.64% |
| Varieties | 2,318 | 2.12% |
| Weed Management | 1,728 | 1.58% |
| `9999` (missing) | 1,439 | 1.31% |
| Seeds and Planting Material | 1,033 | 0.94% |
| Seeds | 1,024 | 0.94% |
| `\tField Preparation\t` | 907 | 0.83% |

Class balance: majority class 37.47%; 37 classes have ≥100 rows and cover 98.4% of data; 20 classes have ≥500 rows and cover 94.1%; **45 classes have <10 rows**.

**`Crop`** — 364 raw values; `Others` 42.95%, `Paddy (Dhan)` 9.39%, `Wheat` 6.53%, `Cotton (Kapas)` 3.90%, `Green Gram (Moong Bean/ Moong)` 2.11%, `Groundnut (pea nut/mung phalli)` 2.01%, `Black Gram (urd bean)` 1.48%, `Onion` 1.41%, `9999` 1.31%, `Chillies` 1.31%, `Potato` 1.25%. **54 singletons, 162 values with <10 rows.**

**`Season`** — 4 values: `NA` 62.68%, `KHARIF` 17.26%, `RABI` 13.33%, `JAYAD` 6.73%. Two-thirds unusable as a label.

**`Sector`** — 10 values: `AGRICULTURE` 79.82%, `HORTICULTURE` 17.47%, `9999` 1.31%, `ANIMAL HUSBANDRY` 1.18%, `FISHERIES` 0.15%, plus junk codes `256`, `825`, `11163`, `10709`, `NA`.

**`StateName`** — 32 values: UTTAR PRADESH 18.15%, RAJASTHAN 12.62%, MAHARASHTRA 10.79%, MADHYA PRADESH 9.39%, HARYANA 6.80%, PUNJAB 5.69%, GUJARAT 5.24%, TAMILNADU 4.94%, BIHAR 4.93%, KARNATAKA 3.87%, ODISHA 3.76%, WEST BENGAL 3.26%, ANDHRA PRADESH 3.23%, TELANGANA 2.65%, … down to 5 rows for the smallest. `NA` × 55. Reasonably clean.

**`DistrictName`** — 604 values; HANUMANGARH 1.27%, BARMER 1.22%, NAGAUR 0.97%, AHMADNAGAR 0.92%. Long tail: 23 singletons, 66 values with <10 rows.

**`BlockName`** — 5,365 values; `"0   "` is the largest at 5,540 (5.06%); 2,549 values have <10 rows and 445 are singletons. **Effectively unusable as a classification label** at this cardinality, but fine as metadata/filter.

**`Category`** — 25 values; `Others` 43.49%, Cereals 16.25%, Vegetables 10.78%, Pulses 6.05%, Oilseeds 4.72%, Fiber Crops 3.91%, Fruits 3.69%, `0` 2.94%.

**Time coverage:** `CreatedOn` parses 100% (0 unparseable) and is **perfectly consistent** with `day`/`month`/`year` (0 mismatches). Range: **2009-01-30 → 2025-07-29** in train, 2009-02-17 → 2025-07-09 in test. Year distribution (train): 2016 is the peak at 13.6%, 2009 has 1.8%, 2025 has 4.2%. `CreatedOn` has 4 string-format variants (19, 21, 22, 23 chars — differing sub-second precision); use `pd.to_datetime(..., format="mixed")`.

---

## 6. Train / test integrity and leakage

### 6.1 The split ratio is unusual

| | Rows | Share |
|---|---|---|
| Train | 109,500 | 99.545% |
| Test | 500 | **0.455%** |

That is **219:1**. A normal 80/20 split of this corpus would give ~27,375 test rows. A 500-row test set yields a 95% confidence interval of roughly ±4.4 percentage points on any accuracy near 50% — too wide for reliable model comparison.

### 6.2 Measured leakage

| Leakage check | Result |
|---|---|
| Distinct normalized queries in train | 41,326 |
| Distinct normalized queries in test | 358 |
| Shared distinct normalized queries | **192** |
| **Test rows whose normalized query appears in train** | **334 / 500 (66.80%)** |
| **Test rows whose exact (query, answer) pair appears in train** | **212 / 500 (42.40%)** |
| Distinct `KCCCallID` overlap | 1 |
| Test rows with `KCCCallID` present in train | 1 / 500 |

Example shared queries: `about weather`, `about weather information`, `ask about information on pm kisan beneficiary status`, `asked about plant protection in ground nut`, `asked about sms activation`, `asking about attack of caterpillar on pigeon pea`.

### 6.3 Are train and test the same population?

Yes, almost certainly a random sample of one corpus. Every test categorical value already exists in train (**0 unseen labels** in `Category`, `Season`, `Sector`, `StateName`, `QueryType`, `Crop`, `DistrictName`), and distribution drift is small:

| Column | Total-variation distance (train vs test) |
|---|---|
| StateName | 0.0061 |
| Sector | 0.0283 |
| Season | 0.0294 |
| Category | 0.0431 |
| year | 0.0486 |
| QueryType | 0.0716 |
| Crop | 0.1407 |

### 6.4 Leakage risk assessment

1. **Retrieval metrics will be badly inflated.** With 42.4% of test rows having an exact (query, answer) match in train, a nearest-neighbour retriever can return a perfect answer for those rows by memorization. Precision@K / Recall@K / MRR on this test set measure memorization, not generalization.
2. **The supplied test set is therefore not a clean held-out set.** It is a *sample of the same corpus*, and the corpus itself is 62.26% duplicate queries. This is a corpus-level property, not a train/test bookkeeping mistake.
3. **There is a label leak inside `QueryText`.** 12,550 rows (11.46%) start with the template `Farmer asked query on <X>`. Of the 12,488 that parse, **11,262 (90.18%) have `<X>` equal to `QueryType`**. A classifier will trivially learn this template and report inflated accuracy. These rows must be stripped or masked before training and evaluation.
4. **Duplicate `KCCCallID`** means ID-based splitting is unsafe; two rows with the same ID can be different calls.

**How to handle this without touching test:** build the *development* evaluation set from **train only**, using group-aware splitting (group by normalized query, so duplicates never straddle the split). Keep the supplied 500-row test as a *secondary, clearly-caveated* number. Never fit a vectorizer, vocabulary, or index on test — and note that even a legitimate test evaluation will be optimistic because of corpus duplication.

---

## 7. PS4 feasibility assessment

Verdicts: **Supported directly** · **Requires preprocessing** · **Requires external knowledge/resources** · **Not feasible with current dataset**

| # | Requirement | Verdict | Evidence from the actual data |
|---|---|---|---|
| **A** | Query cleaning & spelling normalization | **Supported directly** (cleanup) + **Requires external knowledge** (true normalization) | 22,734 queries with stray whitespace, 23,165 tab-padded `QueryType` values, 44.2% of tokens are boilerplate stopwords, 8,827 Hinglish rows, 243 `informetion` vs 36,097 `information`. All cleanable with rules. But there is **no gold query→normalized-query pair**, so "correctness" needs a hand-built dictionary or manual evaluation. Non-standard place spellings (`HISSAR`, `NASIK`, `TAMILNADU`) need an external gazetteer. |
| **B1** | Entity extraction — **crop** | **Requires preprocessing** (weakly supervised) | `Crop` exists (364 values) but `Others` = 43.0%. Of the 58,295 rows with a specific crop label, the crop head token appears verbatim in the query for only **50.4%** — so half the labels cannot be recovered from text alone. Usable as weak supervision, not as gold NER. |
| **B2** | Entity extraction — **pest / disease** | **Requires external knowledge/resources** | **No pest or disease column exists.** Only 8,882 queries (8.11%) contain a pest keyword and 6,073 (5.55%) a disease keyword; 13.61% contain either. 67.5% of pest-keyword rows are `QueryType = Plant Protection`. Needs a pest/disease gazetteer plus manual annotation for evaluation. |
| **B3** | Entity extraction — **location** | **Not feasible from text**; available as metadata | District name appears in the query text for only **4.30%** of rows (4,621/107,430), block **2.37%**, state **0.72%**. Farmers say "my village"/"here". Location must be read from `DistrictName`/`BlockName`/`StateName` columns, not extracted from `QueryText`. |
| **B4** | Entity extraction — **season** | **Requires preprocessing** + external crop calendar | `Season` exists but is `NA` for 62.68%. The remaining 37.32% is usable. Alternative: derive season from `CreatedOn` + crop calendar (external knowledge). |
| **C** | Topic modeling with LDA | **Supported directly** | 109,500 docs, 41,326 distinct; vocabulary only **11,676 distinct tokens** (5,611 with df≥2 covering 99.0% of mass) — a small, tractable vocabulary. Measured: 20k×980 doc-term matrix in 0.7 s; LDA k=10, 5 iterations on 20k docs in **35.7 s** (≈3 min extrapolated to 100k). Topics are already coherent (weather/forecast, PM-Kisan schemes, pest control, mandi prices, varieties). |
| **D** | Similar-query retrieval with TF-IDF | **Supported directly** | Measured: 98,437×20,854 matrix (ngram 1–2, min_df=2, 962,138 nnz) built in **6.3 s**; **0.07 ms** to vectorize a query; **1.42 ms** to score against 98,437 docs. Answers are highly non-repetitive (69,507 distinct; 60,287 used once), so retrieval returns genuinely varied answers. |
| **E** | Semantic retrieval with sentence embeddings | **Requires external resources** (model download) | Feasible: 41,326 distinct queries is small. Must be **multilingual** — queries are English/Hinglish but answers are Devanagari/Gujarati/Tamil/… , so an English-only model would fail query↔answer matching. CPU-only, no GPU (`torch.cuda.is_available() == False`). Embedding throughput was **not measured** in this audit (no model was downloaded); budget ~5–15 min for 41k short queries with a MiniLM-class model on this 8-core ARM laptop. |
| **F** | WSD: Lesk vs contextual embeddings | **Requires external knowledge + manual annotation** | The domain has genuine sense collisions (`rust` disease vs metal, `smut`, `blight`, `borer`, `mite`, `rot`). But the dataset has **no sense labels and no glosses**, NLTK/WordNet is not installed, and WordNet's agricultural coverage is weak. Can be built as a *demo* (Lesk on a hand-picked ambiguous term list vs a contextual model), but **cannot be quantitatively evaluated** without hand-annotating senses. |
| **G** | Classical vs transformer comparison | **Supported directly** (task) / **Requires resources** (transformer side) | Labels exist for a fair comparison (`QueryType`, 120 classes, 37.47% majority). Classical side is cheap: TF-IDF + LinearSVC/LogReg trains in seconds. Transformer **fine-tuning** on 8-core ARM CPU is impractical (hours per epoch) — use a frozen pretrained encoder + linear head, or zero-shot, instead. **Must remove the 11.46% template rows first** or both models will score artificially high. |
| **H1** | Accuracy, F1 | **Supported directly** | `QueryType` is a usable multi-class target. Recommend collapsing to the 20 classes with ≥500 rows (94.1% coverage) and mapping `0`/`9999`/junk codes to a `missing` class or dropping them. |
| **H2** | Precision@K, Recall@K, MRR | **Requires design** — no relevance labels exist | The dataset has **no query→query or query→answer relevance judgments**. Ground truth must be constructed: exact/normalized query match, or clusters of rows sharing the same normalized answer. Both are proxies. Measured train-only example: with duplicates retained, MRR 0.6917 / R@10 0.6940; with duplicates removed from the index, MRR 0.6540 / R@10 0.6720 — i.e. **the duplicate handling changes the score more than most modelling choices will**. |
| **H3** | Latency | **Supported directly** | Measured on this machine: 0.07 ms query vectorization, 1.42 ms cosine scan over 98,437 docs (duplicates retained), 0.41 ms over 38,044 docs (deduplicated). Well inside interactive budget. |

### Additional structural facts that shape the design

- **Query repetition is extreme.** 33,491 of 41,326 distinct queries (81.0%) occur exactly once, yet the top 1% of distinct queries cover **44.7%** of all rows and the top 10% cover **62.7%**. The single query `Farmer asked query on Weather` is 10.68% of the corpus. A retriever tuned on this will look excellent and generalize poorly to novel phrasing.
- **The corpus is weather-heavy.** `QueryType = Weather` is 37.47% of rows; of those, 31,267 have `Crop = Others` and 25,826 have `Season = NA`. Weather rows carry almost no crop/season signal — consider treating them as a separate pipeline rather than mixing them into crop-centric models.
- **Answers are multilingual while queries are not.** This is the single biggest modelling constraint and it is invisible unless you check scripts, as done here.

---

## 8. Resource constraints and recommendations

### 8.1 Sampling

| Purpose | Recommended size | Rationale |
|---|---|---|
| TF-IDF / LDA / classical models | **Full 109,500** | Fits in memory easily; TF-IDF build is 6.3 s; LDA ~3 min. No need to sample. |
| Deduplicated retrieval index | **41,326 distinct queries** | 61.4% smaller index, 3.4× faster scoring, and it removes memorization. |
| Embedding experiments | **20,000–41,326** | Keeps CPU embedding time in minutes. Sample stratified by `QueryType` to preserve topic mix. |
| Transformer fine-tuning | **Do not** fine-tune on CPU | Use frozen encoder + linear head, or a 5k-row subset for a proof of concept. |
| Manual annotation (pest/disease, senses) | **300–500 rows** | Enough for a credible evaluation number without eating the hackathon. |

### 8.2 Models that run on a normal student laptop (CPU, ARM64, 16 GB)

| Task | Recommended | Why |
|---|---|---|
| Cleaning | regex + `html.unescape` + curated dictionary | No model needed; 44.2% of tokens are boilerplate. |
| Classification baseline | `TfidfVectorizer` + `LinearSVC` / `LogisticRegression` | Trains in seconds, strong on short text. |
| Topic modelling | `sklearn.decomposition.LatentDirichletAllocation` | gensim is not installed and sklearn's LDA is sufficient at this vocabulary size. |
| Retrieval (lexical) | `TfidfVectorizer(ngram_range=(1,2))` + `linear_kernel` | Measured 1.42 ms/query. No FAISS needed at 41k docs. |
| Retrieval (semantic) | `sentence-transformers` with `paraphrase-multilingual-MiniLM-L12-v2` (~470 MB) or `all-MiniLM-L6-v2` (~90 MB, English only) | Must be multilingual for query↔answer; MiniLM-class only, never a 7B model. |
| WSD demo | `nltk` Lesk vs frozen contextual encoder | Small and self-contained. |
| Serving | FastAPI or Flask (both installed) | No extra infra. |

**Avoid:** any GPU-dependent plan, fine-tuning BERT/RoBERTa on CPU, `polars` on this machine (crashes), and gensim (not installed).

### 8.3 Minimum dependency set

Already present: `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `torch`, `transformers`, `matplotlib`, `fastapi`, `flask`.

To add: `sentence-transformers` (pulls a compatible torch; verify the ARM64 wheel first), `nltk` (+ WordNet corpus), optionally `pyLDAvis` for topic visualisation. Nothing else is required.

### 8.4 Approximate processing time (measured unless marked)

| Step | Time |
|---|---|
| Load train Parquet | 0.7 s |
| Full-text clean + normalize | ~1–2 min (vectorized pandas) |
| TF-IDF build (98k docs) | **6.3 s** (measured) |
| LDA k=10, 5 iters, 20k docs | **35.7 s** (measured); ~3 min at 100k |
| TF-IDF query latency | **1.42 ms** (measured) |
| Embed 41k queries, MiniLM-class | ~5–15 min (*estimate, not measured*) |
| LinearSVC train on 100k × 20k | ~10–60 s (*estimate*) |

---

## 9. Recommended implementation plan

**Phase 0 — Freeze the evaluation protocol (do this first).**
Build a clean dev split from **train only**: group by normalized `QueryText` so duplicates never cross the boundary; hold out ~10% of *distinct* queries. Keep the 500-row test set untouched until the very end, and report it with an explicit caveat that 42.4% of it is duplicated in train.

**Phase 1 — Deterministic cleaning (no models).**
`html.unescape` → strip/collapse whitespace → unify `QueryType` tabs → drop `?`-destroyed rows (128) → map sentinels (`0`, `9999`, `NA`, `NULL`, `"0   "`) to a single `missing` token → lowercase → remove the `Farmer asked query on …` boilerplate (mask, don't delete, so `QueryType` stays valid) → curated spelling dictionary for the ~30 confirmed variants.

**Phase 2 — Classical baselines.**
TF-IDF + LinearSVC for `QueryType` (20 classes with ≥500 rows), with macro-F1 and per-class F1. TF-IDF retrieval for similar queries with a proxy ground truth (normalized-query match), reporting P@K / R@K / MRR **with and without** index deduplication.

**Phase 3 — Topic modelling.**
LDA k=10–20 on deduplicated queries; report coherence and top terms; use it to validate that the `QueryType` taxonomy is reflected in the text.

**Phase 4 — Semantic layer.**
Multilingual MiniLM embeddings over the deduplicated query set; hybrid score (0.5·TF-IDF + 0.5·cosine) usually beats either alone on short text. Add a cross-lingual answer path using `KccAns_eng` as a 1,490-row sanity check.

**Phase 5 — Entity extraction (honest scoping).**
Crop: gazetteer + fuzzy match against the 364 `Crop` values, evaluated on the 58,295 labelled rows (expect ~50% ceiling from text alone). Pest/disease: gazetteer + manual annotation of 300–500 rows. Location: **read from columns, do not extract**. Season: from `Season` where present, else derive from `CreatedOn` + crop calendar.

**Phase 6 — WSD demo.**
Pick 10–15 genuinely ambiguous agricultural terms; run Lesk vs a frozen contextual encoder; report qualitative examples plus a small hand-annotated accuracy. State clearly that this is a demonstration, not a benchmark.

**Phase 7 — Reporting.**
Accuracy/F1 for classification, P@K/R@K/MRR for retrieval, latency for everything, and an explicit leakage section. Any single headline number computed on the supplied test set without the caveat would be misleading.

---

## 10. Key risks

| Risk | Severity | Mitigation |
|---|---|---|
| Metrics inflated by 42.4% train/test pair overlap | **High** | Group-aware dev split from train; report both numbers; dedupe the index. |
| `QueryType` template leak (11.46% of rows, 90.18% label agreement) | **High** | Mask the template before training and evaluation. |
| 500-row test set → ±4.4 pp confidence interval | **High** | Treat as secondary; primary evaluation on the internal dev split. |
| Query (English) vs answer (multilingual) mismatch | **High** | Use a multilingual encoder; never an English-only model for cross-lingual scoring. |
| 43% `Crop = Others`, 62.7% `Season = NA` | Medium | Scope crop/season claims to the labelled subset; never report them as corpus-wide. |
| Pest/disease has no labels | Medium | Gazetted extraction + manual annotation of 300–500 rows; label it as such. |
| 62.26% duplicate queries → memorization | Medium | Deduplicate; report index size alongside every retrieval metric. |
| Non-standard place spellings | Low | Gazetteer mapping; do not auto-correct blindly. |
| ARM64 wheel availability for `sentence-transformers` | Low | Verify install before committing; fall back to `transformers` mean-pooling. |

---

## 11. Artifacts produced

| Path | Contents |
|---|---|
| `reports/DATASET_AUDIT.md` | This report |
| `data/samples/sample_train_sanitized.csv` | 198 train rows, stratified by `QueryType`, PII masked (UTF-8-BOM, Excel-friendly) |
| `data/samples/sample_train_sanitized.jsonl` | Same rows, JSON Lines |
| `reports/_audit/column_profile.json` | Per-column dtype/null/cardinality/top values |
| `reports/_audit/text_language.json` | Length quantiles, script distribution, encoding anomalies |
| `reports/_audit/duplicates_dates.json` | Duplicate counts, overlap, date integrity |
| `reports/_audit/categoricals.json` | Full categorical distributions, sentinels, test coverage |
| `reports/_audit/pii_samples_fuzzy.json` | PII scan, samples, near-duplicate spellings |
| `reports/_audit/feasibility_probes.json` | Entity-signal, vocabulary, class balance, repetition |
| `reports/_audit/eng_dup_drift.json` | `KccAns_eng` semantics, ID conflicts, train/test drift |
| `scripts/audit/01..14_*.py` | Reproducible, read-only audit scripts |

**Original Parquet files were never modified.** `data/raw/` was opened read-only throughout. The test split was never used for fitting, vocabulary building, or index construction; the retrieval probe in `09_train_only_probe.py` splits **train** internally and does not read test.

---

## 12. Conclusion

The dataset **does support PS4**, but not uniformly, and the honest scope is narrower than a naive reading suggests:

- **Strongly supported:** TF-IDF similar-query retrieval, LDA topic modelling, `QueryType` classification, latency measurement, query cleaning.
- **Supported with work:** crop extraction (weak supervision, ~50% text-recoverable), semantic retrieval (needs a multilingual model), classical-vs-transformer comparison (needs the template leak removed and a frozen-encoder design).
- **Needs external resources:** pest/disease extraction, WSD evaluation, true spelling normalization to official names.
- **Not supported:** location extraction *from query text* — location lives in metadata columns only. And P@K/R@K/MRR have **no native relevance labels**, so those metrics rest on constructed proxies.

The single most important engineering decision is the **evaluation protocol**, not the model: with 62.26% duplicate queries and 42.4% of test rows duplicated in train, a careless pipeline will report excellent numbers that mean nothing.
