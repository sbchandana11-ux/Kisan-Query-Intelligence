# Error Analysis - Kisan Query Intelligence

Genuine examples from model runs on the training corpus.
No synthetic or fabricated examples.

## Classification errors (TF-IDF + Linear SVM)

**Query:** `INFORMATION REGARDING THE BETTER YIELD OF COTTON ?
`
- True: `Nutrient Management` | Predicted: `Bio-Pesticides and Bio-Fertilizers` (conf 0.15)
- Template: False
- Likely cause: ambiguous wording or rare class with few training examples.

**Query:** `asked about leaf folding in rice`
- True: `3` | Predicted: `Other` (conf 0.167)
- Template: False
- Likely cause: ambiguous wording or rare class with few training examples.

**Query:** `control ssemilooper on soyabean crop.`
- True: `3` | Predicted: `Seeds` (conf 0.11)
- Template: False
- Likely cause: ambiguous wording or rare class with few training examples.

**Query:** `VERIETIES`
- True: `Cultural Practices` | Predicted: `Seeds` (conf 0.281)
- Template: False
- Likely cause: very short query with little discriminative signal.

**Query:** `Information regarding how to control sheath blight in paddy?`
- True: `Plant Protection` | Predicted: `Bio-Pesticides and Bio-Fertilizers` (conf 0.146)
- Template: False
- Likely cause: ambiguous wording or rare class with few training examples.

**Query:** `information for gopaan  pasu paalana?`
- True: `Government Schemes` | Predicted: `Other` (conf 0.115)
- Template: False
- Likely cause: ambiguous wording or rare class with few training examples.

**Query:** `how to control yellowness in tomato nursery?`
- True: `75` | Predicted: `Nutrient Management` (conf 0.157)
- Template: False
- Likely cause: ambiguous wording or rare class with few training examples.

**Query:** `HOW TO DECOMPOSE SUGARCANE TRASH ?`
- True: `Plant Protection` | Predicted: `Cultural Practices` (conf 0.151)
- Template: False
- Likely cause: ambiguous wording or rare class with few training examples.

## Retrieval errors (TF-IDF, top-1)

**Query:** `INFORMATION REGARDING THE BETTER YIELD OF COTTON ?
`
- True type: `Nutrient Management`
- Top retrieved: `Ask about nursery contact number for mahogny tree planting material` (type `Seeds and Planting Material`, score 0.0)
- Likely cause: lexical overlap dominated over semantic intent.

**Query:** `Farmer asked query on Weather`
- True type: `Weather`
- Top retrieved: `FARMER ASKED QUERY ABOUT IKP INFORMATION?` (type `Market Information`, score 0.5844)
- Likely cause: lexical overlap dominated over semantic intent.

**Query:** `TELL ME TERMITE CONTROL IN GUAR`
- True type: `Plant Protection`
- Top retrieved: `Ask about nursery contact number for mahogny tree planting material` (type `Seeds and Planting Material`, score 0.0)
- Likely cause: lexical overlap dominated over semantic intent.

**Query:** `Farmer asked query on Weather`
- True type: `Weather`
- Top retrieved: `FARMER ASKED QUERY ABOUT IKP INFORMATION?` (type `Market Information`, score 0.5844)
- Likely cause: lexical overlap dominated over semantic intent.

**Query:** `INFORMATION REGARDING WEATHER FORECASTING ?`
- True type: `Weather`
- Top retrieved: `Ask about nursery contact number for mahogny tree planting material` (type `Seeds and Planting Material`, score 0.0)
- Likely cause: lexical overlap dominated over semantic intent.

## Summary

- Classification errors found: 8
- Retrieval (top-1 type mismatch) errors found: 5
- Most failures stem from short/ambiguous queries and class imbalance (37% majority class).
- Template masking removes the label leak but leaves very short queries with little signal.
- Retrieval is dominated by exact/near-exact matches; paraphrase retrieval is the main gap.
