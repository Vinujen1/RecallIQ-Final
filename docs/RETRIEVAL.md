# RecallIQ — Retrieval: BM25 and Models A, B, C

Code: `ml/retrieval/`. API: `POST /search` (model list and availability: `GET /search/models`).
Training of Models B and C is documented in [`TRAINING.md`](TRAINING.md); metrics and the
evaluation protocol in [`EVALUATION.md`](EVALUATION.md).

```mermaid
flowchart LR
    DB[(recalliq.db<br/>1,000 recalls)] --> C[corpus.py<br/>search_text + fingerprint]
    C --> B[bm25.py<br/>Okapi BM25 index]
    C --> E[embed.py<br/>Model A index, offline]
    C --> F[finetuned.py<br/>Model B / C indexes, offline]
    CK[(training checkpoints<br/>model-b-v1, model-c-v1)] --> F
    E --> A[(ml/artifacts/embeddings/*<br/>embeddings.npy + recall_ids.json + metadata.json)]
    F --> A
    Q[POST /search] --> S[search.py<br/>SearchEngine]
    L[loader.py<br/>builds engine, disables<br/>unavailable models] --> S
    B --> S
    A --> S
```

## The four models

All four rank the **same fixed index of 1,000 notices**, so their results are directly
comparable.

| API name | Model | Type | Implementation | Index |
| --- | --- | --- | --- | --- |
| `bm25` | BM25 baseline | lexical (term overlap) | `retrieval/bm25.py`: Okapi, k1 = 1.5, b = 0.75, non-negative IDF | built in memory on the first `/search` request, cached until the database changes |
| `minilm` | **Model A**: pretrained `sentence-transformers/all-MiniLM-L6-v2` | dense embedding | `retrieval/semantic.py`, revision pinned to an exact commit (`MINILM_REVISION`) | `python -m retrieval.embed` → `ml/artifacts/embeddings/all-MiniLM-L6-v2/` |
| `minilm_finetuned` | **Model B**: MiniLM fine-tuned with MultipleNegativesRanking (in-batch negatives) | dense embedding | `retrieval/finetuned.py` (`CheckpointEncoder`: mean pooling + L2 normalisation, as in training) | `python -m retrieval.finetuned` → `ml/artifacts/embeddings/model-b-v1/` |
| `minilm_hard_negative` | **Model C**: Model B's recipe plus one mined hard negative per query | dense embedding | same as Model B | same command → `ml/artifacts/embeddings/model-c-v1/` |

| | BM25 | Models A, B, C |
| --- | --- | --- |
| Tokenization | NFKC + casefold, `\w+`, tokens > 1 char, 27 English stop-words | MiniLM WordPiece tokenizer |
| Embedding | — | 384-d float32, L2-normalised |
| Query cost | scores all documents | encode the query (CPU) + one matrix-vector product |
| Returns | only documents with score > 0 (may be fewer than `top_k`) | always `top_k` documents |

Models B and C share Model A's architecture and tokenizer; only the weights differ. The
backend imports the same `ml/` package (`pip install -e ml`) as the offline scripts, so
documents and queries are always encoded by the same code.

## Corpus and `search_text`

`search_text` is derived deterministically in `retrieval/corpus.py` from verbatim notice
fields (it is not stored in the database):

```
search_text = title [. product] [. issue] [. category]     (missing fields skipped)
```

- Uses verbatim recall fields only.
- **Excludes the heuristic `product_family`**, so unverified labels never influence
  retrieval scores (see *Leakage* below).
- Excludes "What you should do" (mostly empty, otherwise boilerplate).

## Scores are not comparable across models

| `score_type` | Models | Range | Meaning |
| --- | --- | --- | --- |
| `bm25` | `bm25` | `[0, ∞)` | Sum of IDF-weighted, length-normalised term matches. Depends on corpus statistics and query length; only meaningful for ranking results **of the same query**. |
| `cosine_similarity` | `minilm`, `minilm_finetuned`, `minilm_hard_negative` | `[-1, 1]` | Angle between query and document embeddings. Not a calibrated probability; absolute values vary by query and by model. |

A BM25 score of 8.2 and a cosine of 0.62 cannot be compared or averaged, and cosine values
from different models are on different scales too. Every response carries its `score_type`,
and the UI never presents a score as a probability. No hybrid ranking is implemented; one
would need score normalisation or rank-based fusion (e.g. reciprocal rank fusion).

Ties are broken by smaller recall id, so rankings are deterministic. Every result carries
the original government `recall_id` (NID) and official URL; embedding row *i* maps to
`recall_ids.json[i]`, verified against the database at load time.

## Index integrity

Each index directory holds `embeddings.npy`, `recall_ids.json` and `metadata.json`.
`metadata.json` records `SEARCH_TEXT_VERSION`, a SHA-256 fingerprint of all
`(id, search_text)` pairs, the model id and revision (Model A) or the checkpoint's
weight SHA-256 (Models B and C), and the embedding dimension.

At load time an index is **refused**, not silently used, when:

- the corpus fingerprint or `search_text` version differs from the current database;
- the recall ids, row count or dimension do not match;
- the file is unreadable or truncated, or contains NaN or non-unit rows;
- Model A: the `model_id` differs or no revision is recorded (queries are encoded with the
  recorded revision);
- Models B and C: the checkpoint's weight hash or dimension differs from the one the index
  was built with (`finetuned.check_compatible`).

A refused or missing index disables **only that model** (HTTP 503 with the reason, also
listed by `GET /search/models`); BM25 keeps working with the database alone. A failed model
load is cached for 60 s so requests fail fast. Set `HF_HUB_OFFLINE=1` to forbid network
access once the pretrained model is cached.

### Model A embedding artifacts (verified 2026-11-15)

| Item | Value |
| --- | --- |
| Shape / dtype | (1000, 384) float32, L2 norms 0.99999988 – 1.00000012 |
| `embeddings.npy` size | 1,536,128 bytes (1000 × 384 × 4 + 128-byte header) |
| Model revision | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Rebuild | bitwise-identical on re-run in the same environment (Python 3.12.10, torch 2.15.0 CPU, sentence-transformers 6.3.0, same machine); other CPUs/BLAS/torch versions may differ in the last float bits |
| Revision pin | `MINILM_REVISION` in `retrieval/__init__.py` is the `embed` default; the server refuses embeddings whose `model_id` differs or that lack a revision |
| Download | ~92 MB of model files (filtered; the unfiltered repo snapshot is ~977 MB) |
| Informal local latency (127.0.0.1, 5 requests, median) | BM25 4.3 ms, MiniLM 15.9 ms after a ~14 s first-request model load |

Checkpoints (~90 MB each) and indexes are stored locally under `ml/artifacts/` and are not
committed.

## Evaluation status

- **Proxy.** All four models are compared on 391 template-generated validation
  queries (`python -m evaluation.proxy_eval`; results in
  [`experiments/reports/tables.md`](../experiments/reports/tables.md)). These queries share
  wording with the notices, so they favour lexical matching and are not a measure of
  quality on consumer queries. See [`EVALUATION.md`](EVALUATION.md) §6.
- **Human-written queries.** 16 validation and 6 held-out test queries, single annotator (no
  independent review). Model B was selected on validation MRR@10; the test was evaluated
  once. No difference is statistically significant. See [`EVALUATION.md`](EVALUATION.md) §7.
- BM25 uses textbook defaults and Model A is used as published; neither was tuned on data.
- The "self-retrieval" test (a record's own `search_text` retrieves itself) is a wiring
  sanity check, not a quality metric. Smoke-test queries (`retrieval/smoke.py`) must not be
  reused as evaluation queries.

### Qualitative smoke-test observations (BM25 vs Model A, 6 queries; not an evaluation)

- **BM25 matches surface tokens.** "my child's hoodie has a drawstring" ranks
  "My First Crayon-Ball" 2nd (token *my*); "baby crib that can collapse" ranks a
  "6 **Can** Mini Fridge" 1st. Stop-words were deliberately **not** tuned to these queries,
  to avoid fitting the system to examples already seen.
- **Model A handles paraphrase** in these examples: the hoodie query returns
  drawstring-outerwear recalls; the crib query returns crib recalls.
- Cosine values for the top hit ranged from 0.42 (charger query) to 0.74 (peanut butter
  query), illustrating that absolute cosine values differ by query and are not a
  relevance threshold.

## Uncertain product families and leakage risk

`python -m recall_data.family_review` exports the 458 flagged records to
`data/processed/family_review.csv` (git-ignored) with empty `reviewer_family`,
`reviewer_notes`, `reviewed_by` columns. **None of these families is verified.**

| Review reason | Records | `product_family` |
| --- | ---: | --- |
| `keyword_match_only` | 235 | one keyword family (medium) |
| `no_keyword_match` | 142 | null (low) |
| `ambiguous_keywords` | 44 | null (low) — several families matched |
| `multiple_official_categories` | 37 | first official category (medium) |
| **Total** | **458** | 388 food, 70 consumer products |

**Informal spot check (assistant's judgment, NOT ground truth; seeded random sample,
2026-11-15):**
- `keyword_match_only`, 25 of 235: 19 looked plausible, 3 debatable (meat lasagna →
  *Meat and poultry*; sweet rice pancake → *Grain products*; vegetable California roll →
  *Fruits and vegetables*), 3 wrong (Date Walnut Loaf → *Nuts*; Strawberry Sundae Cup →
  *Fruits and vegetables*; Blue Marlin & Vegetable Skewers → *Fruits and vegetables*,
  because "marlin" is not a keyword).
- `multiple_official_categories`, 8 of 37: taking the first official category is often
  not the most specific (hair flat iron → *Clothing and accessories*; surf clams →
  *Processed*; stud sensors → *Household items* rather than *Tools*).
- `ambiguous_keywords`, 8 of 44: abstaining looked correct in all 8 (fish cakes, chicken
  rice soup, mixed products). One shows **brand-name leakage**: "Bib's (Wholesale)
  **Meats** brand blue cheese" matched *Meat and poultry* via the brand.

Conclusion: the heuristic families are a useful triage aid but have a visible error
rate even within the plausible-looking "medium" group, so they cannot serve as labels
or relevance judgments without human review.

### Leakage risks and how they are handled

1. **Label circularity.** Keyword-derived families come from words in the title/product
   text. Using them as training labels would let a model learn the keyword rules and
   inflate any evaluation that uses the same labels. *Handled:* training positives are
   the source notice and its split group; `ml/training` never reads `product_family`
   ([`TRAINING.md`](TRAINING.md)).
2. **Unverified labels as ground truth.** The 458 `needs_review` records must not be used
   as relevance judgments or training targets. *Handled:* relevance comes only from
   human annotations ([`EVALUATION.md`](EVALUATION.md)).
3. **Duplicate and near-duplicate notices.** *Handled:* splits are grouped by title group,
   product key, brand and manual links, then reviewed by a person and frozen
   ([`EVALUATION.md`](EVALUATION.md) §2). Residual risks are listed there.
4. **Query leakage.** Evaluation queries must be written independently of record text and
   of the smoke-test queries; generating queries from titles and evaluating on those titles
   measures memorisation. This is why the template-generated proxy queries are reported
   only as a diagnostic.

Also in place: `search_text` excludes `product_family`, and every heuristic family carries
`family_source`, `family_confidence`, `needs_review` and `review_reason`.

## Commands (from `ml/`)

```bash
python -m retrieval.embed                 # Model A index (downloads the pinned model once)
python -m retrieval.finetuned --label minilm_finetuned \
    --checkpoint artifacts/models/model-b-v1/checkpoints/best --out artifacts/embeddings/model-b-v1
python -m retrieval.finetuned --label minilm_hard_negative \
    --checkpoint artifacts/models/model-c-v1/checkpoints/best --out artifacts/embeddings/model-c-v1
python -m retrieval.smoke                 # realistic consumer queries, sanity check
python -m recall_data.family_review       # export the needs_review records to CSV
```
