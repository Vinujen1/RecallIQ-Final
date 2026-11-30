# RecallIQ

**Find the official Canadian recall notice that matches the product you own.**
ARTE 4110U Deep Learning Final Project (Group 5), Ontario Tech University.

> RecallIQ points to official notices. It never decides that a product is recalled or safe:
> a match is not confirmation, and no match does not mean a product is safe.

## 1. Overview

A consumer describes a product in plain words ("Bell youth bike helmet", "peanut butter ice
cream salmonella", "heater model XJ-500"). RecallIQ ranks Government of Canada recall notices
for that description. It can also check product codes exactly against each notice and write
a short summary grounded only in the retrieved notices. Every result links to the official
notice on `recalls-rappels.canada.ca`.

The machine-learning contribution is a **controlled comparison of four retrieval models**
over the same index: a BM25 baseline, a pretrained sentence encoder (Model A), and two
contrastively fine-tuned versions of it (Model B with in-batch negatives, Model C with added
hard negatives). The comparison uses leakage-aware, human-reviewed data splits.

## 2. Features

| Feature | What it does | Where |
|---|---|---|
| **Four retrieval models** | BM25, Model A, Model B and Model C, selectable per search | `ml/retrieval/`, `POST /search` |
| **Deterministic identifier checks** | Extracts UPC / model / lot / best-before codes from the query and each notice and compares them **exactly** (MATCH / MISMATCH / UNKNOWN). Embeddings treat "XJ-500" and "XJ-600" as near-identical; recalls do not | `ml/verification/` |
| **Grounded RAG summary** | GPT-4o-mini summarises the top notices; the answer is shown only if it passes deterministic grounding checks, otherwise a fixed template answer is shown with the reason | `ml/rag/`, `POST /explain` |
| **Search filters** | Domain (food / consumer product) and official category, applied before ranking | `POST /search` |
| **Model Lab** | Training curves, proxy metrics with bootstrap confidence intervals, and a live four-model comparison | `/model-lab` |
| **Leakage-aware evaluation** | Grouped 60/20/20 split frozen after 81 human pair decisions; annotation tooling; Recall@5, MRR@10, nDCG@10, false-match rate | `ml/evaluation/` |

## 3. Architecture

```
Browser ──► frontend/ (Next.js 16, :3000) ──HTTP/JSON──► backend/ (FastAPI, :8000)
                                                            │  read-only SQLite + model artifacts
data/raw/HCRSAMOpenData.csv ──► ml/recall_data ──► data/processed/recalliq.db
                                ml/training ──► ml/artifacts/models/*     (checkpoints)
                                ml/retrieval ──► ml/artifacts/embeddings/* (per-model indexes)
query ─► {BM25 | A | B | C} ─► top-k ─► identifier checks ─► [/explain: evidence ─► GPT ─► guards]
```

- **`ml/`** is an offline Python package (data pipeline, training, evaluation, retrieval,
  verification, RAG). The backend installs and imports the same package, so queries and
  documents are always encoded by the same code.
- **`backend/`** serves the API and only *loads* artifacts. A missing or mismatched model
  disables only that model (HTTP 503 with the reason); BM25 needs only the database.
- **`frontend/`** is UI only; it holds no business logic and no secrets.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness |
| GET | `/recalls`, `/recalls/{id}`, `/categories` | Browse notices and categories |
| GET | `/search/models` | Which of the four models are servable, and why not |
| POST | `/search` | `{"query", "model", "top_k", "domain", "category"}` → ranked notices + identifier checks |
| POST | `/explain` | Same body (`top_k` ≤ 5) → grounded summary, cited evidence, official URLs, disclaimer |

Full schemas, design decisions and the Docker deployment view:
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), and the interactive API docs at `/docs`.

## 4. Retrieval Models

All models search the same fixed index of **1,000 Government of Canada recall notices**
(a seeded, stratified sample of 10,586 eligible food and consumer-product recalls).

| API name | Model | How it ranks |
|---|---|---|
| `bm25` | BM25 baseline | Okapi BM25 over title + product + issue + category |
| `minilm` | **Model A**: `sentence-transformers/all-MiniLM-L6-v2` (pinned revision) | Cosine similarity of mean-pooled, L2-normalised 384-d embeddings |
| `minilm_finetuned` | **Model B**: Model A fine-tuned with a contrastive loss, in-batch negatives only | Same as A, with weights trained on recall query pairs |
| `minilm_hard_negative` | **Model C**: Model B's recipe plus one mined hard negative per query | Same as B; trained to separate look-alike notices |

- **Training data.** (query, recall) pairs generated deterministically from training-split
  notices only (brand/product/issue templates and consumer-style questions). Leakage checks
  refuse overlapping groups.
- **Loss.** MultipleNegativesRanking (InfoNCE): for a batch of B queries, the logits are
  `scale · cos(q_i, c_j)` over the B positives (plus B hard negatives for Model C).
  Cross-entropy pushes each query towards its own positive and away from every other
  candidate. Candidates from the query's own product group are masked, so near-duplicate
  notices are not treated as negatives.
- **Hard negatives (Model C).** Training-split notices a person judged `DISTINCT` come first
  (123 training pairs start with one). Further look-alikes are mined from BM25 results and
  the positive's nearest MiniLM neighbours. Anything that might be the same product (same
  group, brand group, or product-key Jaccard ≥ 0.5) is excluded. One of the top 3 is
  sampled each step.
- **Controlled comparison.** The B and C configurations differ only in
  `hard_negatives_per_pair` (0 vs 3); data, order, optimiser, seed and schedule are identical.

BM25 scores and cosine similarities are on different scales. Each response carries a
`score_type`, and the UI never shows scores as probabilities. Details:
[`docs/RETRIEVAL.md`](docs/RETRIEVAL.md), [`docs/TRAINING.md`](docs/TRAINING.md).

## 5. Setup and Execution

### Docker

Requirements: Docker with Compose v2. Restore the artifacts from the bundle
([below](#run-the-evaluated-models-without-retraining)) or build them on the host
([below](#required-dataset-and-model-artifacts)) first; Compose mounts `data/processed/` and
`ml/artifacts/` **read-only** into the backend container. Missing neural artifacts only
disable those models.

```bash
cp .env.docker.example .env.docker      # optional: OpenAI settings for /explain; never commit it
docker compose up -d --build            # UI http://localhost:3000, API http://localhost:8000/docs
docker compose ps                       # backend should report (healthy)
docker compose logs -f backend          # follow API logs
docker compose down                     # stop and remove the containers
```

Without `.env.docker`, `/explain` uses the deterministic template answer. Both ports are
bound to `127.0.0.1`. The first Model A request downloads the pretrained model into a named
volume (`hf-cache`).

> Verification status: the Compose file validates (`docker compose config`), but the Docker
> stack was **not re-run at the final freeze** (no Docker daemon was available). The local
> execution path below, including restoration from the bundle, was verified end to end.

### Normal local execution

Requirements: Python 3.12, Node.js 20+, Git. The commands use Git Bash on Windows; in
PowerShell, activate with `.venv\Scripts\Activate.ps1`.

```bash
# Backend (from the repository root)
cd backend
python -m venv .venv
source .venv/Scripts/activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt -r ../ml/requirements.txt
pip install -e ../ml                 # makes recall_data, retrieval, training, rag, ... importable
cp .env.example .env                 # then edit; never commit .env
uvicorn app.main:app --reload --port 8000      # API docs at http://localhost:8000/docs
python -m app.llm_check              # optional: verify the OpenAI key and model
```

```bash
# Frontend (second terminal)
cd frontend
npm ci                               # exact versions from package-lock.json
cp .env.example .env.local           # NEXT_PUBLIC_API_BASE_URL (default http://localhost:8000)
npm run dev                          # http://localhost:3000 (or: npm run build && npm run start)
```

`ml/requirements.txt` installs PyTorch (CPU build on Windows; a large download). AI summaries
need `RECALLIQ_LLM_PROVIDER=openai` and `OPENAI_API_KEY` in `backend/.env`, never in the
frontend. Without them, `/explain` uses the deterministic template. The first MiniLM request
loads the model (about 15–30 s on CPU). On Windows, prefer `127.0.0.1` in API clients.



### Run the evaluated models without retraining

The exact evaluated model artifacts are packaged separately in `RecallIQ-Reproducibility-Bundle.zip` (approximately 245 MB).

**[Download RecallIQ Reproducibility Bundle (Google Drive)](https://drive.google.com/drive/folders/18mJyndcdcJtE0GvzOO4BquYhDWn3YXqx?usp=drive_link)**

Open the Google Drive folder and download `RecallIQ-Reproducibility-Bundle.zip`.

The bundle contains:
- The 1,000-notice database and frozen dataset splits.
- Model A, B, and C embedding indexes.
- Evaluated Model B and Model C checkpoints.
- Pinned pretrained MiniLM files (revision `1110a243`).
- The original source-data snapshot (Open Government Licence – Canada).
- Restoration instructions and integrity manifests.

The bundle excludes private human evaluation queries, relevance judgments, and credentials.

**SHA-256 checksum:**

`3dca171fdf66cd7051dc7427d4cf2fa575a20cf88b070428293d5370e7314122`

Verify the downloaded ZIP using:

`Get-FileHash .\RecallIQ-Reproducibility-Bundle.zip -Algorithm SHA256`

The included `RESTORE.md`, `MANIFEST.md`, and `manifest.json` document restoration procedures, file hashes, and fingerprints.

Windows PowerShell (paths are examples):

```powershell
# 1. Extract (use a short path: Windows limits paths to 260 characters)
Expand-Archive -Path .\RecallIQ-Reproducibility-Bundle.zip -DestinationPath C:\RecallIQ-bundle
Set-Location C:\RecallIQ-bundle\RecallIQ-Reproducibility-Bundle

# 2. Verify every file; must print "checksum failures: 0"
$bad = 0
Get-Content .\SHA256SUMS | ForEach-Object {
    $hash, $file = $_ -split ' \*', 2
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLower() -ne $hash) { "FAILED $file"; $bad++ }
}
"checksum failures: $bad"

# 3. Restore the expected paths: artifacts into this repository's clone, MiniLM into the HF cache
robocopy .\repo C:\RecallIQ /E                                     # exit codes 0-7 mean success
robocopy .\hf-cache\hub "$env:USERPROFILE\.cache\huggingface\hub" /E

# 4. Start the API: no retraining, no model download, no OpenAI key
Set-Location C:\RecallIQ\backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt -r ..\ml\requirements.txt
pip install -e ..\ml
$env:HF_HUB_OFFLINE = "1"
uvicorn app.main:app --port 8000

# 5. Start the UI (second window)
Set-Location C:\RecallIQ\frontend
npm ci
npm run build
npm run start                                                      # http://localhost:3000
```

Inference check (third window): all four models must report `available = True`.

```powershell
(Invoke-RestMethod http://localhost:8000/search/models).models | Format-Table model, available
Invoke-RestMethod -Method Post -Uri http://localhost:8000/search -ContentType 'application/json' `
  -Body '{"query":"my kid''s stroller wheel came off","model":"minilm_finetuned","top_k":3}' |
  Select-Object -ExpandProperty results | Format-Table rank, recall_id, title
```

`minilm_finetuned` is Model B and `minilm_hard_negative` is Model C. Without `backend\.env`
the API needs no API key: search works for all four models and `/explain` returns the
deterministic template answer. A fine-tuned index is served only if its checkpoint's
SHA-256 matches the hash recorded in the index.

**Retrain Models B and C independently (optional).** From `ml\` with the virtual environment
active, after restoring the bundle (or building items 1–4 below):

```powershell
python -m training.train --config configs/model_b.json --run-name model-b-retrain
python -m training.train --config configs/model_c.json --run-name model-c-retrain
```

Seed 4110; multi-seed configurations are `configs/model_{b,c}_v2_seed{4110,4111,4112}.json`
([`docs/TRAINING.md`](docs/TRAINING.md)). The training pairs are rebuilt exactly (their
fingerprints are recorded in each run's `run_info.json`), but retrained weights may differ
slightly with hardware, thread count and library versions, so the bundled checkpoints are
the evaluated ones. Do not run `evaluate --split test`: the held-out test was evaluated once
and is audit-logged ([`docs/EVALUATION.md`](docs/EVALUATION.md) §7).

### Required dataset and model artifacts

Processed datasets, split manifests and model checkpoints are **stored locally and not
committed** (they are large or derived from a separately licensed download). To use the
exact evaluated artifacts, restore them from the bundle (previous section). To build them
yourself, run these from `ml/` with the backend virtual environment active, in this order:

| # | Artifact | Path | How to produce |
|---|---|---|---|
| 1 | Official CSV | `data/raw/HCRSAMOpenData.csv` | Download the Government of Canada *Recalls and Safety Alerts* open data. The live file changes daily; the exact snapshot used (SHA-256 `30ad9683…`, 2026-11-14) is in the bundle |
| 2 | Database (enough for BM25) | `data/processed/recalliq.db` | `python -m recall_data.build` (seed 4110, 1,000 notices) |
| 3 | Frozen split manifest (training/evaluation only) | `data/processed/splits/recall_splits_v1.json` | `python -m evaluation.split_review apply` (from the tracked human decisions in `data/reviews/`); check with `python -m evaluation.split_review status` |
| 4 | Model A index | `ml/artifacts/embeddings/all-MiniLM-L6-v2/` | `python -m retrieval.embed` (downloads ~92 MB once) |
| 5 | Model B / C checkpoints | `ml/artifacts/models/model-{b,c}-v1/checkpoints/best/` | `python -m training.train --config configs/model_b.json --run-name model-b-v1` (and `model_c` / `model-c-v1`) |
| 6 | Model B / C indexes | `ml/artifacts/embeddings/model-{b,c}-v1/` | `python -m retrieval.finetuned --label minilm_finetuned --checkpoint artifacts/models/model-b-v1/checkpoints/best --out artifacts/embeddings/model-b-v1` (and `minilm_hard_negative` / model-c) |

Each index records the corpus fingerprint and the checkpoint's weight hash or model
revision; a stale or mismatched index is refused, not silently used. All paths can be
overridden in `backend/.env`.

### Checks and tests

```bash
python -m pytest                     # repository root, venv active (pytest.ini sets import paths)

cd frontend
npx tsc --noEmit && npm run lint && npm run build
npm run test:unit                    # pure helpers
npm run test:e2e                     # Playwright, desktop + mobile; needs the backend on :8000
```

Tests never touch real data, models or OpenAI unless stated: they build a synthetic CSV and
use a deterministic fake encoder, and an autouse fixture blocks any real OpenAI client. Tests
that need the real database or trained checkpoints are skipped until those exist.

## 6. Training and Evaluation

```bash
# from ml/
python -m training.train --config configs/model_b.json --run-name model-b-v1
python -m training.train --config configs/model_c.json --run-name model-c-v1
python -m evaluation.proxy_eval --pairs artifacts/models/model-b-v1/validation_pairs.jsonl \
    --checkpoint model_b=artifacts/models/model-b-v1/checkpoints/best \
    --checkpoint model_c=artifacts/models/model-c-v1/checkpoints/best
python -m reports.figures --help     # regenerate experiments/reports from run files
```

- **Configuration.** AdamW (lr 2e-5, weight decay 0.01), 10 % warmup + linear decay, batch 32,
  ≤ 4 epochs, early-stopping patience 2, seed 4110; CPU training (PyTorch 2.15.0+cpu). The v2
  configurations add duplicate-text masking and seeds 4110–4112 for the multi-seed experiment.
- **Model selection.** Checkpoints are selected every epoch on validation proxy MRR@10. The
  model (Model B) was selected on human-validation MRR@10 before the held-out test, which was
  then evaluated **once** (`evaluate --split test` requires `--confirm-final-test`; the run
  is audit-logged). See [`docs/EVALUATION.md`](docs/EVALUATION.md) §7.
- **Reproducibility.** Seeds, configurations, git commit, library versions and per-epoch
  history are stored with each run; lightweight copies are in `experiments/runs/`. Tables and
  figures in `experiments/reports/` are generated from those files, never written by hand.
  Source data SHA-256 `30ad96831dd5d99cc16d63e94fb7ba43c558c464abab8ad73c62cd931aeae84d`;
  corpus fingerprint `7d75d98bb50c7949715ce833e2cc639a499d7c3e90ecf577ae1019e449bb1e2d`;
  frozen split assignment fingerprint
  `5612e28dc9e2e4d6ef4fac2392a2ba9d2b649e33f12060122aa749bec37b0987`.
- **Procedural vs bit-identical reproduction.** The corpus, frozen splits and training pairs
  rebuild exactly (fingerprints above and in each `run_info.json`), and training is seeded
  with deterministic algorithms requested. Retrained weights are still not guaranteed to be
  bit-identical across hardware, thread counts and library versions. The exact evaluated
  weights are provided in the reproducibility bundle (§5).
- **Human evaluation.** Human-written queries with relevance judgments are evaluated with
  `python -m evaluation.evaluate` following [`docs/QUERY_WRITING_GUIDE.md`](docs/QUERY_WRITING_GUIDE.md)
  and [`docs/EVALUATION.md`](docs/EVALUATION.md). Completed with 16 validation and 6 test
  queries, all single-annotator (one person, no independent review); results in §7.

## 7. Results

**Proxy validation metrics only; these are not human judgments.** They come from
**391 generated validation queries** (deterministic templates over validation notices) on
the 1,000-notice index. Source: [`experiments/reports/tables.md`](experiments/reports/tables.md).

| System | Recall@5 | MRR@10 | nDCG@10 | False match @1 |
|---|---:|---:|---:|---:|
| BM25 | 0.9680 | 0.9702 | 0.9627 | 4.9 % (19/391) |
| Model A (pretrained MiniLM) | 0.9463 | 0.9367 | 0.9305 | 9.0 % (35/391) |
| Model B (fine-tuned) | 0.9706 | 0.9743 | 0.9640 | 4.1 % (16/391) |
| Model C (hard negatives) | 0.9719 | 0.9769 | 0.9670 | 3.6 % (14/391) |

Paired ΔMRR@10 with 95 % bootstrap CIs over queries (10,000 resamples):

| Comparison | ΔMRR@10 | 95 % CI |
|---|---:|---|
| B − A | +0.0376 | [+0.0215, +0.0556] |
| C − B | +0.0026 | [−0.0033, +0.0090] |
| B − BM25 | +0.0040 | [−0.0079, +0.0158] |
| C − BM25 | +0.0066 | [−0.0048, +0.0181] |

- **Supported:** fine-tuning improves the pretrained model (B − A CI excludes zero).
- **Not supported:** C over B. Over 3 training seeds C was higher each time, but by only
  +0.0023 MRR@10 (sd 0.0013; [`experiments/reports/seeds.md`](experiments/reports/seeds.md))
  on a proxy close to its ceiling.
- **Not supported:** fine-tuned models over BM25 (within noise).

### Human-written queries (single annotator)

Written and judged by one team member (no independent review). Model B was **selected** on
validation MRR@10 before the test; the test was then evaluated once. Source:
[`experiments/reports/presentation/tables.md`](experiments/reports/presentation/tables.md)
(generated from checksum-verified reports; [`docs/EVALUATION.md`](docs/EVALUATION.md) §7).

| System | Validation (16) R@5 / MRR@10 / nDCG@10 | Final test (6) R@5 / MRR@10 / nDCG@10 |
|---|---|---|
| BM25 | 0.4185 / 0.5443 / 0.5023 | 0.7083 / 0.8333 / 0.7861 |
| Model A | 0.6086 / 0.6094 / 0.5996 | 1.0000 / 1.0000 / 0.9971 |
| **Model B (selected)** | 0.6685 / 0.7589 / 0.7378 | 0.9583 / 1.0000 / 0.9892 |
| Model C | 0.6492 / 0.6896 / 0.6961 | 0.9583 / 1.0000 / 0.9863 |

- **Not supported (human validation):** any pairwise difference. B − A +0.1496
  [−0.0446, +0.3594]; C − B −0.0693 [−0.1615, +0.0030]; C − BM25 +0.1453 [−0.1354, +0.4214]
  (95 % paired bootstrap CIs). Model B is the selected model, not a model shown to be better.
- **Test:** Models A, B and C all reach MRR@10 = 1.000 on 6 queries; it cannot rank them.
- Generated proxy queries overstate quality: every system scores ≥ 0.936 MRR@10 on the proxy
  but 0.544–0.759 on human validation queries.

Presentation figures: [`experiments/reports/presentation/`](experiments/reports/presentation/).
Learning curves: [`loss_model_b.svg`](experiments/reports/loss_model_b.svg),
[`loss_model_c.svg`](experiments/reports/loss_model_c.svg),
[`validation_loss_compare.svg`](experiments/reports/validation_loss_compare.svg),
[`proxy_mrr_compare.svg`](experiments/reports/proxy_mrr_compare.svg).

## 8. Repository Structure

```
RecallIQ/
├── backend/            FastAPI service (config, routers, schemas) + Dockerfile
├── frontend/           Next.js App Router UI: /, /search, /recalls/[id], /model-lab, /how-it-works + Dockerfile
├── ml/                 Offline Python package (installed editable; also imported by the API)
│   ├── recall_data/    CSV → cleaned, grouped, sampled corpus → SQLite
│   ├── retrieval/      BM25, MiniLM encoder, fine-tuned indexes, SearchEngine
│   ├── training/       Pair generation, hard-negative mining, contrastive trainer
│   ├── evaluation/     Splits, split review, annotation tools, metrics, proxy evaluation
│   ├── verification/   Deterministic UPC / model / lot / best-before matching
│   ├── rag/            Evidence selection, OpenAI adapter, grounding guards
│   ├── reports/        Generates experiments/reports from run files
│   └── configs/        Training configurations (Models B and C, v1 and seeds 4110–4112)
├── data/               raw/ + processed/ (local only), annotations/ (format + templates), reviews/ (split review evidence)
├── experiments/        Run configs + histories (runs/) and generated tables/figures (reports/)
├── docs/               Method and design documentation
├── tests/              pytest suites: backend, ml, training, evaluation, verification, rag, reports
├── compose.yaml        Docker Compose stack (backend + frontend)
└── .env.docker.example Optional Docker settings template
```

## 9. Documentation

| Document | Contents |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Components, design decisions, Docker deployment, API schemas, data model |
| [`docs/DATA_PIPELINE.md`](docs/DATA_PIPELINE.md) | Filtering, cleaning, grouping and sampling of the official CSV |
| [`docs/RETRIEVAL.md`](docs/RETRIEVAL.md) | BM25 and Models A–C, score semantics, index integrity, leakage risks |
| [`docs/TRAINING.md`](docs/TRAINING.md) | Pair generation, contrastive loss, hard-negative mining, multi-seed experiment |
| [`docs/EVALUATION.md`](docs/EVALUATION.md) | Frozen split, annotation workflow, review modes, metrics, test-set rules |
| [`docs/QUERY_WRITING_GUIDE.md`](docs/QUERY_WRITING_GUIDE.md) | Protocol for writing and judging human evaluation queries |
| [`docs/RAG.md`](docs/RAG.md) | RAG flow, safeguards, configuration, observability, limitations |
| [`ml/README.md`](ml/README.md) | Module guide for the `ml/` package |
| [`frontend/README.md`](frontend/README.md) | Frontend routes, layout and checks |
| [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md) | Member contributions and AI-use disclosure |

Data source: Government of Canada *Recalls and Safety Alerts* open data, downloaded as a CSV.
RecallIQ does not scrape government webpages; record URLs point to the official notices.

## 10. Limitations

- **Small, single-annotator human evaluation.** 16 validation and 6 test queries, written
  and judged by one person with no independent review; some are close paraphrases, and
  unjudged notices count as non-relevant. No difference between models is statistically
  significant on these queries, and the test is too small and too easy to rank Models A–C.
- **Proxy metrics overstate accuracy.** Generated queries share wording with the notices and
  favour lexical matching.
- **Model C vs B is unresolved** on both the proxy and the human queries (see Results).
- **English only.** The corpus is English; French queries retrieve poorly.
- **Split review** was done by one reviewer, and only for candidate pairs above lexical and
  embedding similarity thresholds; the splits are not claimed to be leakage-free
  ([`docs/EVALUATION.md`](docs/EVALUATION.md) §2).
- **Identifier checks** have little to match: only 6 of the 1,000 indexed notices contain an
  extractable code, because the corpus uses the CSV fields rather than full notice pages.
- **Corpus scope.** A 1,000-notice sample of food and consumer-product recalls; English only.
- **RAG guards are lexical.** They catch invented codes, names, URLs and ids and unhedged
  safety claims, but cannot prove that every paraphrase is entailed by the evidence.
- **Code provenance.** Most training runs were made from a working tree with uncommitted
  changes (recorded in each `run_info.json`; see [`docs/TRAINING.md`](docs/TRAINING.md)).
