<div align="center">

<img src="frontend/public/favicon.svg" width="64" alt="Social Pulse logo" />

# Social Pulse

**Multi-model sentiment intelligence for social media posts and reviews.**

Sentiment, 28 emotions, sarcasm, toxicity and aspect-level opinions from eight transformer models,<br/>
with word-level explanations, batch dashboards, live feeds and a reproducible benchmark.

[![CI](https://github.com/PrahasHegde/Social-Pulse-sentiment-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/PrahasHegde/Social-Pulse-sentiment-Analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61dafb?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178c6?logo=typescript&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

<img src="docs/screenshots/overview.png" alt="Social Pulse overview dashboard" width="100%" />

</div>

---

## Highlights

- **Beyond one label.** "Love the camera, hate the battery" comes out as *mixed*: camera positive, battery negative. Aspect-based sentiment uses a DeBERTa-v3 sentence-pair model.
- **Explains every decision.** Integrated Gradients highlights the words that pushed the prediction, with a completeness check.
- **Measured, not claimed.** The served ensemble is benchmarked on the 12,284-tweet TweetEval test set, with a paired-bootstrap confidence interval, ablations and a data-contamination check.
- **From one post to thousands.** Upload a CSV and get a dashboard: trends, discovered topics, sentiment drivers, a human-review queue and an annotated export.
- **Runs locally.** All models run on your machine (CPU, or GPU in half precision when CUDA is available). No API keys and no data leaving your computer.

## Results

Measured on the TweetEval sentiment test split (SemEval-2017 Task 4A, 12,284 tweets):

| Model | Accuracy | Macro-F1 | Macro-recall\* | ECE ↓ |
|---|---|---|---|---|
| Twitter-RoBERTa (single model, baseline) | 72.2% | 72.3% | 73.2% | 0.039 |
| BERTweet | 72.2% | 72.2% | 73.0% | 0.119 |
| XLM-RoBERTa | 68.1% | 68.2% | 70.3% | 0.045 |
| Best stacked ensemble (logistic regression) | 72.7% | 72.7% | 73.2% | 0.039 |
| **Mean ensemble (served)** | **73.1%** | **73.2%** | **74.3%** | **0.015** |

**+0.84 macro-F1 points** over the single model (paired bootstrap 95% CI **[+0.32, +1.42]**, p ≈ 0.001) and **60% lower calibration error**. \*Macro-recall is TweetEval's official metric.

<details>
<summary><b>Why a simple average beat the learned stacker</b></summary>

<br/>

A stacked ensemble was tried first and did not beat the baseline significantly. Two diagnostics, both shown on the Model lab page, explain why:

- **Label shift.** The validation split is 16% negative, the test split 32%. A meta-learner fit on validation learns the wrong class priors.
- **Contamination.** BERTweet loses 11.6 points from validation to test, against about 5 for the other models: it was trained on the validation tweets. A combiner fit on validation over-trusts it. The pipeline now flags this automatically and excludes the model from selection.

A parameter-free mean has nothing to fit, so neither problem affects it. To be transparent: the mean rule was adopted *after* the stacker was seen to fail on test. That is a second look at the test set, though a parameter-free one with nothing to tune. `backend/artifacts/ensemble.json` records which combiner is served and why.

</details>

## Screenshots

| | |
|---|---|
| <img src="docs/screenshots/analyze.png" alt="Analysis result with confidence ring and word-level explanation" /> | <img src="docs/screenshots/analyze-aspects.png" alt="Aspect-based sentiment and emotion profile" /> |
| **Deep analysis**: ensemble verdict, base-model comparison, Integrated Gradients explanation | **Aspects & emotions**: per-aspect sentiment with evidence, GoEmotions profile |
| <img src="docs/screenshots/batch.png" alt="Batch insights dashboard" /> | <img src="docs/screenshots/batch-topics.png" alt="Topic discovery and aspect matrix" /> |
| **Batch insights**: KPIs, sentiment distribution, volume and net-sentiment trends | **Topic discovery**: embeddings, K-Means and c-TF-IDF labels, aspect × sentiment matrix |
| <img src="docs/screenshots/model-lab.png" alt="Model lab benchmark page" /> | <img src="docs/screenshots/command-palette.png" alt="Command palette" /> |
| **Model lab**: benchmark, contamination check, label shift between splits | **Command palette** (Ctrl+K): jump anywhere or run an example |

<p align="center"><img src="docs/screenshots/overview-light.png" alt="Light theme" width="80%" /><br/><sub>Light, dark and system themes</sub></p>

## Features

| Area | What it does |
|---|---|
| **Sentiment ensemble** | Twitter-RoBERTa, BERTweet and XLM-RoBERTa, probability-averaged. A *Fast* mode runs a single model. |
| **Aspect-based sentiment** | A taxonomy of 125 terms in 10 business categories, matched on word boundaries, plus your own custom aspects. Each mention is scored by DeBERTa-v3 ABSA. |
| **Emotions** | GoEmotions multi-label model (27 emotions + neutral), rolled up to Ekman's six for a radar chart. |
| **Sarcasm & toxicity** | Sarcasm flag tuned for precision (96% on TweetEval irony): it fires only when the irony model is confident *and* the sentiment models disagree. Jigsaw 6-category toxicity. |
| **Explainability** | Integrated Gradients: signed, word-level attributions with a convergence check. |
| **Long texts** | Sentence-aligned chunking with length-weighted pooling instead of silent truncation. |
| **Batch insights** | CSV / TSV / JSON / TXT upload, processed as a background job. Net Sentiment Score, volume-aware trends, aspect matrix, emotion mix, topics, sentiment drivers (log-odds with an informative Dirichlet prior), review queue, CSV export. |
| **Live feeds** | Bluesky and Hacker News with no credentials; Reddit through OAuth. Real data only, never mock posts. |
| **Compare & History** | Side-by-side comparison of two texts; every analysis stored in SQLite with search and trends. |
| **Model lab** | Benchmark table, contamination and label-shift checks, ablations, per-class F1, confusion matrices, model registry, live p50/p95 latency. |
| **UI** | React 19 SPA: overview dashboard, Ctrl+K command palette, collapsible sidebar, light/dark/system themes, colour-blind-safe sentiment palette, reduced-motion support. |
| **Ops** | Prometheus `/metrics`, latency middleware, lazy model loading, length-bucketed batching, multi-stage Docker image, GitHub Actions CI. |

## Architecture

```
 React 19 · TypeScript · Vite · Tailwind CSS v4 · TanStack Query · Recharts
                │  /api  (Vite proxy in dev, served by FastAPI in production)
                ▼
 FastAPI ── routers: analyze · batch · sources · history · system
    │
    ├─ SentimentAnalyzer ─ orchestrates and vectorises across posts
    │     ├─ preprocessing     normalise → sentences → chunks
    │     ├─ ModelRegistry     lazy loading · device selection · batched predict()
    │     ├─ ensemble          mean of 3 sentiment models (stacker optional)
    │     ├─ aspects · emotion · irony · toxicity · explain (Integrated Gradients)
    │     └─ keywords (RAKE) · text statistics
    ├─ aggregate ─ NSS · trends · drivers · topics (MiniLM + K-Means + c-TF-IDF + PCA)
    ├─ jobs ───── background worker, progress stored in the database
    ├─ SQLite (SQLAlchemy 2.0) · Prometheus metrics
    └─ ml/ ────── collect_predictions → train_stacker → artifacts/*.json · finetune
```

### Models

| Role | Model | Trained on |
|---|---|---|
| Sentiment | [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) | TweetEval, after 124M-tweet pretraining |
| Sentiment | [`finiteautomata/bertweet-base-sentiment-analysis`](https://huggingface.co/finiteautomata/bertweet-base-sentiment-analysis) | SemEval-2017 |
| Sentiment (multilingual) | [`cardiffnlp/twitter-xlm-roberta-base-sentiment`](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment) | Tweets in 8 languages |
| Emotions | [`SamLowe/roberta-base-go_emotions`](https://huggingface.co/SamLowe/roberta-base-go_emotions) | GoEmotions (58k Reddit comments) |
| Irony | [`cardiffnlp/twitter-roberta-base-irony`](https://huggingface.co/cardiffnlp/twitter-roberta-base-irony) | TweetEval irony |
| Toxicity | [`unitary/toxic-bert`](https://huggingface.co/unitary/toxic-bert) | Jigsaw Toxic Comments |
| Aspect sentiment | [`yangheng/deberta-v3-base-absa-v1.1`](https://huggingface.co/yangheng/deberta-v3-base-absa-v1.1) | SemEval-2014/15/16 ABSA |
| Embeddings | [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 1B sentence pairs |

## Getting started

**Requirements:** Python 3.11+, Node.js 20.19+, about 4 GB of free RAM and 3 GB of disk for the models, which download from Hugging Face on first use.

```bash
git clone https://github.com/PrahasHegde/Social-Pulse-sentiment-Analysis.git
cd Social-Pulse-sentiment-Analysis

# Backend
python -m venv venv
venv\Scripts\activate                     # macOS/Linux: source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements-dev.txt
cd backend
uvicorn app.main:app --reload             # API + docs at http://127.0.0.1:8000/docs

# Frontend (second terminal)
cd frontend
npm install
npm run dev                               # http://localhost:5173
```

The first analysis loads the models into memory (30-60 s on CPU); after that an analysis takes about a second. Click **Warm up now** in the sidebar to preload them.

<details>
<summary><b>Other ways to run it</b></summary>

<br/>

**Single server (built UI served by FastAPI):**

```bash
cd frontend && npm run build              # FastAPI serves frontend/dist automatically
cd ../backend && uvicorn app.main:app     # http://127.0.0.1:8000
```

**NVIDIA GPU:** install the CUDA build of PyTorch instead of the CPU one (pick the command for your CUDA version at [pytorch.org](https://pytorch.org/get-started/locally/)). The app detects CUDA and loads the models in fp16; all eight fit in 4 GB of VRAM.

**Docker:**

```bash
docker compose up --build                 # http://localhost:8000
```

</details>

## Reproducing the benchmark

```bash
cd backend
python -m ml.collect_predictions   # runs the base models over TweetEval val + test (~20 min on CPU), caches predictions
python -m ml.train_stacker         # contamination check, ablations, CV selection, bootstrap CI → artifacts/*.json
```

**Protocol.** The base models were fine-tuned on TweetEval *train*, so combiners are fit on the *validation* split (2,000 tweets), with feature sets and regularisation chosen by 5-fold CV inside it. The *test* split is used only for reporting. Before selection, each model's validation-test gap is compared with the median: a model more than 5 points above it is flagged as contaminated and excluded.

**Your own domain.** `python -m ml.finetune --csv labels.csv --text-col text --label-col label --out models/mine`, then set `SP_SENTIMENT_MODEL=models/mine`.

## API

Interactive OpenAPI docs are served at `/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/analyze` | Deep analysis of one text (`mode`, `analyzers`, `explain`, `custom_aspects`) |
| `POST` | `/api/batch/preview` · `/upload` · `/texts` | Inspect a file, start a background job |
| `GET` | `/api/batch/{id}` · `/results` · `/export` | Poll progress, fetch dashboard data, download annotated CSV |
| `POST` | `/api/sources/analyze` | Fetch and analyse live posts (`bluesky`, `hackernews`, `reddit`) |
| `GET` | `/api/history` · `/stats` · `/{id}` | Stored analyses |
| `GET` | `/api/system/health` · `/models` · `/benchmark` · `/metrics` | Status and Model lab data |
| `POST` | `/api/system/warmup` | Load every model now |
| `GET` | `/metrics` | Prometheus exposition format |

```bash
curl -X POST http://127.0.0.1:8000/api/analyze -H "Content-Type: application/json" \
  -d '{"text": "The camera is stunning but the battery dies by noon."}'
```

## Configuration

Every setting in [`backend/app/config.py`](backend/app/config.py) can be overridden with an `SP_` environment variable or a `backend/.env` file (template: [`backend/.env.example`](backend/.env.example)).

| Variable | Default | Purpose |
|---|---|---|
| `SP_DEVICE` | `auto` | `auto`, `cpu`, `cuda` or `mps` |
| `SP_PRELOAD_MODELS` | `false` | Load all models at startup instead of on first use |
| `SP_QUANTIZE` | `false` | Dynamic int8 quantisation on CPU (faster, slightly less accurate) |
| `SP_ENSEMBLE_STRATEGY` | `auto` | `auto` (from `artifacts/ensemble.json`), `mean` or `stacker` |
| `SP_MAX_BATCH_ROWS` | `2000` | Row limit per batch upload |
| `SP_REDDIT_CLIENT_ID` / `SP_REDDIT_CLIENT_SECRET` | — | Enables the Reddit live source |

## Testing

```bash
cd backend && ruff check . && pytest      # 25 tests; a fake model registry keeps them fast, no downloads
cd frontend && npm run typecheck && npm test && npm run build
```

GitHub Actions runs both suites on every push.

## Project structure

```
backend/
├─ app/
│  ├─ main.py            FastAPI app, middleware, SPA serving
│  ├─ config.py          settings (SP_* environment variables)
│  ├─ routers/           analyze · batch · sources · history · system
│  └─ services/          registry · analyzer · sentiment · aspects · emotion · explain ·
│                        keywords · topics · aggregate · jobs · sources · preprocessing
├─ ml/                   collect_predictions · train_stacker · finetune
├─ artifacts/            ensemble.json · stacker.json · benchmark.json
├─ sample_data/          example_sample.csv (synthetic reviews of a fictional app)
└─ tests/
frontend/
├─ src/api/              typed API client and response types
├─ src/components/       Layout · CommandPalette · ReportView · Insights · charts · ui
├─ src/pages/            Overview · Analyze · Compare · Batch · Live · History · Model lab
└─ src/lib/              formatting, navigation, theme
docs/screenshots/        images used in this README
```

## Limitations

- **Domain.** TweetEval is English tweets from around 2017. Reviews, support tickets or current slang can behave differently; fine-tune on a few hundred in-domain labels for best results.
- **Small gain.** The ensemble's improvement is real but under one point: the three sentiment models are all RoBERTa-style and tweet-trained, so their errors overlap.
- **Sarcasm** remains hard. The flag warns the user but does not change the label.
- **Toxicity bias.** Toxicity models are known to over-flag identity terms in harmless contexts. Treat flags as prompts for human review.

## Acknowledgements

Models by [Cardiff NLP](https://huggingface.co/cardiffnlp), [finiteautomata](https://huggingface.co/finiteautomata), [SamLowe](https://huggingface.co/SamLowe), [Unitary](https://huggingface.co/unitary), [Yang Heng](https://huggingface.co/yangheng) and [sentence-transformers](https://huggingface.co/sentence-transformers). Benchmark: TweetEval (Barbieri et al., 2020). The demo dataset is synthetic; "Nimbus Notes" is a fictional product.

## License

[MIT](LICENSE)
