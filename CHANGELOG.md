# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

### Changed

- The API is woken when someone opens the web app instead of being kept awake around the
  clock. A script at the top of the page asks the API for `/health` while the page loads,
  before the app's code has downloaded, with a `preconnect` to the API address; the app
  reuses that answer and, until the API first answers, checks again every 2 seconds
- A message appears when the visitor asks for something (opens or writes a ticket,
  scores a file, votes or opens Monitoring) while the API is still starting, and a short
  one when it is ready. Nothing is shown while they only read or when the API is already
  up. This replaces the banner that appeared on every slow start
- New brand mark: a square whose top-right quarter has stepped out of it, in ink and
  stamp violet. It replaces the ticket-stub tile in the header, favicon, app icons, share
  image and README logos. The mark follows the light and dark themes, and the construction
  rules are in `frontend/DESIGN.md`

### Fixed

- Groq shut down `llama-3.1-8b-instant` on 2026-08-16, so drafted replies on Groq would
  have failed. The Groq provider now uses `openai/gpt-oss-20b` with low reasoning effort
  and a larger token budget, both set per provider in the config

### Removed

- The keep-alive workflow that pinged the Render API every 14 minutes

## [1.7.0] - 2026-11-25

### Added

- Semantic model that decides the queue and the risk from the meaning of a ticket: similar
  past tickets for familiar ones, linear models trained on 288 hand-written shop tickets
  for the rest. On 40 holdout shop tickets it chooses 34 right queues (17 before) and
  orders urgency with a ROC-AUC of 0.922 (0.527 before)
- Hand-written shop test set of 80 tickets, half of it held out, and an evaluation that
  breaks the public test split down by similarity to the training tickets
- `make semantic` and `make evaluate-semantic`, the `resolveiq-semantic` registry entry,
  a model card and `service.decisions` to switch back
- Reasons that quote similar past tickets or the closest urgent example

### Changed

- The production alert threshold is 0.15. Calm tickets are flagged far less often, and
  some urgent tickets in calm language are no longer flagged
- Highlights come from removing words, which raises the median response to about 0.3 s
- The lite bundle no longer contains DistilBERT: 50 MB instead of 105 MB
- The About page reports the new results with their limits

### Fixed

- Explaining a ticket no longer rebuilds the TF-IDF vocabulary each time

## [1.6.0] - 2026-11-24

### Added

- Web app redesigned as a sorting office. Triage opens on an inbox of twelve sample
  tickets ranked by risk, next to the ticket being sorted
- Sorting rack: one pigeonhole per queue, filled in proportion to its probability, with
  the ticket's slip dropping into the chosen one
- Words behind the queue or the risk marked in the message itself, switchable in place
- About page with how it works, the measured results next to the simple baselines, and
  the limits
- Keyboard control: `/` searches, `n` starts a ticket, arrow keys move, Enter opens
- Every ticket, page and new-ticket form has its own address, so links and the back
  button work
- Work that failed while the server was away is done again when it returns

### Changed

- `category.top` in the API lists all ten queues instead of three
- One bundled typeface (Archivo, whose width axis replaces three families), a new palette
  for both themes, and a new logo, icons and share image
- Wide tables turn into one block per row on phones
- The app says plainly where the models are weak instead of overstating their results

### Removed

- The single-ticket Analyze page, its verdict strip and the count-up animation

## [1.5.0] - 2026-11-20

### Added

- Oracle Cloud Always Free deployment in `deploy/oracle/`: a setup script for Ubuntu
  24.04 on Ampere A1, a hardened systemd service, Caddy with free HTTPS on an sslip.io
  name or your own domain, `make oracle-push` to copy the models and web app over SSH,
  and an update script. Runs the full service on a server that never sleeps

### Changed

- Hugging Face Spaces that run code now need a paid plan, so they are no longer
  presented as free: `deploy_space.py` uploads only with `--paid-plan`
  (`make deploy-space PAID=1`), and the docs point to Oracle Cloud and Render

## [1.4.0] - 2026-11-20

### Added

- Lite runtime (`RESOLVEIQ_RUNTIME=lite`): the classifier and embedder as 8-bit ONNX
  graphs with per-channel quantization, a NumPy index and no PyTorch, ChromaDB or
  sentence-transformers. 347 MB idle, 363 MB under load, about 2.6 s to start; 90% label
  agreement with the full classifier at equal accuracy and 0.997 embedding cosine
- `scripts/export_lite.py` builds and checks the bundle, `publish_models.py lite`
  publishes it and `scripts/fetch_lite.py` downloads it at build time
- Render blueprint (`render.yaml`): the lite API and the web app as a static site, both
  on free plans, with precompiled bytecode so waking up downloads and compiles nothing
- The web app pings the API on load and explains when the free server is waking up
- Optional keep-alive workflow that pings the Render API every 14 minutes
- CORS for a separately hosted frontend (`RESOLVEIQ_CORS_ORIGINS`), and
  `RESOLVEIQ_TRUST_PROXY` for per-visitor rate limits behind a proxy
- A CI job that installs only `requirements-lite.txt`, as Render does

## [1.3.0] - 2026-11-20

### Added

- Streaming: `POST /analyze/stream` sends the category and risk first, then the draft as
  the language model writes it; Ollama, Groq, OpenRouter and Gemini clients stream
- Word highlights for both decisions (DistilBERT gradient times input, risk text model
  contributions) and a Why card in the web app
- Draft grounding: citation coverage and invalid citations on every draft, shown as
  numbered citation chips in the web app
- `run_rag_eval.py run --judge`: a language model judges correctness and support,
  replacing hand labels, with citation and support rates in the summary
- Rate limits per caller (30 a minute anonymous, 300 with an API key), API keys from
  `RESOLVEIQ_API_KEYS`, 429 with `Retry-After` and 401 for unknown keys
- Public demo of the full web app on Hugging Face Spaces without Docker: `space.py`
  serves the React app and the API, and `scripts/deploy_space.py` builds, stages and
  uploads it
- Free-only guarantee: `llm.free_only` rejects paid OpenRouter models, the Space is
  always created on free `cpu-basic` hardware with a warning for paid hardware, and a
  costs section lists every service and its free limits

### Removed

- The Render deployment option, whose free tier cannot hold the models

## [1.2.0] - 2026-11-20

### Changed

- Redesigned the web app as a triage instrument (see `frontend/DESIGN.md`)
  - Paper and Night themes, Instrument Serif, Geist and Geist Mono bundled locally
  - A verdict strip that answers route, risk and reply before the evidence
  - A ruled risk meter with the alert threshold, numbered sources with match bars and a
    response-time bar that accounts for every millisecond
  - Navigation rail on desktop, top bar on tablets, bottom tab bar on phones
  - Staggered entrance, meter fills and a risk count-up, all off under reduced motion
  - A new logo: an R whose leg resolves into the lime verdict dot on a ticket-stub tile,
    with a matching favicon, home screen icons, a link preview image and README logos

### Fixed

- File sync duplicates such as `App 2.tsx` are excluded from type checking, tests and lint

## [1.1.0] - 2026-11-17

### Added

- React and TypeScript web app served by the API
  - Analyze page with the draft, category and risk cards, linked sources, timings and
    feedback
  - Batch page with CSV upload, a ranked table, an alerts-only filter and CSV export
  - Monitoring dashboard over the request log
  - Live health status and light and dark themes
  - Vitest and Testing Library tests, and a CI job for lint, type check, tests and build
- `GET /requests` and `GET /stats` endpoints for the dashboard, without ticket text

## [1.0.0] - 2026-11-17

### Added

- Packaging (Phase 5)
  - Evaluation report with the RAG, classifier, risk, cost and system tables, results by
    ticket type, five failure cases and limits
  - Model card for the escalation risk model, and a script that publishes either model
    to the Hugging Face Hub
  - README with a screenshot, results summary, run instructions without Docker and
    limitations

- Service, UI and MLOps (Phase 4)
  - `Copilot.analyze`: draft reply, category and risk in one call, with a partial result
    when the language model is unavailable
  - FastAPI service with `/analyze`, `/batch`, `/feedback` and `/health`, request IDs,
    explicit 413, 422, 404 and 503 errors, and contract tests
  - Gradio web UI with source links, a confidence bar, a risk gauge with reasons,
    batch upload and feedback buttons
  - SQLite request log and feedback store that keep text length and hash, never text
  - Drift detection with KS and chi-square tests plus PSI, an HTML report, sample
    reports and a retrain rule
  - MLflow model registry with a `production` alias loaded by the service
  - Retrieval-only RAG experiments on dev and a final holdout run
  - API benchmark, in-process replay and per-ticket-type evaluation scripts
  - Hosting without Docker: provider and model repository settings from the environment

### Fixed

- Knowledge base indexing skips hidden files and sync-tool duplicates such as
  `refunds 2.md`

- Escalation risk model (Phase 3)
  - Written proxy label (high priority) and a leakage checklist for every dataset column
  - Feature builder: text statistics, VADER sentiment, keyword groups, ticket type,
    out-of-fold queue probabilities and an out-of-fold text score
  - Logistic regression baseline, XGBoost with early stopping and an 18-trial grid
    search, and sigmoid calibration, all tracked in MLflow
  - Metrics for imbalanced labels: PR-AUC, recall at fixed precision, Brier score and
    ROC-AUC, with precision-recall and calibration plots
  - Alert threshold chosen on validation from a cost ratio, with a cost table
  - Top three reasons per ticket from TreeSHAP values, and a SHAP summary plot
  - Batch scoring of a CSV of tickets into a list ranked by risk
  - Single-thread XGBoost when PyTorch is loaded, avoiding an OpenMP conflict on macOS

- Ticket classifier (Phase 2)
  - Download from a pinned dataset revision, cleaning, PII masking, deduplication and a
    stratified split, with a data profile
  - TF-IDF and logistic regression baseline
  - DistilBERT fine-tuning loop with class-weighted loss, warmup, length bucketing and
    early stopping on validation macro F1, running on CUDA, MPS or CPU
  - Review threshold chosen on validation, stored with the model
  - Final test-set evaluation with comparison table, per-class report, confusion matrix,
    calibration curve and error analysis
  - Model card and a script to publish the model to the Hugging Face Hub
  - Results for three training seeds (42, 7, 1234) with mean and spread

- RAG assistant (Phase 1)
  - Knowledge base of 31 synthetic help center articles for the fictional retailer Altura
  - Loaders for PDF, Markdown, text and HTML with page-level metadata
  - Text cleaning that removes running headers and footers and repairs line breaks
  - Token-aware chunking with configurable size and overlap
  - Persistent ChromaDB vector store and BM25 keyword index with an index manifest
  - Hybrid retrieval with reciprocal rank fusion and optional cross-encoder reranking
  - Grounded answers with citations, a similarity-based refusal rule and a
    prompt-injection guard
  - Language model clients for Ollama, Gemini, Groq and OpenRouter behind a config switch
  - 40-question evaluation set with dev and holdout splits and an evaluation script that
    logs every run to MLflow

## [0.1.0]

### Added

- Project structure, packaging, pinned dependencies and tooling (ruff, pytest, pre-commit)
- Validated YAML configuration
- GitHub Actions workflow running lint and tests with a coverage gate
