# Shoal — Live Internship Finder

**Shoal** is a live-web internship discovery, verification, and transparent ranking agent built for the **TinyFish × GDG Build Day** bounty (GDG on Campus VIT Vellore).

It takes a student's profile, optional resume text, and preferences, discovers currently open internships from live career sites and ATS boards using **TinyFish** (`TinySearch` and `TinyFetch`), extracts structured fields deterministically before falling back to trimmed **Gemini** structured outputs, verifies posting liveness at run time, and streams live progress to a single-file web UI over Server-Sent Events (SSE).

## Key Features

- **Three Search Modes:**
  - **Hybrid (default):** Broad live discovery with user-supplied target employers boosted in ranking.
  - **Discover for me:** Rule-based multi-synonym search across official career sites and ATS boards.
  - **My target companies:** Resolves user-supplied company names or career URLs and expands their job listings.
- **TinyFish-First, Cost-Controlled Pipeline:**
  - Rule-based query generation and URL triage (no LLM calls in discovery).
  - Single HTML `TinyFetch` (`links=true`, `include_html_head=true`) plus public ATS JSON fast path (Greenhouse, Lever, Ashby) -> `JobPosting` JSON-LD -> regex extractors with verbatim evidence quotes -> trimmed `6,000`-char Gemini Flash-Lite fallback for missing fields only.
  - Built-in `CostLedger` (`usage/ledger.json`) enforcing daily fetch soft/hard limits (`800` / `900` pages), per-run USD caps, and `RUN_MODE` (`dev` vs `demo`).
- **Transparent Verification & Ranking:**
  - Deduplicates cross-posted/multi-location roles (`normalise.py`) choosing `preferred_source` by authority (`official_career_site > employer_ats > other > job_platform`).
  - Deterministic weighted scoring (`0–100`) with skill alias normalisation, soft location/work-mode/work-authorisation penalties, and optional top-10 rationale polish (`ranking.py`).
  - Live re-fetch verification (`verify.py`) labeling postings `open`, `closed` (`http_404`, `soft_404_text`, `redirect_to_generic`, `deadline_passed`), or `unverified`.
- **Zero-Build Web UI + Exports:**
  - Single-file `static/index.html` (vanilla JS + Tailwind CDN) with live SSE progress chips, filters, expandable evidence/provenance rows, `Closed` toggle, Coverage & TinyFish-vs-LLM panels, side-by-side Profile Compare view, and CSV/JSON export.

## Project Layout

```text
internship-finder/
  SPEC.md
  PLAN.md
  NOTES.md
  .env.example
  requirements.txt
  app/
    config.py           # Model IDs, pricing, daily/run limits, ATS/platform patterns, skill aliases
    models.py           # Pydantic v2 schemas (SearchRequest, Posting, CostSummary, RunResult)
    cost_ledger.py      # Per-run and daily TinyFish/Gemini usage & quota guards
    tinyfish_client.py  # Async TinySearch, TinyFetch, and TinyAgent /run-sse wrappers
    llm.py              # Bounded-concurrency Gemini structured-output helper with retries
    utils.py            # URL domain/source classification, company/title validators, blocked/closed detection
    profile.py          # Profile & resume normalisation
    discovery.py        # Rule-based queries, triage, aggregator resolution, listing expansion
    extraction.py       # ATS JSON fast path -> JSON-LD -> regex -> trimmed Gemini + evidence guards
    normalise.py        # Deduplication, multi-location grouping, authority selection
    ranking.py          # Weighted scoring + matched/missing skills + top-10 rationale polish
    verify.py           # Live TinyFetch liveness re-check on top 15 preferred URLs
    pipeline.py         # End-to-end async SSE pipeline orchestrator
    main.py             # FastAPI server (/, /run, /export/csv, /export/json, /usage, /health)
  scripts/
    smoke_test.py
    run_discovery.py
    run_pipeline.py
    acceptance_check.py
    profiles/
  static/
    index.html          # Single-file Shoal web UI
  tests/                # Unit tests with recorded fixtures
```

## Setup & Running Locally

1. **Install dependencies** (Python 3.11+):
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure API keys** (never commit `.env`):
   ```bash
   cp .env.example .env
   ```
   Fill in `TINYFISH_API_KEY` and `GEMINI_API_KEY` inside `.env`.
3. **Start the web app:**
   ```bash
   uvicorn app.main:app --reload
   ```
   Open `http://127.0.0.1:8000` in your browser.
4. **CLI usage (optional):**
   ```bash
   python scripts/run_pipeline.py --mode discover --profile scripts/profiles/ml_python.json
   ```
5. **Run unit tests & linter:**
   ```bash
   pytest -q
   ruff check .
   ```

## API Endpoints

- `GET /` — Serves `static/index.html`
- `POST /run` — Runs the pipeline and streams SSE `progress` and `result` events
- `GET /export/csv` — Downloads the latest run's ranked postings as CSV
- `GET /export/json` — Downloads the latest run's results and diagnostics as JSON
- `GET /usage` — Returns daily and latest-run TinyFish/Gemini usage from the cost ledger
- `GET /health` — Health and `RUN_MODE` check
