# Internship Finder — Phases 4–7 Execution Plan

All phases execute strictly in order. After each phase: run `pytest -q`, tick completed checkboxes, fix any failures before proceeding, and print a 5-line phase summary.

## Phase 4: Data Quality (`app/utils.py`, `app/extraction.py`, `app/discovery.py`, `app/config.py`, `app/models.py`)
- [x] **4.1** Tighten `classify_source_type` (`official_career_site` requires token match with extracted/hit/target company + careers host/path; `employer_ats` for Greenhouse/Lever/Ashby/Workday/SmartRecruiters/Rippling/ApplyToJob/Careers-Page/CareerPuck/iCIMS; `job_platform` in central config; unknown -> `other`) + heuristic aggregator detection (many distinct job links, multiple `JobPosting` JSON-LD items, aggregator title patterns).
- [x] **4.2** Post-fetch page-type gate: never emit listing/aggregate pages as postings; route to listing expansion (TinyFetch `links`, filter internship job-detail links, enqueue within `MAX_FETCH_PER_RUN`) or drop with reason `"listing_page"` in `filtered_out`.
- [x] **4.3** Company/title extraction priority (`ATS URL slug > JSON-LD > H1/page title > Gemini`) + validators rejecting numeric/currency/generic/platform names as company + title boilerplate stripping (`company_source`, `title_source`); closed & snippet-only rows inherit company/title from search hit.
- [x] **4.4** Structured `Stipend` `{min, max, currency, period, raw}`: require currency + period word or compensation keyword within 60 chars; reject funding/valuation (`billion`/`million`/`B`/`M`/`raised`/`funding`/`valuation`/`revenue`); collapse equal ranges (`75-75 -> 75`); keep qualitative text as `raw` with `structured=None`; detect `INR`/`GBP`/`EUR`/`USD`.
- [x] **4.5** Dates with `dateparser` -> ISO (`YYYY-MM-DD`); `"rolling"` / `"until filled"` -> `"rolling"`; require nearby deadline label or JSON-LD `validThrough`; reject `< today` (`status="closed"`, `status_reason="deadline_passed"`), `> 18` months ahead, or `< datePosted`; store `deadline_evidence`.
- [x] **4.6** Rule-first `is_internship` classifier (`intern`/`co-op`/`apprentice`/`trainee`/`placement`/`summer analyst`/`graduate programme` or JSON-LD `employmentType`; exclude `senior`/`staff`/`lead`/`principal`/`manager` unless `"intern"` present; exclude listing pages); track `filtered_out` counts by reason.
- [x] **4.7** Closed row semantics: carry `status_reason` (`http_404 | soft_404_text | redirect_to_generic | deadline_passed`) + evidence; retain under Closed filter and exclude from top ranking.
- [x] **4.8** Snippet-only resolution: resolve `job_platform` hits via TinySearch `"{company} {title} careers"` to official/ATS URLs (`preferred_source`, keeping platform URL in `all_source_urls`), else keep `unverified` with parsed company/title (never domain).
- [x] **4.9** Method label by provenance (`deterministic | hybrid | llm_assisted | snippet_only`) + per-run provenance stats (% of populated fields by source).
- [x] **4.10** Location & work-authorisation: add `preferences.location` / `work_mode` to profiles + third sample profile (`india_student.json`); pass `location` to TinySearch; extract `work_authorization_required` flag & eligibility text (soft ranking penalty only).
- [x] **4.11** ATS JSON fast path: verified live via TinyFetch on Greenhouse (`boards-api.greenhouse.io`), Lever (`api.lever.co`), and Ashby (`api.ashbyhq.com`) — all 3 returned HTTP 200 JSON; integrate structured ATS extractor with `404 -> closed`.
- [x] **4.12** JS-only pages (`insufficient_content` on official/ATS hosts): mark `needs_agent` instead of hard failure (no TinyAgent escalation yet).
- [x] **4.T** Unit tests for classifier cases, company validators, stipend rejects (`"$5.8B funding"`), date sanity, internship rules, `404 -> closed` with inherited company/title; run `pytest -q`.

## Phase 5: Normalise, Rank, Verify (`app/normalise.py`, `app/ranking.py`, `app/verify.py`)
- [x] **5.1** `app/normalise.py`: dedupe on normalised `company + title + location` with `rapidfuzz` fuzzy fallback; group multi-location roles into one row with `locations[]`; merge `all_source_urls[]`; choose `preferred_source` by authority (`official > employer_ats > other > job_platform`).
- [x] **5.2** `app/ranking.py`: deterministic 0–100 weighted scoring (skill overlap via alias map, role-title match, eligibility fit, soft location/work-mode fit, duration/stipend fit, target-company boost, source-authority bonus, soft `work_authorization_required` penalty) + template rationale + ONE batched Flash-Lite call (top 10 only) to polish rationales; assert two profiles yield different top-5.
- [x] **5.3** `app/verify.py`: TinyFetch-only re-fetch of top 15 `preferred_source` URLs (reusing pages `< 10` minutes old, respecting daily fetch guard); set `open | closed | unverified`, `confidence`, `status_reason`, and stamp `retrieved_at`.
- [x] **5.T** Unit tests for normalise, ranking (different top-5 across profiles), and verify; run `pytest -q`.

## Phase 6: Three Modes Pipeline (`app/pipeline.py`, `scripts/run_pipeline.py`)
- [x] **6.1** `app/pipeline.py`: async generator orchestrating `profile -> discovery -> extraction -> normalise -> ranking -> verify`, emitting stage and per-source progress events with bounded concurrency, per-source timeouts, and `FailedSource` isolation.
- [x] **6.2** Support all three modes: `discover`, `target` (resolve company names via TinySearch, validate pasted URLs via TinyFetch, expand listings via `links`), and `hybrid` (default, union + target-company boost); generate clear no-results explanation when nothing matches.
- [x] **6.3** `scripts/run_pipeline.py` (`--mode`, `--profile`, `--companies`, `--fresh`) printing ranked results, coverage, failed sources, filtered-out counts, provenance stats, and cost ledger; run `pytest -q`.

## Phase 7: Acceptance Gate & GUI (`scripts/acceptance_check.py`, `app/main.py`, `static/index.html`)
- [ ] **7.1** `scripts/acceptance_check.py` (live runs, `--fresh`): verify all 3 modes, profile differentiation, 10-result live re-fetch verification table, provenance/evidence/schema assertions, and summary stats; fix and rerun if needed before GUI.
- [x] **7.2** FastAPI backend (`POST /run` SSE, `GET /export/csv`, `GET /export/json`, `GET /usage`) + single-file `static/index.html` (Tailwind CDN, live chips, filters, expandable rows, coverage/TinyFish-vs-LLM panels, compare view, exports) + live GUI smoke test; run `pytest -q`.
