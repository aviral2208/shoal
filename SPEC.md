# Internship Finder — Specification

Built for the **TinyFish x GDG Build Day** bounty (GDG on Campus VIT Vellore).

## GOAL
An agent that takes a student's profile and preferences, discovers currently open internships from credible LIVE web sources using TinyFish, verifies them, ranks them transparently with matched/missing skills, and exports results. The student picks a search mode: **"Discover for me"**, **"My target companies"**, or **"Hybrid"** (default: **Hybrid** = broad discovery with the student's preferred employers boosted).

## MANDATORY RULES (Judging Disqualifiers)
- **No hardcoded company names, URLs, or results** anywhere in the code, tests (except recorded fixtures), or UI.
- **No fake output.** TinyFish must do real live-web work (`TinySearch`, `TinyFetch`, `TinyAgent`).
- **Never invent a deadline, stipend, eligibility condition, or link.** Missing values are the exact string `"not stated"`.
- **Must work on multiple different inputs/profiles**, producing visibly different, justified rankings.
- **Never bypass login walls or CAPTCHAs:** detect them and report as failed sources.
- **API keys only via `.env`** (`TINYFISH_API_KEY`, `GEMINI_API_KEY`); never commit them. Provide `.env.example`.

## TECH STACK
- **Backend / Runtime:** Python 3.11, FastAPI, `asyncio`, Pydantic v2, `httpx`.
- **TinyFish:** Official Python SDK (`pip install tinyfish`) or direct REST:
  - `TinySearch`: `GET https://api.search.tinyfish.ai` (suggested timeout: `10s`)
  - `TinyFetch`: `POST https://api.fetch.tinyfish.ai` (up to 10 URLs per request, returns per-URL errors; suggested timeout: `150s`)
  - `TinyAgent`: `https://agent.tinyfish.ai/v1/automation/` (`/run`, `/run-async`, `/run-sse`; suggested timeout: `120s`)
  - Docs index: `https://docs.tinyfish.ai/llms.txt` and `https://docs.tinyfish.ai/for-coding-agents.md`
  - **Cost policy:** Search and Fetch are cheap; Agent costs credits, so use `TinyAgent` only as a fallback.
- **LLM:** Gemini via the `google-genai` SDK, with structured output (`response_mime_type="application/json"` + `response_schema` = Pydantic model).
  - Use a **Flash-class model** for query generation, extraction, and internship classification.
  - Use a **Pro-class model** only for final match rationale on the top ~20 candidates.
  - Keep model IDs as config values in one place.
  - Use a small LLM concurrency semaphore (`3–5`), retry with exponential backoff on HTTP `429`, and cache LLM extraction results by `URL + content hash` on disk.
- **Frontend:** A single `static/index.html` (vanilla JS + Tailwind CDN), no Node build step. Live progress via Server-Sent Events (SSE).

## INPUTS (Typed `SearchRequest`)
- `search_mode`: `discover` | `target` | `hybrid` (required; default `hybrid`).
- `skill profile`: free text or form: `skills`, `preferred_roles`, `degree`, `graduation_year` (required).
- `target_companies`: names or career URLs (required for `target` and `hybrid`).
- `preferences` (optional): `location`, `work_mode` (`remote` / `hybrid` / `on-site`), `min_duration`, `min_stipend`, `preferred_domains`. Preferences only lower/raise ranking; they must **NEVER** silently exclude otherwise relevant roles.
- `resume_text` (optional): extract only job-relevant skills and experience.

## PIPELINE (One Module per Stage, Each Independently Testable)
1. **`app/profile.py`**: Validate raw inputs, then use Gemini to normalise free text + resume into a typed `SearchRequest` (`skills[]`, `preferred_roles[]`, `degree`, `graduation_year`, `target_companies[]`, `preferences`).
2. **`app/discovery.py`**:
   - **Discover:** Gemini generates 8–15 varied search queries from the profile, including title synonyms (`internship`, `trainee`, `apprentice`, `graduate engineer`, `summer analyst`, `co-op`). Run via `TinySearch`.
   - **Target:** Resolve company names to career URLs via `TinySearch`, or validate supplied URLs.
   - **Hybrid:** Run both, flagging target-company results so they are boosted in ranking.
   - Classify every URL by domain into `source_type`: `official_career_site` | `employer_ats` | `job_platform` | `other`. Never treat a search snippet as verified evidence.
3. **`app/extraction.py`**: Router with escalation:
   - `(a)` `TinyFetch` the page; Gemini extracts structured fields.
   - `(b)` If the URL matches a known ATS pattern (Greenhouse, Lever, Workday, SmartRecruiters), use an ATS-specific extractor through `TinyFetch`.
   - `(c)` If content is missing / JS-rendered / paginated / filtered, escalate to `TinyAgent` with a natural-language goal.
   - Record `extraction_method` per result.
   - Preserve exact source wording for `eligibility`.
   - Validate that any extracted `deadline` or `stipend` string actually appears in the fetched text; otherwise set `"not stated"`.
4. **`app/normalise.py`**:
   - Normalise dates to ISO (`YYYY-MM-DD`, `"rolling"`, or `"not stated"`), canonicalise locations.
   - `is_internship` filter (drop full-time roles that merely mention interns).
   - De-duplicate cross-posted roles (`key = normalised company + title + location`, plus fuzzy fallback).
   - Keep `all_source_urls[]` and choose `preferred_source` by authority (`official_career_site` > `employer_ats` > `job_platform` > `other`).
   - Merge or group multi-location duplicates.
5. **`app/ranking.py`**:
   - Compute `match_score` (`0–100`) = deterministic component (skill overlap, location, work mode, batch-year/degree eligibility, duration, stipend, domain, target-company boost) + Gemini semantic-fit component (Pro-class model on top ~20).
   - Output `matched_skills[]`, `missing_skills[]`, and a concise `explanation`.
   - Different profiles/preferences MUST yield visibly different, justified rankings.
6. **`app/verify.py`**:
   - Re-fetch shortlisted links at run time and label each `status = open | closed | unverified` with a `confidence` value (`0.0–1.0`).
   - Signals: HTTP status, `"no longer accepting"` / `"position filled"` text, presence of an apply button, redirect to a generic careers page.
   - Handle expired postings and batch-restricted roles.
7. **Presentation / Export (`app/pipeline.py`, `app/main.py`, `static/index.html`)**:
   - Stream live progress and results via SSE; support CSV and JSON export.

## CROSS-CUTTING REQUIREMENTS
- Bounded concurrency (`asyncio.Semaphore`) and per-source timeouts (`asyncio.wait_for`).
- One failed source must never stop the run: every task is wrapped, and failures become `FailedSource{url, source_type, reason}` records (`timeout`, `login_wall`, `captcha`, `http_error`, `parse_error`).
- Every result keeps provenance: `source_type`, `source_domain`, `retrieved_at` (UTC ISO timestamp).
- Handle: login/CAPTCHA pages (report, never bypass), region-varying pages, companies listed only via third-party boards, rolling deadlines, expired postings, batch-specific roles, duplicate multi-location postings, non-internship listings.
- When no suitable openings exist, return a clear explanation instead of an empty table.

## OUTPUT SCHEMA (Pydantic `Posting`)
- `search_mode`: `discover | target | hybrid`
- `company`: `str`
- `role_title`: `str` (exactly as posted)
- `source_type`: `official_career_site | employer_ats | job_platform | other`
- `source_url`: `str`
- `location`: `str`
- `work_mode`: `on-site | hybrid | remote | not stated`
- `duration`: `str` (as stated else `"not stated"`)
- `stipend`: `str` (as stated else `"not stated"`)
- `eligibility`: `str` (verbatim, else `"not stated"`)
- `skills_required`: `list[str]`
- `deadline`: `str` (ISO date `YYYY-MM-DD` | `"rolling"` | `"not stated"`)
- `apply_url`: `str`
- `preferred_source`: `str`
- `all_source_urls`: `list[str]`
- `retrieved_at`: `datetime` (UTC ISO timestamp)
- `match_score`: `float` (`0–100`)
- `match_rationale`: `{matched_skills[], missing_skills[], explanation}`
- `status`: `open | closed | unverified`
- `confidence`: `float` (`0–1`)
- `extraction_method`: `tinyfetch_llm | tinyfetch_ats | tinyagent`

## UI (`static/index.html`)
- **Left sidebar:** Mode toggle (`Hybrid` default, one-line trade-off note under each mode), profile textarea, resume paste box, target-company input, preferences, Run button.
- **Main panel:**
  1. Live progress strip with per-source chips (`queued` / `running` / `done` / `failed` / `timeout`) streamed over SSE.
  2. Ranked results table: score, company, role, location/mode, deadline, status badge, source badge, extraction-method badge, Apply link; filters for status, source type, work mode, min score.
  3. Expandable row with rationale, matched skills (green), missing skills (red), verbatim eligibility, all source URLs with preferred one starred, `retrieved_at`.
- **Coverage panel:** Counts by source category, failed sources with reasons, duplicates merged.
- **Footer:** Export CSV, Export JSON, `"change mode/preferences and rerun"`.
- **Compare view:** Run two profiles side by side to show different rankings.

## PROJECT LAYOUT
```text
internship-finder/
  SPEC.md
  .env.example
  requirements.txt
  app/
    __init__.py
    models.py
    profile.py
    discovery.py
    extraction.py
    normalise.py
    ranking.py
    verify.py
    pipeline.py
    main.py
  scripts/
    smoke_test.py
  static/
    index.html
  tests/
    fixtures/
    test_profile.py
    test_discovery.py
    test_extraction.py
    test_normalise.py
    test_ranking.py
    test_verify.py
    test_pipeline.py
```

### API Endpoints
- `POST /run` — SSE stream of progress events + final ranked results
- `GET /export/csv` — Download latest (or specified run) results as CSV
- `GET /export/json` — Download latest (or specified run) results as JSON

## STRETCH GOALS (Only After Core Requirements Work, In Order)
1. Resume gap analysis (aggregate `missing_skills` across top roles).
2. iCalendar (`.ics`) export of deadlines.
3. Application tracker with a status per opportunity.
4. TinyMonitor alerts for new matching internships.
