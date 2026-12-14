# Internship Finder — Wiring Notes

- GUI (`static/index.html`) is wired directly to FastAPI (`app/main.py`) via `POST /run` (SSE), `GET /export/csv`, `GET /export/json`, `GET /usage`, and `GET /health`.
- All 6 pipeline stages (`profile` -> `discovery` -> `extraction` -> `normalise` -> `ranking` -> `verify`) run live end-to-end via `app/pipeline.py` (`run_pipeline_stream`).
- Verified `scripts/run_pipeline.py --mode discover --profile scripts/profiles/ml_python.json` in 67s with 41 postings, $0.00032 estimated cost, and 0 TinyAgent steps.
- TinyAgent browser escalation (`MAX_AGENT_STEPS_PER_RUN=0` in `RUN_MODE=dev`) and stretch goals (gap analysis, `.ics`, tracker, TinyMonitor) are intentionally skipped.
- Missing extracted fields always render as `"not stated"`, and failing/blocked sources become `FailedSource` entries without halting the run.
