"""FastAPI SSE backend for Internship Finder."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from app.config import PROJECT_ROOT, get_settings
from app.cost_ledger import CostLedger
from app.models import RawProfileInput, RunResult, SearchMode, UserPreferences
from app.pipeline import run_pipeline_stream

STATIC_DIR = PROJECT_ROOT / "static"
INDEX_HTML = STATIC_DIR / "index.html"

app = FastAPI(title="Shoal", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_LAST_RUN_RESULT: RunResult | None = None


class RunPayload(BaseModel):
    """JSON body accepted by POST /run."""

    mode: SearchMode = "hybrid"
    profile_text: str = ""
    target_companies: list[str] = Field(default_factory=list)
    preferences: dict[str, Any] = Field(default_factory=dict)
    resume_text: str = ""
    fresh: bool = False
    skills: list[str] = Field(default_factory=list)
    preferred_roles: list[str] = Field(default_factory=list)
    degree: str | None = None
    graduation_year: int | None = None


def _build_preferences(raw_prefs: dict[str, Any]) -> UserPreferences:
    loc = str(raw_prefs.get("location") or "").strip() or None
    wm_raw = str(raw_prefs.get("work_mode") or "").strip().lower()
    wm = wm_raw if wm_raw in ("on-site", "hybrid", "remote") else None
    min_dur = str(raw_prefs.get("min_duration") or "").strip() or None
    min_stip = str(raw_prefs.get("min_stipend") or raw_prefs.get("stipend") or "").strip() or None
    dom_raw = raw_prefs.get("preferred_domains") if "preferred_domains" in raw_prefs else raw_prefs.get("domains")
    if isinstance(dom_raw, str):
        domains = [d.strip() for d in dom_raw.split(",") if d.strip()]
    elif isinstance(dom_raw, list):
        domains = [str(d).strip() for d in dom_raw if str(d).strip()]
    else:
        domains = []
    return UserPreferences(
        location=loc,
        work_mode=wm,  # type: ignore[arg-type]
        min_duration=min_dur,
        min_stipend=min_stip,
        preferred_domains=domains,
    )


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _serialise_final_payload(result: RunResult) -> dict[str, Any]:
    dumped = result.model_dump(mode="json")
    return {
        "search_mode": dumped["search_mode"],
        "results": dumped["postings"],
        "coverage": dumped["coverage"],
        "failed_sources": dumped["failed_sources"],
        "filtered_out": dumped["coverage"].get("filtered_out", {}),
        "duplicates_merged": dumped["coverage"].get("duplicates_merged", 0),
        "ledger": dumped["cost_summary"],
        "no_results_explanation": dumped.get("explanation"),
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    cfg = get_settings()
    return {"status": "ok", "run_mode": cfg.run_mode}


@app.get("/favicon.ico")
async def favicon() -> Response:
    return Response(status_code=204)


@app.get("/")
async def index() -> FileResponse:
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(INDEX_HTML)


@app.get("/usage")
async def usage() -> dict[str, Any]:
    cfg = get_settings()
    ledger = CostLedger(cfg)
    return {
        "run_mode": cfg.run_mode,
        "daily": ledger.daily_snapshot(),
        "limits": {
            "daily_fetch_soft_limit": cfg.daily_fetch_soft_limit,
            "daily_fetch_hard_limit": cfg.daily_fetch_hard_limit,
            "max_agent_steps_per_run": cfg.max_agent_steps_per_run,
            "max_usd_per_run": cfg.max_usd_per_run,
        },
        "last_run_ledger": _LAST_RUN_RESULT.cost_summary.model_dump(mode="json")
        if _LAST_RUN_RESULT and _LAST_RUN_RESULT.cost_summary
        else None,
    }


@app.post("/run")
async def run_search(payload: RunPayload) -> StreamingResponse:
    cfg = get_settings()
    ledger = CostLedger(cfg)

    raw_input = RawProfileInput(
        search_mode=payload.mode,
        profile_text=payload.profile_text,
        skills=payload.skills,
        preferred_roles=payload.preferred_roles,
        degree=payload.degree,
        graduation_year=payload.graduation_year,
        target_companies=[c.strip() for c in payload.target_companies if c.strip()],
        preferences=_build_preferences(payload.preferences),
        resume_text=payload.resume_text,
    )

    async def event_generator() -> AsyncIterator[str]:
        global _LAST_RUN_RESULT
        try:
            async for evt in run_pipeline_stream(
                raw_input,
                use_cache=not payload.fresh,
                ledger=ledger,
                settings=cfg,
            ):
                if evt.event == "stage":
                    payload_out: dict[str, Any] = {
                        "stage": evt.stage,
                        "source": evt.stage,
                        "url": "",
                        "status": "done" if evt.stage == "complete" else "running",
                        "message": str(evt.data.get("message", "")),
                    }
                    for key in ("total_discovered", "queued"):
                        if key in evt.data:
                            payload_out[key] = evt.data[key]
                    yield _format_sse("progress", payload_out)
                elif evt.event == "source_progress":
                    raw_status = str(evt.data.get("status", "running"))
                    ui_status = "closed" if raw_status == "needs_agent" else raw_status
                    yield _format_sse(
                        "progress",
                        {
                            "stage": evt.stage,
                            "source": str(evt.data.get("url", "")),
                            "url": str(evt.data.get("url", "")),
                            "source_type": str(evt.data.get("source_type", "other")),
                            "status": ui_status,
                            "message": str(evt.data.get("message", "")),
                        },
                    )
                elif evt.event == "result":
                    parsed = RunResult.model_validate(evt.data)
                    _LAST_RUN_RESULT = parsed
                    yield _format_sse("result", _serialise_final_payload(parsed))
        except (ValidationError, ValueError) as exc:
            yield _format_sse("error", {"message": f"Invalid input: {exc}"})
        except (RuntimeError, OSError, LookupError, TypeError) as exc:
            yield _format_sse("error", {"message": f"Pipeline failed: {exc}"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/export/json")
async def export_json() -> Response:
    if _LAST_RUN_RESULT is None:
        return JSONResponse(status_code=404, content={"error": "No completed run available yet."})
    body = json.dumps(_serialise_final_payload(_LAST_RUN_RESULT), indent=2, ensure_ascii=False)
    return Response(
        content=body,
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="internships.json"'},
    )


@app.get("/export/csv")
async def export_csv() -> Response:
    if _LAST_RUN_RESULT is None:
        return JSONResponse(status_code=404, content={"error": "No completed run available yet."})

    buf = io.StringIO()
    fieldnames = [
        "search_mode",
        "company",
        "role_title",
        "source_type",
        "source_url",
        "location",
        "work_mode",
        "duration",
        "stipend",
        "eligibility",
        "skills_required",
        "deadline",
        "apply_url",
        "preferred_source",
        "all_source_urls",
        "retrieved_at",
        "match_score",
        "matched_skills",
        "missing_skills",
        "match_explanation",
        "status",
        "status_reason",
        "confidence",
        "extraction_method",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for p in _LAST_RUN_RESULT.postings:
        writer.writerow(
            {
                "search_mode": p.search_mode,
                "company": p.company,
                "role_title": p.role_title,
                "source_type": p.source_type,
                "source_url": p.source_url,
                "location": p.location,
                "work_mode": p.work_mode,
                "duration": p.duration,
                "stipend": p.stipend,
                "eligibility": p.eligibility,
                "skills_required": "; ".join(p.skills_required),
                "deadline": p.deadline,
                "apply_url": p.apply_url,
                "preferred_source": p.preferred_source,
                "all_source_urls": "; ".join(p.all_source_urls),
                "retrieved_at": p.retrieved_at.isoformat(),
                "match_score": p.match_score,
                "matched_skills": "; ".join(p.match_rationale.matched_skills),
                "missing_skills": "; ".join(p.match_rationale.missing_skills),
                "match_explanation": p.match_rationale.explanation,
                "status": p.status,
                "status_reason": p.status_reason,
                "confidence": p.confidence,
                "extraction_method": p.extraction_method,
            }
        )

    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="internships.csv"'},
    )
