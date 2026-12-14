"""Unit tests for app/pipeline.py 3-mode orchestration and SSE event stream."""

from __future__ import annotations

from pathlib import Path

import pytest
from app.config import Settings
from app.cost_ledger import CostLedger
from app.models import (
    FetchAPIResponse,
    FetchedPage,
    RawProfileInput,
    SearchAPIResponse,
    SearchHit,
)
from app.pipeline import run_pipeline, run_pipeline_stream


class _MockTinyFish:
    def __init__(self, ledger: CostLedger) -> None:
        self.ledger = ledger

    async def search(self, query: str, **_: object) -> SearchAPIResponse:
        self.ledger.record_search(1)
        return SearchAPIResponse(
            query=query,
            results=[
                SearchHit(
                    position=1,
                    url="https://careers.examplelabs.com/jobs/ml-intern-2027",
                    title="Machine Learning Intern - ExampleLabs",
                    snippet="Python PyTorch internship",
                )
            ],
            total_results=1,
            page=0,
        )

    async def fetch(self, urls: list[str], **_: object) -> FetchAPIResponse:
        self.ledger.record_fetch(len(urls))
        return FetchAPIResponse(
            results=[
                FetchedPage(
                    url=u,
                    final_url=u,
                    title="Machine Learning Intern",
                    text=(
                        "<html><body><h1>Machine Learning Intern</h1>"
                        "<p>ExampleLabs is hiring a 12-week hybrid Machine Learning Intern in Python and PyTorch. "
                        "You will build training pipelines, evaluate models, and collaborate with senior engineers. "
                        "Stipend: $50/hour. Apply by 2027-03-01. Apply now!</p></body></html>"
                    ),
                    format="html",
                )
                for u in urls
            ],
            errors=[],
        )

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_pipeline_stream_emits_stages_and_handles_three_modes(tmp_path: Path) -> None:
    cfg = Settings(
        gemini_api_key="",
        max_queries=2,
        cache_dir=tmp_path / "cache",
        ledger_path=tmp_path / "ledger.json",
    )

    for mode in ("discover", "target", "hybrid"):
        ledger = CostLedger(cfg)
        raw = RawProfileInput(
            search_mode=mode,  # type: ignore[arg-type]
            skills=["Python", "PyTorch"],
            preferred_roles=["Machine Learning Intern"],
            target_companies=["ExampleLabs"] if mode != "discover" else [],
        )
        events = [
            evt
            async for evt in run_pipeline_stream(
                raw,
                tinyfish=_MockTinyFish(ledger),  # type: ignore[arg-type]
                ledger=ledger,
                settings=cfg,
            )
        ]
        event_types = [e.event for e in events]
        assert "stage" in event_types
        assert event_types[-1] == "result"
        result_data = events[-1].data
        assert result_data["search_mode"] == mode
        assert len(result_data["postings"]) == 1
        assert result_data["postings"][0]["status"] == "open"
        assert result_data["cost_summary"]["tinyfish_searches"] >= 1


@pytest.mark.asyncio
async def test_pipeline_returns_no_results_explanation_when_empty(tmp_path: Path) -> None:
    class _EmptyTinyFish:
        async def search(self, query: str, **_: object) -> SearchAPIResponse:
            return SearchAPIResponse(query=query, results=[], total_results=0, page=0)

        async def fetch(self, urls: list[str], **_: object) -> FetchAPIResponse:
            return FetchAPIResponse(results=[], errors=[])

        async def aclose(self) -> None:
            return None

    cfg = Settings(gemini_api_key="", max_queries=2, ledger_path=tmp_path / "ledger.json")
    raw = RawProfileInput(search_mode="discover", skills=["Rust"], preferred_roles=["Kernel Intern"])
    res = await run_pipeline(raw, tinyfish=_EmptyTinyFish(), settings=cfg)  # type: ignore[arg-type]
    assert res.postings == []
    assert res.explanation is not None
    assert "discover" in res.explanation
