"""Unit tests for app/verify.py TinyFetch-only verification and 10-minute reuse."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from app.config import Settings
from app.cost_ledger import CostLedger
from app.models import (
    FetchAPIResponse,
    FetchedPage,
    FetchErrorItem,
    MatchRationale,
    Posting,
)
from app.verify import verify_postings


def _make_posting(url: str) -> Posting:
    return Posting(
        search_mode="discover",
        company="Example",
        role_title="SWE Intern",
        source_type="official_career_site",
        source_url=url,
        apply_url=url,
        preferred_source=url,
        all_source_urls=[url],
        retrieved_at=datetime.now(UTC),
        match_score=85.0,
        match_rationale=MatchRationale(explanation="Match"),
        status="unverified",
        confidence=0.65,
        extraction_method="deterministic",
    )


@pytest.mark.asyncio
async def test_verify_reuses_recent_pages_and_handles_404_and_open(tmp_path: Path) -> None:
    fetch_calls: list[list[str]] = []

    class _FakeTinyFish:
        async def fetch(self, urls: list[str], **_: object) -> FetchAPIResponse:
            fetch_calls.append(urls)
            return FetchAPIResponse(
                results=[
                    FetchedPage(
                        url="https://careers.example.com/jobs/open-2",
                        final_url="https://careers.example.com/jobs/open-2",
                        title="SWE Intern",
                        text="Build scalable software systems. " * 20 + " Apply Now",
                        format="html",
                    )
                ],
                errors=[FetchErrorItem(url="https://careers.example.com/jobs/closed-3", error="404")],
            )

        async def aclose(self) -> None:
            return None

    cfg = Settings(ledger_path=tmp_path / "ledger.json")
    ledger = CostLedger(cfg)
    now = datetime.now(UTC)

    p_cached = _make_posting("https://careers.example.com/jobs/cached-1")
    p_open = _make_posting("https://careers.example.com/jobs/open-2")
    p_closed = _make_posting("https://careers.example.com/jobs/closed-3")

    recent = {
        "https://careers.example.com/jobs/cached-1": (
            FetchedPage(
                url="https://careers.example.com/jobs/cached-1",
                final_url="https://careers.example.com/jobs/cached-1",
                title="SWE Intern",
                text="Great internship opportunity. " * 15 + " Apply now",
                format="html",
            ),
            now - timedelta(minutes=2),
        )
    }

    verified = await verify_postings(
        [p_cached, p_open, p_closed],
        recent_pages=recent,
        tinyfish=_FakeTinyFish(),  # type: ignore[arg-type]
        ledger=ledger,
        settings=cfg,
    )

    # Cached URL (<10 min) must NOT be re-fetched
    assert len(fetch_calls) == 1
    assert "https://careers.example.com/jobs/cached-1" not in fetch_calls[0]

    by_url = {p.source_url: p for p in verified}
    assert by_url["https://careers.example.com/jobs/cached-1"].status == "open"
    assert by_url["https://careers.example.com/jobs/open-2"].status == "open"
    assert by_url["https://careers.example.com/jobs/closed-3"].status == "closed"
    assert by_url["https://careers.example.com/jobs/closed-3"].status_reason == "http_404"
    # Closed row sorted below open rows
    assert verified[-1].status == "closed"
