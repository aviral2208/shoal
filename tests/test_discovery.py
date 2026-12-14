"""Unit tests for rule-based discovery, triage, aggregator resolution, and listing expansion."""

from __future__ import annotations

from pathlib import Path

import pytest
from app.config import Settings
from app.cost_ledger import CostLedger
from app.discovery import build_search_queries, discover_urls, triage_hit_by_rules
from app.models import (
    FetchAPIResponse,
    FetchedPage,
    SearchAPIResponse,
    SearchHit,
    SearchRequest,
)


def test_build_search_queries_respects_max_queries_and_synonyms() -> None:
    cfg = Settings(max_queries=12)
    req = SearchRequest(
        search_mode="discover",
        skills=["Python", "PyTorch", "SQL"],
        preferred_roles=["Machine Learning Intern", "Data Science Intern"],
        graduation_year=2027,
    )
    queries, direct = build_search_queries(req, cfg)
    assert 1 <= len(queries) <= 12
    assert direct == []
    joined = " ".join(queries).lower()
    assert "2027" in joined
    assert any(syn in joined for syn in ("internship", "intern", "trainee", "co-op", "apprentice"))


def test_triage_hit_by_rules() -> None:
    label1, _ = triage_hit_by_rules(
        "https://boards.greenhouse.io/example/jobs/123456",
        "Software Engineering Intern (Summer 2027)",
    )
    assert label1 == "single_posting"

    label2, _ = triage_hit_by_rules(
        "https://careers.example.com/university/internships",
        "University Recruiting & Internships",
    )
    assert label2 == "listing_page"

    label3, _ = triage_hit_by_rules(
        "https://medium.com/some-author/how-to-get-an-internship",
        "How to Get an Internship in 2027",
    )
    assert label3 == "irrelevant"

    label4, _ = triage_hit_by_rules(
        "https://careers.example.com/jobs/999",
        "Senior Staff Principal Engineer",
    )
    assert label4 == "irrelevant"


@pytest.mark.asyncio
async def test_aggregator_resolution_and_snippet_only_fallback(tmp_path: Path) -> None:
    cfg = Settings(
        max_queries=2,
        max_listing_pages=2,
        max_fetch_per_run=10,
        ledger_path=tmp_path / "ledger.json",
    )
    ledger = CostLedger(cfg)

    class _FakeTinyFish:
        async def search(self, query: str, **_: object) -> SearchAPIResponse:
            if "ExampleOrg" in query:
                return SearchAPIResponse(
                    query=query,
                    results=[
                        SearchHit(
                            position=1,
                            url="https://careers.exampleorg.com/jobs/intern-99",
                            title="ML Intern - ExampleOrg",
                            snippet="Apply directly",
                        )
                    ],
                    total_results=1,
                    page=0,
                )
            return SearchAPIResponse(
                query=query,
                results=[
                    SearchHit(
                        position=1,
                        url="https://www.linkedin.com/jobs/view/111",
                        title="ML Intern at ExampleOrg",
                        snippet="ML Intern role",
                    ),
                    SearchHit(
                        position=2,
                        url="https://hiring.cafe/jobs/222",
                        title="Data Intern at UnresolvedCo",
                        snippet="Data Intern",
                    ),
                ],
                total_results=2,
                page=0,
            )

        async def fetch(self, urls: list[str], **_: object) -> FetchAPIResponse:
            return FetchAPIResponse(results=[], errors=[])

        async def aclose(self) -> None:
            return None

    req = SearchRequest(
        search_mode="discover",
        skills=["Python"],
        preferred_roles=["ML Intern"],
    )
    res = await discover_urls(req, tinyfish=_FakeTinyFish(), ledger=ledger, settings=cfg)  # type: ignore[arg-type]

    # ExampleOrg resolved from linkedin -> promoted into fetch_candidates with both URLs tracked
    assert any(c.url == "https://careers.exampleorg.com/jobs/intern-99" for c in res.fetch_candidates)
    resolved = next(c for c in res.fetch_candidates if c.url == "https://careers.exampleorg.com/jobs/intern-99")
    assert "https://www.linkedin.com/jobs/view/111" in resolved.all_source_urls

    # UnresolvedCo kept as snippet-only unverified posting (never fetched directly)
    assert len(res.snippet_only_postings) == 1
    assert res.snippet_only_postings[0].extraction_method == "snippet_only"
    assert res.snippet_only_postings[0].status == "unverified"
    assert res.snippet_only_postings[0].deadline == "not stated"


@pytest.mark.asyncio
async def test_listing_page_expansion_harvests_links(tmp_path: Path) -> None:
    cfg = Settings(max_queries=1, max_listing_pages=2, ledger_path=tmp_path / "ledger.json")
    ledger = CostLedger(cfg)

    class _FakeTinyFish:
        async def search(self, query: str, **_: object) -> SearchAPIResponse:
            return SearchAPIResponse(
                query=query,
                results=[
                    SearchHit(
                        position=1,
                        url="https://careers.example.com/internships",
                        title="Example Student Internships",
                        snippet="Open internship roles",
                    )
                ],
                total_results=1,
                page=0,
            )

        async def fetch(self, urls: list[str], **_: object) -> FetchAPIResponse:
            return FetchAPIResponse(
                results=[
                    FetchedPage(
                        url=urls[0],
                        final_url=urls[0],
                        title="Example Internships",
                        text="<html><body>Open intern roles</body></html>",
                        links=[
                            "https://careers.example.com/jobs/ml-intern-2027",
                            "https://careers.example.com/about-us",
                        ],
                        format="html",
                    )
                ],
                errors=[],
            )

        async def aclose(self) -> None:
            return None

    req = SearchRequest(search_mode="discover", skills=["Python"], preferred_roles=["ML Intern"])
    res = await discover_urls(req, tinyfish=_FakeTinyFish(), ledger=ledger, settings=cfg)  # type: ignore[arg-type]
    assert any(c.url == "https://careers.example.com/jobs/ml-intern-2027" for c in res.fetch_candidates)
    assert all(c.url != "https://careers.example.com/about-us" for c in res.fetch_candidates)
