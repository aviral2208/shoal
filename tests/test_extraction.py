"""Unit tests for Phase 4 extraction: stipends, dates, ATS API, 404->closed, needs_agent."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from app.config import Settings
from app.extraction import (
    _parse_ats_json,
    apply_evidence_guards,
    build_trimmed_context,
    detect_ats_api_url,
    extract_postings,
    parse_deadline_with_evidence,
    parse_stipend_with_evidence,
    verify_evidence_quote,
)
from app.models import (
    NOT_STATED,
    DiscoveredURL,
    FetchAPIResponse,
    FetchedPage,
    FetchErrorItem,
    LLMExtractedPosting,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _fixture_text() -> str:
    raw = json.loads((FIXTURES_DIR / "fetch_response.json").read_text(encoding="utf-8"))
    page = FetchedPage.model_validate(raw["results"][0])
    assert page.text is not None
    return page.text


def test_verify_evidence_quote_and_guards() -> None:
    text = _fixture_text()
    assert verify_evidence_quote(
        "The weekly base pay for this role will be between $4,325/Week (Bachelors), $4,325/Week (Masters)",
        text,
    )
    assert not verify_evidence_quote("Applications close on December 31, 2026.", text)

    llm_out = LLMExtractedPosting(
        company="Fixture Company",
        role_title="Software Engineering Internship (Summer 2027)",
        stipend="$4,325/Week",
        stipend_evidence_quote="The weekly base pay for this role will be between $4,325/Week (Bachelors)",
        deadline="2026-11-30",
        deadline_evidence_quote="Fake quote not in text",
    )
    guarded, any_found = apply_evidence_guards(llm_out, text)
    assert any_found is True
    assert guarded.stipend == "$4,325/Week"
    assert guarded.deadline == NOT_STATED


def test_stipend_validation_rejects_funding_and_collapses_ranges() -> None:
    # Reject funding / valuation numbers
    s_bad, info_bad, _ = parse_stipend_with_evidence(
        "Our company raised $5.8B in Series C funding and reached a $5.4 million valuation."
    )
    assert s_bad == NOT_STATED and info_bad is None

    # Collapse equal range 75-75/hour -> $75/hour
    s_eq, info_eq, _ = parse_stipend_with_evidence("Hourly compensation is $75 - $75 per hour.")
    assert info_eq is not None
    assert info_eq.min == 75.0 and info_eq.max == 75.0 and info_eq.currency == "USD" and info_eq.period == "hour"
    assert s_eq == "$75/hour"

    # INR monthly stipend
    s_inr, info_inr, _ = parse_stipend_with_evidence("Stipend: ₹45,000/month for 3 months.")
    assert info_inr is not None and info_inr.currency == "INR" and info_inr.period == "month"
    assert "45,000" in s_inr

    # Qualitative text -> raw preserved, structured min/max None
    s_qual, info_qual, _ = parse_stipend_with_evidence("Compensation: To be discussed during interview.")
    assert s_qual.lower() == "to be discussed"
    assert info_qual is not None and info_qual.min is None


def test_date_sanity_past_implausible_and_rolling() -> None:
    dl_roll, _, passed_roll, _ = parse_deadline_with_evidence("Applications reviewed on a rolling basis.")
    assert dl_roll == "rolling" and passed_roll is False

    # Past date -> marks deadline_passed=True
    past_str = (datetime.now(UTC).date() - timedelta(days=20)).isoformat()
    dl_past, _, passed_flag, _ = parse_deadline_with_evidence(f"Apply by: {past_str}")
    assert dl_past == past_str and passed_flag is True

    # > 18 months ahead -> rejected
    far_future = (datetime.now(UTC).date() + timedelta(days=700)).isoformat()
    dl_far, _, _, _ = parse_deadline_with_evidence(f"Deadline: {far_future}")
    assert dl_far == NOT_STATED

    # Unlabeled date -> rejected
    next_year = (datetime.now(UTC).date() + timedelta(days=90)).isoformat()
    dl_unlabeled, _, _, _ = parse_deadline_with_evidence(f"Program starts on {next_year}.")
    assert dl_unlabeled == NOT_STATED


def test_ats_api_detection_and_parsing() -> None:
    spec_gh = detect_ats_api_url("https://boards.greenhouse.io/acme/jobs/123456")
    assert spec_gh is not None and spec_gh.api_url == "https://boards-api.greenhouse.io/v1/boards/acme/jobs/123456"

    spec_lv = detect_ats_api_url("https://jobs.lever.co/acme/509caa0f-2077-4da2-9fa3-28f01f36660a")
    assert spec_lv is not None and spec_lv.provider == "lever"

    spec_ab = detect_ats_api_url("https://jobs.ashbyhq.com/acme/ddd78d20-3e7c-4902-987b-55f6e208ab34")
    assert spec_ab is not None and spec_ab.provider == "ashby"

    # Ashby missing job ID -> closed_in_board=True
    _, _, _, closed = _parse_ats_json(spec_ab, json.dumps({"jobs": [{"id": "other-id", "title": "Intern"}]}))
    assert closed is True


def test_build_trimmed_context_caps_at_6000_chars() -> None:
    big_text = ("Intro paragraph. " * 120) + "Responsibilities: build ML pipelines. " + ("Filler. " * 900)
    trimmed = build_trimmed_context("ML Intern", big_text, max_chars=6_000)
    assert len(trimmed) <= 6_000
    assert "Responsibilities" in trimmed


@pytest.mark.asyncio
async def test_404_inherits_company_title_and_js_only_marks_needs_agent(tmp_path: Path) -> None:
    class _FakeTinyFish:
        async def fetch(self, urls: list[str], **_: object) -> FetchAPIResponse:
            if "greenhouse" in urls[0]:
                return FetchAPIResponse(
                    results=[],
                    errors=[FetchErrorItem(url=urls[0], error="page_not_found")],
                )
            return FetchAPIResponse(
                results=[
                    FetchedPage(
                        url=urls[0],
                        final_url=urls[0],
                        title="Workday",
                        text="<html><body>Loading...</body></html>",
                        format="html",
                    )
                ],
                errors=[],
            )

        async def aclose(self) -> None:
            return None

    cfg = Settings(gemini_api_key="", cache_dir=tmp_path / "cache", ledger_path=tmp_path / "ledger.json")
    c_404 = DiscoveredURL(
        url="https://boards.greenhouse.io/example-labs/jobs/999",
        title_hint="ML Intern - Example Labs",
        company_hint="Example Labs",
        source_type="employer_ats",
        source_domain="boards.greenhouse.io",
    )
    res_404 = await extract_postings([c_404], search_mode="discover", tinyfish=_FakeTinyFish(), settings=cfg)  # type: ignore[arg-type]
    assert len(res_404.failed_sources) == 0
    assert len(res_404.postings) == 1
    assert res_404.postings[0].status == "closed"
    assert res_404.postings[0].status_reason == "http_404"
    assert res_404.postings[0].company == "Example Labs"
    assert res_404.postings[0].role_title == "ML Intern"

    c_js = DiscoveredURL(
        url="https://acme.wd5.myworkdayjobs.com/en-US/Ext/job/Intern-1",
        title_hint="Intern",
        source_type="employer_ats",
        source_domain="acme.wd5.myworkdayjobs.com",
    )
    res_js = await extract_postings([c_js], search_mode="discover", tinyfish=_FakeTinyFish(), settings=cfg)  # type: ignore[arg-type]
    assert len(res_js.failed_sources) == 1
    assert res_js.failed_sources[0].reason == "needs_agent"
