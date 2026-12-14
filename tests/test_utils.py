"""Unit tests for app/utils.py classifier, validators, aggregator, and closed/blocked rules."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import Settings
from app.models import NOT_STATED, FetchedPage, SearchAPIResponse
from app.utils import (
    ats_slug_company,
    classify_source_type,
    clean_role_title,
    country_code_for_location,
    detect_blocked,
    detect_closed_posting,
    domain_of,
    extract_company_title_from_hit,
    is_closed_fetch_error,
    is_internship_posting,
    is_listing_or_aggregator_page,
    is_redirect_to_generic_careers,
    is_valid_company,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def test_domain_of_and_country_code() -> None:
    raw = json.loads((FIXTURES_DIR / "search_response.json").read_text(encoding="utf-8"))
    parsed = SearchAPIResponse.model_validate(raw)
    assert len(parsed.results) > 0

    for hit in parsed.results:
        host = domain_of(hit.url)
        assert host and " " not in host and not host.startswith("www.")

    assert domain_of("https://www.Example.COM:8443/careers/intern") == "example.com"
    assert country_code_for_location("India") == "IN"
    assert country_code_for_location("United States") == "US"
    assert country_code_for_location("remote") is None


def test_classify_source_type_observed_boards_ats_and_company_token() -> None:
    cfg = Settings()

    # Boards observed in live runs must be job_platform (never official_career_site)
    for plat_url in (
        "https://typescriptjobs.net/jobs/123",
        "https://buildlist.xyz/jobs/456",
        "https://olibr.com/jobs/frontend-intern",
        "https://thehub.io/jobs/123",
        "https://jobs.accel.com/jobs/1",
        "https://jobs.a16z.com/jobs/revolut/intern",
        "https://builtinchicago.org/job/123",
        "https://newgrad-jobs.com/jobs/1",
        "https://remoterocketship.com/jobs/intern",
        "https://www.glassdoor.sg/Job/intern-jobs.htm",
        "https://linuxcareers.com/jobs/123",
        "https://careers.swe.org/job/85401117",
        "https://eworker.co/jobs/123",
        "https://hiring.cafe/job/123",
    ):
        assert classify_source_type(plat_url, cfg) == "job_platform", plat_url

    # Known ATS hosts
    for ats_url in (
        "https://boards.greenhouse.io/acme/jobs/123",
        "https://jobs.lever.co/acme/abc-123",
        "https://acme.wd5.myworkdayjobs.com/en-US/Ext/job/Intern",
        "https://jobs.smartrecruiters.com/Acme/743999",
        "https://jobs.ashbyhq.com/acme/xyz-role",
        "https://ats.rippling.com/uplinq/jobs/123",
        "https://techinsights.applytojob.com/apply/123",
        "https://careers-page.com/manatal/job/123",
        "https://acme.careerpuck.com/jobs/123",
    ):
        assert classify_source_type(ats_url, cfg) == "employer_ats", ats_url

    # Official career site ONLY when host token matches company or target company
    assert classify_source_type("https://careers.acme.com/jobs/123", cfg, company_hint="Acme") == "official_career_site"
    assert classify_source_type("https://careers.acme.com/jobs/123", cfg, company_hint="DifferentCorp") == "other"
    assert classify_source_type("https://portal.acme.io/openings/1", cfg, target_companies=["Acme"]) == "official_career_site"
    assert classify_source_type("https://unknown-site.example.org/foo/bar", cfg) == "other"
    assert classify_source_type("https://career.example.edu/jobs/123", cfg) == "other"


def test_company_validators_ats_slug_and_title_cleaning() -> None:
    cfg = Settings()
    assert not is_valid_company("$34", cfg)
    assert not is_valid_company("$18", cfg)
    assert not is_valid_company("developer", cfg)
    assert not is_valid_company("Careers", cfg)
    assert not is_valid_company("LinkedIn", cfg)
    assert not is_valid_company("RemoteRocketship", cfg)
    assert is_valid_company("Two Sigma", cfg)

    assert ats_slug_company("https://job-boards.greenhouse.io/courier-health/jobs/123") == "Courier Health"
    assert ats_slug_company("https://jobs.lever.co/toyota-research/abc-123") == "Toyota Research"

    assert clean_role_title("Job Details | Software Intern", "Acme") == "Software Intern"
    assert clean_role_title("Acme Careers | ML Intern", "Acme") == "ML Intern"

    c, t = extract_company_title_from_hit("ML Intern at ExampleLabs - Remote", "", cfg)
    assert c == "ExampleLabs"
    assert "ML Intern" in t

    c_bad, _ = extract_company_title_from_hit("$18/hr developer - Remote", "", cfg)
    assert c_bad == NOT_STATED


def test_aggregator_detection_and_internship_rules() -> None:
    is_agg, _ = is_listing_or_aggregator_page(
        "<html><body></body></html>",
        "Best Web Developer Jobs in Chicago",
        "Best Web Developer Jobs in Chicago",
        [],
        "https://example.org/list",
    )
    assert is_agg is True

    is_agg_links, _ = is_listing_or_aggregator_page(
        "<html><body></body></html>",
        "Open roles",
        "Careers",
        [f"https://example.org/jobs/{i}" for i in range(7)],
        "https://example.org/careers",
    )
    assert is_agg_links is True

    assert is_internship_posting("https://x.com/jobs/1", "ML Intern", "ML Intern")[0] is True
    assert is_internship_posting("https://x.com/jobs/1", "Applied AI Co-op", "Applied AI Co-op")[0] is True
    assert is_internship_posting("https://x.com/jobs/1", "Senior Staff Engineer", "Senior Staff Engineer")[0] is False
    assert is_internship_posting("https://x.com/jobs/1", "Senior Intern Coordinator", "Senior Intern")[0] is True


def test_detect_blocked_and_closed_rules() -> None:
    raw = json.loads((FIXTURES_DIR / "fetch_response.json").read_text(encoding="utf-8"))
    live_page = FetchedPage.model_validate(raw["results"][0])
    assert detect_blocked(live_page) is None
    assert detect_closed_posting(live_page)[0] is False

    assert is_closed_fetch_error("page_not_found") is True
    assert is_closed_fetch_error("HTTP 410 Gone") is True
    assert is_closed_fetch_error("bot_blocked") is False

    closed_page = FetchedPage(
        url="https://careers.example.com/jobs/1",
        title="Not found - Example",
        text="Sorry, this job is closed and we are no longer accepting applications.",
    )
    is_c, reason, _ = detect_closed_posting(closed_page)
    assert is_c is True and reason == "soft_404_text"

    generic_redirect_page = FetchedPage(
        url="https://careers.example.com/jobs/intern-2027/9981",
        final_url="https://careers.example.com/careers/",
        text="Explore all open opportunities.",
    )
    assert is_redirect_to_generic_careers(generic_redirect_page) is True
