"""Unit tests for app/normalise.py deduplication, authority preference, and multi-location grouping."""

from __future__ import annotations

from app.models import ExtractedPosting
from app.normalise import normalise_and_dedupe


def test_normalise_merges_cross_posted_and_multi_location_roles() -> None:
    p_plat = ExtractedPosting(
        search_mode="discover",
        company="Example Labs",
        role_title="Software Engineering Intern (Summer 2027)",
        source_type="job_platform",
        source_domain="board.example.test",
        source_url="https://board.example.test/jobs/101",
        preferred_source="https://board.example.test/jobs/101",
        all_source_urls=["https://board.example.test/jobs/101"],
        location="San Francisco, CA",
        skills_required=["Python"],
        extraction_method="snippet_only",
    )
    p_official = ExtractedPosting(
        search_mode="discover",
        company="Example Labs Inc",
        role_title="Software Engineering Intern",
        source_type="official_career_site",
        source_domain="careers.examplelabs.com",
        source_url="https://careers.examplelabs.com/jobs/101",
        preferred_source="https://careers.examplelabs.com/jobs/101",
        all_source_urls=["https://careers.examplelabs.com/jobs/101"],
        location="New York, NY",
        stipend="$50/hour",
        skills_required=["PyTorch"],
        extraction_method="deterministic",
    )

    res = normalise_and_dedupe([p_plat, p_official])
    assert res.duplicates_merged == 1
    assert len(res.postings) == 1
    merged = res.postings[0]
    assert merged.preferred_source == "https://careers.examplelabs.com/jobs/101"
    assert merged.source_type == "official_career_site"
    assert set(merged.locations) == {"San Francisco, CA", "New York, NY"}
    assert "https://board.example.test/jobs/101" in merged.all_source_urls
    assert "https://careers.examplelabs.com/jobs/101" in merged.all_source_urls
    assert merged.stipend == "$50/hour"
    assert set(merged.skills_required) == {"Python", "PyTorch"}
