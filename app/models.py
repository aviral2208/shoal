"""Pydantic v2 domain models for Internship Finder."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

NOT_STATED: Literal["not stated"] = "not stated"

SearchMode = Literal["discover", "target", "hybrid"]
WorkMode = Literal["on-site", "hybrid", "remote", "not stated"]
PreferredWorkMode = Literal["on-site", "hybrid", "remote"]
SourceType = Literal["official_career_site", "employer_ats", "job_platform", "other"]
PostingStatus = Literal["open", "closed", "unverified"]
StatusReason = Literal[
    "http_404",
    "soft_404_text",
    "redirect_to_generic",
    "deadline_passed",
    "verified_open",
    "unverified_source",
    "",
]
ExtractionMethod = Literal[
    "deterministic",
    "hybrid",
    "llm_assisted",
    "snippet_only",
    "tinyagent",
]
FieldSource = Literal[
    "ats_api",
    "ats_slug",
    "jsonld",
    "h1",
    "page_title",
    "regex",
    "llm",
    "snippet",
    "not stated",
]
FailureReason = Literal[
    "timeout",
    "login_wall",
    "captcha",
    "http_error",
    "parse_error",
    "insufficient_content",
    "generic_careers_page",
    "needs_agent",
]
SourceProgressStatus = Literal["queued", "running", "done", "failed", "timeout", "needs_agent"]
TriageLabel = Literal["single_posting", "listing_page", "irrelevant"]
StipendPeriod = Literal["hour", "week", "month", "year", "total"]


def _clean_str_list(values: list[str]) -> list[str]:
    """Strip whitespace, drop empty entries, and preserve insertion order without duplicates."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in values:
        val = item.strip()
        if not val:
            continue
        key = val.casefold()
        if key not in seen:
            seen.add(key)
            cleaned.append(val)
    return cleaned


def _validate_deadline_value(value: str) -> str:
    """Validate that deadline is 'not stated', 'rolling', or a valid ISO YYYY-MM-DD date."""
    cleaned = value.strip()
    if not cleaned:
        return NOT_STATED
    lowered = cleaned.casefold()
    if lowered in ("not stated", "rolling"):
        return lowered
    try:
        parsed = date.fromisoformat(cleaned)
        return parsed.isoformat()
    except ValueError as exc:
        raise ValueError(
            "deadline must be an ISO date (YYYY-MM-DD), 'rolling', or 'not stated'"
        ) from exc


class StipendInfo(BaseModel):
    """Structured stipend/compensation representation alongside verbatim raw text."""

    min: float | None = None
    max: float | None = None
    currency: str | None = None
    period: StipendPeriod | None = None
    raw: str = NOT_STATED


class UserPreferences(BaseModel):
    """Optional ranking preferences. Never used to silently exclude relevant postings."""

    location: str | None = None
    work_mode: PreferredWorkMode | None = None
    min_duration: str | None = None
    min_stipend: str | None = None
    preferred_domains: list[str] = Field(default_factory=list)

    @field_validator("preferred_domains")
    @classmethod
    def _clean_domains(cls, v: list[str]) -> list[str]:
        return _clean_str_list(v)


class RawProfileInput(BaseModel):
    """Raw user submission accepted by API/UI before profile normalisation."""

    search_mode: SearchMode = "hybrid"
    profile_text: str = ""
    skills: list[str] = Field(default_factory=list)
    preferred_roles: list[str] = Field(default_factory=list)
    degree: str | None = None
    graduation_year: int | None = Field(default=None, ge=2000, le=2040)
    target_companies: list[str] = Field(default_factory=list)
    preferences: UserPreferences = Field(default_factory=UserPreferences)
    resume_text: str = ""

    @field_validator("skills", "preferred_roles", "target_companies")
    @classmethod
    def _clean_lists(cls, v: list[str]) -> list[str]:
        return _clean_str_list(v)


class SearchRequest(BaseModel):
    """Typed, normalised student profile and search request."""

    search_mode: SearchMode = "hybrid"
    skills: list[str] = Field(default_factory=list)
    preferred_roles: list[str] = Field(default_factory=list)
    degree: str = NOT_STATED
    graduation_year: int | None = Field(default=None, ge=2000, le=2040)
    target_companies: list[str] = Field(default_factory=list)
    preferences: UserPreferences = Field(default_factory=UserPreferences)
    resume_skills: list[str] = Field(default_factory=list)
    resume_experience_summary: str = NOT_STATED

    @field_validator("skills", "preferred_roles", "target_companies", "resume_skills")
    @classmethod
    def _clean_lists(cls, v: list[str]) -> list[str]:
        return _clean_str_list(v)

    @field_validator("degree", "resume_experience_summary")
    @classmethod
    def _default_not_stated(cls, v: str) -> str:
        cleaned = v.strip()
        return cleaned if cleaned else NOT_STATED

    @model_validator(mode="after")
    def _validate_mode_and_profile(self) -> SearchRequest:
        if self.search_mode in ("target", "hybrid") and not self.target_companies:
            raise ValueError(
                f"target_companies is required when search_mode is '{self.search_mode}'"
            )
        if not (self.skills or self.preferred_roles or self.resume_skills):
            raise ValueError(
                "Provide at least one skill, preferred role, or resume skill"
            )
        return self


class SearchHit(BaseModel):
    """Single item returned by TinySearch (GET https://api.search.tinyfish.ai)."""

    position: int
    site_name: str = ""
    snippet: str = ""
    title: str = ""
    url: str


class SearchAPIResponse(BaseModel):
    """Top-level JSON shape returned by TinySearch."""

    query: str
    results: list[SearchHit] = Field(default_factory=list)
    total_results: int = 0
    page: int = 0


class FetchedPage(BaseModel):
    """Single fetched page returned by TinyFetch (POST https://api.fetch.tinyfish.ai)."""

    url: str
    final_url: str | None = None
    title: str | None = None
    description: str | None = None
    language: str | None = None
    text: str | None = None
    author: str | None = None
    published_date: str | None = None
    latency_ms: float | None = None
    format: str = "markdown"
    links: list[str] = Field(default_factory=list)


class FetchErrorItem(BaseModel):
    """Single per-URL error item returned inside TinyFetch `errors`."""

    url: str
    error: str


class FetchAPIResponse(BaseModel):
    """Top-level JSON shape returned by TinyFetch."""

    results: list[FetchedPage] = Field(default_factory=list)
    errors: list[FetchErrorItem] = Field(default_factory=list)


class SearchQueryPlan(BaseModel):
    """Structured query plan model."""

    queries: list[str] = Field(default_factory=list)


class DiscoveredURL(BaseModel):
    """Candidate URL discovered via TinySearch or supplied by the user."""

    url: str
    query: str = ""
    title_hint: str = ""
    snippet_hint: str = ""
    source_type: SourceType = "other"
    source_domain: str = ""
    triage_label: TriageLabel | None = None
    triage_reason: str = ""
    is_target_company: bool = False
    target_company_name: str | None = None
    company_hint: str = ""
    preferred_source: str = ""
    all_source_urls: list[str] = Field(default_factory=list)
    needs_agent: bool = False
    snippet_only: bool = False
    discovered_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class LLMExtractedPosting(BaseModel):
    """Structured extraction schema passed to Gemini for missing fields only."""

    company: str = NOT_STATED
    role_title: str = NOT_STATED
    location: str = NOT_STATED
    work_mode: WorkMode = NOT_STATED
    duration: str = NOT_STATED
    stipend: str = NOT_STATED
    stipend_evidence_quote: str = ""
    eligibility: str = NOT_STATED
    eligibility_evidence_quote: str = ""
    skills_required: list[str] = Field(default_factory=list)
    deadline: str = NOT_STATED
    deadline_evidence_quote: str = ""
    responsibilities_summary: str = NOT_STATED
    apply_url: str = NOT_STATED
    is_internship: bool = True
    is_login_or_captcha: bool = False
    blocking_reason: str = ""


class ExtractedPosting(BaseModel):
    """Extracted posting record prior to normalisation, ranking, and verification."""

    search_mode: SearchMode
    company: str = NOT_STATED
    role_title: str = NOT_STATED
    company_source: FieldSource = NOT_STATED
    title_source: FieldSource = NOT_STATED
    source_type: SourceType = "other"
    source_domain: str = ""
    source_url: str
    final_url: str = ""
    preferred_source: str = ""
    all_source_urls: list[str] = Field(default_factory=list)
    status: PostingStatus = "unverified"
    status_reason: StatusReason = ""
    status_evidence: str = ""
    location: str = NOT_STATED
    locations: list[str] = Field(default_factory=list)
    work_mode: WorkMode = NOT_STATED
    duration: str = NOT_STATED
    stipend: str = NOT_STATED
    stipend_structured: StipendInfo | None = None
    stipend_evidence_quote: str = ""
    eligibility: str = NOT_STATED
    eligibility_evidence_quote: str = ""
    work_authorization_required: bool = False
    work_authorization_note: str = NOT_STATED
    skills_required: list[str] = Field(default_factory=list)
    deadline: str = NOT_STATED
    deadline_evidence_quote: str = ""
    responsibilities_summary: str = NOT_STATED
    evidence_found: bool = False
    from_cache: bool = False
    field_provenance: dict[str, FieldSource] = Field(default_factory=dict)
    apply_url: str = NOT_STATED
    is_internship: bool = True
    is_target_company: bool = False
    extraction_method: ExtractionMethod
    raw_text_hash: str = ""
    raw_clean_text: str = ""
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("skills_required")
    @classmethod
    def _clean_skills(cls, v: list[str]) -> list[str]:
        return _clean_str_list(v)

    @field_validator("deadline")
    @classmethod
    def _validate_deadline(cls, v: str) -> str:
        return _validate_deadline_value(v)


class FailedSource(BaseModel):
    """Recorded failure for a single source URL without halting the pipeline."""

    url: str
    source_type: SourceType = "other"
    reason: FailureReason
    detail: str = ""
    status_code: int | None = None
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class MatchRationale(BaseModel):
    """Transparent skill-level and semantic justification for a posting's score."""

    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    explanation: str = ""


class Posting(BaseModel):
    """Final verified, ranked internship posting matching the output specification."""

    search_mode: SearchMode
    company: str
    role_title: str
    company_source: FieldSource = NOT_STATED
    title_source: FieldSource = NOT_STATED
    source_type: SourceType
    source_url: str
    location: str = NOT_STATED
    locations: list[str] = Field(default_factory=list)
    work_mode: WorkMode = NOT_STATED
    duration: str = NOT_STATED
    stipend: str = NOT_STATED
    stipend_structured: StipendInfo | None = None
    stipend_evidence: str = ""
    eligibility: str = NOT_STATED
    work_authorization_required: bool = False
    work_authorization_note: str = NOT_STATED
    skills_required: list[str] = Field(default_factory=list)
    deadline: str = NOT_STATED
    deadline_evidence: str = ""
    apply_url: str = NOT_STATED
    preferred_source: str
    all_source_urls: list[str] = Field(default_factory=list)
    retrieved_at: datetime
    match_score: float = Field(..., ge=0.0, le=100.0)
    match_rationale: MatchRationale
    status: PostingStatus = "unverified"
    status_reason: StatusReason = ""
    status_evidence: str = ""
    confidence: float = Field(..., ge=0.0, le=1.0)
    extraction_method: ExtractionMethod
    field_provenance: dict[str, FieldSource] = Field(default_factory=dict)
    from_cache: bool = False
    source_domain: str = ""
    is_target_company: bool = False

    @field_validator("deadline")
    @classmethod
    def _validate_deadline(cls, v: str) -> str:
        return _validate_deadline_value(v)

    @field_validator("skills_required", "all_source_urls", "locations")
    @classmethod
    def _clean_lists(cls, v: list[str]) -> list[str]:
        return _clean_str_list(v)


class CoverageStats(BaseModel):
    """Summary counts for sources discovered, extracted, merged, filtered, and provenance."""

    counts_by_source_type: dict[str, int] = Field(default_factory=dict)
    total_discovered: int = 0
    total_extracted: int = 0
    duplicates_merged: int = 0
    failed_count: int = 0
    filtered_out: dict[str, int] = Field(default_factory=dict)
    provenance_pct: dict[str, float] = Field(default_factory=dict)


class SourceProgressEvent(BaseModel):
    """Live per-source chip status streamed over SSE."""

    url: str
    source_type: SourceType = "other"
    status: SourceProgressStatus
    message: str = ""


class PipelineEvent(BaseModel):
    """Envelope for SSE progress and completion events."""

    event: Literal["stage", "source_progress", "result", "error"]
    stage: str
    data: dict[str, Any] = Field(default_factory=dict)


class CostSummary(BaseModel):
    """Per-run and daily cost/usage summary exposed to CLI and UI."""

    run_mode: str = "dev"
    tinyfish_searches: int = 0
    tinyfish_pages_fetched: int = 0
    tinyagent_steps: int = 0
    gemini_calls: int = 0
    gemini_input_tokens: int = 0
    gemini_output_tokens: int = 0
    estimated_usd: float = 0.0
    daily_tinyfish_searches: int = 0
    daily_tinyfish_pages_fetched: int = 0
    daily_tinyagent_steps: int = 0
    daily_gemini_calls: int = 0
    daily_estimated_usd: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    summary_banner: str = ""


class RunResult(BaseModel):
    """Complete pipeline response returned at run end and used for exports."""

    search_mode: SearchMode
    postings: list[Posting] = Field(default_factory=list)
    failed_sources: list[FailedSource] = Field(default_factory=list)
    coverage: CoverageStats = Field(default_factory=CoverageStats)
    cost_summary: CostSummary | None = None
    explanation: str | None = None
