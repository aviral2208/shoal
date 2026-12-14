"""Stage 3: Deterministic-first extraction (ATS JSON -> JSON-LD -> Regex -> Trimmed LLM)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import dateparser
from bs4 import BeautifulSoup
from google.genai.errors import APIError
from pydantic import BaseModel, Field, ValidationError, create_model

from app.config import Settings, get_settings
from app.cost_ledger import BudgetExceededError, CostLedger
from app.llm import GeminiClient
from app.models import (
    NOT_STATED,
    DiscoveredURL,
    ExtractedPosting,
    ExtractionMethod,
    FailedSource,
    FetchedPage,
    FieldSource,
    LLMExtractedPosting,
    PostingStatus,
    SearchMode,
    StatusReason,
    StipendInfo,
    StipendPeriod,
    WorkMode,
)
from app.tinyfish_client import TinyFishClient
from app.utils import (
    ats_slug_company,
    classify_source_type,
    clean_company_name,
    clean_role_title,
    detect_blocked,
    detect_closed_posting,
    domain_of,
    extract_company_title_from_hit,
    filter_internship_job_links,
    html_to_clean_text,
    is_closed_fetch_error,
    is_internship_posting,
    is_listing_or_aggregator_page,
    is_redirect_to_generic_careers,
    is_valid_company,
)

logger = logging.getLogger(__name__)

_WINDOW_KEYWORDS = (
    "responsibilities",
    "what you'll do",
    "requirements",
    "qualifications",
    "eligibility",
    "compensation",
    "salary",
    "stipend",
    "base pay",
    "deadline",
    "apply by",
    "closing date",
    "duration",
    "weeks",
    "months",
    "location",
    "remote",
    "hybrid",
    "authorized to work",
    "sponsorship",
)

_FUNDING_CONTEXT_RE = re.compile(
    r"\b(?:billion|million|bn|mn|raised|funding|valuation|revenue|series\s+[a-e]|market\s+cap)\b|"
    r"\d+(?:\.\d+)?\s*[bm]\b",
    re.IGNORECASE,
)

_STIPEND_NUMERIC_RE = re.compile(
    r"(?P<curr>[$₹€£]|\b(?:USD|INR|Rs\.?|GBP|EUR|CAD|C\$)\b)\s*"
    r"(?P<min>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*(?:-|–|to)\s*(?:[$₹€£]|USD|INR|GBP|EUR|CAD|C\$)?\s*(?P<max>\d[\d,]*(?:\.\d+)?))?"
    r"(?:\s*(?P<unit>(?:/|\bper\s+)\s*(?:hr|hour|wk|week|mo|month|yr|year|annum)|hourly|weekly|monthly|annually|yearly))?",
    re.IGNORECASE,
)

_STIPEND_COMP_WORD_RE = re.compile(
    r"\b(?:stipend|salary|base\s+pay|hourly\s+pay|pay\s+range|compensation|wage|remuneration)\b",
    re.IGNORECASE,
)

_STIPEND_QUALITATIVE_RE = re.compile(
    r"\b(?:unpaid|non-paid|competitive\s+(?:salary|stipend|compensation)|to\s+be\s+discussed|"
    r"stipend\s*[:\-]\s*(?:unpaid|competitive|negotiable|tbd))\b",
    re.IGNORECASE,
)

_DURATION_RE = re.compile(
    r"\b(\d{1,2}\s*(?:-|–|to)\s*\d{1,2}\s*(?:weeks?|months?)|\d{1,2}[-\s]+(?:weeks?|months?))\b",
    re.IGNORECASE,
)

_DEADLINE_ROLLING_RE = re.compile(
    r"[^.\n]*(?:rolling\s+basis|rolling\s+deadline|reviewed\s+on\s+a\s+rolling|until\s+filled)[^.\n]*",
    re.IGNORECASE,
)

_DEADLINE_LABELED_RE = re.compile(
    r"(?:apply\s+by|closing\s+date|close\s+date|applications?\s+close|application\s+deadline|"
    r"deadline|due\s+by|last\s+date|valid\s+through)"
    r"[\s:–-]*(?P<date>[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9},?\s+\d{4}|"
    r"[A-Za-z]{3,9}\s+\d{1,2}|\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
    re.IGNORECASE,
)

_ELIGIBILITY_SENTENCE_RE = re.compile(
    r"[^.\n]*(?:graduat(?:ing|ion)|class\s+of\s+\d{4}|expected\s+(?:spring|summer|fall|winter)?\s*\d{4}|"
    r"pursuing\s+(?:a\s+)?(?:bachelor|master|ph\.?d|b\.?tech|b\.?s|m\.?s)|"
    r"currently\s+enrolled|minimum\s+(?:gpa|cgpa)|coursework\s+towards)[^.\n]*\.?",
    re.IGNORECASE,
)

_WORK_AUTH_RE = re.compile(
    r"[^.\n]*(?:authorized\s+to\s+work\s+in\s+the\s+(?:u\.?s\.?|united\s+states)|"
    r"work\s+authorization\s+in\s+the\s+(?:u\.?s\.?|united\s+states)|"
    r"enrolled\s+in\s+a\s+(?:u\.?s\.?|united\s+states)\s+university|"
    r"(?:u\.?s\.?|united\s+states)\s+citizen|green\s+card|"
    r"no\s+visa\s+sponsorship|without\s+(?:visa\s+)?sponsorship|unable\s+to\s+sponsor)[^.\n]*\.?",
    re.IGNORECASE,
)

_WORK_MODE_RE = re.compile(r"\b(remote|hybrid|on-site|onsite|in-office|in-person)\b", re.IGNORECASE)

_LOCATION_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:location|office|work\s*location)\s*[:\-]\s*([^\n|]{2,65})",
    re.IGNORECASE,
)
_CITY_STATE_RE = re.compile(r"\b([A-Z][a-zA-Z .]{2,24},\s*(?:[A-Z]{2}|India|UK|Canada|USA))\b")

_KNOWN_SKILLS_PATTERN = re.compile(
    r"\b(Python|PyTorch|TensorFlow|Scikit-Learn|SQL|Java|C\+\+|Go|Rust|TypeScript|"
    r"JavaScript|React|Next\.js|Node\.js|Tailwind\s*CSS|GraphQL|Docker|Kubernetes|"
    r"AWS|GCP|Azure|FastAPI|Django|Flask|Spark|Pandas|NumPy|HTML|CSS|Git|Linux)\b",
    re.IGNORECASE,
)

_PERIOD_MAP: dict[str, StipendPeriod] = {
    "hr": "hour",
    "hour": "hour",
    "hourly": "hour",
    "wk": "week",
    "week": "week",
    "weekly": "week",
    "mo": "month",
    "month": "month",
    "monthly": "month",
    "yr": "year",
    "year": "year",
    "annum": "year",
    "annually": "year",
    "yearly": "year",
}

_CURRENCY_MAP = {
    "$": "USD",
    "usd": "USD",
    "₹": "INR",
    "inr": "INR",
    "rs": "INR",
    "rs.": "INR",
    "£": "GBP",
    "gbp": "GBP",
    "€": "EUR",
    "eur": "EUR",
    "cad": "CAD",
    "c$": "CAD",
}


@dataclass
class ATSApiSpec:
    """Mapped public ATS JSON endpoint for a candidate posting URL."""

    provider: str
    api_url: str
    original_url: str
    slug: str
    job_id: str


@dataclass
class ExtractionResult:
    """Output of extraction stage: structured postings, expanded links, filtered counts, failures."""

    postings: list[ExtractedPosting]
    failed_sources: list[FailedSource]
    discovered_listing_links: list[str] = field(default_factory=list)
    filtered_out: dict[str, int] = field(default_factory=dict)
    provenance_pct: dict[str, float] = field(default_factory=dict)
    recent_pages: dict[str, tuple[FetchedPage, datetime]] = field(default_factory=dict)


def _normalise_for_quote_match(text: str) -> str:
    cleaned = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2014", "-")
        .replace("\u2013", "-")
    )
    cleaned = re.sub(r"[*_`#>]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip().casefold()


def verify_evidence_quote(quote: str, fetched_text: str) -> bool:
    """Return True iff quote is meaningful (>=4 chars) and actually appears in fetched_text."""
    q = (quote or "").strip()
    if not q or q.casefold() == NOT_STATED or len(q) < 4:
        return False
    if q in fetched_text:
        return True
    norm_quote = _normalise_for_quote_match(q)
    norm_text = _normalise_for_quote_match(fetched_text)
    if len(norm_quote) < 4:
        return False
    return norm_quote in norm_text


def apply_evidence_guards(
    extracted: LLMExtractedPosting,
    fetched_text: str,
) -> tuple[LLMExtractedPosting, bool]:
    """Verify evidence quotes for deadline, stipend, and eligibility."""
    guarded = extracted.model_copy(deep=True)
    any_found = False

    if guarded.deadline.strip().casefold() != NOT_STATED:
        if verify_evidence_quote(guarded.deadline_evidence_quote, fetched_text):
            any_found = True
        else:
            guarded.deadline = NOT_STATED
            guarded.deadline_evidence_quote = ""

    if guarded.stipend.strip().casefold() != NOT_STATED:
        if verify_evidence_quote(guarded.stipend_evidence_quote, fetched_text):
            any_found = True
        else:
            guarded.stipend = NOT_STATED
            guarded.stipend_evidence_quote = ""

    if guarded.eligibility.strip().casefold() != NOT_STATED:
        if verify_evidence_quote(guarded.eligibility_evidence_quote, fetched_text):
            any_found = True
        else:
            guarded.eligibility = NOT_STATED
            guarded.eligibility_evidence_quote = ""

    return guarded, any_found


def detect_ats_api_url(url: str) -> ATSApiSpec | None:
    """Map Greenhouse, Lever, or Ashby posting URLs to their public JSON endpoint."""
    raw = (url or "").strip()
    parsed = urlparse(raw if "://" in raw else f"https://{raw}")
    host = (parsed.hostname or "").lower().removeprefix("www.")
    path_parts = [p for p in parsed.path.split("/") if p]

    # Greenhouse hosted board or gh_jid query param
    m_gh = re.search(r"^(?:boards|job-boards)\.greenhouse\.io/([^/]+)/jobs/(\d+)", f"{host}{parsed.path}", re.IGNORECASE)
    if m_gh:
        slug, job_id = m_gh.group(1), m_gh.group(2)
        return ATSApiSpec(
            provider="greenhouse",
            api_url=f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs/{job_id}",
            original_url=raw,
            slug=slug,
            job_id=job_id,
        )

    qs = parse_qs(parsed.query)
    if qs.get("gh_jid"):
        slug = host.split(".")[0]
        if slug and slug not in ("www", "careers", "jobs"):
            job_id = qs["gh_jid"][0]
            return ATSApiSpec(
                provider="greenhouse",
                api_url=f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs/{job_id}",
                original_url=raw,
                slug=slug,
                job_id=job_id,
            )

    # Lever
    if host == "jobs.lever.co" and len(path_parts) >= 2:
        slug, job_id = path_parts[0], path_parts[1]
        if re.match(r"^[0-9a-f-]{8,}$", job_id, re.IGNORECASE):
            return ATSApiSpec(
                provider="lever",
                api_url=f"https://api.lever.co/v0/postings/{slug}/{job_id}",
                original_url=raw,
                slug=slug,
                job_id=job_id,
            )

    # Ashby
    if host == "jobs.ashbyhq.com" and len(path_parts) >= 2:
        slug, job_id = path_parts[0], path_parts[1]
        if re.match(r"^[0-9a-f-]{8,}$", job_id, re.IGNORECASE):
            return ATSApiSpec(
                provider="ashby",
                api_url=f"https://api.ashbyhq.com/posting-api/job-board/{slug}",
                original_url=raw,
                slug=slug,
                job_id=job_id,
            )

    return None


def _parse_ats_json(spec: ATSApiSpec, raw_text: str) -> tuple[dict[str, Any], dict[str, FieldSource], str, bool]:
    """Parse Greenhouse/Lever/Ashby JSON payload into fields + provenance + clean_text + is_closed."""
    data = json.loads(raw_text)
    fields: dict[str, Any] = {}
    prov: dict[str, FieldSource] = {}
    body_text = ""

    if spec.provider == "greenhouse" and isinstance(data, dict):
        if data.get("title"):
            fields["role_title"] = str(data["title"]).strip()
            prov["role_title"] = "ats_api"
        if data.get("company_name"):
            fields["company"] = str(data["company_name"]).strip()
            prov["company"] = "ats_api"
        loc = data.get("location")
        if isinstance(loc, dict) and loc.get("name"):
            fields["location"] = str(loc["name"]).strip()
            prov["location"] = "ats_api"
        if data.get("absolute_url"):
            fields["apply_url"] = str(data["absolute_url"]).strip()
        body_text = html_to_clean_text(str(data.get("content", "")))
        return fields, prov, body_text, False

    if spec.provider == "lever" and isinstance(data, dict):
        if data.get("text"):
            fields["role_title"] = str(data["text"]).strip()
            prov["role_title"] = "ats_api"
        cats = data.get("categories") or {}
        if isinstance(cats, dict) and cats.get("location"):
            fields["location"] = str(cats["location"]).strip()
            prov["location"] = "ats_api"
        workplace = str(data.get("workplaceType", "") or cats.get("workplaceType", "")).lower()
        if workplace in ("remote", "hybrid", "on-site", "onsite"):
            fields["work_mode"] = "on-site" if workplace == "onsite" else workplace
            prov["work_mode"] = "ats_api"
        if data.get("applyUrl") or data.get("hostedUrl"):
            fields["apply_url"] = str(data.get("applyUrl") or data.get("hostedUrl")).strip()
        chunks = [str(data.get("descriptionPlain", ""))]
        for lst in data.get("lists", []) or []:
            if isinstance(lst, dict):
                chunks.append(f"{lst.get('text', '')}\n{html_to_clean_text(str(lst.get('content', '')))}")
        chunks.append(str(data.get("additionalPlain", "")))
        body_text = "\n".join(c for c in chunks if c.strip())
        return fields, prov, body_text, False

    if spec.provider == "ashby" and isinstance(data, dict):
        jobs = data.get("jobs") or []
        matched = None
        for job in jobs:
            if not isinstance(job, dict):
                continue
            if str(job.get("id", "")).lower() == spec.job_id.lower() or spec.job_id.lower() in str(job.get("jobUrl", "")).lower():
                matched = job
                break
        if matched is None:
            return fields, prov, "", True
        if matched.get("title"):
            fields["role_title"] = str(matched["title"]).strip()
            prov["role_title"] = "ats_api"
        if matched.get("location"):
            fields["location"] = str(matched["location"]).strip()
            prov["location"] = "ats_api"
        if matched.get("isRemote") is True:
            fields["work_mode"] = "remote"
            prov["work_mode"] = "ats_api"
        elif str(matched.get("workplaceType", "")).lower() in ("remote", "hybrid", "onsite", "on-site"):
            wt = str(matched["workplaceType"]).lower()
            fields["work_mode"] = "on-site" if wt == "onsite" else wt
            prov["work_mode"] = "ats_api"
        if matched.get("employmentType"):
            fields["employment_type"] = str(matched["employmentType"])
        if matched.get("applyUrl") or matched.get("jobUrl"):
            fields["apply_url"] = str(matched.get("applyUrl") or matched.get("jobUrl")).strip()
        body_text = str(matched.get("descriptionPlain") or html_to_clean_text(str(matched.get("descriptionHtml", ""))))
        return fields, prov, body_text, False

    return fields, prov, "", False


def _format_stipend_display(info: StipendInfo) -> str:
    if info.min is None or info.currency is None:
        return info.raw or NOT_STATED
    sym = {"USD": "$", "INR": "₹", "GBP": "£", "EUR": "€", "CAD": "CAD "}.get(info.currency, f"{info.currency} ")
    min_s = f"{int(info.min):,}" if info.min.is_integer() else f"{info.min:,.2f}"
    if info.max is not None and info.max != info.min:
        max_s = f"{int(info.max):,}" if info.max.is_integer() else f"{info.max:,.2f}"
        amount = f"{sym}{min_s} - {sym}{max_s}"
    else:
        amount = f"{sym}{min_s}"
    return f"{amount}/{info.period}" if info.period else amount


def parse_stipend_with_evidence(
    clean_text: str,
) -> tuple[str, StipendInfo | None, str]:
    """Extract validated stipend with structured {min, max, currency, period, raw}."""
    for m in _STIPEND_NUMERIC_RE.finditer(clean_text):
        lo = max(0, m.start() - 60)
        hi = min(len(clean_text), m.end() + 60)
        window = clean_text[lo:hi]
        if _FUNDING_CONTEXT_RE.search(window):
            continue

        unit_raw = (m.group("unit") or "").lower().lstrip("/ ").replace("per ", "").strip()
        period = _PERIOD_MAP.get(unit_raw)
        has_comp_word = bool(_STIPEND_COMP_WORD_RE.search(window))
        if period is None and not has_comp_word:
            continue

        curr_tok = (m.group("curr") or "").lower().strip()
        currency = _CURRENCY_MAP.get(curr_tok, curr_tok.upper())
        min_val = float(m.group("min").replace(",", ""))
        max_raw = m.group("max")
        max_val = float(max_raw.replace(",", "")) if max_raw else min_val
        if max_val < min_val:
            min_val, max_val = max_val, min_val
        # Collapse equal ranges (75-75 -> 75)
        raw_snippet = " ".join(m.group(0).split())
        info = StipendInfo(
            min=min_val,
            max=max_val,
            currency=currency,
            period=period,
            raw=raw_snippet,
        )
        return _format_stipend_display(info), info, " ".join(window.split())

    m_qual = _STIPEND_QUALITATIVE_RE.search(clean_text)
    if m_qual:
        qual_raw = " ".join(m_qual.group(0).split())
        lo = max(0, m_qual.start() - 30)
        hi = min(len(clean_text), m_qual.end() + 30)
        info = StipendInfo(min=None, max=None, currency=None, period=None, raw=qual_raw)
        return qual_raw, info, " ".join(clean_text[lo:hi].split())

    return NOT_STATED, None, ""


def _parse_iso_date_bounded(
    raw_date: str,
    *,
    date_posted: date | None = None,
) -> tuple[str, bool]:
    """Parse date via dateparser into ISO YYYY-MM-DD and check plausibility bounds.

    Returns (iso_or_not_stated, deadline_passed).
    """
    cleaned = (raw_date or "").strip()
    if not cleaned:
        return NOT_STATED, False

    today = datetime.now(UTC).date()
    parsed_dt = dateparser.parse(
        cleaned,
        settings={"PREFER_DATES_FROM": "future", "RETURN_AS_TIMEZONE_AWARE": False},
    )
    if parsed_dt is None:
        return NOT_STATED, False

    d = parsed_dt.date()
    if d < today:
        return d.isoformat(), True
    if d > today + timedelta(days=548):
        return NOT_STATED, False
    if date_posted is not None and d < date_posted:
        return NOT_STATED, False
    return d.isoformat(), False


def parse_deadline_with_evidence(
    clean_text: str,
    *,
    jsonld_valid_through: str | None = None,
    date_posted_str: str | None = None,
) -> tuple[str, str, bool, FieldSource]:
    """Extract validated deadline with dateparser.

    Returns (deadline_value, evidence_quote, deadline_passed, provenance).
    """
    posted_date: date | None = None
    if date_posted_str:
        dp = dateparser.parse(date_posted_str[:25])
        if dp is not None:
            posted_date = dp.date()

    if jsonld_valid_through:
        iso, passed = _parse_iso_date_bounded(jsonld_valid_through, date_posted=posted_date)
        if iso != NOT_STATED:
            return iso, f"validThrough: {jsonld_valid_through}", passed, "jsonld"

    m_roll = _DEADLINE_ROLLING_RE.search(clean_text)
    if m_roll:
        evid = " ".join(m_roll.group(0).split())[:220]
        return "rolling", evid, False, "regex"

    for m in _DEADLINE_LABELED_RE.finditer(clean_text):
        raw_d = m.group("date")
        iso, passed = _parse_iso_date_bounded(raw_d, date_posted=posted_date)
        if iso != NOT_STATED:
            lo = max(0, m.start() - 20)
            hi = min(len(clean_text), m.end() + 30)
            evid = " ".join(clean_text[lo:hi].split())
            return iso, evid, passed, "regex"

    return NOT_STATED, "", False, NOT_STATED


def _find_job_posting_ld(node: Any) -> dict[str, Any] | None:
    if isinstance(node, dict):
        t = node.get("@type")
        if (isinstance(t, str) and "JobPosting" in t) or (
            isinstance(t, list) and any("JobPosting" in str(x) for x in t)
        ):
            return node
        for val in node.values():
            found = _find_job_posting_ld(val)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _find_job_posting_ld(item)
            if found is not None:
                return found
    return None


def _format_ld_location(loc: Any) -> str:
    if isinstance(loc, list) and loc:
        parts = [_format_ld_location(x) for x in loc[:3]]
        joined = "; ".join(p for p in parts if p and p != NOT_STATED)
        return joined or NOT_STATED
    if isinstance(loc, dict):
        addr = loc.get("address") if isinstance(loc.get("address"), dict) else loc
        if isinstance(addr, dict):
            pieces = [
                str(addr.get(k, "")).strip()
                for k in ("addressLocality", "addressRegion", "addressCountry")
                if addr.get(k)
            ]
            if pieces:
                return ", ".join(pieces)
        if isinstance(loc.get("name"), str) and loc["name"].strip():
            return loc["name"].strip()
    if isinstance(loc, str) and loc.strip():
        return loc.strip()
    return NOT_STATED


def _format_ld_salary(sal: Any) -> tuple[str, StipendInfo | None]:
    if isinstance(sal, dict):
        currency = str(sal.get("currency", "")).strip().upper() or None
        val = sal.get("value")
        if isinstance(val, dict):
            min_v = val.get("minValue")
            max_v = val.get("maxValue")
            single_v = val.get("value")
            unit_raw = str(val.get("unitText", "")).strip().lower()
            period = _PERIOD_MAP.get(unit_raw)
            if min_v is not None and max_v is not None:
                fmin, fmax = float(min_v), float(max_v)
                if fmin == 0.0 and fmax == 0.0:
                    return NOT_STATED, None
                info = StipendInfo(min=fmin, max=fmax, currency=currency, period=period, raw=f"{currency or ''} {fmin}-{fmax}/{unit_raw}".strip())
                return _format_stipend_display(info), info
            if single_v is not None:
                fs = float(single_v)
                if fs == 0.0:
                    return NOT_STATED, None
                info = StipendInfo(min=fs, max=fs, currency=currency, period=period, raw=f"{currency or ''} {fs}/{unit_raw}".strip())
                return _format_stipend_display(info), info
        elif val is not None:
            try:
                fs = float(val)
                if fs > 0:
                    info = StipendInfo(min=fs, max=fs, currency=currency, period=None, raw=f"{currency or ''} {fs}".strip())
                    return _format_stipend_display(info), info
            except (TypeError, ValueError):
                pass
    return NOT_STATED, None


def extract_jsonld_and_meta(
    raw_html: str,
    page: FetchedPage,
    settings: Settings,
) -> tuple[dict[str, Any], dict[str, FieldSource], str | None, str | None]:
    """Extract JobPosting JSON-LD, H1, and meta/OG fields. Returns (fields, prov, valid_through, date_posted)."""
    fields: dict[str, Any] = {}
    provenance: dict[str, FieldSource] = {}
    valid_through: str | None = None
    date_posted: str | None = None

    if "<" not in (raw_html or ""):
        return fields, provenance, valid_through, date_posted

    soup = BeautifulSoup(raw_html, "lxml")

    for script in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.IGNORECASE)}):
        raw_json = script.string or script.get_text() or ""
        if not raw_json.strip():
            continue
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        job_ld = _find_job_posting_ld(parsed)
        if not job_ld:
            continue

        if isinstance(job_ld.get("title"), str) and job_ld["title"].strip():
            fields["role_title"] = job_ld["title"].strip()
            provenance["role_title"] = "jsonld"

        org = job_ld.get("hiringOrganization")
        if isinstance(org, dict) and isinstance(org.get("name"), str) and org["name"].strip():
            cand_c = org["name"].strip()
            if is_valid_company(cand_c, settings):
                fields["company"] = cand_c
                provenance["company"] = "jsonld"

        if isinstance(job_ld.get("validThrough"), str) and job_ld["validThrough"].strip():
            valid_through = job_ld["validThrough"].strip()
        if isinstance(job_ld.get("datePosted"), str) and job_ld["datePosted"].strip():
            date_posted = job_ld["datePosted"].strip()

        loc = _format_ld_location(job_ld.get("jobLocation"))
        if loc != NOT_STATED:
            fields["location"] = loc
            provenance["location"] = "jsonld"

        loc_type = str(job_ld.get("jobLocationType", "")).upper()
        if "TELECOMMUTE" in loc_type:
            fields["work_mode"] = "remote"
            provenance["work_mode"] = "jsonld"

        sal_str, sal_info = _format_ld_salary(job_ld.get("baseSalary"))
        if sal_str != NOT_STATED and sal_info is not None:
            fields["stipend"] = sal_str
            fields["stipend_structured"] = sal_info
            provenance["stipend"] = "jsonld"

        qual = job_ld.get("qualifications") or job_ld.get("experienceRequirements")
        if isinstance(qual, str) and qual.strip():
            clean_qual = html_to_clean_text(qual)
            if clean_qual:
                fields["eligibility"] = clean_qual[:280]
                provenance["eligibility"] = "jsonld"

        emp_type = str(job_ld.get("employmentType", ""))
        if emp_type:
            fields["employment_type"] = emp_type
        break

    # Priority: H1 > page title / OG title (for role_title) and OG site_name (for company if valid)
    if "company" not in fields:
        og_site = soup.find("meta", attrs={"property": "og:site_name"})
        if og_site and og_site.get("content", "").strip():
            cand_c = og_site["content"].strip()
            if is_valid_company(cand_c, settings):
                fields["company"] = cand_c
                provenance["company"] = "jsonld"

    if "role_title" not in fields:
        h1 = soup.find("h1")
        h1_text = " ".join(h1.get_text(" ", strip=True).split()) if h1 else ""
        if h1_text and len(h1_text) >= 4:
            fields["role_title"] = h1_text
            provenance["role_title"] = "h1"
        else:
            og_title = soup.find("meta", attrs={"property": "og:title"})
            if og_title and og_title.get("content", "").strip():
                fields["role_title"] = og_title["content"].strip()
                provenance["role_title"] = "page_title"
            elif page.title and page.title.strip():
                fields["role_title"] = page.title.strip()
                provenance["role_title"] = "page_title"

    return fields, provenance, valid_through, date_posted


def extract_with_regex(
    clean_text: str,
    existing_fields: dict[str, Any],
    provenance: dict[str, FieldSource],
    *,
    valid_through: str | None = None,
    date_posted: str | None = None,
) -> tuple[dict[str, Any], dict[str, FieldSource], dict[str, str], bool]:
    """Run deterministic regex & dateparser extractors with evidence quotes."""
    fields = dict(existing_fields)
    prov = dict(provenance)
    quotes: dict[str, str] = {}
    deadline_passed = False

    if fields.get("stipend", NOT_STATED) == NOT_STATED:
        sal_str, sal_info, sal_evid = parse_stipend_with_evidence(clean_text)
        if sal_str != NOT_STATED:
            fields["stipend"] = sal_str
            fields["stipend_structured"] = sal_info
            quotes["stipend"] = sal_evid
            prov["stipend"] = "regex"

    if fields.get("duration", NOT_STATED) == NOT_STATED:
        m = _DURATION_RE.search(clean_text)
        if m:
            fields["duration"] = " ".join(m.group(1).split())
            prov["duration"] = "regex"

    if fields.get("deadline", NOT_STATED) == NOT_STATED:
        dl_val, dl_evid, dl_passed, dl_src = parse_deadline_with_evidence(
            clean_text,
            jsonld_valid_through=valid_through,
            date_posted_str=date_posted,
        )
        if dl_val != NOT_STATED:
            fields["deadline"] = dl_val
            quotes["deadline"] = dl_evid
            prov["deadline"] = dl_src
            deadline_passed = dl_passed

    if fields.get("eligibility", NOT_STATED) == NOT_STATED:
        m = _ELIGIBILITY_SENTENCE_RE.search(clean_text)
        if m:
            sentence = " ".join(m.group(0).split())[:280]
            if len(sentence) >= 12:
                fields["eligibility"] = sentence
                quotes["eligibility"] = sentence
                prov["eligibility"] = "regex"

    m_auth = _WORK_AUTH_RE.search(clean_text)
    if m_auth:
        auth_sentence = " ".join(m_auth.group(0).split())[:260]
        fields["work_authorization_required"] = True
        fields["work_authorization_note"] = auth_sentence

    if fields.get("work_mode", NOT_STATED) == NOT_STATED:
        m = _WORK_MODE_RE.search(clean_text[:5000])
        if m:
            raw_mode = m.group(1).lower()
            mapped: WorkMode = (
                "on-site"
                if raw_mode in ("on-site", "onsite", "in-office", "in-person")
                else raw_mode  # type: ignore[assignment]
            )
            fields["work_mode"] = mapped
            prov["work_mode"] = "regex"

    if fields.get("location", NOT_STATED) == NOT_STATED:
        m_loc = _LOCATION_LINE_RE.search(clean_text[:4000])
        if m_loc:
            fields["location"] = " ".join(m_loc.group(1).split())[:80]
            prov["location"] = "regex"
        else:
            m_cs = _CITY_STATE_RE.search(clean_text[:2000])
            if m_cs:
                fields["location"] = m_cs.group(1).strip()
                prov["location"] = "regex"

    if not fields.get("skills_required"):
        found_skills: list[str] = []
        seen: set[str] = set()
        for sm in _KNOWN_SKILLS_PATTERN.finditer(clean_text):
            val = sm.group(1).strip()
            key = val.casefold()
            if key not in seen:
                seen.add(key)
                found_skills.append(val)
        if found_skills:
            fields["skills_required"] = found_skills
            prov["skills_required"] = "regex"

    return fields, prov, quotes, deadline_passed


def build_trimmed_context(title: str, clean_text: str, max_chars: int = 6_000) -> str:
    """Build <=6,000-char context: title + first 1,500 chars + +-400-char keyword windows."""
    header = f"Title: {title}\n" if title else ""
    intro = clean_text[:1500]
    spans: list[tuple[int, int]] = []
    lowered = clean_text.lower()

    for kw in _WINDOW_KEYWORDS:
        idx = lowered.find(kw)
        if idx != -1:
            spans.append((max(1500, idx - 400), min(len(clean_text), idx + 400)))

    spans.sort()
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    chunks = [header, intro]
    used_len = len(header) + len(intro)
    for s, e in merged:
        snippet = clean_text[s:e]
        sep = "\n...\n"
        if used_len + len(sep) + len(snippet) > max_chars:
            remaining = max_chars - used_len - len(sep)
            if remaining > 80:
                chunks.append(sep + snippet[:remaining])
            break
        chunks.append(sep + snippet)
        used_len += len(sep) + len(snippet)

    return "".join(chunks)[:max_chars]


def _missing_field_names(fields: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    for key in ("company", "role_title", "location", "work_mode", "duration", "stipend", "eligibility", "deadline"):
        if not fields.get(key) or str(fields[key]).strip().casefold() == NOT_STATED:
            missing.append(key)
    if not fields.get("skills_required"):
        missing.append("skills_required")
    if not fields.get("responsibilities_summary") or fields.get("responsibilities_summary") == NOT_STATED:
        missing.append("responsibilities_summary")
    return missing


def _build_missing_schema(missing: list[str]) -> type[BaseModel]:
    schema_fields: dict[str, Any] = {}
    if "company" in missing:
        schema_fields["company"] = (str, NOT_STATED)
    if "role_title" in missing:
        schema_fields["role_title"] = (str, NOT_STATED)
    if "location" in missing:
        schema_fields["location"] = (str, NOT_STATED)
    if "work_mode" in missing:
        schema_fields["work_mode"] = (WorkMode, NOT_STATED)
    if "duration" in missing:
        schema_fields["duration"] = (str, NOT_STATED)
    if "stipend" in missing:
        schema_fields["stipend"] = (str, NOT_STATED)
        schema_fields["stipend_evidence_quote"] = (str, "")
    if "eligibility" in missing:
        schema_fields["eligibility"] = (str, NOT_STATED)
        schema_fields["eligibility_evidence_quote"] = (str, "")
    if "deadline" in missing:
        schema_fields["deadline"] = (str, NOT_STATED)
        schema_fields["deadline_evidence_quote"] = (str, "")
    if "skills_required" in missing:
        schema_fields["skills_required"] = (list[str], Field(default_factory=list))
    if "responsibilities_summary" in missing:
        schema_fields["responsibilities_summary"] = (str, NOT_STATED)
    schema_fields["is_internship"] = (bool, True)
    return create_model("MissingFieldsExtraction", **schema_fields)


def _derive_method_from_provenance(provenance: dict[str, FieldSource]) -> ExtractionMethod:
    det_sources = {"ats_api", "ats_slug", "jsonld", "h1", "page_title", "regex"}
    det_count = sum(1 for v in provenance.values() if v in det_sources)
    llm_count = sum(1 for v in provenance.values() if v == "llm")
    snip_count = sum(1 for v in provenance.values() if v == "snippet")

    if llm_count == 0 and det_count > 0:
        return "deterministic"
    if llm_count == 0 and snip_count > 0:
        return "snippet_only"
    if det_count > 0 and llm_count > 0:
        return "hybrid" if det_count >= llm_count else "llm_assisted"
    if llm_count > 0:
        return "llm_assisted"
    return "deterministic"


def compute_provenance_stats(postings: list[ExtractedPosting]) -> dict[str, float]:
    """Compute percentage of populated tracked fields by provenance source."""
    totals: dict[str, int] = {}
    total_populated = 0
    for p in postings:
        for src in p.field_provenance.values():
            if src != NOT_STATED:
                totals[src] = totals.get(src, 0) + 1
                total_populated += 1
    if total_populated == 0:
        return {}
    return {k: round((v / total_populated) * 100.0, 1) for k, v in sorted(totals.items())}


def _inherit_company_title(url: str, candidate: DiscoveredURL | None, cfg: Settings) -> tuple[str, FieldSource, str, FieldSource]:
    slug_comp = ats_slug_company(url)
    if slug_comp != NOT_STATED and is_valid_company(slug_comp, cfg):
        comp, comp_src = slug_comp, "ats_slug"
    elif candidate and candidate.company_hint and is_valid_company(candidate.company_hint, cfg):
        comp, comp_src = candidate.company_hint, "snippet"
    elif candidate and candidate.title_hint:
        parsed_c, parsed_t = extract_company_title_from_hit(candidate.title_hint, candidate.snippet_hint, cfg)
        if parsed_c != NOT_STATED:
            comp, comp_src = parsed_c, "snippet"
        else:
            comp, comp_src = NOT_STATED, NOT_STATED
        return comp, comp_src, parsed_t, ("snippet" if parsed_t != NOT_STATED else NOT_STATED)
    else:
        comp, comp_src = NOT_STATED, NOT_STATED

    if candidate and candidate.title_hint:
        _, parsed_t = extract_company_title_from_hit(candidate.title_hint, candidate.snippet_hint, cfg)
        title = clean_role_title(parsed_t, comp)
        return comp, comp_src, title, ("snippet" if title != NOT_STATED else NOT_STATED)

    return comp, comp_src, NOT_STATED, NOT_STATED


def _cache_key(url: str, content_hash_input: str, missing: list[str]) -> str:
    payload = f"{url}\n{','.join(sorted(missing))}\n{content_hash_input}"
    return hashlib.sha256(payload.encode()).hexdigest()


def _load_cached(cache_dir: Path, key: str) -> dict[str, Any] | None:
    path = cache_dir / f"{key}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _save_cached(cache_dir: Path, key: str, data: dict[str, Any]) -> None:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / f"{key}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError as exc:
        logger.debug("Failed to write extraction cache %s: %s", key, exc)


def _map_fetch_error_reason(error_msg: str) -> str:
    lowered = error_msg.lower()
    if "timeout" in lowered or "timed out" in lowered:
        return "timeout"
    if "captcha" in lowered or "cloudflare" in lowered or "bot_blocked" in lowered:
        return "captcha"
    if "login" in lowered or "401" in lowered or "403" in lowered:
        return "login_wall"
    return "http_error"


async def _process_extracted_content(
    *,
    url: str,
    final_url: str,
    page_title: str | None,
    raw_html: str,
    clean_text: str,
    fields: dict[str, Any],
    provenance: dict[str, FieldSource],
    valid_through: str | None,
    date_posted: str | None,
    candidate: DiscoveredURL | None,
    search_mode: SearchMode,
    target_companies: list[str],
    llm: GeminiClient | None,
    settings: Settings,
    use_cache: bool,
    is_closed: bool = False,
    status_reason: StatusReason = "",
    status_evidence: str = "",
) -> tuple[ExtractedPosting | None, FailedSource | None, str | None]:
    """Run company/title priority, regex, internship gate, and trimmed LLM fallback.

    Returns (posting, failure, filtered_out_reason).
    """
    # Inherit ATS slug / search hit company & title if not already populated
    inh_comp, inh_comp_src, inh_title, inh_title_src = _inherit_company_title(final_url, candidate, settings)
    if (
        inh_comp != NOT_STATED
        and provenance.get("company") != "ats_api"
        and (inh_comp_src == "ats_slug" or "company" not in fields)
    ):
        fields["company"] = inh_comp
        provenance["company"] = inh_comp_src
    if "role_title" not in fields and inh_title != NOT_STATED:
        fields["role_title"] = inh_title
        provenance["role_title"] = inh_title_src

    # Regex extractors
    fields, provenance, quotes, dl_passed = extract_with_regex(
        clean_text,
        fields,
        provenance,
        valid_through=valid_through,
        date_posted=date_posted,
    )
    if dl_passed and not is_closed:
        is_closed = True
        status_reason = "deadline_passed"
        status_evidence = quotes.get("deadline", fields.get("deadline", ""))

    # Clean role_title & validate company
    comp_val = clean_company_name(str(fields.get("company", NOT_STATED)).strip())
    if not is_valid_company(comp_val, settings):
        comp_val = NOT_STATED
        fields.pop("company", None)
        provenance.pop("company", None)
    else:
        fields["company"] = comp_val

    raw_role = str(fields.get("role_title", NOT_STATED)).strip()
    cleaned_role = clean_role_title(raw_role, comp_val)
    fields["role_title"] = cleaned_role

    # Re-classify source_type with extracted company hint
    source_type = classify_source_type(
        final_url,
        settings,
        target_companies=target_companies,
        company_hint=comp_val if comp_val != NOT_STATED else None,
    )
    source_domain = domain_of(final_url) or domain_of(url)

    # Rule-first is_internship gate (skip filtering already-closed 404 rows if title had intern)
    emp_type = str(fields.get("employment_type", ""))
    is_intern, reject_reason = is_internship_posting(
        final_url,
        page_title,
        cleaned_role,
        employment_type=emp_type,
        clean_text=clean_text,
    )
    if not is_intern and not is_closed:
        return None, None, reject_reason

    missing = _missing_field_names(fields)
    text_hash = hashlib.sha256(f"{url}\n{clean_text[:30_000]}".encode()).hexdigest()
    from_cache = False

    if not is_closed and is_intern and missing and llm is not None:
        key = _cache_key(url, clean_text[:30_000], missing)
        cached_dict = _load_cached(settings.cache_dir, key) if use_cache else None
        llm_dict: dict[str, Any] | None = cached_dict
        if cached_dict is not None:
            from_cache = True

        if llm_dict is None:
            trimmed = build_trimmed_context(page_title or cleaned_role, clean_text, settings.extraction_max_chars)
            reduced_schema = _build_missing_schema(missing)
            prompt = f"""Extract ONLY the requested missing fields for this internship posting.
STRICT RULES:
- Use ONLY the provided excerpt. Never invent a deadline, stipend, or eligibility condition.
- If a field is not stated in the excerpt, return "not stated".
- For deadline, stipend, or eligibility, provide an exact verbatim quote from the excerpt in *_evidence_quote.
- Keep responsibilities_summary to 1 concise sentence.

Page URL: {final_url}
Already known: company={fields.get('company', NOT_STATED)}, role_title={fields.get('role_title', NOT_STATED)}

Excerpt:
---
{trimmed}
---
"""
            try:
                parsed_model = await asyncio.wait_for(
                    llm.generate_structured(
                        prompt=prompt,
                        response_schema=reduced_schema,
                        model=settings.gemini_flash_model,
                        system_instruction=(
                            "Extract only missing structured fields accurately with verbatim evidence quotes."
                        ),
                    ),
                    timeout=60.0,
                )
                llm_dict = parsed_model.model_dump()
                _save_cached(settings.cache_dir, key, llm_dict)
            except (BudgetExceededError, TimeoutError, APIError, ValidationError, ValueError, RuntimeError, OSError) as exc:
                logger.warning("Gemini missing-field fallback skipped for %s: %s", url, exc)

        if llm_dict is not None:
            llm_wrapper = LLMExtractedPosting(
                deadline=str(llm_dict.get("deadline", fields.get("deadline", NOT_STATED))),
                deadline_evidence_quote=str(llm_dict.get("deadline_evidence_quote", "")),
                stipend=str(llm_dict.get("stipend", fields.get("stipend", NOT_STATED))),
                stipend_evidence_quote=str(llm_dict.get("stipend_evidence_quote", "")),
                eligibility=str(llm_dict.get("eligibility", fields.get("eligibility", NOT_STATED))),
                eligibility_evidence_quote=str(llm_dict.get("eligibility_evidence_quote", "")),
            )
            guarded, _ = apply_evidence_guards(llm_wrapper, clean_text)

            if "company" in missing and llm_dict.get("company"):
                cand_c = str(llm_dict["company"]).strip()
                if is_valid_company(cand_c, settings):
                    fields["company"] = cand_c
                    provenance["company"] = "llm"

            for field_name in ("role_title", "location", "work_mode", "duration", "responsibilities_summary"):
                if field_name in missing and llm_dict.get(field_name):
                    val = str(llm_dict[field_name]).strip()
                    if val and val.casefold() != NOT_STATED:
                        fields[field_name] = clean_role_title(val, str(fields.get("company", ""))) if field_name == "role_title" else val
                        provenance[field_name] = "llm"

            if "skills_required" in missing and isinstance(llm_dict.get("skills_required"), list):
                cleaned_sk = [str(s).strip() for s in llm_dict["skills_required"] if str(s).strip()]
                if cleaned_sk:
                    fields["skills_required"] = cleaned_sk
                    provenance["skills_required"] = "llm"

            if "stipend" in missing and guarded.stipend != NOT_STATED:
                # Re-validate LLM stipend through funding/range checks
                sal_s, sal_info, _ = parse_stipend_with_evidence(guarded.stipend_evidence_quote)
                if sal_s != NOT_STATED:
                    fields["stipend"] = sal_s
                    fields["stipend_structured"] = sal_info
                    quotes["stipend"] = guarded.stipend_evidence_quote
                    provenance["stipend"] = "llm"

            if "deadline" in missing and guarded.deadline != NOT_STATED:
                dl_iso, dl_evid, dl_past, _ = parse_deadline_with_evidence(
                    f"deadline: {guarded.deadline}",
                )
                if dl_iso != NOT_STATED:
                    fields["deadline"] = dl_iso
                    quotes["deadline"] = guarded.deadline_evidence_quote or dl_evid
                    provenance["deadline"] = "llm"
                    if dl_past:
                        is_closed = True
                        status_reason = "deadline_passed"
                        status_evidence = quotes["deadline"]

            if "eligibility" in missing and guarded.eligibility != NOT_STATED:
                fields["eligibility"] = guarded.eligibility
                quotes["eligibility"] = guarded.eligibility_evidence_quote
                provenance["eligibility"] = "llm"

            if llm_dict.get("is_internship") is False:
                return None, None, "non_internship"

    for track_key in ("company", "role_title", "location", "work_mode", "duration", "stipend", "eligibility", "deadline", "skills_required"):
        provenance.setdefault(track_key, NOT_STATED)

    any_evidence = any(
        provenance.get(f) in ("ats_api", "jsonld", "regex", "llm")
        and str(fields.get(f, NOT_STATED)).casefold() != NOT_STATED
        for f in ("deadline", "stipend", "eligibility")
    )

    work_mode_val: WorkMode = fields.get("work_mode", NOT_STATED)
    if work_mode_val not in ("on-site", "hybrid", "remote", NOT_STATED):
        work_mode_val = NOT_STATED

    preferred_source = candidate.preferred_source if (candidate and candidate.preferred_source) else final_url
    all_urls = list(candidate.all_source_urls) if (candidate and candidate.all_source_urls) else [url]
    if final_url not in all_urls:
        all_urls.append(final_url)

    status: PostingStatus = "closed" if is_closed else "unverified"
    method = _derive_method_from_provenance(provenance)
    final_comp = str(fields.get("company", NOT_STATED)).strip() or NOT_STATED
    final_role = str(fields.get("role_title", NOT_STATED)).strip() or NOT_STATED

    posting = ExtractedPosting(
        search_mode=search_mode,
        company=final_comp,
        role_title=final_role,
        company_source=provenance.get("company", NOT_STATED),
        title_source=provenance.get("role_title", NOT_STATED),
        source_type=source_type,
        source_domain=source_domain,
        source_url=url,
        final_url=final_url,
        preferred_source=preferred_source,
        all_source_urls=all_urls,
        status=status,
        status_reason=status_reason,
        status_evidence=status_evidence,
        location=str(fields.get("location", NOT_STATED)).strip() or NOT_STATED,
        locations=[str(fields.get("location", NOT_STATED)).strip()]
        if str(fields.get("location", NOT_STATED)).strip() != NOT_STATED
        else [],
        work_mode=work_mode_val,
        duration=str(fields.get("duration", NOT_STATED)).strip() or NOT_STATED,
        stipend=str(fields.get("stipend", NOT_STATED)).strip() or NOT_STATED,
        stipend_structured=fields.get("stipend_structured"),
        stipend_evidence_quote=quotes.get("stipend", ""),
        eligibility=str(fields.get("eligibility", NOT_STATED)).strip() or NOT_STATED,
        eligibility_evidence_quote=quotes.get("eligibility", ""),
        work_authorization_required=bool(fields.get("work_authorization_required", False)),
        work_authorization_note=str(fields.get("work_authorization_note", NOT_STATED)),
        skills_required=list(fields.get("skills_required", [])),
        deadline=str(fields.get("deadline", NOT_STATED)).strip() or NOT_STATED,
        deadline_evidence_quote=quotes.get("deadline", ""),
        responsibilities_summary=str(fields.get("responsibilities_summary", NOT_STATED)).strip() or NOT_STATED,
        evidence_found=any_evidence,
        from_cache=from_cache,
        field_provenance=provenance,
        apply_url=str(fields.get("apply_url") or final_url),
        is_internship=True,
        is_target_company=candidate.is_target_company if candidate else False,
        extraction_method=method,
        raw_text_hash=text_hash,
        raw_clean_text=clean_text[:12_000],
    )
    return posting, None, None


async def extract_postings(
    candidates: list[DiscoveredURL],
    *,
    search_mode: SearchMode,
    target_companies: list[str] | None = None,
    tinyfish: TinyFishClient | None = None,
    llm: GeminiClient | None = None,
    ledger: CostLedger | None = None,
    settings: Settings | None = None,
    use_cache: bool = True,
) -> ExtractionResult:
    """Extract postings via ATS JSON fast path -> HTML JSON-LD -> Regex -> Trimmed Gemini."""
    if not candidates:
        return ExtractionResult(postings=[], failed_sources=[])

    cfg = settings or get_settings()
    active_ledger = ledger or CostLedger(cfg)
    own_tf = tinyfish is None
    tf = tinyfish or TinyFishClient(cfg, ledger=active_ledger)
    gemini = llm or (GeminiClient(cfg, ledger=active_ledger) if cfg.gemini_api_key else None)
    t_companies = target_companies or []

    try:
        by_url = {c.url: c for c in candidates}
        ats_specs: dict[str, ATSApiSpec] = {}
        html_candidates: list[DiscoveredURL] = []

        for cand in candidates:
            spec = detect_ats_api_url(cand.url)
            if spec is not None:
                ats_specs[spec.api_url] = spec
            else:
                html_candidates.append(cand)

        failed_sources: list[FailedSource] = []
        postings: list[ExtractedPosting] = []
        discovered_listing_links: list[str] = []
        filtered_out: dict[str, int] = {}
        recent_pages: dict[str, tuple[FetchedPage, datetime]] = {}

        def _bump_filtered(reason: str) -> None:
            filtered_out[reason] = filtered_out.get(reason, 0) + 1

        # 1. ATS JSON fast path
        fallback_to_html: list[DiscoveredURL] = []
        if ats_specs:
            try:
                ats_resp = await tf.fetch(
                    list(ats_specs.keys()),
                    output_format="markdown",
                    links=False,
                )
            except BudgetExceededError as exc:
                failed_sources.append(
                    FailedSource(url="budget://ats-fetch", source_type="employer_ats", reason="http_error", detail=str(exc))
                )
                ats_resp = None

            if ats_resp is not None:
                for err in ats_resp.errors:
                    spec = ats_specs.get(err.url)
                    orig_url = spec.original_url if spec else err.url
                    cand = by_url.get(orig_url)
                    if is_closed_fetch_error(err.error):
                        comp, comp_src, title, title_src = _inherit_company_title(orig_url, cand, cfg)
                        postings.append(
                            ExtractedPosting(
                                search_mode=search_mode,
                                company=comp,
                                role_title=title,
                                company_source=comp_src,
                                title_source=title_src,
                                source_type="employer_ats",
                                source_domain=domain_of(orig_url),
                                source_url=orig_url,
                                final_url=orig_url,
                                preferred_source=orig_url,
                                all_source_urls=list(cand.all_source_urls) if cand and cand.all_source_urls else [orig_url],
                                status="closed",
                                status_reason="http_404",
                                status_evidence=err.error,
                                extraction_method="deterministic",
                                field_provenance={},
                                apply_url=orig_url,
                                is_target_company=cand.is_target_company if cand else False,
                            )
                        )
                    elif cand is not None:
                        fallback_to_html.append(cand)

                for page in ats_resp.results:
                    spec = ats_specs.get(page.url)
                    if spec is None:
                        continue
                    cand = by_url.get(spec.original_url)
                    try:
                        fields, prov, body_text, closed_in_board = _parse_ats_json(spec, page.text or "")
                    except (json.JSONDecodeError, ValueError):
                        if cand is not None:
                            fallback_to_html.append(cand)
                        continue

                    if closed_in_board:
                        comp, comp_src, title, title_src = _inherit_company_title(spec.original_url, cand, cfg)
                        postings.append(
                            ExtractedPosting(
                                search_mode=search_mode,
                                company=comp,
                                role_title=title,
                                company_source=comp_src,
                                title_source=title_src,
                                source_type="employer_ats",
                                source_domain=domain_of(spec.original_url),
                                source_url=spec.original_url,
                                final_url=spec.original_url,
                                preferred_source=spec.original_url,
                                all_source_urls=list(cand.all_source_urls) if cand and cand.all_source_urls else [spec.original_url],
                                status="closed",
                                status_reason="http_404",
                                status_evidence="Job ID absent from ATS board",
                                extraction_method="deterministic",
                                field_provenance={},
                                apply_url=spec.original_url,
                                is_target_company=cand.is_target_company if cand else False,
                            )
                        )
                        continue

                    posting, fail, rej = await _process_extracted_content(
                        url=spec.original_url,
                        final_url=spec.original_url,
                        page_title=str(fields.get("role_title", "")),
                        raw_html="",
                        clean_text=body_text,
                        fields=fields,
                        provenance=prov,
                        valid_through=None,
                        date_posted=None,
                        candidate=cand,
                        search_mode=search_mode,
                        target_companies=t_companies,
                        llm=gemini,
                        settings=cfg,
                        use_cache=use_cache,
                    )
                    if rej:
                        _bump_filtered(rej)
                    elif fail:
                        failed_sources.append(fail)
                    elif posting:
                        postings.append(posting)

        # 2. HTML TinyFetch path
        html_targets = html_candidates + fallback_to_html
        if html_targets:
            html_by_url = {c.url: c for c in html_targets}
            try:
                fetch_resp = await tf.fetch(
                    list(html_by_url.keys()),
                    output_format="html",
                    include_html_head=True,
                    links=True,
                )
            except BudgetExceededError as exc:
                failed_sources.append(
                    FailedSource(url="budget://tinyfetch", source_type="other", reason="http_error", detail=str(exc))
                )
                return ExtractionResult(
                    postings=postings,
                    failed_sources=failed_sources,
                    discovered_listing_links=discovered_listing_links,
                    filtered_out=filtered_out,
                    provenance_pct=compute_provenance_stats(postings),
                )

            for err in fetch_resp.errors:
                cand = html_by_url.get(err.url)
                src_type = cand.source_type if cand else classify_source_type(err.url, cfg, target_companies=t_companies)
                if is_closed_fetch_error(err.error):
                    comp, comp_src, title, title_src = _inherit_company_title(err.url, cand, cfg)
                    postings.append(
                        ExtractedPosting(
                            search_mode=search_mode,
                            company=comp,
                            role_title=title,
                            company_source=comp_src,
                            title_source=title_src,
                            source_type=src_type,
                            source_domain=domain_of(err.url),
                            source_url=err.url,
                            final_url=err.url,
                            preferred_source=cand.preferred_source if cand and cand.preferred_source else err.url,
                            all_source_urls=list(cand.all_source_urls) if cand and cand.all_source_urls else [err.url],
                            status="closed",
                            status_reason="http_404",
                            status_evidence=err.error,
                            extraction_method="deterministic",
                            field_provenance={},
                            apply_url=err.url,
                            is_target_company=cand.is_target_company if cand else False,
                        )
                    )
                elif "empty_content" in err.error.lower() and src_type in ("official_career_site", "employer_ats"):
                    failed_sources.append(
                        FailedSource(
                            url=err.url,
                            source_type=src_type,
                            reason="needs_agent",
                            detail=f"JS-rendered official/ATS page ({err.error}); requires TinyAgent",
                        )
                    )
                else:
                    failed_sources.append(
                        FailedSource(
                            url=err.url,
                            source_type=src_type,
                            reason=_map_fetch_error_reason(err.error),  # type: ignore[arg-type]
                            detail=err.error,
                        )
                    )

            async def _handle_html_page(page: FetchedPage) -> tuple[ExtractedPosting | None, FailedSource | None, str | None, list[str]]:
                cand = html_by_url.get(page.url)
                final_url = page.final_url or page.url
                src_type = cand.source_type if cand else classify_source_type(final_url, cfg, target_companies=t_companies)
                raw_html = page.text or ""
                clean_text = html_to_clean_text(raw_html)

                # Redirect to generic careers => closed posting with inherited company/title
                if is_redirect_to_generic_careers(page):
                    comp, comp_src, title, title_src = _inherit_company_title(page.url, cand, cfg)
                    return (
                        ExtractedPosting(
                            search_mode=search_mode,
                            company=comp,
                            role_title=title,
                            company_source=comp_src,
                            title_source=title_src,
                            source_type=src_type,
                            source_domain=domain_of(page.url),
                            source_url=page.url,
                            final_url=final_url,
                            preferred_source=cand.preferred_source if cand and cand.preferred_source else page.url,
                            all_source_urls=list(cand.all_source_urls) if cand and cand.all_source_urls else [page.url],
                            status="closed",
                            status_reason="redirect_to_generic",
                            status_evidence=f"Redirected to {final_url}",
                            extraction_method="deterministic",
                            field_provenance={},
                            apply_url=final_url,
                            is_target_company=cand.is_target_company if cand else False,
                        ),
                        None,
                        None,
                        [],
                    )

                blocked = detect_blocked(page, clean_text)
                if blocked in ("login_wall", "captcha"):
                    return (
                        None,
                        FailedSource(url=page.url, source_type=src_type, reason=blocked, detail=f"Blocked ({blocked}) at {final_url}"),
                        None,
                        [],
                    )

                is_closed, close_reason, close_evid = detect_closed_posting(page, clean_text)
                if blocked == "insufficient_content" and not is_closed:
                    reason_out = "needs_agent" if src_type in ("official_career_site", "employer_ats") else "insufficient_content"
                    return (
                        None,
                        FailedSource(
                            url=page.url,
                            source_type=src_type,
                            reason=reason_out,  # type: ignore[arg-type]
                            detail=f"JS-only or insufficient content at {final_url}",
                        ),
                        None,
                        [],
                    )

                # Post-fetch listing/aggregator page gate (4.2)
                if not is_closed:
                    is_list, list_reason = is_listing_or_aggregator_page(
                        raw_html, clean_text, page.title, page.links, final_url
                    )
                    if is_list:
                        logger.debug("Filtered listing page %s (%s)", final_url, list_reason)
                        extra_links = filter_internship_job_links(page.links, final_url)
                        return None, None, "listing_page", extra_links

                fields, prov, valid_through, date_posted = extract_jsonld_and_meta(raw_html, page, cfg)
                posting, fail, rej = await _process_extracted_content(
                    url=page.url,
                    final_url=final_url,
                    page_title=page.title,
                    raw_html=raw_html,
                    clean_text=clean_text,
                    fields=fields,
                    provenance=prov,
                    valid_through=valid_through,
                    date_posted=date_posted,
                    candidate=cand,
                    search_mode=search_mode,
                    target_companies=t_companies,
                    llm=gemini,
                    settings=cfg,
                    use_cache=use_cache,
                    is_closed=is_closed,
                    status_reason=close_reason,
                    status_evidence=close_evid,
                )
                return posting, fail, rej, []

            outcomes = await asyncio.gather(*(_handle_html_page(p) for p in fetch_resp.results), return_exceptions=True)
            now_ts = datetime.now(UTC)
            for page, outcome in zip(fetch_resp.results, outcomes, strict=False):
                recent_pages[page.url] = (page, now_ts)
                if page.final_url:
                    recent_pages[page.final_url] = (page, now_ts)
                if isinstance(outcome, Exception):
                    cand = html_by_url.get(page.url)
                    failed_sources.append(
                        FailedSource(
                            url=page.url,
                            source_type=cand.source_type if cand else "other",
                            reason="parse_error",
                            detail=str(outcome),
                        )
                    )
                    continue
                posting, fail, rej, extra_links = outcome
                discovered_listing_links.extend(extra_links)
                if rej:
                    _bump_filtered(rej)
                elif fail:
                    failed_sources.append(fail)
                elif posting:
                    postings.append(posting)

        return ExtractionResult(
            postings=postings,
            failed_sources=failed_sources,
            discovered_listing_links=discovered_listing_links,
            filtered_out=filtered_out,
            provenance_pct=compute_provenance_stats(postings),
            recent_pages=recent_pages,
        )
    finally:
        if own_tf:
            await tf.aclose()
