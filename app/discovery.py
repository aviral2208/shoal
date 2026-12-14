"""Stage 2: Rule-based TinySearch discovery, aggregator resolution, and listing expansion."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from urllib.parse import parse_qsl, quote_plus, urlencode, urljoin, urlparse, urlunparse

from app.config import Settings, get_settings
from app.cost_ledger import BudgetExceededError, CostLedger
from app.models import (
    NOT_STATED,
    DiscoveredURL,
    ExtractedPosting,
    FailedSource,
    FieldSource,
    SearchAPIResponse,
    SearchHit,
    SearchRequest,
    TriageLabel,
)
from app.tinyfish_client import TinyFishAPIError, TinyFishClient
from app.utils import (
    classify_source_type,
    country_code_for_location,
    domain_of,
    extract_company_title_from_hit,
    filter_internship_job_links,
    html_to_clean_text,
)

logger = logging.getLogger(__name__)

_TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "ref",
    "fbclid",
    "gclid",
}

_TITLE_SYNONYMS = (
    "internship",
    "intern",
    "trainee",
    "apprentice",
    "co-op",
    "graduate engineer",
    "summer analyst",
)

_INTERN_KEYWORDS = (
    "intern",
    "internship",
    "trainee",
    "apprentice",
    "co-op",
    "coop",
    "summer analyst",
    "graduate engineer",
    "graduate program",
    "graduate programme",
    "placement",
    "early career",
)

_JOB_DETAIL_PATTERNS = (
    re.compile(r"/jobs?/[^/]+", re.IGNORECASE),
    re.compile(r"/jobdetail/", re.IGNORECASE),
    re.compile(r"/job-detail/", re.IGNORECASE),
    re.compile(r"/careers/.+/\d+", re.IGNORECASE),
    re.compile(r"/careers/.+-[0-9]{4,}", re.IGNORECASE),
    re.compile(r"/positions?/[^/]+", re.IGNORECASE),
    re.compile(r"/openings?/[^/]+", re.IGNORECASE),
    re.compile(r"/apply/[^/]+", re.IGNORECASE),
    re.compile(r"gh_jid=\d+", re.IGNORECASE),
    re.compile(r"boards\.greenhouse\.io/[^/]+/jobs/\d+", re.IGNORECASE),
    re.compile(r"job-boards\.greenhouse\.io/[^/]+/jobs/\d+", re.IGNORECASE),
    re.compile(r"jobs\.lever\.co/[^/]+/[0-9a-f-]{8,}", re.IGNORECASE),
    re.compile(r"myworkdayjobs\.com/.+/job/", re.IGNORECASE),
    re.compile(r"jobs\.smartrecruiters\.com/[^/]+/\d+", re.IGNORECASE),
    re.compile(r"jobs\.ashbyhq\.com/[^/]+/[0-9a-f-]{8,}", re.IGNORECASE),
    re.compile(r"careerpuck\.com/.+/jobs?/", re.IGNORECASE),
    re.compile(r"/viewjob", re.IGNORECASE),
)

_IRRELEVANT_URL_PATTERNS = (
    "/blog/",
    "/news/",
    "/article/",
    "/guide/",
    "/how-to-",
    "/forum/",
    "reddit.com/r/",
    "medium.com/",
    "youtube.com/",
    "quora.com/",
    "wikipedia.org/",
    "coursera.org/",
    "udemy.com/",
)

_IRRELEVANT_TITLE_PHRASES = (
    "how to get",
    "how to land",
    "top 10 ",
    "best internships",
    "resume tips",
    "interview questions",
    "salary guide",
    "bootcamp",
)

_SENIOR_ONLY_PHRASES = (
    "senior ",
    "staff ",
    "principal ",
    "director ",
    "vp ",
    "vice president",
    "manager ",
)

_AUTHORITY_RANK = {
    "official_career_site": 3,
    "employer_ats": 3,
    "other": 1,
    "job_platform": 0,
}

_TINYAGENT_LISTING_GOAL = (
    "List internship postings on this page (title, URL, location). "
    "Follow pagination up to 2 pages. Return JSON."
)


@dataclass
class DiscoveryResult:
    """Output of discovery stage: prioritised fetch candidates, snippet-only rows, and failures."""

    urls: list[DiscoveredURL]
    fetch_candidates: list[DiscoveredURL] = field(default_factory=list)
    snippet_only_postings: list[ExtractedPosting] = field(default_factory=list)
    failed_sources: list[FailedSource] = field(default_factory=list)


def normalise_url(url: str) -> str:
    """Canonicalise a URL for deduplication without dropping meaningful job IDs."""
    raw = url.strip()
    if not raw:
        return ""
    if "://" not in raw:
        raw = f"https://{raw}"
    parsed = urlparse(raw)
    clean_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_PARAMS
    ]
    path = parsed.path.rstrip("/") or "/"
    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            path,
            "",
            urlencode(clean_query),
            "",
        )
    )


def _looks_like_url(value: str) -> bool:
    s = value.strip()
    if " " in s:
        return False
    return s.startswith(("http://", "https://")) or ("." in s and "/" in s) or (
        "." in s and not s.endswith(".")
    )


def _target_year(request: SearchRequest) -> int:
    if request.graduation_year is not None:
        return request.graduation_year
    return datetime.now(UTC).year + 1


def build_search_queries(
    request: SearchRequest,
    settings: Settings | None = None,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Deterministically build search queries (NO LLM calls) capped at MAX_QUERIES."""
    cfg = settings or get_settings()
    year = _target_year(request)

    direct_targets: list[tuple[str, str]] = []
    target_names: list[str] = []
    for item in request.target_companies:
        if _looks_like_url(item):
            full_url = item if item.startswith(("http://", "https://")) else f"https://{item}"
            direct_targets.append((full_url, domain_of(full_url)))
        else:
            target_names.append(item.strip())

    queries: list[str] = []
    roles = request.preferred_roles or ["Software Engineer"]
    skills = request.skills or request.resume_skills
    mode_suffix = request.preferences.work_mode or ""
    loc_hint = request.preferences.location.strip() if request.preferences.location else ""
    tail = " ".join(part for part in (mode_suffix, loc_hint) if part).strip()

    if request.search_mode == "target":
        for company in target_names:
            for role in roles[:2]:
                queries.append(f"{company} {role} internship {year} {loc_hint}".strip())
            queries.append(f"{company} careers intern {year} {loc_hint}".strip())
    else:
        for idx, role in enumerate(roles[:4]):
            clean_role = re.sub(r"\b(intern|internship)\b", "", role, flags=re.IGNORECASE).strip() or role
            syn = _TITLE_SYNONYMS[idx % len(_TITLE_SYNONYMS)]
            queries.append(f"{clean_role} {syn} {year} {tail}".strip())
            alt_syn = _TITLE_SYNONYMS[(idx + 2) % len(_TITLE_SYNONYMS)]
            queries.append(f"{clean_role} {alt_syn} {year} {loc_hint}".strip())

        if skills:
            top_skills = " ".join(skills[:3])
            queries.append(f"{top_skills} internship {year} {loc_hint}".strip())
            if len(skills) >= 2:
                queries.append(f"{skills[0]} {skills[1]} summer intern {year} {tail}".strip())
            queries.append(f"{skills[0]} co-op trainee {year} {loc_hint}".strip())

        if roles:
            base_role = re.sub(r"\b(intern|internship)\b", "", roles[0], flags=re.IGNORECASE).strip() or roles[0]
            queries.append(f"{base_role} apprentice trainee {year} {loc_hint}".strip())
            queries.append(f"{base_role} summer analyst graduate {year} {loc_hint}".strip())

        if request.search_mode == "hybrid":
            first_role = roles[0]
            for company in target_names:
                queries.append(f"{company} {first_role} internship {year} {loc_hint}".strip())

    deduped: list[str] = []
    seen: set[str] = set()
    for q in queries:
        norm_q = " ".join(q.split())
        if not norm_q:
            continue
        key = norm_q.casefold()
        if key not in seen:
            seen.add(key)
            deduped.append(norm_q)
        if len(deduped) >= cfg.max_queries:
            break

    return deduped, direct_targets


def triage_hit_by_rules(url: str, title: str, snippet: str = "") -> tuple[TriageLabel, str]:
    """Deterministically classify a search hit into single_posting | listing_page | irrelevant."""
    u_lower = (url or "").lower()
    t_lower = (title or "").lower()
    s_lower = (snippet or "").lower()

    if any(pat in u_lower for pat in _IRRELEVANT_URL_PATTERNS):
        return "irrelevant", "non-posting editorial/forum URL"
    if any(phrase in t_lower for phrase in _IRRELEVANT_TITLE_PHRASES):
        return "irrelevant", "article/guide title"

    has_intern_kw = any(kw in t_lower or kw in u_lower for kw in _INTERN_KEYWORDS)
    if any(sr in t_lower for sr in _SENIOR_ONLY_PHRASES) and not has_intern_kw:
        return "irrelevant", "senior/non-internship title"

    is_job_detail_url = any(pat.search(url or "") for pat in _JOB_DETAIL_PATTERNS)
    if is_job_detail_url and has_intern_kw:
        return "single_posting", "job-detail URL + internship keyword"

    parsed = urlparse(url if "://" in url else f"https://{url}")
    path = parsed.path.lower()
    is_listing_path = any(
        tok in path
        for tok in ("/careers", "/jobs", "/internships", "/university", "/students", "/search", "/openings")
    ) or any(tok in (parsed.query or "").lower() for tok in ("q=", "query=", "keyword="))
    if is_listing_path and (has_intern_kw or "career" in t_lower or "jobs" in t_lower or "intern" in s_lower):
        return "listing_page", "careers/listing URL pattern"

    if has_intern_kw and any(tok in path for tok in ("/role", "/position", "/job", "/apply", "/opening")):
        return "single_posting", "role path + internship keyword"

    if has_intern_kw:
        return "listing_page", "internship keyword without specific job ID"

    return "irrelevant", "no internship signal in URL or title"


def _matches_target_company(
    url: str,
    title: str,
    snippet: str,
    target_companies: list[str],
) -> str | None:
    if not target_companies:
        return None
    haystack = f"{domain_of(url)} {url} {title} {snippet}".casefold()
    for target in target_companies:
        cleaned = target.strip()
        if not cleaned:
            continue
        token = domain_of(cleaned) if _looks_like_url(cleaned) else cleaned.casefold()
        if token and token in haystack:
            return cleaned
    return None


async def _run_single_search(
    query: str,
    *,
    tinyfish: TinyFishClient,
    semaphore: asyncio.Semaphore,
    location: str | None,
    language: str | None,
    timeout_s: float,
) -> tuple[str, SearchAPIResponse | None, FailedSource | None]:
    search_pseudo_url = f"tinysearch://?query={quote_plus(query)}"
    async with semaphore:
        try:
            resp = await asyncio.wait_for(
                tinyfish.search(query, location=location, language=language),
                timeout=timeout_s,
            )
            return query, resp, None
        except TimeoutError:
            return (
                query,
                None,
                FailedSource(
                    url=search_pseudo_url,
                    source_type="other",
                    reason="timeout",
                    detail=f"TinySearch timed out for query: {query}",
                ),
            )
        except TinyFishAPIError as exc:
            return (
                query,
                None,
                FailedSource(
                    url=search_pseudo_url,
                    source_type="other",
                    reason="http_error",
                    detail=str(exc),
                    status_code=exc.status_code,
                ),
            )
        except (ValueError, RuntimeError, OSError) as exc:
            return (
                query,
                None,
                FailedSource(
                    url=search_pseudo_url,
                    source_type="other",
                    reason="parse_error",
                    detail=str(exc),
                ),
            )


def _same_company_and_role(cand: SearchHit, company: str, role_title: str) -> bool:
    comp_tok = re.sub(r"[^a-z0-9]", "", company.lower())
    hay = f"{cand.url} {cand.title} {cand.snippet}".lower()
    hay_flat = re.sub(r"[^a-z0-9]", "", hay)
    if comp_tok and comp_tok not in hay_flat:
        return False
    role_words = [w for w in re.findall(r"[a-z]{3,}", role_title.lower()) if w not in ("intern", "internship", "summer")]
    if role_words and not any(w in hay for w in role_words):
        return False
    return any(kw in hay for kw in _INTERN_KEYWORDS)


async def _resolve_aggregators(
    platform_hits: list[DiscoveredURL],
    *,
    request: SearchRequest,
    tinyfish: TinyFishClient,
    semaphore: asyncio.Semaphore,
    location: str | None,
    settings: Settings,
) -> tuple[list[DiscoveredURL], list[ExtractedPosting], list[FailedSource]]:
    """Resolve job_platform hits via TinySearch '{company} {title} careers', else snippet_only."""
    resolved_urls: list[DiscoveredURL] = []
    snippet_only: list[ExtractedPosting] = []
    failures: list[FailedSource] = []

    async def _resolve_one(hit: DiscoveredURL) -> None:
        company, role_title = extract_company_title_from_hit(
            hit.title_hint, hit.snippet_hint, settings
        )
        if company == NOT_STATED:
            snippet_only.append(
                _build_snippet_only_posting(
                    hit, company=company, role_title=role_title, mode=request.search_mode
                )
            )
            return

        query = f"{company} {role_title} careers".strip()
        _, resp, err = await _run_single_search(
            query,
            tinyfish=tinyfish,
            semaphore=semaphore,
            location=location,
            language="en",
            timeout_s=settings.search_timeout_s + 2.0,
        )
        if err is not None:
            failures.append(err)
            snippet_only.append(
                _build_snippet_only_posting(
                    hit, company=company, role_title=role_title, mode=request.search_mode
                )
            )
            return

        matched_official: SearchHit | None = None
        if resp is not None:
            for cand in resp.results:
                stype = classify_source_type(
                    cand.url,
                    settings,
                    target_companies=request.target_companies,
                    company_hint=company,
                )
                if stype in ("official_career_site", "employer_ats") and _same_company_and_role(
                    cand, company, role_title
                ):
                    matched_official = cand
                    break

        if matched_official is not None:
            stype = classify_source_type(
                matched_official.url,
                settings,
                target_companies=request.target_companies,
                company_hint=company,
            )
            resolved_urls.append(
                DiscoveredURL(
                    url=matched_official.url,
                    query=query,
                    title_hint=matched_official.title or role_title,
                    snippet_hint=matched_official.snippet,
                    source_type=stype,
                    source_domain=domain_of(matched_official.url),
                    triage_label="single_posting",
                    triage_reason=f"Resolved from aggregator {hit.source_domain}",
                    is_target_company=hit.is_target_company,
                    target_company_name=hit.target_company_name,
                    company_hint=company,
                    preferred_source=matched_official.url,
                    all_source_urls=[matched_official.url, hit.url],
                )
            )
        else:
            snippet_only.append(
                _build_snippet_only_posting(
                    hit, company=company, role_title=role_title, mode=request.search_mode
                )
            )

    await asyncio.gather(*(_resolve_one(h) for h in platform_hits))
    return resolved_urls, snippet_only, failures


def _build_snippet_only_posting(
    hit: DiscoveredURL,
    *,
    company: str,
    role_title: str,
    mode: str,
) -> ExtractedPosting:
    provenance: dict[str, FieldSource] = {
        "company": "snippet" if company != NOT_STATED else NOT_STATED,
        "role_title": "snippet" if role_title != NOT_STATED else NOT_STATED,
        "location": NOT_STATED,
        "work_mode": NOT_STATED,
        "duration": NOT_STATED,
        "stipend": NOT_STATED,
        "eligibility": NOT_STATED,
        "deadline": NOT_STATED,
        "skills_required": NOT_STATED,
    }
    return ExtractedPosting(
        search_mode=mode,  # type: ignore[arg-type]
        company=company or NOT_STATED,
        role_title=role_title or NOT_STATED,
        company_source="snippet" if company != NOT_STATED else NOT_STATED,
        title_source="snippet" if role_title != NOT_STATED else NOT_STATED,
        source_type=hit.source_type,
        source_domain=hit.source_domain,
        source_url=hit.url,
        final_url=hit.url,
        preferred_source=hit.url,
        all_source_urls=[hit.url],
        status="unverified",
        status_reason="unverified_source",
        location=NOT_STATED,
        work_mode=NOT_STATED,
        duration=NOT_STATED,
        stipend=NOT_STATED,
        eligibility=NOT_STATED,
        skills_required=[],
        deadline=NOT_STATED,
        evidence_found=False,
        field_provenance=provenance,
        apply_url=hit.url,
        is_internship=True,
        is_target_company=hit.is_target_company,
        extraction_method="snippet_only",
    )


def _looks_js_rendered(raw_html: str, clean_text: str) -> bool:
    lower = (raw_html or "").lower()
    if len(clean_text.strip()) < 300:
        return True
    return any(tok in lower for tok in ("__next_data__", 'id="root"', 'id="app"', "enable javascript"))


def _extract_agent_urls(agent_result: object, base_url: str) -> list[str]:
    found: list[str] = []
    if isinstance(agent_result, list):
        items = agent_result
    elif isinstance(agent_result, dict):
        items = agent_result.get("postings") or agent_result.get("jobs") or agent_result.get("results") or []
    else:
        items = []

    if isinstance(items, list):
        for entry in items:
            if isinstance(entry, dict):
                raw_u = entry.get("url") or entry.get("apply_url") or entry.get("link")
                if isinstance(raw_u, str) and raw_u.strip():
                    found.append(urljoin(base_url, raw_u.strip()))
    return found


async def expand_listing_pages(
    listing_urls: list[DiscoveredURL],
    *,
    existing_norm_urls: set[str],
    request: SearchRequest,
    tinyfish: TinyFishClient,
    ledger: CostLedger | None,
    settings: Settings,
) -> tuple[list[DiscoveredURL], list[FailedSource]]:
    """Fetch up to MAX_LISTING_PAGES authoritative listing URLs with links=True to harvest jobs."""
    authoritative = [
        u for u in listing_urls if u.source_type in ("official_career_site", "employer_ats")
    ][: settings.max_listing_pages]
    if not authoritative:
        return [], []

    failures: list[FailedSource] = []
    try:
        fetch_resp = await tinyfish.fetch(
            [u.url for u in authoritative],
            output_format="html",
            include_html_head=True,
            links=True,
        )
    except BudgetExceededError as exc:
        failures.append(
            FailedSource(
                url="budget://listing-expansion",
                source_type="other",
                reason="http_error",
                detail=str(exc),
            )
        )
        return [], failures

    for err in fetch_resp.errors:
        failures.append(
            FailedSource(
                url=err.url,
                source_type=classify_source_type(
                    err.url, settings, target_companies=request.target_companies
                ),
                reason="http_error",
                detail=err.error,
            )
        )

    by_url = {u.url: u for u in authoritative}
    discovered_from_listings: list[DiscoveredURL] = []

    for page in fetch_resp.results:
        parent = by_url.get(page.url)
        base_url = page.final_url or page.url
        job_links = filter_internship_job_links(page.links, base_url)

        for link in job_links:
            norm = normalise_url(link)
            if not norm or norm in existing_norm_urls:
                continue
            existing_norm_urls.add(norm)
            stype = classify_source_type(
                link,
                settings,
                target_companies=request.target_companies,
                company_hint=parent.target_company_name if parent else None,
            )
            discovered_from_listings.append(
                DiscoveredURL(
                    url=link,
                    query=f"listing:{page.url}",
                    title_hint=page.title or "",
                    snippet_hint="",
                    source_type=stype,
                    source_domain=domain_of(link),
                    triage_label="single_posting",
                    triage_reason="Harvested from authoritative listing page",
                    is_target_company=parent.is_target_company if parent else False,
                    target_company_name=parent.target_company_name if parent else None,
                    company_hint=parent.target_company_name or "" if parent else "",
                    preferred_source=link,
                    all_source_urls=[link],
                )
            )

        clean_text = html_to_clean_text(page.text or "")
        if len(job_links) < 2 and _looks_js_rendered(page.text or "", clean_text):
            if parent is not None:
                parent.needs_agent = True
            steps_avail = (
                ledger.remaining_agent_steps()
                if ledger is not None
                else settings.max_agent_steps_per_run
            )
            if steps_avail > 0:
                try:
                    agent_out = await tinyfish.run_agent_sse(
                        url=base_url,
                        goal=_TINYAGENT_LISTING_GOAL,
                        max_steps=steps_avail,
                    )
                    for a_url in _extract_agent_urls(agent_out.get("result"), base_url):
                        norm = normalise_url(a_url)
                        if norm and norm not in existing_norm_urls:
                            existing_norm_urls.add(norm)
                            stype = classify_source_type(
                                a_url, settings, target_companies=request.target_companies
                            )
                            discovered_from_listings.append(
                                DiscoveredURL(
                                    url=a_url,
                                    query=f"tinyagent:{base_url}",
                                    title_hint="",
                                    source_type=stype,
                                    source_domain=domain_of(a_url),
                                    triage_label="single_posting",
                                    triage_reason="Harvested by TinyAgent listing pagination",
                                    is_target_company=parent.is_target_company if parent else False,
                                    target_company_name=parent.target_company_name if parent else None,
                                    preferred_source=a_url,
                                    all_source_urls=[a_url],
                                )
                            )
                except (BudgetExceededError, TinyFishAPIError, ValueError) as exc:
                    failures.append(
                        FailedSource(
                            url=base_url,
                            source_type=parent.source_type if parent else "other",
                            reason="http_error",
                            detail=f"TinyAgent listing fallback failed: {exc}",
                        )
                    )

    return discovered_from_listings, failures


def _normalise_skill(token: str, aliases: dict[str, str]) -> str:
    low = token.strip().lower()
    return aliases.get(low, low)


def prioritise_candidates(
    candidates: list[DiscoveredURL],
    request: SearchRequest,
    settings: Settings | None = None,
) -> list[DiscoveredURL]:
    """Rank fetch candidates by source authority then title/skill overlap, capped at MAX_FETCH_PER_RUN."""
    cfg = settings or get_settings()
    profile_tokens: set[str] = set()
    for role in request.preferred_roles:
        for tok in re.findall(r"[a-z0-9+#.]+", role.lower()):
            if len(tok) >= 2:
                profile_tokens.add(_normalise_skill(tok, cfg.skill_aliases))
    for skill in request.skills + request.resume_skills:
        norm_s = _normalise_skill(skill, cfg.skill_aliases)
        profile_tokens.add(norm_s)
        for tok in re.findall(r"[a-z0-9+#.]+", norm_s):
            if len(tok) >= 2:
                profile_tokens.add(tok)

    def _score(item: DiscoveredURL) -> tuple[int, int, int]:
        auth = _AUTHORITY_RANK.get(item.source_type, 1)
        target_bonus = 1 if item.is_target_company else 0
        text = f"{item.title_hint} {item.snippet_hint} {item.url}".lower()
        overlap = sum(1 for tok in profile_tokens if tok in text)
        return (auth, target_bonus, overlap)

    ordered = sorted(candidates, key=_score, reverse=True)
    return ordered[: cfg.max_fetch_per_run]


async def discover_urls(
    request: SearchRequest,
    *,
    tinyfish: TinyFishClient | None = None,
    ledger: CostLedger | None = None,
    settings: Settings | None = None,
) -> DiscoveryResult:
    """Discover, rule-triage, resolve aggregators, expand listings, and prioritise candidates."""
    cfg = settings or get_settings()
    active_ledger = ledger or CostLedger(cfg)
    own_tf = tinyfish is None
    tf = tinyfish or TinyFishClient(cfg, ledger=active_ledger)

    try:
        queries, direct_targets = build_search_queries(request, cfg)
        loc_code = country_code_for_location(request.preferences.location)

        semaphore = asyncio.Semaphore(max(1, cfg.search_concurrency))
        tasks = [
            _run_single_search(
                q,
                tinyfish=tf,
                semaphore=semaphore,
                location=loc_code,
                language="en",
                timeout_s=cfg.search_timeout_s + 2.0,
            )
            for q in queries
        ]
        search_outcomes = await asyncio.gather(*tasks)

        deduped: dict[str, DiscoveredURL] = {}
        failed_sources: list[FailedSource] = []

        for direct_url, company_label in direct_targets:
            norm = normalise_url(direct_url)
            if norm and norm not in deduped:
                stype = classify_source_type(
                    direct_url, cfg, target_companies=request.target_companies
                )
                label, reason = triage_hit_by_rules(direct_url, company_label)
                deduped[norm] = DiscoveredURL(
                    url=direct_url,
                    query="direct_target_url",
                    title_hint=company_label,
                    snippet_hint="",
                    source_type=stype,
                    source_domain=domain_of(direct_url),
                    triage_label="single_posting" if label == "single_posting" else "listing_page",
                    triage_reason=f"User-supplied target URL ({reason})",
                    is_target_company=True,
                    target_company_name=company_label,
                    company_hint=company_label,
                    preferred_source=direct_url,
                    all_source_urls=[direct_url],
                )

        for query, resp, err in search_outcomes:
            if err is not None:
                failed_sources.append(err)
                continue
            if resp is None:
                continue
            for hit in resp.results:
                raw_url = hit.url.strip()
                norm = normalise_url(raw_url)
                if not norm:
                    continue
                matched_target = _matches_target_company(
                    raw_url, hit.title, hit.snippet, request.target_companies
                )
                if norm in deduped:
                    if matched_target and not deduped[norm].is_target_company:
                        deduped[norm].is_target_company = True
                        deduped[norm].target_company_name = matched_target
                    continue
                label, reason = triage_hit_by_rules(raw_url, hit.title, hit.snippet)
                comp_hint, _ = extract_company_title_from_hit(hit.title, hit.snippet, cfg)
                stype = classify_source_type(
                    raw_url,
                    cfg,
                    target_companies=request.target_companies,
                    company_hint=comp_hint if comp_hint != NOT_STATED else None,
                )
                deduped[norm] = DiscoveredURL(
                    url=raw_url,
                    query=query,
                    title_hint=hit.title,
                    snippet_hint=hit.snippet,
                    source_type=stype,
                    source_domain=domain_of(raw_url),
                    triage_label=label,
                    triage_reason=reason,
                    is_target_company=matched_target is not None,
                    target_company_name=matched_target,
                    company_hint=comp_hint if comp_hint != NOT_STATED else "",
                    preferred_source=raw_url,
                    all_source_urls=[raw_url],
                )

        all_discovered = list(deduped.values())
        single_direct = [
            u
            for u in all_discovered
            if u.triage_label == "single_posting" and u.source_type != "job_platform"
        ]
        platform_singles = [
            u
            for u in all_discovered
            if u.triage_label == "single_posting" and u.source_type == "job_platform"
        ]
        listing_pages = [u for u in all_discovered if u.triage_label == "listing_page"]

        resolved_from_platforms, snippet_only_postings, agg_failures = await _resolve_aggregators(
            platform_singles,
            request=request,
            tinyfish=tf,
            semaphore=semaphore,
            location=loc_code,
            settings=cfg,
        )
        failed_sources.extend(agg_failures)

        existing_norms = set(deduped.keys())
        for r in resolved_from_platforms:
            existing_norms.add(normalise_url(r.url))

        expanded_from_listings, list_failures = await expand_listing_pages(
            listing_pages,
            existing_norm_urls=existing_norms,
            request=request,
            tinyfish=tf,
            ledger=active_ledger,
            settings=cfg,
        )
        failed_sources.extend(list_failures)

        combined_singles: dict[str, DiscoveredURL] = {}
        for item in single_direct + resolved_from_platforms + expanded_from_listings:
            norm = normalise_url(item.url)
            if not norm:
                continue
            if norm in combined_singles:
                for extra in item.all_source_urls:
                    if extra not in combined_singles[norm].all_source_urls:
                        combined_singles[norm].all_source_urls.append(extra)
                continue
            combined_singles[norm] = item

        fetch_candidates = prioritise_candidates(list(combined_singles.values()), request, cfg)
        return DiscoveryResult(
            urls=all_discovered,
            fetch_candidates=fetch_candidates,
            snippet_only_postings=snippet_only_postings,
            failed_sources=failed_sources,
        )
    finally:
        if own_tf:
            await tf.aclose()
