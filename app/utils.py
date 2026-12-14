"""URL, source classification, company/title validation, aggregator & closed/blocked detection."""

from __future__ import annotations

import html
import json
import re
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from app.config import Settings, get_settings
from app.models import NOT_STATED, FailureReason, FetchedPage, SourceType, StatusReason

MIN_CONTENT_CHARS = 180

_CAREER_HOST_PREFIXES = (
    "careers.",
    "career.",
    "jobs.",
    "job.",
    "join.",
    "work.",
    "workat.",
    "talent.",
    "recruiting.",
    "campus.",
    "university.",
    "earlycareers.",
    "internships.",
)

_CAREER_PATH_SEGMENTS = (
    "/careers",
    "/career",
    "/jobs",
    "/jobdetail",
    "/job-detail",
    "/job/",
    "/join",
    "/work",
    "/workat",
    "/university-recruiting",
    "/early-careers",
    "/early-career",
    "/openings",
    "/positions",
    "/roles",
    "/apply",
)

_GENERIC_NON_COMPANY_TOKENS = {
    "job",
    "jobs",
    "career",
    "careers",
    "intern",
    "interns",
    "internship",
    "internships",
    "hire",
    "hiring",
    "work",
    "workat",
    "join",
    "apply",
    "talent",
    "recruiting",
    "developer",
    "engineer",
    "software",
    "op",
    "home",
    "jobdetails",
    "jobdetail",
    "unknown",
    "notstated",
    "swejoblists",
    "joblists",
    "remotenex",
    "reddit",
    "facebook",
    "twitter",
    "x",
    "medium",
    "substack",
    "github",
    "youtube",
    "wordpress",
    "blogspot",
    "notion",
    "docs",
    "news",
    "blog",
    "remote",
    "hybrid",
    "onsite",
    "fulltime",
    "parttime",
    "usa",
    "india",
    "uk",
}

_PLATFORM_BRAND_NAMES = {
    "linkedin",
    "indeed",
    "glassdoor",
    "builtin",
    "builtinchicago",
    "builtinsf",
    "builtinnyc",
    "ziprecruiter",
    "monster",
    "simplyhired",
    "handshake",
    "joinhandshake",
    "wellfound",
    "internshala",
    "naukri",
    "unstop",
    "hiringcafe",
    "hiring.cafe",
    "jobright",
    "jobrightai",
    "jobleads",
    "remoterocketship",
    "newgradjobs",
    "newgrad-jobs",
    "typescriptjobs",
    "buildlist",
    "olibr",
    "thehub",
    "thehub.io",
    "swecareercenter",
    "eworker",
    "applychill",
    "apprentistart",
    "aimlroles",
    "scaleengineer",
    "greenhouse",
    "lever",
    "workday",
    "ashby",
    "smartrecruiters",
    "icims",
    "rippling",
    "careerpuck",
}

_ACADEMIC_GOV_SUFFIXES = (".edu", ".ac.in", ".ac.uk", ".gov", ".gov.in")

_COUNTRY_CODE_MAP = {
    "india": "IN",
    "in": "IN",
    "united states": "US",
    "usa": "US",
    "us": "US",
    "u.s.": "US",
    "united kingdom": "GB",
    "uk": "GB",
    "gb": "GB",
    "canada": "CA",
    "ca": "CA",
    "germany": "DE",
    "de": "DE",
    "singapore": "SG",
    "sg": "SG",
    "australia": "AU",
    "au": "AU",
    "netherlands": "NL",
    "nl": "NL",
    "france": "FR",
    "fr": "FR",
    "remote": "",
}

_LOGIN_URL_MARKERS = (
    "/login",
    "/signin",
    "/sign-in",
    "/auth/",
    "/uas/login",
    "/accounts/login",
    "/sso/",
    "authwall",
)

_GENERIC_CAREER_PATHS = {
    "",
    "/",
    "/careers",
    "/careers/",
    "/jobs",
    "/jobs/",
    "/career",
    "/career/",
    "/en/careers",
    "/en/careers/",
    "/company/careers",
    "/company/careers/",
}

_CAPTCHA_PHRASES = (
    "verify you are human",
    "checking your browser before accessing",
    "enable javascript and cookies to continue",
    "please complete the security check",
    "attention required! | cloudflare",
    "just a moment...",
    "px-captcha",
    "g-recaptcha",
    "hcaptcha",
    "cf-challenge",
    "are you a robot",
    "unusual traffic from your computer network",
)

_LOGIN_PHRASES = (
    "sign in to apply",
    "log in to apply",
    "sign in to continue",
    "log in to continue",
    "sign in to view",
    "you must be logged in",
    "create an account to apply",
    "join now to see",
    "sign in to your account",
    "member login",
)

_CLOSED_ERROR_MARKERS = ("404", "410", "page_not_found", "not_found", "gone")

_CLOSED_POSTING_PHRASES = (
    "no longer accepting",
    "position has been filled",
    "position is filled",
    "position filled",
    "job has expired",
    "posting has expired",
    "this posting has closed",
    "this job is no longer available",
    "this position is no longer available",
    "this job is closed",
    "this position is closed",
    "requisition has been closed",
    "role has been filled",
    "applications are closed",
    "application deadline has passed",
    "the job you are looking for is no longer open",
    "sorry, this job is closed",
)

_AGGREGATOR_TITLE_RE = re.compile(
    r"(?:^\d[\d,]*\+?\s+.*?\bjobs\b|\bbest\s+.*\bjobs\b|\btop\s+\d+\b|"
    r"\bjobs\s+in\s+[a-z]|\bjob\s+board\b|\bremote\s+internships\s+in\b|"
    r"\bentry\s+level\s+jobs\b)",
    re.IGNORECASE,
)

_JOB_LINK_DETAIL_RE = re.compile(
    r"(?:/jobs?/[^/]+|/jobdetail/|/job-detail/|/careers/.+/\d+|/positions?/[^/]+|"
    r"/openings?/[^/]+|/apply/[^/]+|gh_jid=\d+|boards\.greenhouse\.io/[^/]+/jobs/\d+|"
    r"job-boards\.greenhouse\.io/[^/]+/jobs/\d+|jobs\.lever\.co/[^/]+/[0-9a-f-]{8,}|"
    r"myworkdayjobs\.com/.+/job/|jobs\.ashbyhq\.com/[^/]+/[0-9a-f-]{8,})",
    re.IGNORECASE,
)

_INTERN_LINK_KEYWORDS = (
    "intern",
    "internship",
    "trainee",
    "co-op",
    "coop",
    "apprentice",
    "summer-analyst",
    "summer_analyst",
    "graduate-engineer",
    "placement",
)

_INTERN_POSITIVE_RE = re.compile(
    r"\b(intern|internship|internships|co-op|coop|apprentice|apprenticeship|"
    r"trainee|traineeship|placement|summer\s+analyst|graduate\s+program(?:me)?|"
    r"graduate\s+engineer)\b",
    re.IGNORECASE,
)

_SENIOR_ROLE_RE = re.compile(
    r"\b(senior|sr\.?|staff|lead|principal|manager|director|vp|vice\s+president|"
    r"head\s+of|architect)\b",
    re.IGNORECASE,
)


def domain_of(url: str) -> str:
    """Extract normalised lowercase host domain from a URL via urlparse (never site_name)."""
    raw = (url or "").strip()
    if not raw:
        return ""
    if "://" not in raw:
        raw = f"https://{raw}"
    parsed = urlparse(raw)
    host = (parsed.hostname or parsed.netloc or "").strip().lower()
    return host.removeprefix("www.")


def country_code_for_location(location: str | None) -> str | None:
    """Map free-text country/city preference to a TinySearch 2-letter country code if known."""
    if not location:
        return None
    low = location.strip().lower()
    if low in _COUNTRY_CODE_MAP:
        return _COUNTRY_CODE_MAP[low] or None
    if len(low) == 2 and low.isalpha():
        return low.upper()
    for name, code in _COUNTRY_CODE_MAP.items():
        if len(name) > 2 and name in low and code:
            return code
    return None


def _matches_domain_list(host: str, domains: tuple[str, ...]) -> bool:
    """Return True if host equals or is a subdomain of any domain in domains."""
    for candidate in domains:
        cand = candidate.lower().lstrip(".")
        if host == cand or host.endswith(f".{cand}"):
            return True
    return False


def _normalised_company_token(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def _extract_host_brand_token(host: str) -> str:
    """Extract the primary organisation label from a host, stripping careers prefixes & TLD."""
    parts = [p for p in host.split(".") if p]
    if len(parts) < 2:
        return parts[0] if parts else ""
    while len(parts) > 2 and f"{parts[0]}." in _CAREER_HOST_PREFIXES:
        parts = parts[1:]
    idx = (
        -3
        if len(parts) >= 3 and parts[-2] in {"co", "com", "org", "net"} and len(parts[-1]) == 2
        else -2
    )
    brand = parts[idx]
    for suffix in ("careers", "career", "jobs", "job"):
        if brand.endswith(suffix) and len(brand) > len(suffix) + 1:
            brand = brand[: -len(suffix)]
            break
    return _normalised_company_token(brand)


def classify_source_type(
    url: str,
    settings: Settings | None = None,
    *,
    target_companies: list[str] | None = None,
    company_hint: str | None = None,
) -> SourceType:
    """Classify URL into official_career_site | employer_ats | job_platform | other."""
    cfg = settings or get_settings()
    raw = (url or "").strip()
    if not raw:
        return "other"

    host = domain_of(raw)
    if not host:
        return "other"

    lowered_url = raw.lower()
    parsed = urlparse(raw if "://" in raw else f"https://{raw}")
    path = parsed.path.lower()

    # 1. Known ATS hosts / patterns (configured in app/config.py)
    if _matches_domain_list(host, cfg.employer_ats_domains) or any(
        marker in lowered_url for marker in cfg.ats_url_markers
    ):
        return "employer_ats"

    # 2. Known job-platform / aggregator domains (configured in app/config.py)
    if _matches_domain_list(host, cfg.job_platform_domains) or host.startswith("glassdoor.") or ".glassdoor." in host:
        return "job_platform"

    # 3. Academic/gov domains are not company career sites
    if host.endswith(_ACADEMIC_GOV_SUFFIXES):
        return "other"

    # 4. User-supplied target company match
    host_flat = _normalised_company_token(host)
    if target_companies:
        for target in target_companies:
            tok = _normalised_company_token(domain_of(target) if "." in target else target)
            if len(tok) >= 2 and tok in host_flat:
                return "official_career_site"

    # 5. Official career site: requires careers host/path + company token match
    looks_like_careers_host = host.startswith(_CAREER_HOST_PREFIXES) or any(
        kw in host.split(".")[0] for kw in ("careers", "career", "jobs", "workat", "join")
    )
    looks_like_careers_path = any(seg in path for seg in _CAREER_PATH_SEGMENTS)

    if looks_like_careers_host or looks_like_careers_path:
        brand = _extract_host_brand_token(host)
        if not brand or brand in _GENERIC_NON_COMPANY_TOKENS or brand in _PLATFORM_BRAND_NAMES:
            return "other"

        if company_hint and company_hint.casefold() != NOT_STATED:
            hint_tok = _normalised_company_token(company_hint)
            if len(hint_tok) >= 2 and (hint_tok in host_flat or brand in hint_tok):
                return "official_career_site"
            # Extracted company does not match host token -> third-party/other
            return "other"

        if len(brand) >= 2:
            return "official_career_site"

    return "other"


def ats_slug_company(url: str) -> str:
    """Extract a clean company name from a known ATS URL slug when present."""
    raw = (url or "").strip()
    if not raw:
        return NOT_STATED
    parsed = urlparse(raw if "://" in raw else f"https://{raw}")
    host = (parsed.hostname or "").lower().removeprefix("www.")
    segments = [seg for seg in parsed.path.split("/") if seg]

    slug = ""
    if host in ("boards.greenhouse.io", "job-boards.greenhouse.io", "jobs.lever.co", "jobs.ashbyhq.com", "jobs.smartrecruiters.com", "ats.rippling.com", "careers-page.com"):
        if segments:
            slug = segments[0]
    elif host.endswith((".myworkdayjobs.com", ".applytojob.com", ".careerpuck.com")):
        slug = host.split(".")[0]

    slug = re.sub(r"^(?:jobs|careers)-?", "", slug, flags=re.IGNORECASE)
    slug = re.sub(r"(?:internships?|careers?|jobs?)$", "", slug, flags=re.IGNORECASE)
    slug = slug.replace("-", " ").replace("_", " ").strip()
    if not slug or len(slug) < 2:
        return NOT_STATED
    # Preserve acronym-like short slugs cleanly, title-case multi-word slugs
    return slug.upper() if len(slug) <= 3 else slug.title()


def is_valid_company(name: str, settings: Settings | None = None) -> bool:
    """Reject numeric/currency, generic words, comma-clause titles, and job-platform brand names."""
    cfg = settings or get_settings()
    cleaned = " ".join((name or "").split()).strip()
    if not cleaned or cleaned.casefold() == NOT_STATED or len(cleaned) < 2 or len(cleaned) > 60:
        return False
    if "," in cleaned and not re.search(r",\s*(?:inc|llc|ltd|corp)\.?\s*$", cleaned, re.IGNORECASE):
        return False
    if re.match(r"^[$₹€£]?\s*\d[\d,.\-]*\s*(?:k|m|b|hr|/hr)?$", cleaned, re.IGNORECASE):
        return False
    tok = _normalised_company_token(cleaned)
    if not tok or tok in _GENERIC_NON_COMPANY_TOKENS or tok in _PLATFORM_BRAND_NAMES:
        return False
    for plat in cfg.job_platform_domains:
        if tok == _normalised_company_token(plat.split(".")[0]) or cleaned.lower() == plat:
            return False
    return True


def clean_company_name(name: str) -> str:
    """Strip trailing career-portal suffixes like 'Careers' or '.jobs' from company names."""
    cleaned = " ".join((name or "").split()).strip()
    cleaned = re.sub(r"\.jobs$", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s+(?:Careers|Jobs|Recruiting)$", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned or NOT_STATED


def clean_role_title(raw_title: str, company: str = "") -> str:
    """Strip common career-portal boilerplate prefixes/suffixes and decode HTML entities."""
    title = html.unescape(" ".join((raw_title or "").split())).strip()
    if not title or title.casefold() == NOT_STATED:
        return NOT_STATED
    for prefix in ("Job Details |", "Careers |", "The Hub |", "Job Application for "):
        if title.lower().startswith(prefix.lower()):
            title = title[len(prefix) :].strip()
    if company and company.casefold() != NOT_STATED:
        comp_esc = re.escape(company.strip())
        title = re.sub(rf"^{comp_esc}\s*(?:Careers\s*)?[|\-–:]\s*", "", title, flags=re.IGNORECASE)
        title = re.sub(rf"\s*[|\-–]\s*{comp_esc}$", "", title, flags=re.IGNORECASE)
    title = re.sub(r"\s*[|\-–]\s*(?:Careers|Jobs|Job Details)$", "", title, flags=re.IGNORECASE)
    return title.strip() or NOT_STATED


def extract_company_title_from_hit(
    hit_title: str,
    snippet: str = "",
    settings: Settings | None = None,
) -> tuple[str, str]:
    """Parse validated (company, role_title) from a search hit title/snippet."""
    cfg = settings or get_settings()
    clean_title = re.sub(r"\s+", " ", (hit_title or "")).strip()
    if not clean_title:
        return NOT_STATED, NOT_STATED

    # Pattern: "Role Title at Company"
    m_at = re.match(r"^(.+?)\s+at\s+([^|\-–]+?)(?:\s*[|\-–].*)?$", clean_title, flags=re.IGNORECASE)
    if m_at:
        cand_role = clean_role_title(m_at.group(1))
        cand_comp = clean_company_name(m_at.group(2).strip())
        if is_valid_company(cand_comp, cfg):
            return cand_comp, cand_role
        return NOT_STATED, cand_role

    parts = [p.strip() for p in re.split(r"\s*[|\-–]\s*", clean_title) if p.strip()]
    if len(parts) >= 2:
        p0_intern = bool(_INTERN_POSITIVE_RE.search(parts[0]))
        p1_intern = bool(_INTERN_POSITIVE_RE.search(parts[1]))
        if p0_intern and not p1_intern:
            cand_comp, cand_role = clean_company_name(parts[1]), clean_role_title(parts[0], parts[1])
        elif p1_intern and not p0_intern:
            cand_comp, cand_role = clean_company_name(parts[0]), clean_role_title(parts[1], parts[0])
        else:
            cand_comp, cand_role = clean_company_name(parts[1]), clean_role_title(parts[0], parts[1])
        return (cand_comp if is_valid_company(cand_comp, cfg) else NOT_STATED), cand_role

    m_snip = re.match(r"^([A-Z][A-Za-z0-9&., ]{1,35})\s+(?:is hiring|seeks)\b", snippet or "")
    if m_snip and is_valid_company(m_snip.group(1), cfg):
        return m_snip.group(1).strip(), clean_role_title(clean_title)

    return NOT_STATED, clean_role_title(clean_title)


def filter_internship_job_links(links: list[str], base_url: str) -> list[str]:
    """Filter page links down to unique internship-looking job-detail URLs."""
    seen: set[str] = set()
    kept: list[str] = []
    for raw in links:
        abs_url = urljoin(base_url, (raw or "").strip())
        if not abs_url.startswith(("http://", "https://")):
            continue
        low = abs_url.lower()
        if any(kw in low for kw in _INTERN_LINK_KEYWORDS) and _JOB_LINK_DETAIL_RE.search(abs_url):
            key = abs_url.split("#")[0].rstrip("/")
            if key not in seen:
                seen.add(key)
                kept.append(abs_url)
    return kept


def is_listing_or_aggregator_page(
    raw_html: str,
    clean_text: str,
    page_title: str | None,
    page_links: list[str],
    base_url: str,
) -> tuple[bool, str]:
    """Detect whether a fetched page is a listing/aggregate page rather than a single posting."""
    title = " ".join((page_title or "").split())
    if title and _AGGREGATOR_TITLE_RE.search(title):
        return True, f"aggregator title pattern: {title[:60]}"

    # Count distinct JobPosting JSON-LD objects
    if "<" in (raw_html or ""):
        soup = BeautifulSoup(raw_html, "lxml")
        job_ld_count = 0
        for script in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.IGNORECASE)}):
            txt = script.string or script.get_text() or ""
            if "JobPosting" not in txt:
                continue
            try:
                data = json.loads(txt)
                if isinstance(data, list):
                    job_ld_count += sum(1 for item in data if isinstance(item, dict) and "JobPosting" in str(item.get("@type", "")))
                elif isinstance(data, dict):
                    if "@graph" in data and isinstance(data["@graph"], list):
                        job_ld_count += sum(1 for item in data["@graph"] if isinstance(item, dict) and "JobPosting" in str(item.get("@type", "")))
                    elif "JobPosting" in str(data.get("@type", "")):
                        job_ld_count += 1
            except json.JSONDecodeError:
                continue
        if job_ld_count >= 2:
            return True, f"multiple JobPosting JSON-LD blocks ({job_ld_count})"

    # Many distinct job-detail links on one page -> listing hub
    distinct_job_links: set[str] = set()
    for raw_link in page_links:
        abs_url = urljoin(base_url, (raw_link or "").strip()).split("#")[0].rstrip("/")
        if (
            abs_url.startswith(("http://", "https://"))
            and _JOB_LINK_DETAIL_RE.search(abs_url)
            and abs_url.rstrip("/") != base_url.split("#")[0].rstrip("/")
        ):
            distinct_job_links.add(abs_url)
    if len(distinct_job_links) >= 6:
        return True, f"many distinct job links ({len(distinct_job_links)})"

    if clean_text and _AGGREGATOR_TITLE_RE.search(clean_text[:200]):
        return True, "aggregator heading in body"

    return False, ""


def is_internship_posting(
    url: str,
    title: str | None,
    role_title: str,
    *,
    employment_type: str = "",
    clean_text: str = "",
) -> tuple[bool, str]:
    """Rule-first internship classifier. Returns (is_internship, rejection_reason)."""
    combined_title = f"{title or ''} {role_title}".strip()
    has_positive_title = bool(_INTERN_POSITIVE_RE.search(combined_title))
    has_positive_emp = bool(_INTERN_POSITIVE_RE.search(employment_type))
    has_positive_url = bool(_INTERN_POSITIVE_RE.search(url))

    # Senior/staff/lead/principal/manager without intern keyword -> exclude
    if _SENIOR_ROLE_RE.search(role_title or title or "") and not has_positive_title:
        return False, "non_internship_senior_role"

    if has_positive_title or has_positive_emp or has_positive_url:
        return True, ""

    if _INTERN_POSITIVE_RE.search(clean_text[:1500]):
        return True, ""

    return False, "non_internship"


def html_to_clean_text(raw_content: str) -> str:
    """Convert HTML (or markdown/plain text) to clean readable text locally."""
    text = (raw_content or "").strip()
    if not text:
        return ""
    if "<" not in text or ">" not in text:
        return text
    soup = BeautifulSoup(text, "lxml")
    for tag in soup(["script", "style", "noscript", "svg", "template"]):
        tag.decompose()
    rendered = soup.get_text(separator="\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in rendered.splitlines()]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty)


def is_closed_fetch_error(error_msg: str) -> bool:
    """Return True if a TinyFetch error string indicates HTTP 404/410 closed posting."""
    lowered = (error_msg or "").lower()
    return any(marker in lowered for marker in _CLOSED_ERROR_MARKERS)


def detect_closed_posting(page: FetchedPage, clean_text: str | None = None) -> tuple[bool, StatusReason, str]:
    """Return (is_closed, status_reason, status_evidence) for closed/expired postings."""
    body = clean_text if clean_text is not None else html_to_clean_text(page.text or "")
    title_low = (page.title or "").lower()
    if any(tok in title_low for tok in ("not found", "404", "410", "page unavailable", "job closed")):
        return True, "soft_404_text", (page.title or "")[:180]

    combined = f"{title_low}\n{body[:4000]}".lower()
    for phrase in _CLOSED_POSTING_PHRASES:
        idx = combined.find(phrase)
        if idx != -1:
            lo = max(0, idx - 30)
            hi = min(len(combined), idx + len(phrase) + 50)
            return True, "soft_404_text", " ".join(combined[lo:hi].split())

    if len(body.strip()) < 600:
        for tok in ("404", "page not found", "job not found"):
            if tok in body.lower():
                return True, "soft_404_text", body.strip()[:180]

    return False, "", ""


def _has_specific_job_path(url: str) -> bool:
    parsed = urlparse(url if "://" in url else f"https://{url}")
    path = parsed.path.rstrip("/").lower()
    if not path or f"{path}/" in _GENERIC_CAREER_PATHS or path in _GENERIC_CAREER_PATHS:
        return False
    segments = [seg for seg in path.split("/") if seg]
    return len(segments) >= 2


def is_redirect_to_generic_careers(page: FetchedPage) -> bool:
    """Return True if a specific job URL redirected to a generic careers/jobs landing page."""
    final_url = (page.final_url or "").strip()
    orig_url = (page.url or "").strip()
    if not final_url or not orig_url or final_url.lower() == orig_url.lower():
        return False
    final_path = urlparse(final_url.lower()).path.rstrip("/") or "/"
    return (
        final_path in _GENERIC_CAREER_PATHS or f"{final_path}/" in _GENERIC_CAREER_PATHS
    ) and _has_specific_job_path(orig_url)


def detect_blocked(page: FetchedPage, clean_text: str | None = None) -> FailureReason | None:
    """Inspect a TinyFetch FetchedPage and return a FailureReason if blocked/unusable."""
    final_url = (page.final_url or page.url or "").strip()
    final_lower = final_url.lower()
    title_lower = (page.title or "").lower()
    text = clean_text if clean_text is not None else html_to_clean_text(page.text or "")
    text_lower = text.lower()
    compact_len = len(re.sub(r"\s+", " ", text))

    if any(marker in final_lower for marker in _LOGIN_URL_MARKERS):
        return "login_wall"

    if is_redirect_to_generic_careers(page):
        return "generic_careers_page"

    combined_head = f"{title_lower}\n{text_lower[:2000]}"
    if any(phrase in combined_head for phrase in _CAPTCHA_PHRASES) and compact_len < 3000:
        return "captcha"

    if any(phrase in title_lower for phrase in _LOGIN_PHRASES):
        return "login_wall"
    if any(phrase in text_lower[:1500] for phrase in _LOGIN_PHRASES) and compact_len < 1500:
        return "login_wall"

    if compact_len < MIN_CONTENT_CHARS:
        return "insufficient_content"

    return None
