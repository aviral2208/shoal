"""Stage 5: Transparent deterministic ranking + batched Gemini rationale polish on top 10."""

from __future__ import annotations

import logging
import re

from google.genai.errors import APIError
from pydantic import BaseModel, Field, ValidationError
from rapidfuzz import fuzz

from app.config import Settings, get_settings
from app.cost_ledger import BudgetExceededError, CostLedger
from app.llm import GeminiClient
from app.models import (
    NOT_STATED,
    ExtractedPosting,
    MatchRationale,
    Posting,
    SearchRequest,
)

logger = logging.getLogger(__name__)

_SOURCE_AUTHORITY_FRACTION = {
    "official_career_site": 1.0,
    "employer_ats": 0.85,
    "other": 0.45,
    "job_platform": 0.2,
}

_NON_US_MARKERS = ("india", "uk", "united kingdom", "germany", "canada", "singapore", "europe", "australia")


class _RationaleItem(BaseModel):
    index: int
    explanation: str


class _BatchedRationales(BaseModel):
    items: list[_RationaleItem] = Field(default_factory=list)


def normalise_skill(token: str, aliases: dict[str, str]) -> str:
    cleaned = re.sub(r"\s+", " ", (token or "").strip().lower())
    return aliases.get(cleaned, cleaned)


def _extract_posting_skills(posting: ExtractedPosting, aliases: dict[str, str]) -> list[str]:
    """Combine extracted skills_required with normalised alias matching in text."""
    seen: set[str] = set()
    skills: list[str] = []
    for sk in posting.skills_required:
        norm = normalise_skill(sk, aliases)
        if norm and norm not in seen:
            seen.add(norm)
            skills.append(sk.strip())
    return skills


def _compute_skill_overlap(
    student_skills: list[str],
    posting: ExtractedPosting,
    aliases: dict[str, str],
) -> tuple[float, list[str], list[str]]:
    stud_map = {normalise_skill(s, aliases): s.strip() for s in student_skills if s.strip()}
    post_skills = _extract_posting_skills(posting, aliases)
    post_norm_map = {normalise_skill(s, aliases): s for s in post_skills}

    # Also detect student skills mentioned directly in posting title/clean text
    body_low = f"{posting.role_title}\n{posting.raw_clean_text[:3000]}".lower()
    matched: list[str] = []
    matched_norms: set[str] = set()

    for s_norm, s_disp in stud_map.items():
        if s_norm in post_norm_map or len(s_norm) >= 2 and re.search(rf"(?<!\w){re.escape(s_norm)}(?!\w)", body_low):
            matched.append(s_disp)
            matched_norms.add(s_norm)

    missing = [disp for norm, disp in post_norm_map.items() if norm not in matched_norms]

    if not post_norm_map and not matched:
        return 0.35, matched, missing
    denom_post = max(1, len(post_norm_map) if post_norm_map else len(matched))
    denom_stud = max(1, len(stud_map))
    frac = 0.7 * (len(matched) / denom_post) + 0.3 * (len(matched) / denom_stud)
    return min(1.0, frac), matched, missing


def _role_title_fit(preferred_roles: list[str], role_title: str) -> float:
    if not preferred_roles or not role_title or role_title == NOT_STATED:
        return 0.3
    best = max(fuzz.token_set_ratio(r.lower(), role_title.lower()) for r in preferred_roles)
    return min(1.0, best / 100.0)


def _eligibility_fit(request: SearchRequest, posting: ExtractedPosting) -> float:
    elig_text = f"{posting.eligibility} {posting.role_title}".lower()
    if not posting.eligibility or posting.eligibility == NOT_STATED:
        # Check graduation year in title if present
        if request.graduation_year and str(request.graduation_year) in elig_text:
            return 1.0
        return 0.5

    score = 0.5
    if request.graduation_year:
        yr = str(request.graduation_year)
        if yr in elig_text:
            score += 0.35
        else:
            other_years = re.findall(r"\b202[4-9]\b", elig_text)
            if other_years and yr not in other_years:
                score -= 0.25

    deg_low = request.degree.lower()
    if deg_low != NOT_STATED and (
        (
            any(tok in deg_low for tok in ("b.tech", "b.e", "bachelor", "b.s", "undergrad"))
            and any(tok in elig_text for tok in ("bachelor", "b.s", "b.tech", "undergrad", "bs/"))
        )
        or ("master" in deg_low and "master" in elig_text)
        or ("phd" in deg_low and "phd" in elig_text)
    ):
        score += 0.2

    return max(0.0, min(1.0, score))


def _location_mode_fit(request: SearchRequest, posting: ExtractedPosting) -> float:
    pref_loc = (request.preferences.location or "").strip().lower()
    pref_mode = (request.preferences.work_mode or "").strip().lower()
    post_loc = f"{posting.location} {' '.join(posting.locations)}".lower()
    post_mode = (posting.work_mode or "").lower()

    mode_score = 0.5
    if pref_mode:
        if post_mode == pref_mode:
            mode_score = 1.0
        elif post_mode == NOT_STATED:
            mode_score = 0.5
        elif pref_mode == "hybrid" and post_mode in ("remote", "on-site"):
            mode_score = 0.65
        else:
            mode_score = 0.25

    loc_score = 0.5
    if pref_loc:
        if pref_loc in post_loc or post_mode == "remote":
            loc_score = 1.0
        elif post_loc == NOT_STATED or not post_loc.strip():
            loc_score = 0.45
        else:
            loc_score = 0.2

    return 0.55 * loc_score + 0.45 * mode_score


def _duration_stipend_fit(request: SearchRequest, posting: ExtractedPosting) -> float:
    score = 0.3
    if posting.stipend and posting.stipend != NOT_STATED:
        score += 0.35
        if posting.stipend_structured and posting.stipend_structured.min is not None:
            score += 0.15
    if posting.duration and posting.duration != NOT_STATED:
        score += 0.2
    return min(1.0, score)


def _build_template_rationale(
    posting: ExtractedPosting,
    matched: list[str],
    missing: list[str],
    score: float,
    *,
    work_auth_penalised: bool,
) -> str:
    m_str = ", ".join(matched[:5]) if matched else "none detected"
    miss_str = ", ".join(missing[:4]) if missing else "none"
    parts = [
        f"Score {score:.0f}/100: matched skills [{m_str}]; missing [{miss_str}].",
        f"Source: {posting.source_type} ({posting.extraction_method}).",
    ]
    if posting.is_target_company:
        parts.append("Boosted as a target company.")
    if work_auth_penalised:
        parts.append("Soft penalty applied for US work-authorisation requirement.")
    if posting.status == "closed":
        parts.append(f"Closed ({posting.status_reason or 'closed'}).")
    return " ".join(parts)


def _posting_to_ranked(
    p: ExtractedPosting,
    score: float,
    matched: list[str],
    missing: list[str],
    explanation: str,
) -> Posting:
    return Posting(
        search_mode=p.search_mode,
        company=p.company,
        role_title=p.role_title,
        company_source=p.company_source,
        title_source=p.title_source,
        source_type=p.source_type,
        source_url=p.source_url,
        location=p.location,
        locations=p.locations,
        work_mode=p.work_mode,
        duration=p.duration,
        stipend=p.stipend,
        stipend_structured=p.stipend_structured,
        stipend_evidence=p.stipend_evidence_quote,
        eligibility=p.eligibility,
        work_authorization_required=p.work_authorization_required,
        work_authorization_note=p.work_authorization_note,
        skills_required=p.skills_required,
        deadline=p.deadline,
        deadline_evidence=p.deadline_evidence_quote,
        apply_url=p.apply_url,
        preferred_source=p.preferred_source or p.final_url or p.source_url,
        all_source_urls=p.all_source_urls or [p.source_url],
        retrieved_at=p.retrieved_at,
        match_score=round(score, 1),
        match_rationale=MatchRationale(
            matched_skills=matched,
            missing_skills=missing,
            explanation=explanation,
        ),
        status=p.status,
        status_reason=p.status_reason,
        status_evidence=p.status_evidence,
        confidence=0.35 if p.extraction_method == "snippet_only" else 0.65,
        extraction_method=p.extraction_method,
        field_provenance=p.field_provenance,
        from_cache=p.from_cache,
        source_domain=p.source_domain,
        is_target_company=p.is_target_company,
    )


async def rank_postings(
    postings: list[ExtractedPosting],
    request: SearchRequest,
    *,
    llm: GeminiClient | None = None,
    ledger: CostLedger | None = None,
    settings: Settings | None = None,
    polish_top_n: int = 10,
) -> list[Posting]:
    """Deterministically score/rank postings and optionally polish top-10 rationales via 1 Gemini call."""
    if not postings:
        return []

    cfg = settings or get_settings()
    weights = cfg.ranking_weights
    student_skills = list(dict.fromkeys(request.skills + request.resume_skills))
    pref_loc_low = (request.preferences.location or "").lower()
    is_non_us_student = any(m in pref_loc_low for m in _NON_US_MARKERS)

    scored: list[Posting] = []
    for p in postings:
        skill_frac, matched, missing = _compute_skill_overlap(student_skills, p, cfg.skill_aliases)
        role_frac = _role_title_fit(request.preferred_roles, p.role_title)
        elig_frac = _eligibility_fit(request, p)
        loc_frac = _location_mode_fit(request, p)
        ds_frac = _duration_stipend_fit(request, p)
        auth_frac = _SOURCE_AUTHORITY_FRACTION.get(p.source_type, 0.3)

        raw_score = (
            skill_frac * weights["skill_overlap"]
            + role_frac * weights["role_title"]
            + elig_frac * weights["eligibility"]
            + loc_frac * weights["location_mode"]
            + ds_frac * weights["duration_stipend"]
            + auth_frac * weights["source_authority"]
        )

        if p.is_target_company and request.search_mode in ("target", "hybrid"):
            raw_score += weights["target_boost"]

        work_auth_penalised = False
        if p.work_authorization_required and is_non_us_student:
            raw_score -= weights["work_auth_penalty"]
            work_auth_penalised = True

        clamped = max(0.0, min(100.0, raw_score))
        template = _build_template_rationale(
            p, matched, missing, clamped, work_auth_penalised=work_auth_penalised
        )
        scored.append(_posting_to_ranked(p, clamped, matched, missing, template))

    # Exclude closed rows from top ranking (place after all non-closed postings)
    scored.sort(key=lambda item: (item.status != "closed", item.match_score), reverse=True)

    # ONE batched cheapest-tier Gemini call on top 10 non-closed items
    gemini = llm or (GeminiClient(cfg, ledger=ledger) if cfg.gemini_api_key else None)
    top_indices = [i for i, p in enumerate(scored) if p.status != "closed"][:polish_top_n]
    if gemini is not None and top_indices:
        payload = [
            {
                "index": idx,
                "company": scored[idx].company,
                "role_title": scored[idx].role_title,
                "score": scored[idx].match_score,
                "matched_skills": scored[idx].match_rationale.matched_skills,
                "missing_skills": scored[idx].match_rationale.missing_skills,
                "location": scored[idx].location,
                "work_mode": scored[idx].work_mode,
                "target_company": scored[idx].is_target_company,
                "work_auth_required": scored[idx].work_authorization_required,
            }
            for idx in top_indices
        ]
        prompt = f"""Rewrite each internship match rationale into 1-2 crisp, objective sentences for a student.
STRICT RULES:
- Use ONLY the provided matched_skills, missing_skills, score, location, work_mode, target_company, and work_auth_required fields.
- Do NOT invent any skills, deadlines, or compensation details not listed.

Items:
{payload}
"""
        try:
            polished = await gemini.generate_structured(
                prompt=prompt,
                response_schema=_BatchedRationales,
                model=cfg.gemini_flash_model,
                system_instruction="Rewrite match rationales concisely using only the provided fields.",
            )
            by_idx = {it.index: it.explanation.strip() for it in polished.items if it.explanation.strip()}
            for idx, exp in by_idx.items():
                if 0 <= idx < len(scored):
                    scored[idx].match_rationale.explanation = exp
        except (BudgetExceededError, APIError, ValidationError, ValueError, RuntimeError, OSError) as exc:
            logger.warning("Batched rationale polish skipped (%s); keeping template rationales", exc)

    return scored
