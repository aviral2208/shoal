"""Stage 1: Validate and normalise student profile + optional resume into SearchRequest."""

from __future__ import annotations

import logging
import re

from google.genai.errors import APIError
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings, get_settings
from app.cost_ledger import BudgetExceededError, CostLedger
from app.llm import GeminiClient
from app.models import NOT_STATED, RawProfileInput, SearchRequest

logger = logging.getLogger(__name__)

_FALLBACK_SKILL_RE = re.compile(
    r"\b(Python|PyTorch|TensorFlow|Scikit-Learn|SQL|Java|C\+\+|Go|Rust|TypeScript|"
    r"JavaScript|React|Next\.js|Node\.js|Tailwind\s*CSS|GraphQL|Docker|Kubernetes|"
    r"AWS|GCP|Azure|FastAPI|Django|Flask|Pandas|NumPy|HTML|CSS|Machine\s+Learning|Deep\s+Learning)\b",
    re.IGNORECASE,
)


class _ProfileExtraction(BaseModel):
    skills: list[str] = Field(default_factory=list)
    preferred_roles: list[str] = Field(default_factory=list)
    degree: str = NOT_STATED
    graduation_year: int | None = None
    resume_skills: list[str] = Field(default_factory=list)
    resume_experience_summary: str = NOT_STATED


def _deterministic_extract_skills(text: str) -> list[str]:
    seen: set[str] = set()
    found: list[str] = []
    for m in _FALLBACK_SKILL_RE.finditer(text or ""):
        val = " ".join(m.group(1).split())
        key = val.casefold()
        if key not in seen:
            seen.add(key)
            found.append(val)
    return found


def _deterministic_grad_year(text: str) -> int | None:
    m = re.search(r"\b(202[5-9]|203[0-5])\b", text or "")
    return int(m.group(1)) if m else None


async def normalise_profile(
    raw: RawProfileInput | SearchRequest,
    *,
    llm: GeminiClient | None = None,
    ledger: CostLedger | None = None,
    settings: Settings | None = None,
) -> SearchRequest:
    """Normalise RawProfileInput (free text + resume + form fields) into SearchRequest."""
    if isinstance(raw, SearchRequest):
        return raw

    cfg = settings or get_settings()
    skills = list(raw.skills)
    roles = list(raw.preferred_roles)
    degree = (raw.degree or "").strip() or NOT_STATED
    grad_year = raw.graduation_year
    resume_skills: list[str] = []
    resume_summary = NOT_STATED

    has_free_text = bool(raw.profile_text.strip() or raw.resume_text.strip())
    gemini = llm or (GeminiClient(cfg, ledger=ledger) if (has_free_text and cfg.gemini_api_key) else None)

    if has_free_text and gemini is not None:
        prompt = f"""Normalise this student profile and optional resume into job-relevant fields.
Extract ONLY job-relevant skills, roles, degree, graduation year, and a 1-2 sentence experience summary.
Ignore personal contact details, hobbies, or unrelated coursework.

Search mode: {raw.search_mode}
Existing form skills: {raw.skills}
Existing form roles: {raw.preferred_roles}
Profile text:
{raw.profile_text[:2500]}

Resume text:
{raw.resume_text[:4000]}
"""
        try:
            parsed = await gemini.generate_structured(
                prompt=prompt,
                response_schema=_ProfileExtraction,
                model=cfg.gemini_flash_model,
                system_instruction="Extract structured, job-relevant internship profile fields cleanly.",
            )
            skills.extend(parsed.skills)
            roles.extend(parsed.preferred_roles)
            if degree == NOT_STATED and parsed.degree and parsed.degree != NOT_STATED:
                degree = parsed.degree
            if grad_year is None and parsed.graduation_year is not None:
                grad_year = parsed.graduation_year
            resume_skills.extend(parsed.resume_skills)
            if parsed.resume_experience_summary and parsed.resume_experience_summary != NOT_STATED:
                resume_summary = parsed.resume_experience_summary
        except (BudgetExceededError, APIError, ValidationError, ValueError, RuntimeError, OSError) as exc:
            logger.warning("Gemini profile normalisation skipped (%s); using deterministic fallback", exc)

    if has_free_text:
        if not skills and raw.profile_text.strip():
            skills.extend(_deterministic_extract_skills(raw.profile_text))
        if not resume_skills and raw.resume_text.strip():
            resume_skills.extend(_deterministic_extract_skills(raw.resume_text))
        if grad_year is None:
            grad_year = _deterministic_grad_year(f"{raw.profile_text} {raw.resume_text}")
        if not roles and (skills or resume_skills):
            roles.append("Software Engineering Intern")

    return SearchRequest(
        search_mode=raw.search_mode,
        skills=skills,
        preferred_roles=roles,
        degree=degree,
        graduation_year=grad_year,
        target_companies=raw.target_companies,
        preferences=raw.preferences,
        resume_skills=resume_skills,
        resume_experience_summary=resume_summary,
    )
