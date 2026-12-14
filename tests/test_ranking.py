"""Unit tests for app/ranking.py deterministic scoring, aliases, and cross-profile differentiation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from app.config import Settings
from app.models import ExtractedPosting, SearchRequest
from app.ranking import normalise_skill, rank_postings

PROFILES_DIR = Path(__file__).resolve().parent.parent / "scripts" / "profiles"


def _sample_postings() -> list[ExtractedPosting]:
    specs = [
        ("Alpha ML Labs", "Machine Learning Intern", ["Python", "PyTorch", "Scikit-Learn", "SQL"], "US", "hybrid", False),
        ("Beta AI Systems", "AI Engineering Intern", ["Python", "FastAPI", "Machine Learning"], "Remote", "remote", False),
        ("Gamma Data Corp", "Data Science Intern", ["Python", "SQL", "Machine Learning"], "US", "on-site", True),
        ("Delta Frontend", "Frontend Engineering Intern", ["React", "TypeScript", "Next.js", "Tailwind CSS"], "Remote", "remote", False),
        ("Epsilon Web", "UI Software Engineer Intern", ["React", "JavaScript", "HTML", "CSS", "GraphQL"], "US", "hybrid", False),
        ("Zeta UI Studio", "Web Developer Intern", ["TypeScript", "React", "CSS"], "Remote", "remote", False),
        ("Eta Vision", "Computer Vision Intern", ["Python", "PyTorch", "C++"], "US", "on-site", False),
        ("Theta Cloud", "Full Stack Intern", ["Python", "React", "TypeScript", "FastAPI"], "US", "hybrid", False),
    ]
    return [
        ExtractedPosting(
            search_mode="discover",
            company=comp,
            role_title=role,
            source_type="official_career_site",
            source_domain=f"careers.{comp.lower().replace(' ', '')}.example.com",
            source_url=f"https://careers.example.com/jobs/{i}",
            preferred_source=f"https://careers.example.com/jobs/{i}",
            all_source_urls=[f"https://careers.example.com/jobs/{i}"],
            location=loc,
            work_mode=wm,  # type: ignore[arg-type]
            skills_required=skills,
            work_authorization_required=auth,
            extraction_method="deterministic",
        )
        for i, (comp, role, skills, loc, wm, auth) in enumerate(specs, start=1)
    ]


def test_skill_alias_normalisation() -> None:
    cfg = Settings()
    assert normalise_skill("ML", cfg.skill_aliases) == "machine learning"
    assert normalise_skill("sklearn", cfg.skill_aliases) == "scikit-learn"
    assert normalise_skill("ReactJS", cfg.skill_aliases) == "react"
    assert normalise_skill("TS", cfg.skill_aliases) == "typescript"


@pytest.mark.asyncio
async def test_two_sample_profiles_produce_different_top_5() -> None:
    ml_raw = json.loads((PROFILES_DIR / "ml_python.json").read_text(encoding="utf-8"))
    fe_raw = json.loads((PROFILES_DIR / "frontend_react.json").read_text(encoding="utf-8"))
    ml_req = SearchRequest.model_validate(ml_raw)
    fe_req = SearchRequest.model_validate(fe_raw)

    cfg = Settings(gemini_api_key="")
    postings = _sample_postings()

    ml_ranked = await rank_postings(postings, ml_req, settings=cfg)
    fe_ranked = await rank_postings(postings, fe_req, settings=cfg)

    ml_top5 = [p.role_title for p in ml_ranked[:5]]
    fe_top5 = [p.role_title for p in fe_ranked[:5]]

    assert ml_top5 != fe_top5
    assert "Machine Learning Intern" in ml_top5[:2]
    assert "Frontend Engineering Intern" in fe_top5[:2]
    assert len(ml_ranked[0].match_rationale.matched_skills) > 0
    assert ml_ranked[0].match_rationale.explanation


@pytest.mark.asyncio
async def test_work_auth_applies_soft_penalty_for_india_student() -> None:
    in_raw = json.loads((PROFILES_DIR / "india_student.json").read_text(encoding="utf-8"))
    in_req = SearchRequest.model_validate(in_raw)
    cfg = Settings(gemini_api_key="")

    p_open = ExtractedPosting(
        search_mode="discover",
        company="OpenCo",
        role_title="Machine Learning Intern",
        source_type="official_career_site",
        source_url="https://careers.openco.example.com/1",
        preferred_source="https://careers.openco.example.com/1",
        skills_required=["Python", "PyTorch"],
        work_authorization_required=False,
        extraction_method="deterministic",
    )
    p_auth = p_open.model_copy(
        update={
            "company": "AuthCo",
            "source_url": "https://careers.authco.example.com/2",
            "preferred_source": "https://careers.authco.example.com/2",
            "work_authorization_required": True,
        }
    )

    ranked = await rank_postings([p_auth, p_open], in_req, settings=cfg)
    assert ranked[0].company == "OpenCo"
    assert ranked[0].match_score > ranked[1].match_score
    assert "authorisation" in ranked[1].match_rationale.explanation.lower()
