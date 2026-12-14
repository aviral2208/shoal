"""Unit tests for app/profile.py profile and resume normalisation."""

from __future__ import annotations

import pytest
from app.config import Settings
from app.models import RawProfileInput
from app.profile import normalise_profile


@pytest.mark.asyncio
async def test_profile_deterministic_fallback_and_validation() -> None:
    cfg = Settings(gemini_api_key="")
    raw = RawProfileInput(
        search_mode="hybrid",
        profile_text="B.Tech 2027 student skilled in Python, PyTorch, and FastAPI.",
        resume_text="Built ML pipelines using Scikit-Learn and SQL.",
        target_companies=["ExampleCorp"],
    )
    req = await normalise_profile(raw, settings=cfg)
    assert req.search_mode == "hybrid"
    assert req.graduation_year == 2027
    assert "Python" in req.skills
    assert "SQL" in req.resume_skills
    assert req.target_companies == ["ExampleCorp"]
    assert len(req.preferred_roles) >= 1


@pytest.mark.asyncio
async def test_target_mode_requires_target_companies() -> None:
    cfg = Settings(gemini_api_key="")
    raw = RawProfileInput(search_mode="target", skills=["Python"])
    with pytest.raises(ValueError, match="target_companies"):
        await normalise_profile(raw, settings=cfg)
