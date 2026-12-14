"""Centralised configuration for Internship Finder.

All model IDs, pricing, daily/run limits, TinyFish endpoints/timeouts, ATS patterns,
skill aliases, ranking weights, and known job-platform domains live here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH)
else:
    load_dotenv()

RunMode = Literal["dev", "demo"]


def _resolve_run_mode() -> RunMode:
    raw = os.getenv("RUN_MODE", "dev").strip().lower()
    return "demo" if raw == "demo" else "dev"


def _resolve_max_agent_steps(mode: RunMode) -> int:
    raw = os.getenv("MAX_AGENT_STEPS_PER_RUN", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return 15 if mode == "demo" else 0


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    tinyfish_api_key: str = field(default_factory=lambda: os.getenv("TINYFISH_API_KEY", "").strip())
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    run_mode: RunMode = field(default_factory=_resolve_run_mode)

    # Centralised Gemini model IDs (cheapest Flash-Lite tier)
    gemini_flash_model: str = field(
        default_factory=lambda: (
            os.getenv("GEMINI_FLASH_MODEL", "").strip()
            if os.getenv("GEMINI_FLASH_MODEL", "").strip()
            not in ("", "gemini-2.5-flash")
            else "gemini-3.5-flash-lite"
        )
    )
    gemini_flash_fallback_model: str = "gemini-3.5-flash"
    gemini_pro_model: str = field(
        default_factory=lambda: (
            os.getenv("GEMINI_PRO_MODEL", "").strip()
            if os.getenv("GEMINI_PRO_MODEL", "").strip()
            not in ("", "gemini-2.5-pro")
            else "gemini-4-hydrogen"
        )
    )

    # TinyFish REST endpoints & timeouts
    tinyfish_search_url: str = "https://api.search.tinyfish.ai"
    tinyfish_fetch_url: str = "https://api.fetch.tinyfish.ai"
    tinyfish_agent_base_url: str = "https://agent.tinyfish.ai/v1/automation"
    search_timeout_s: float = 10.0
    fetch_timeout_s: float = 150.0
    agent_timeout_s: float = 120.0
    fetch_batch_size: int = 10

    # Discovery, fetch, and verification caps
    max_queries: int = 12
    max_fetch_per_run: int = 40
    max_listing_pages: int = 6
    max_verify_top: int = 15
    verify_reuse_ttl_seconds: int = 600

    # Cost ledger limits & unit prices (USD)
    daily_fetch_soft_limit: int = 800
    daily_fetch_hard_limit: int = 900
    max_agent_steps_per_run: int = field(
        default_factory=lambda: _resolve_max_agent_steps(_resolve_run_mode())
    )
    max_usd_per_run: float = 0.50
    tinyfish_search_usd: float = 0.0
    tinyfish_fetch_usd: float = 0.0
    tinyagent_usd_per_step: float = 0.016
    gemini_prices_per_1m: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "gemini-3.5-flash-lite": (0.10, 0.40),
            "gemini-3.5-flash": (0.30, 2.50),
            "gemini-3.8-flash": (0.30, 2.50),
            "gemini-4-hydrogen": (1.25, 10.00),
        }
    )

    # Concurrency & paths
    search_concurrency: int = 5
    llm_concurrency: int = 3
    extraction_max_chars: int = 6_000
    cache_dir: Path = field(default_factory=lambda: PROJECT_ROOT / ".cache" / "extraction")
    ledger_path: Path = field(default_factory=lambda: PROJECT_ROOT / "usage" / "ledger.json")

    # Configurable known job-platform / aggregator domains (infrastructure, not employers)
    job_platform_domains: tuple[str, ...] = (
        "linkedin.com",
        "indeed.com",
        "glassdoor.com",
        "glassdoor.co.in",
        "glassdoor.co.uk",
        "glassdoor.sg",
        "glassdoor.ca",
        "glassdoor.de",
        "hiring.cafe",
        "hiringcafe.com",
        "builtin.com",
        "builtinaustin.com",
        "builtinnyc.com",
        "builtinsf.com",
        "builtinchicago.org",
        "builtinchicago.com",
        "internshala.com",
        "naukri.com",
        "wellfound.com",
        "angel.co",
        "ziprecruiter.com",
        "monster.com",
        "simplyhired.com",
        "dice.com",
        "handshake.com",
        "joinhandshake.com",
        "wayup.com",
        "ycombinator.com",
        "workatastartup.com",
        "levels.fyi",
        "unstop.com",
        "foundit.in",
        "hirist.tech",
        "simplify.jobs",
        "prosple.com",
        "gradcracker.com",
        "otta.com",
        "welcome.tothejungle.com",
        "welcometothejungle.com",
        "remotive.com",
        "weworkremotely.com",
        "swejoblists.com",
        "remotenex.us",
        "vaia.com",
        "rvc.global",
        "jobleads.com",
        "jobright.ai",
        "aimlroles.com",
        "apprentistart.org.uk",
        "applychill.com",
        "scaleengineer.com",
        "newgrad.ai",
        "newgrad-jobs.com",
        "typescriptjobs.net",
        "buildlist.xyz",
        "olibr.com",
        "thehub.io",
        "jobs.accel.com",
        "accel.com",
        "jobs.a16z.com",
        "a16z.com",
        "remoterocketship.com",
        "linuxcareers.com",
        "swe.org",
        "careers.swe.org",
        "eworker.co",
        "ixdf.org",
    )

    # Known employer ATS domains & URL path patterns (infrastructure, not employers)
    employer_ats_domains: tuple[str, ...] = (
        "greenhouse.io",
        "boards.greenhouse.io",
        "job-boards.greenhouse.io",
        "boards-api.greenhouse.io",
        "lever.co",
        "jobs.lever.co",
        "api.lever.co",
        "myworkdayjobs.com",
        "workday.com",
        "smartrecruiters.com",
        "jobs.smartrecruiters.com",
        "ashbyhq.com",
        "jobs.ashbyhq.com",
        "api.ashbyhq.com",
        "rippling.com",
        "ats.rippling.com",
        "rippling-ats.com",
        "applytojob.com",
        "careers-page.com",
        "careerpuck.com",
        "jobs.careerpuck.com",
        "icims.com",
        "taleo.net",
        "successfactors.com",
        "bamboohr.com",
        "workable.com",
        "apply.workable.com",
        "recruitee.com",
        "breezy.hr",
        "dover.com",
        "pinpointhq.com",
    )

    ats_url_markers: tuple[str, ...] = (
        "greenhouse.io",
        "lever.co",
        "myworkdayjobs.com",
        "smartrecruiters.com",
        "ashbyhq.com",
        "rippling.com",
        "applytojob.com",
        "careers-page.com",
        "careerpuck.com",
        "icims.com",
        "gh_jid=",
    )

    # Skill alias map for normalisation & ranking
    skill_aliases: dict[str, str] = field(
        default_factory=lambda: {
            "ml": "machine learning",
            "ai": "artificial intelligence",
            "dl": "deep learning",
            "nlp": "natural language processing",
            "cv": "computer vision",
            "sklearn": "scikit-learn",
            "scikit learn": "scikit-learn",
            "tf": "tensorflow",
            "js": "javascript",
            "ts": "typescript",
            "reactjs": "react",
            "react.js": "react",
            "nextjs": "next.js",
            "nodejs": "node.js",
            "tailwind": "tailwind css",
            "tailwindcss": "tailwind css",
            "postgres": "postgresql",
            "py": "python",
            "cpp": "c++",
            "k8s": "kubernetes",
            "llm": "large language models",
            "llms": "large language models",
            "genai": "generative ai",
        }
    )

    # Deterministic ranking weights (sum ~ 100 before soft modifiers)
    ranking_weights: dict[str, float] = field(
        default_factory=lambda: {
            "skill_overlap": 42.0,
            "role_title": 22.0,
            "eligibility": 12.0,
            "location_mode": 12.0,
            "duration_stipend": 6.0,
            "source_authority": 6.0,
            "target_boost": 15.0,
            "work_auth_penalty": 10.0,
        }
    )


def get_settings() -> Settings:
    """Return a fresh Settings snapshot from the current environment."""
    return Settings()
