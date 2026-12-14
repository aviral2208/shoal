"""Unit tests for app/cost_ledger.py limits, persistence, and summaries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from app.config import Settings
from app.cost_ledger import BudgetExceededError, CostLedger


def test_ledger_daily_fetch_soft_and_hard_limits(tmp_path: Path) -> None:
    ledger_file = tmp_path / "usage" / "ledger.json"
    cfg = Settings(
        daily_fetch_soft_limit=800,
        daily_fetch_hard_limit=900,
        ledger_path=ledger_file,
    )
    ledger = CostLedger(cfg)

    assert ledger.check_fetch_budget(790) == 790
    ledger.record_fetch(790)
    assert len(ledger.warnings) == 0

    # Crossing 800 triggers soft warning
    allowed = ledger.check_fetch_budget(20)
    assert allowed == 20
    ledger.record_fetch(20)
    assert len(ledger.warnings) == 1

    # Reaching 900 clips remaining budget, then refuses further fetches
    allowed_rem = ledger.check_fetch_budget(150)
    assert allowed_rem == 90
    ledger.record_fetch(90)

    with pytest.raises(BudgetExceededError):
        ledger.check_fetch_budget(1)

    saved = json.loads(ledger_file.read_text(encoding="utf-8"))
    assert len(saved["days"]) == 1


def test_ledger_agent_step_caps_and_usd_guard(tmp_path: Path) -> None:
    dev_cfg = Settings(
        run_mode="dev",
        max_agent_steps_per_run=0,
        max_usd_per_run=0.50,
        ledger_path=tmp_path / "dev_ledger.json",
    )
    dev_ledger = CostLedger(dev_cfg)
    assert dev_ledger.remaining_agent_steps() == 0

    demo_cfg = Settings(
        run_mode="demo",
        max_agent_steps_per_run=15,
        max_usd_per_run=0.50,
        tinyagent_usd_per_step=0.016,
        ledger_path=tmp_path / "demo_ledger.json",
    )
    demo_ledger = CostLedger(demo_cfg)
    assert demo_ledger.remaining_agent_steps() == 15
    demo_ledger.record_agent_steps(10)
    assert demo_ledger.remaining_agent_steps() == 5

    # Exceeding USD run guard stops Gemini and TinyAgent
    demo_ledger.record_gemini_call("gemini-3.5-flash-lite", 1_000_000, 1_000_000)
    assert demo_ledger.remaining_agent_steps() == 0
    with pytest.raises(BudgetExceededError):
        demo_ledger.check_gemini_budget()

    summary = demo_ledger.to_summary()
    assert "Work done by TinyFish:" in summary.summary_banner
    assert "10 agent steps" in summary.summary_banner
