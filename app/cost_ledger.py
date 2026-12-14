"""Per-run and per-day cost and usage ledger with hard budget guards."""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.models import CostSummary

logger = logging.getLogger(__name__)


class BudgetExceededError(RuntimeError):
    """Raised when a daily or per-run usage/USD guard prevents another API call."""


def _empty_day_bucket() -> dict[str, Any]:
    return {
        "tinyfish_searches": 0,
        "tinyfish_pages_fetched": 0,
        "tinyagent_steps": 0,
        "gemini_calls": 0,
        "gemini_input_tokens": 0,
        "gemini_output_tokens": 0,
        "estimated_usd": 0.0,
    }


class CostLedger:
    """Tracks TinyFish & Gemini usage per run and per UTC day, persisted to JSON."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._soft_warned = False
        self.warnings: list[str] = []

        # Per-run counters
        self.run_searches = 0
        self.run_pages_fetched = 0
        self.run_agent_steps = 0
        self.run_gemini_calls = 0
        self.run_gemini_input_tokens = 0
        self.run_gemini_output_tokens = 0
        self.run_estimated_usd = 0.0

    @staticmethod
    def _today_key() -> str:
        return datetime.now(UTC).date().isoformat()

    def _load_store(self) -> dict[str, Any]:
        path: Path = self.settings.ledger_path
        if not path.exists():
            return {"days": {}}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("days"), dict):
                return data
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read ledger %s (%s); starting fresh", path, exc)
        return {"days": {}}

    def _save_store(self, store: dict[str, Any]) -> None:
        path: Path = self.settings.ledger_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(store, indent=2), encoding="utf-8")
        tmp_path.replace(path)

    def _get_today_bucket(self, store: dict[str, Any]) -> dict[str, Any]:
        today = self._today_key()
        days = store.setdefault("days", {})
        bucket = days.get(today)
        if not isinstance(bucket, dict):
            bucket = _empty_day_bucket()
            days[today] = bucket
        for key, default_val in _empty_day_bucket().items():
            bucket.setdefault(key, default_val)
        return bucket

    def daily_snapshot(self) -> dict[str, Any]:
        """Return a copy of today's persisted usage bucket."""
        with self._lock:
            store = self._load_store()
            return dict(self._get_today_bucket(store))

    def check_fetch_budget(self, requested_pages: int) -> int:
        """Check daily TinyFetch guards. Returns allowed page count or raises BudgetExceededError."""
        if requested_pages <= 0:
            return 0
        with self._lock:
            store = self._load_store()
            bucket = self._get_today_bucket(store)
            used = int(bucket["tinyfish_pages_fetched"])
            hard = self.settings.daily_fetch_hard_limit
            soft = self.settings.daily_fetch_soft_limit

            if used >= hard:
                raise BudgetExceededError(
                    f"Daily TinyFetch hard limit ({hard} pages/day) reached (used={used}). "
                    "Refusing further fetches."
                )

            allowed = min(requested_pages, hard - used)
            projected = used + allowed
            if projected >= soft and not self._soft_warned:
                msg = (
                    f"Daily TinyFetch soft limit warning: {projected}/{hard} pages fetched today "
                    f"(soft limit={soft})."
                )
                logger.warning(msg)
                self.warnings.append(msg)
                self._soft_warned = True
            return allowed

    def record_search(self, count: int = 1) -> None:
        if count <= 0:
            return
        cost = count * self.settings.tinyfish_search_usd
        with self._lock:
            self.run_searches += count
            self.run_estimated_usd += cost
            store = self._load_store()
            bucket = self._get_today_bucket(store)
            bucket["tinyfish_searches"] += count
            bucket["estimated_usd"] = round(float(bucket["estimated_usd"]) + cost, 6)
            self._save_store(store)

    def record_fetch(self, pages_count: int) -> None:
        if pages_count <= 0:
            return
        cost = pages_count * self.settings.tinyfish_fetch_usd
        with self._lock:
            self.run_pages_fetched += pages_count
            self.run_estimated_usd += cost
            store = self._load_store()
            bucket = self._get_today_bucket(store)
            bucket["tinyfish_pages_fetched"] += pages_count
            bucket["estimated_usd"] = round(float(bucket["estimated_usd"]) + cost, 6)
            self._save_store(store)

    def remaining_agent_steps(self) -> int:
        """Return how many TinyAgent steps remain under step and USD run guards."""
        with self._lock:
            step_cap = max(0, self.settings.max_agent_steps_per_run)
            steps_left = max(0, step_cap - self.run_agent_steps)
            if steps_left == 0:
                return 0
            usd_left = self.settings.max_usd_per_run - self.run_estimated_usd
            if usd_left <= 0:
                return 0
            if self.settings.tinyagent_usd_per_step > 0:
                usd_steps = int(usd_left // self.settings.tinyagent_usd_per_step)
                return max(0, min(steps_left, usd_steps))
            return steps_left

    def record_agent_steps(self, steps: int) -> None:
        if steps <= 0:
            return
        cost = steps * self.settings.tinyagent_usd_per_step
        with self._lock:
            self.run_agent_steps += steps
            self.run_estimated_usd += cost
            store = self._load_store()
            bucket = self._get_today_bucket(store)
            bucket["tinyagent_steps"] += steps
            bucket["estimated_usd"] = round(float(bucket["estimated_usd"]) + cost, 6)
            self._save_store(store)

    def check_gemini_budget(self) -> None:
        """Raise BudgetExceededError if per-run USD guard has been reached."""
        with self._lock:
            if self.run_estimated_usd >= self.settings.max_usd_per_run:
                raise BudgetExceededError(
                    f"Per-run USD budget (${self.settings.max_usd_per_run:.2f}) reached "
                    f"(spent=${self.run_estimated_usd:.4f})."
                )

    def _gemini_cost_usd(self, model: str, input_tokens: int, output_tokens: int) -> float:
        in_price, out_price = self.settings.gemini_prices_per_1m.get(model, (0.30, 2.50))
        return (input_tokens / 1_000_000.0) * in_price + (output_tokens / 1_000_000.0) * out_price

    def record_gemini_call(self, model: str, input_tokens: int, output_tokens: int) -> None:
        in_tok = max(0, input_tokens)
        out_tok = max(0, output_tokens)
        cost = self._gemini_cost_usd(model, in_tok, out_tok)
        with self._lock:
            self.run_gemini_calls += 1
            self.run_gemini_input_tokens += in_tok
            self.run_gemini_output_tokens += out_tok
            self.run_estimated_usd += cost
            store = self._load_store()
            bucket = self._get_today_bucket(store)
            bucket["gemini_calls"] += 1
            bucket["gemini_input_tokens"] += in_tok
            bucket["gemini_output_tokens"] += out_tok
            bucket["estimated_usd"] = round(float(bucket["estimated_usd"]) + cost, 6)
            self._save_store(store)

    def to_summary(self) -> CostSummary:
        """Build a CostSummary with per-run and daily figures plus UI banner."""
        with self._lock:
            store = self._load_store()
            bucket = self._get_today_bucket(store)
            banner = (
                f"Work done by TinyFish: {self.run_searches} searches, "
                f"{self.run_pages_fetched} pages, {self.run_agent_steps} agent steps | "
                f"Gemini: {self.run_gemini_calls} calls"
            )
            return CostSummary(
                run_mode=self.settings.run_mode,
                tinyfish_searches=self.run_searches,
                tinyfish_pages_fetched=self.run_pages_fetched,
                tinyagent_steps=self.run_agent_steps,
                gemini_calls=self.run_gemini_calls,
                gemini_input_tokens=self.run_gemini_input_tokens,
                gemini_output_tokens=self.run_gemini_output_tokens,
                estimated_usd=round(self.run_estimated_usd, 6),
                daily_tinyfish_searches=int(bucket["tinyfish_searches"]),
                daily_tinyfish_pages_fetched=int(bucket["tinyfish_pages_fetched"]),
                daily_tinyagent_steps=int(bucket["tinyagent_steps"]),
                daily_gemini_calls=int(bucket["gemini_calls"]),
                daily_estimated_usd=round(float(bucket["estimated_usd"]), 6),
                warnings=list(self.warnings),
                summary_banner=banner,
            )

    def format_summary(self) -> str:
        """Return a multi-line human-readable ledger summary for CLI output."""
        s = self.to_summary()
        lines = [
            f"Cost Ledger Summary (RUN_MODE={s.run_mode}):",
            f"  {s.summary_banner}",
            (
                f"  Run totals   : searches={s.tinyfish_searches}, pages={s.tinyfish_pages_fetched}, "
                f"agent_steps={s.tinyagent_steps}, gemini_calls={s.gemini_calls} "
                f"(in={s.gemini_input_tokens}, out={s.gemini_output_tokens}), "
                f"est_usd=${s.estimated_usd:.5f}"
            ),
            (
                f"  Daily totals : searches={s.daily_tinyfish_searches}, "
                f"pages={s.daily_tinyfish_pages_fetched}/{self.settings.daily_fetch_hard_limit}, "
                f"agent_steps={s.daily_tinyagent_steps}, gemini_calls={s.daily_gemini_calls}, "
                f"est_usd=${s.daily_estimated_usd:.5f}"
            ),
        ]
        for warn in s.warnings:
            lines.append(f"  WARNING: {warn}")
        return "\n".join(lines)
