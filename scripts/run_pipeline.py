"""CLI runner for the full 3-mode Internship Finder pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.cost_ledger import CostLedger
from app.models import SearchMode, SearchRequest
from app.pipeline import run_pipeline


def _truncate(val: str, width: int) -> str:
    clean = " ".join((val or "").split())
    return clean if len(clean) <= width else clean[: width - 3] + "..."


def _load_companies(path: Path | None) -> list[str]:
    if path is None:
        return []
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        return [str(x).strip() for x in data if str(x).strip()]
    return [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]


async def _run(
    profile_path: Path,
    mode: SearchMode | None,
    companies_path: Path | None,
    fresh: bool,
) -> int:
    cfg = get_settings()
    ledger = CostLedger(cfg)
    raw = json.loads(profile_path.read_text(encoding="utf-8"))
    if mode is not None:
        raw["search_mode"] = mode
    if companies_path is not None:
        raw["target_companies"] = _load_companies(companies_path)

    request = SearchRequest.model_validate(raw)
    print(
        f"Running pipeline: mode={request.search_mode}, profile={profile_path.name}, "
        f"targets={request.target_companies}, fresh={fresh}, RUN_MODE={cfg.run_mode}",
        flush=True,
    )

    result = await run_pipeline(request, use_cache=not fresh, ledger=ledger, settings=cfg)

    headers = ["Score", "Company", "Role", "Loc/Mode", "Deadline", "Status", "Source", "Method"]
    rows = [
        [
            f"{p.match_score:.1f}",
            _truncate(p.company, 18),
            _truncate(p.role_title, 30),
            _truncate(f"{p.location} ({p.work_mode})", 22),
            _truncate(p.deadline, 12),
            p.status,
            p.source_type,
            p.extraction_method,
        ]
        for p in result.postings
    ]
    if rows:
        widths = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headers)]
        fmt = " | ".join(f"{{:<{w}}}" for w in widths)
        print("\n" + fmt.format(*headers))
        print("-+-".join("-" * w for w in widths))
        for r in rows:
            print(fmt.format(*r))
    elif result.explanation:
        print(f"\nNo results: {result.explanation}")

    print(f"\nCoverage by source: {result.coverage.counts_by_source_type}")
    print(f"Duplicates merged : {result.coverage.duplicates_merged}")
    print(f"Filtered out      : {result.coverage.filtered_out}")
    print(f"Provenance %      : {result.coverage.provenance_pct}")
    print(f"Failed sources ({len(result.failed_sources)}):")
    for fail in result.failed_sources:
        print(f"  - [{fail.reason}] ({fail.source_type}) {fail.url}: {fail.detail[:120]}")
    print(f"\n{ledger.format_summary()}")
    return 0


def main() -> int:
    default_profile = PROJECT_ROOT / "scripts" / "profiles" / "ml_python.json"
    parser = argparse.ArgumentParser(description="Run full Internship Finder pipeline.")
    parser.add_argument("--mode", choices=["discover", "target", "hybrid"], default=None)
    parser.add_argument("--profile", type=Path, default=default_profile)
    parser.add_argument("--companies", type=Path, default=None, help="File with target company names/URLs")
    parser.add_argument("--fresh", action="store_true", help="Bypass extraction disk cache")
    parser.add_argument("--run-mode", choices=["dev", "demo"], default=None)
    args = parser.parse_args()
    if args.run_mode:
        os.environ["RUN_MODE"] = args.run_mode
    return asyncio.run(_run(args.profile, args.mode, args.companies, args.fresh))


if __name__ == "__main__":
    raise SystemExit(main())
