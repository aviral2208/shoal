"""CLI runner for rule-based discovery, deterministic-first extraction, and cost ledger."""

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
from app.discovery import discover_urls
from app.extraction import extract_postings
from app.models import ExtractedPosting, SearchRequest


def _truncate(val: str, width: int) -> str:
    clean = " ".join((val or "").split())
    if len(clean) <= width:
        return clean
    return clean[: width - 3] + "..."


def _format_provenance(posting: ExtractedPosting) -> str:
    det = sum(
        1
        for src in posting.field_provenance.values()
        if src in ("ats_api", "ats_slug", "jsonld", "h1", "page_title", "regex")
    )
    llm = sum(1 for src in posting.field_provenance.values() if src == "llm")
    snip = sum(1 for src in posting.field_provenance.values() if src == "snippet")
    return f"D:{det} L:{llm} S:{snip}"


def _print_table(rows: list[list[str]], headers: list[str]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    sep = "-+-".join("-" * w for w in widths)
    print(fmt.format(*headers))
    print(sep)
    for row in rows:
        print(fmt.format(*row))


async def _run(profile_path: Path, limit: int | None) -> int:
    cfg = get_settings()
    ledger = CostLedger(cfg)

    raw = json.loads(profile_path.read_text(encoding="utf-8"))
    request = SearchRequest.model_validate(raw)

    print(f"Loaded profile: {profile_path.name} (mode={request.search_mode}, RUN_MODE={cfg.run_mode})", flush=True)
    print(f"Roles: {request.preferred_roles}", flush=True)
    print(f"Skills: {request.skills}\n", flush=True)

    discovery = await discover_urls(request, ledger=ledger, settings=cfg)
    candidates = discovery.fetch_candidates[:limit] if limit is not None else discovery.fetch_candidates

    print(
        f"Discovery summary: {len(discovery.urls)} search URLs | "
        f"fetch_candidates={len(candidates)} (max={cfg.max_fetch_per_run}) | "
        f"snippet_only={len(discovery.snippet_only_postings)} | "
        f"search_failures={len(discovery.failed_sources)}",
        flush=True,
    )
    print(f"Fetching & extracting {len(candidates)} candidates...\n", flush=True)

    extraction = await extract_postings(
        candidates,
        search_mode=request.search_mode,
        ledger=ledger,
        settings=cfg,
    )
    all_postings = extraction.postings + discovery.snippet_only_postings
    all_failures = discovery.failed_sources + extraction.failed_sources

    headers = [
        "Company",
        "Title",
        "Domain",
        "Source Type",
        "Method",
        "Status",
        "Deadline",
        "Stipend",
        "Prov",
        "Evid",
    ]
    rows = [
        [
            _truncate(p.company, 18),
            _truncate(p.role_title, 30),
            _truncate(p.source_domain, 22),
            p.source_type,
            _truncate(p.extraction_method, 22),
            p.status,
            _truncate(p.deadline, 14),
            _truncate(p.stipend, 20),
            _format_provenance(p),
            "Y" if p.evidence_found else "N",
        ]
        for p in all_postings
    ]

    if rows:
        _print_table(rows, headers)
    else:
        print("No postings extracted.")

    closed_rows = [p for p in all_postings if p.status == "closed"]
    unverified_rows = [p for p in all_postings if p.extraction_method == "snippet_only"]
    print(
        f"\nRow breakdown: total={len(all_postings)}, closed={len(closed_rows)}, "
        f"snippet_only_unverified={len(unverified_rows)}, filtered_out={extraction.filtered_out}"
    )
    if extraction.provenance_pct:
        print(f"Field provenance %: {extraction.provenance_pct}")

    print(f"\nFailedSource entries ({len(all_failures)}):")
    if not all_failures:
        print("  (none)")
    else:
        for fail in all_failures:
            print(f"  - [{fail.reason}] ({fail.source_type}) {fail.url}: {fail.detail[:140]}")

    print(f"\n{ledger.format_summary()}")
    return 0


def main() -> int:
    default_profile = PROJECT_ROOT / "scripts" / "profiles" / "ml_python.json"
    parser = argparse.ArgumentParser(description="Run Phase 3 discovery + extraction on a profile JSON.")
    parser.add_argument("--profile", type=Path, default=default_profile, help="Path to sample profile JSON")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on fetch candidates")
    parser.add_argument("--mode", choices=["dev", "demo"], default=None, help="Override RUN_MODE")
    args = parser.parse_args()
    if args.mode:
        os.environ["RUN_MODE"] = args.mode
    return asyncio.run(_run(args.profile, args.limit))


if __name__ == "__main__":
    raise SystemExit(main())
