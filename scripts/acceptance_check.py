"""Live end-to-end acceptance gate (Phase 7.1). Zero mocks; exits non-zero on failure."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.cost_ledger import CostLedger
from app.extraction import detect_ats_api_url
from app.models import NOT_STATED, Posting, SearchRequest
from app.pipeline import run_pipeline
from app.tinyfish_client import TinyFishClient
from app.utils import domain_of, html_to_clean_text, is_closed_fetch_error
from app.verify import _evaluate_page_liveness


def _load_profile(path: Path) -> SearchRequest:
    data = json.loads(path.read_text(encoding="utf-8"))
    return SearchRequest.model_validate(data)


def _assert_result_invariants(postings: list[Posting], mode_label: str) -> None:
    for p in postings:
        assert p.source_type in ("official_career_site", "employer_ats", "job_platform", "other"), (
            f"[{mode_label}] invalid source_type on {p.source_url}"
        )
        assert p.source_domain or domain_of(p.source_url), (
            f"[{mode_label}] missing domain on {p.source_url}"
        )
        assert p.retrieved_at is not None, f"[{mode_label}] missing retrieved_at on {p.source_url}"
        assert (p.apply_url and p.apply_url != NOT_STATED) or p.status == "unverified", (
            f"[{mode_label}] missing apply_url on non-unverified {p.source_url}"
        )

        # (e) Evidence assertion: no stipend/deadline/eligibility without evidence/provenance
        if p.stipend != NOT_STATED:
            has_prov = p.field_provenance.get("stipend") in ("ats_api", "jsonld", "regex", "llm")
            assert p.stipend_evidence or has_prov, (
                f"[{mode_label}] stipend '{p.stipend}' lacks evidence on {p.source_url}"
            )
        if p.deadline != NOT_STATED:
            has_prov = p.field_provenance.get("deadline") in ("ats_api", "jsonld", "regex", "llm")
            assert p.deadline_evidence or has_prov, (
                f"[{mode_label}] deadline '{p.deadline}' lacks evidence on {p.source_url}"
            )
        if p.eligibility != NOT_STATED:
            has_prov = p.field_provenance.get("eligibility") in ("ats_api", "jsonld", "regex", "llm")
            assert has_prov, (
                f"[{mode_label}] eligibility '{p.eligibility[:40]}' lacks provenance on {p.source_url}"
            )


async def _verify_sample_10(postings: list[Posting], ledger: CostLedger) -> None:
    cfg = get_settings()
    pool = [p for p in postings if p.extraction_method != "snippet_only" and p.status != "closed"]
    if not pool:
        pool = [p for p in postings if p.extraction_method != "snippet_only"]
    sample = random.sample(pool, min(10, len(pool))) if pool else []
    assert sample, "No non-snippet postings available to spot-verify!"

    print("\n=== (c) Live 10-Posting Spot Re-Fetch Verification ===")
    headers = ["Company", "Title", "Pref URL", "Orig Status", "Live Status", "Text Match", "Agree"]
    table_rows: list[list[str]] = []

    async with TinyFishClient(cfg, ledger=ledger) as tf:
        # Map ATS API endpoints where applicable, else fetch preferred_source HTML
        url_map: dict[str, Posting] = {}
        ats_urls: list[str] = []
        html_urls: list[str] = []
        for p in sample:
            pref = p.preferred_source or p.source_url
            spec = detect_ats_api_url(pref)
            if spec is not None:
                url_map[spec.api_url] = p
                ats_urls.append(spec.api_url)
            else:
                url_map[pref] = p
                html_urls.append(pref)

        fetched_pages = {}
        fetch_errors = {}
        if ats_urls:
            r_ats = await tf.fetch(ats_urls, output_format="markdown", links=False)
            for pg in r_ats.results:
                fetched_pages[pg.url] = (pg, True)
            for err in r_ats.errors:
                fetch_errors[err.url] = err.error
        if html_urls:
            r_html = await tf.fetch(html_urls, output_format="html", include_html_head=True, links=False)
            for pg in r_html.results:
                fetched_pages[pg.url] = (pg, False)
            for err in r_html.errors:
                fetch_errors[err.url] = err.error

    agreements = 0
    for fetch_u, p in url_map.items():
        if fetch_u in fetch_errors:
            err_msg = fetch_errors[fetch_u]
            live_status = "closed" if is_closed_fetch_error(err_msg) else "unverified"
            text_ok = "ERR"
        else:
            pg, is_ats = fetched_pages[fetch_u]
            if is_ats:
                live_status = "open"
                clean = (pg.text or "").lower()
            else:
                from datetime import UTC, datetime

                live_status, _, _, _ = _evaluate_page_liveness(pg, now=datetime.now(UTC))
                clean = html_to_clean_text(pg.text or "").lower()

            title_words = [
                w for w in re.findall(r"[a-z]{4,}", p.role_title.lower())
                if w not in ("intern", "internship", "summer", "2027")
            ]
            comp_tok = re.sub(r"[^a-z0-9]", "", p.company.lower()) if p.company != NOT_STATED else ""
            has_comp = (not comp_tok) or (comp_tok in re.sub(r"[^a-z0-9]", "", clean))
            has_title = (not title_words) or any(w in clean for w in title_words)
            text_ok = "Y" if (has_comp or has_title) else "N"

        agree = p.status == live_status or (p.status == "unverified" and live_status == "open")
        if agree:
            agreements += 1
        table_rows.append(
            [
                p.company[:16],
                p.role_title[:26],
                (p.preferred_source or p.source_url)[:36],
                p.status,
                live_status,
                text_ok,
                "Y" if agree else "N",
            ]
        )

    widths = [max([len(h)] + [len(r[i]) for r in table_rows]) for i, h in enumerate(headers)]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print("-+-".join("-" * w for w in widths))
    for row in table_rows:
        print(fmt.format(*row))

    assert agreements >= max(1, int(len(sample) * 0.7)), (
        f"Spot verification agreement too low: {agreements}/{len(sample)}"
    )


async def _main_async(companies_file: Path | None) -> int:
    cfg = get_settings()
    ledger = CostLedger(cfg)
    profiles_dir = PROJECT_ROOT / "scripts" / "profiles"
    ml_req = _load_profile(profiles_dir / "ml_python.json")
    fe_req = _load_profile(profiles_dir / "frontend_react.json")

    print("=== (a.1) Running DISCOVER mode (ML/Python, --fresh) ===", flush=True)
    res_ml = await run_pipeline(ml_req, use_cache=False, ledger=ledger, settings=cfg)
    assert res_ml.postings or res_ml.explanation, "Discover mode yielded neither postings nor explanation"
    _assert_result_invariants(res_ml.postings, "discover_ml")

    print("=== (b) Running DISCOVER mode (Frontend/React, --fresh) ===", flush=True)
    res_fe = await run_pipeline(fe_req, use_cache=False, ledger=ledger, settings=cfg)
    assert res_fe.postings or res_fe.explanation, "Frontend discover yielded neither postings nor explanation"
    _assert_result_invariants(res_fe.postings, "discover_fe")

    top5_ml = [(p.company, p.role_title) for p in res_ml.postings[:5]]
    top5_fe = [(p.company, p.role_title) for p in res_fe.postings[:5]]
    print(f"\nML Top-5      : {top5_ml}")
    print(f"Frontend Top-5: {top5_fe}")
    assert top5_ml != top5_fe, "Two distinct profiles produced identical top-5 rankings!"
    assert any(p.match_rationale.matched_skills for p in res_ml.postings[:5]), "Missing matched_skills in ML top-5"

    # Derive target companies dynamically from live discover results (or optional file)
    targets: list[str] = []
    if companies_file and companies_file.exists():
        targets = [line.strip() for line in companies_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        seen_roots: set[str] = set()
        for p in res_ml.postings:
            if p.company != NOT_STATED and p.status != "closed":
                root = p.company.split()[0].lower()
                if root not in seen_roots:
                    seen_roots.add(root)
                    targets.append(p.company)
            if len(targets) >= 2:
                break
    assert targets, "Could not derive dynamic target companies from discover results"

    print(f"\n=== (a.2) Running TARGET mode (targets={targets}, --fresh) ===", flush=True)
    target_req = ml_req.model_copy(update={"search_mode": "target", "target_companies": targets})
    res_target = await run_pipeline(target_req, use_cache=False, ledger=ledger, settings=cfg)
    assert res_target.postings or res_target.explanation, "Target mode yielded neither postings nor explanation"
    _assert_result_invariants(res_target.postings, "target")

    print(f"\n=== (a.3) Running HYBRID mode (targets={targets}, --fresh) ===", flush=True)
    hybrid_req = ml_req.model_copy(update={"search_mode": "hybrid", "target_companies": targets})
    res_hybrid = await run_pipeline(hybrid_req, use_cache=False, ledger=ledger, settings=cfg)
    assert res_hybrid.postings or res_hybrid.explanation, "Hybrid mode yielded neither postings nor explanation"
    _assert_result_invariants(res_hybrid.postings, "hybrid")

    await _verify_sample_10(res_hybrid.postings or res_ml.postings, ledger)

    print("\n=== (f) Run Coverage, Filtering, Provenance & Ledger Summary ===")
    for name, r in (("ML Discover", res_ml), ("FE Discover", res_fe), ("Target", res_target), ("Hybrid", res_hybrid)):
        closed_n = sum(1 for p in r.postings if p.status == "closed")
        print(
            f"- {name}: postings={len(r.postings)} (closed={closed_n}), "
            f"dups_merged={r.coverage.duplicates_merged}, failed={len(r.failed_sources)}, "
            f"filtered_out={r.coverage.filtered_out}, prov%={r.coverage.provenance_pct}"
        )
    print(f"\n{ledger.format_summary()}")
    print("\nACCEPTANCE CHECK PASSED!")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run live acceptance gate for Internship Finder.")
    parser.add_argument("--companies", type=Path, default=None, help="Optional target companies file")
    args = parser.parse_args()
    return asyncio.run(_main_async(args.companies))


if __name__ == "__main__":
    raise SystemExit(main())
