"""Stage 7 Orchestrator: async generator pipeline across all three search modes."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any

from app.config import Settings, get_settings
from app.cost_ledger import CostLedger
from app.discovery import discover_urls, normalise_url
from app.extraction import compute_provenance_stats, extract_postings
from app.llm import GeminiClient
from app.models import (
    CoverageStats,
    DiscoveredURL,
    FailedSource,
    PipelineEvent,
    Posting,
    RawProfileInput,
    RunResult,
    SearchRequest,
    SourceProgressEvent,
)
from app.normalise import normalise_and_dedupe
from app.profile import normalise_profile
from app.ranking import rank_postings
from app.tinyfish_client import TinyFishClient
from app.utils import classify_source_type, domain_of
from app.verify import verify_postings

logger = logging.getLogger(__name__)


def _stage_event(stage: str, message: str, **extra: Any) -> PipelineEvent:
    return PipelineEvent(event="stage", stage=stage, data={"message": message, **extra})


def _source_event(
    stage: str,
    url: str,
    source_type: str,
    status: str,
    message: str = "",
) -> PipelineEvent:
    payload = SourceProgressEvent(
        url=url,
        source_type=source_type,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        message=message,
    ).model_dump()
    return PipelineEvent(event="source_progress", stage=stage, data=payload)


def _build_no_results_explanation(
    request: SearchRequest,
    *,
    total_discovered: int,
    failed_sources: list[FailedSource],
    filtered_out: dict[str, int],
    closed_count: int,
) -> str:
    parts = [
        f"No currently open internships matched your profile in '{request.search_mode}' mode.",
        f"Searched roles {request.preferred_roles} with skills {request.skills[:6]}",
    ]
    if request.target_companies:
        parts.append(f"and target companies {request.target_companies}")
    parts.append(
        f"(checked {total_discovered} discovered URLs; {len(failed_sources)} sources failed/blocked, "
        f"{sum(filtered_out.values())} non-internship/listing pages filtered out, {closed_count} closed postings)."
    )
    if request.search_mode == "target":
        parts.append("Try switching to Hybrid mode or adding broader career URLs.")
    else:
        parts.append("Try broadening role titles, removing restrictive preferences, or switching to Hybrid mode.")
    return " ".join(parts)


async def run_pipeline_stream(
    raw_input: RawProfileInput | SearchRequest,
    *,
    use_cache: bool = True,
    tinyfish: TinyFishClient | None = None,
    llm: GeminiClient | None = None,
    ledger: CostLedger | None = None,
    settings: Settings | None = None,
) -> AsyncIterator[PipelineEvent]:
    """Execute profile -> discovery -> extraction -> normalise -> ranking -> verify as SSE events."""
    cfg = settings or get_settings()
    active_ledger = ledger or CostLedger(cfg)
    own_tf = tinyfish is None
    tf = tinyfish or TinyFishClient(cfg, ledger=active_ledger)
    gemini = llm or (GeminiClient(cfg, ledger=active_ledger) if cfg.gemini_api_key else None)

    try:
        # 1. Profile normalisation
        yield _stage_event("profile", "Normalising student profile and preferences...")
        request = await normalise_profile(raw_input, llm=gemini, ledger=active_ledger, settings=cfg)
        yield _stage_event(
            "profile",
            f"Profile ready ({request.search_mode} mode, {len(request.skills)} skills, {len(request.preferred_roles)} roles)",
            search_request=request.model_dump(),
        )

        # 2. Discovery
        yield _stage_event("discovery", f"Discovering internship URLs ({request.search_mode} mode)...")
        disc = await discover_urls(request, tinyfish=tf, ledger=active_ledger, settings=cfg)
        for cand in disc.fetch_candidates:
            yield _source_event("discovery", cand.url, cand.source_type, "queued", "Queued for extraction")
        yield _stage_event(
            "discovery",
            f"Discovered {len(disc.urls)} URLs; {len(disc.fetch_candidates)} queued for extraction, "
            f"{len(disc.snippet_only_postings)} snippet-only.",
            total_discovered=len(disc.urls),
            queued=len(disc.fetch_candidates),
        )

        # 3. Extraction (plus optional second-pass listing-link expansion within MAX_FETCH_PER_RUN)
        yield _stage_event("extraction", f"Extracting {len(disc.fetch_candidates)} candidate pages via TinyFetch...")
        for cand in disc.fetch_candidates:
            yield _source_event("extraction", cand.url, cand.source_type, "running", "Fetching page")

        ext = await extract_postings(
            disc.fetch_candidates,
            search_mode=request.search_mode,
            target_companies=request.target_companies,
            tinyfish=tf,
            llm=gemini,
            ledger=active_ledger,
            settings=cfg,
            use_cache=use_cache,
        )

        all_extracted = list(ext.postings)
        all_failures: list[FailedSource] = list(disc.failed_sources) + list(ext.failed_sources)
        filtered_out: dict[str, int] = dict(ext.filtered_out)
        recent_pages = dict(ext.recent_pages)

        # Enqueue newly discovered listing links from post-fetch aggregator gates if fetch budget remains
        remaining_fetch = max(0, cfg.max_fetch_per_run - len(disc.fetch_candidates))
        if ext.discovered_listing_links and remaining_fetch > 0:
            seen_norms = {normalise_url(c.url) for c in disc.fetch_candidates}
            extra_cands: list[DiscoveredURL] = []
            for link in ext.discovered_listing_links:
                norm = normalise_url(link)
                if norm and norm not in seen_norms:
                    seen_norms.add(norm)
                    extra_cands.append(
                        DiscoveredURL(
                            url=link,
                            query="post-fetch-listing-expansion",
                            source_type=classify_source_type(link, cfg, target_companies=request.target_companies),
                            source_domain=domain_of(link),
                            triage_label="single_posting",
                            preferred_source=link,
                            all_source_urls=[link],
                        )
                    )
                if len(extra_cands) >= remaining_fetch:
                    break
            if extra_cands:
                ext2 = await extract_postings(
                    extra_cands,
                    search_mode=request.search_mode,
                    target_companies=request.target_companies,
                    tinyfish=tf,
                    llm=gemini,
                    ledger=active_ledger,
                    settings=cfg,
                    use_cache=use_cache,
                )
                all_extracted.extend(ext2.postings)
                all_failures.extend(ext2.failed_sources)
                for k, v in ext2.filtered_out.items():
                    filtered_out[k] = filtered_out.get(k, 0) + v
                recent_pages.update(ext2.recent_pages)

        # Emit per-source extraction statuses
        failed_by_url = {f.url: f for f in all_failures}
        for cand in disc.fetch_candidates:
            fail = failed_by_url.get(cand.url)
            if fail is not None:
                chip_status = (
                    "timeout"
                    if fail.reason == "timeout"
                    else ("needs_agent" if fail.reason == "needs_agent" else "failed")
                )
                yield _source_event("extraction", cand.url, cand.source_type, chip_status, fail.detail[:120])
            else:
                yield _source_event("extraction", cand.url, cand.source_type, "done", "Extracted")

        all_extracted.extend(disc.snippet_only_postings)
        yield _stage_event(
            "extraction",
            f"Extracted {len(all_extracted)} postings ({len(all_failures)} failures/gates).",
        )

        # 4. Normalise & deduplicate
        yield _stage_event("normalise", "Normalising and deduplicating cross-posted roles...")
        norm_res = normalise_and_dedupe(all_extracted)
        yield _stage_event(
            "normalise",
            f"{len(norm_res.postings)} unique postings after merging {norm_res.duplicates_merged} duplicates.",
        )

        # 5. Rank
        yield _stage_event("ranking", "Scoring and ranking postings against student profile...")
        ranked = await rank_postings(
            norm_res.postings,
            request,
            llm=gemini,
            ledger=active_ledger,
            settings=cfg,
        )

        # 6. Verify top 15 preferred URLs
        yield _stage_event("verify", "Verifying top shortlisted links via TinyFetch...")
        verified: list[Posting] = await verify_postings(
            ranked,
            recent_pages=recent_pages,
            tinyfish=tf,
            ledger=active_ledger,
            settings=cfg,
        )

        counts_by_source: dict[str, int] = {}
        for p in verified:
            counts_by_source[p.source_type] = counts_by_source.get(p.source_type, 0) + 1

        # Compute provenance across final verified postings
        prov_counts: dict[str, int] = {}
        total_pop = 0
        for p in verified:
            for src in p.field_provenance.values():
                if src != "not stated":
                    prov_counts[src] = prov_counts.get(src, 0) + 1
                    total_pop += 1
        prov_pct = (
            {k: round((v / total_pop) * 100.0, 1) for k, v in sorted(prov_counts.items())}
            if total_pop
            else compute_provenance_stats(norm_res.postings)
        )

        coverage = CoverageStats(
            counts_by_source_type=counts_by_source,
            total_discovered=len(disc.urls),
            total_extracted=len(all_extracted),
            duplicates_merged=norm_res.duplicates_merged,
            failed_count=len(all_failures),
            filtered_out=filtered_out,
            provenance_pct=prov_pct,
        )

        open_or_unverified = [p for p in verified if p.status != "closed"]
        explanation = None
        if not open_or_unverified:
            explanation = _build_no_results_explanation(
                request,
                total_discovered=len(disc.urls),
                failed_sources=all_failures,
                filtered_out=filtered_out,
                closed_count=sum(1 for p in verified if p.status == "closed"),
            )

        cost_summary = active_ledger.to_summary()
        result = RunResult(
            search_mode=request.search_mode,
            postings=verified,
            failed_sources=all_failures,
            coverage=coverage,
            cost_summary=cost_summary,
            explanation=explanation,
        )
        yield PipelineEvent(event="result", stage="complete", data=result.model_dump(mode="json"))
    finally:
        if own_tf:
            await tf.aclose()


async def run_pipeline(
    raw_input: RawProfileInput | SearchRequest,
    *,
    use_cache: bool = True,
    tinyfish: TinyFishClient | None = None,
    llm: GeminiClient | None = None,
    ledger: CostLedger | None = None,
    settings: Settings | None = None,
) -> RunResult:
    """Run the full pipeline to completion and return the final RunResult."""
    final_result: RunResult | None = None
    async for evt in run_pipeline_stream(
        raw_input,
        use_cache=use_cache,
        tinyfish=tinyfish,
        llm=llm,
        ledger=ledger,
        settings=settings,
    ):
        if evt.event == "result":
            final_result = RunResult.model_validate(evt.data)
    if final_result is None:
        raise RuntimeError("Pipeline completed without emitting a result event")
    return final_result
