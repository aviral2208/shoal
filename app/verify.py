"""Stage 6: TinyFetch-only liveness verification for top shortlisted preferred URLs."""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime

from app.config import Settings, get_settings
from app.cost_ledger import BudgetExceededError, CostLedger
from app.models import FetchedPage, Posting, PostingStatus, StatusReason
from app.tinyfish_client import TinyFishClient
from app.utils import (
    detect_blocked,
    detect_closed_posting,
    html_to_clean_text,
    is_closed_fetch_error,
    is_redirect_to_generic_careers,
)

logger = logging.getLogger(__name__)

_APPLY_BUTTON_RE = re.compile(
    r"\b(?:apply\s+now|apply\s+for\s+this\s+job|submit\s+application|easy\s+apply|apply\s+online|apply)\b",
    re.IGNORECASE,
)


def _evaluate_page_liveness(
    page: FetchedPage,
    *,
    now: datetime,
) -> tuple[PostingStatus, StatusReason, str, float]:
    """Inspect a FetchedPage and return (status, status_reason, status_evidence, confidence)."""
    if is_redirect_to_generic_careers(page):
        final_u = page.final_url or page.url
        return "closed", "redirect_to_generic", f"Redirected to {final_u}", 0.90

    clean_text = html_to_clean_text(page.text or "")
    is_closed, close_reason, close_evid = detect_closed_posting(page, clean_text)
    if is_closed:
        return "closed", close_reason or "soft_404_text", close_evid, 0.90

    blocked = detect_blocked(page, clean_text)
    if blocked in ("login_wall", "captcha", "insufficient_content"):
        return "unverified", "unverified_source", f"Verification blocked ({blocked})", 0.40

    has_apply = bool(_APPLY_BUTTON_RE.search(page.text or "") or _APPLY_BUTTON_RE.search(clean_text))
    if has_apply and len(clean_text) >= 250:
        return "open", "verified_open", "Live posting with apply CTA", 0.92
    if len(clean_text) >= 250:
        return "open", "verified_open", "Live posting text verified", 0.78

    return "unverified", "unverified_source", "Short content on re-fetch", 0.45


async def verify_postings(
    postings: list[Posting],
    *,
    recent_pages: dict[str, tuple[FetchedPage, datetime]] | None = None,
    tinyfish: TinyFishClient | None = None,
    ledger: CostLedger | None = None,
    settings: Settings | None = None,
) -> list[Posting]:
    """Re-fetch up to top 15 preferred URLs via TinyFetch, reusing pages < 10 minutes old."""
    if not postings:
        return []

    cfg = settings or get_settings()
    active_ledger = ledger or CostLedger(cfg)
    own_tf = tinyfish is None
    tf = tinyfish or TinyFishClient(cfg, ledger=active_ledger)
    cache_pages = recent_pages or {}
    now = datetime.now(UTC)

    try:
        candidates_idx = [
            i
            for i, p in enumerate(postings)
            if p.status != "closed" and p.extraction_method != "snippet_only"
        ][: cfg.max_verify_top]

        urls_to_fetch: list[str] = []
        url_to_indices: dict[str, list[int]] = {}

        for idx in candidates_idx:
            pref = postings[idx].preferred_source or postings[idx].source_url
            cached_entry = cache_pages.get(pref)
            if cached_entry is not None:
                cached_page, fetched_at = cached_entry
                age_s = (now - fetched_at).total_seconds()
                if age_s < cfg.verify_reuse_ttl_seconds:
                    status, s_reason, s_evid, conf = _evaluate_page_liveness(cached_page, now=now)
                    postings[idx].status = status
                    postings[idx].status_reason = s_reason
                    postings[idx].status_evidence = s_evid
                    postings[idx].confidence = conf
                    postings[idx].retrieved_at = fetched_at
                    continue

            url_to_indices.setdefault(pref, []).append(idx)
            if pref not in urls_to_fetch:
                urls_to_fetch.append(pref)

        if urls_to_fetch:
            try:
                fetch_resp = await tf.fetch(
                    urls_to_fetch,
                    output_format="html",
                    include_html_head=True,
                    links=False,
                )
            except BudgetExceededError as exc:
                logger.warning("Verification skipped due to fetch budget guard: %s", exc)
                fetch_resp = None

            if fetch_resp is not None:
                for err in fetch_resp.errors:
                    for idx in url_to_indices.get(err.url, []):
                        if is_closed_fetch_error(err.error):
                            postings[idx].status = "closed"
                            postings[idx].status_reason = "http_404"
                            postings[idx].status_evidence = err.error
                            postings[idx].confidence = 0.95
                        else:
                            postings[idx].status = "unverified"
                            postings[idx].status_reason = "unverified_source"
                            postings[idx].status_evidence = err.error
                            postings[idx].confidence = 0.35
                        postings[idx].retrieved_at = now

                for page in fetch_resp.results:
                    status, s_reason, s_evid, conf = _evaluate_page_liveness(page, now=now)
                    for idx in url_to_indices.get(page.url, []):
                        postings[idx].status = status
                        postings[idx].status_reason = s_reason
                        postings[idx].status_evidence = s_evid
                        postings[idx].confidence = conf
                        postings[idx].retrieved_at = now

        # Keep closed postings ranked below open/unverified postings
        postings.sort(key=lambda item: (item.status != "closed", item.match_score), reverse=True)
        return postings
    finally:
        if own_tf:
            await tf.aclose()
