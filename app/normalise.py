"""Stage 4: Deduplication, multi-location grouping, and preferred source selection."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from app.models import NOT_STATED, ExtractedPosting

_SOURCE_AUTHORITY = {
    "official_career_site": 4,
    "employer_ats": 3,
    "other": 2,
    "job_platform": 1,
}

_METHOD_RANK = {
    "deterministic": 4,
    "hybrid": 3,
    "llm_assisted": 2,
    "tinyagent": 2,
    "snippet_only": 1,
}


@dataclass
class NormaliseResult:
    """Normalised, deduplicated postings and merge count."""

    postings: list[ExtractedPosting]
    duplicates_merged: int


def _norm_text(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (value or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _norm_company(company: str) -> str:
    tok = _norm_text(company)
    for suffix in (" inc", " llc", " ltd", " corp", " corporation", " technologies", " labs"):
        if tok.endswith(suffix):
            tok = tok[: -len(suffix)].strip()
    return tok


def _norm_title(title: str) -> str:
    tok = _norm_text(title)
    tok = re.sub(r"\b(202[5-9]|summer|fall|spring|winter)\b", "", tok)
    return re.sub(r"\s+", " ", tok).strip()


def _canonical_location(loc: str) -> str:
    cleaned = " ".join((loc or "").split()).strip()
    if not cleaned or cleaned.casefold() == NOT_STATED:
        return NOT_STATED
    # Strip trailing ", USA" / ", United States" consistency minor whitespace
    return re.sub(r"\s*,\s*", ", ", cleaned)


def _authority_key(p: ExtractedPosting) -> tuple[int, int, int, int]:
    non_closed = 1 if p.status != "closed" else 0
    auth = _SOURCE_AUTHORITY.get(p.source_type, 1)
    meth = _METHOD_RANK.get(p.extraction_method, 1)
    richness = sum(
        1
        for val in (p.stipend, p.deadline, p.eligibility, p.duration, p.location)
        if val and val != NOT_STATED
    ) + len(p.skills_required)
    return (non_closed, auth, meth, richness)


def _merge_two(primary: ExtractedPosting, secondary: ExtractedPosting) -> ExtractedPosting:
    # Choose higher-authority record as base
    if _authority_key(secondary) > _authority_key(primary):
        primary, secondary = secondary, primary

    merged = primary.model_copy(deep=True)
    # Merge all_source_urls preserving uniqueness
    urls: list[str] = []
    for u in primary.all_source_urls + [primary.source_url, primary.final_url] + secondary.all_source_urls + [secondary.source_url, secondary.final_url]:
        u_clean = (u or "").strip()
        if u_clean and u_clean not in urls:
            urls.append(u_clean)
    merged.all_source_urls = urls
    merged.preferred_source = primary.preferred_source or primary.final_url or primary.source_url

    # Group multi-location duplicates
    locs: list[str] = []
    for cand_loc in primary.locations + [primary.location] + secondary.locations + [secondary.location]:
        canon = _canonical_location(cand_loc)
        if canon != NOT_STATED and canon not in locs:
            locs.append(canon)
    merged.locations = locs
    if len(locs) > 1:
        merged.location = " | ".join(locs[:3]) + (f" (+{len(locs)-3} more)" if len(locs) > 3 else "")
    elif len(locs) == 1:
        merged.location = locs[0]

    # Fill missing fields from secondary if primary lacked them
    for field_name in ("stipend", "deadline", "eligibility", "duration", "work_mode", "responsibilities_summary"):
        p_val = getattr(merged, field_name)
        s_val = getattr(secondary, field_name)
        if (not p_val or p_val == NOT_STATED) and s_val and s_val != NOT_STATED:
            setattr(merged, field_name, s_val)
            if field_name in secondary.field_provenance:
                merged.field_provenance[field_name] = secondary.field_provenance[field_name]
    if merged.stipend_structured is None and secondary.stipend_structured is not None:
        merged.stipend_structured = secondary.stipend_structured
    if not merged.stipend_evidence_quote and secondary.stipend_evidence_quote:
        merged.stipend_evidence_quote = secondary.stipend_evidence_quote
    if not merged.deadline_evidence_quote and secondary.deadline_evidence_quote:
        merged.deadline_evidence_quote = secondary.deadline_evidence_quote
    if not merged.eligibility_evidence_quote and secondary.eligibility_evidence_quote:
        merged.eligibility_evidence_quote = secondary.eligibility_evidence_quote
    if not merged.work_authorization_required and secondary.work_authorization_required:
        merged.work_authorization_required = True
        merged.work_authorization_note = secondary.work_authorization_note
    if secondary.is_target_company:
        merged.is_target_company = True

    seen_sk = {s.casefold() for s in merged.skills_required}
    for sk in secondary.skills_required:
        if sk.casefold() not in seen_sk:
            merged.skills_required.append(sk)
            seen_sk.add(sk.casefold())

    return merged


def normalise_and_dedupe(postings: list[ExtractedPosting]) -> NormaliseResult:
    """Canonicalise fields, dedupe cross-posted/multi-location roles, pick preferred_source."""
    groups: list[ExtractedPosting] = []
    duplicates_merged = 0

    for item in postings:
        canon = item.model_copy(deep=True)
        canon.location = _canonical_location(canon.location)
        if canon.location != NOT_STATED and canon.location not in canon.locations:
            canon.locations.append(canon.location)
        if not canon.preferred_source:
            canon.preferred_source = canon.final_url or canon.source_url

        c_comp = _norm_company(canon.company)
        c_title = _norm_title(canon.role_title)
        c_url = (canon.final_url or canon.source_url).rstrip("/").lower()

        matched_idx: int | None = None
        for idx, existing in enumerate(groups):
            e_url = (existing.final_url or existing.source_url).rstrip("/").lower()
            if c_url and e_url and c_url == e_url:
                matched_idx = idx
                break

            if not c_comp or c_comp == "not stated":
                continue

            e_comp = _norm_company(existing.company)
            if c_comp != e_comp:
                continue

            e_title = _norm_title(existing.role_title)
            if c_title and e_title and (c_title == e_title or fuzz.token_set_ratio(c_title, e_title) >= 88):
                matched_idx = idx
                break

        if matched_idx is not None:
            groups[matched_idx] = _merge_two(groups[matched_idx], canon)
            duplicates_merged += 1
        else:
            groups.append(canon)

    return NormaliseResult(postings=groups, duplicates_merged=duplicates_merged)
