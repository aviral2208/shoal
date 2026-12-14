"""Smoke test for TinySearch and TinyFetch live API responses.

Loads TINYFISH_API_KEY from .env, runs one TinySearch query
("software engineering internship 2027"), fetches the first returned URL
via TinyFetch, and prints raw response JSON shapes plus latencies.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

SEARCH_URL = "https://api.search.tinyfish.ai"
FETCH_URL = "https://api.fetch.tinyfish.ai"
TEST_QUERY = "software engineering internship 2027"
SEARCH_TIMEOUT_S = 10.0
FETCH_TIMEOUT_S = 150.0


def describe_shape(value: Any, max_list_items: int = 1) -> Any:
    """Return a recursive structural type summary of a JSON value."""
    if isinstance(value, dict):
        return {k: describe_shape(v, max_list_items=max_list_items) for k, v in value.items()}
    if isinstance(value, list):
        if not value:
            return ["<empty list>"]
        sample = [describe_shape(item, max_list_items=max_list_items) for item in value[:max_list_items]]
        if len(value) > max_list_items:
            sample.append(f"... ({len(value)} items total)")
        return sample
    if value is None:
        return "null"
    return type(value).__name__


def truncate_strings(value: Any, max_len: int = 400) -> Any:
    """Copy a JSON value while truncating very long string fields for terminal readability."""
    if isinstance(value, dict):
        return {k: truncate_strings(v, max_len=max_len) for k, v in value.items()}
    if isinstance(value, list):
        return [truncate_strings(v, max_len=max_len) for v in value]
    if isinstance(value, str) and len(value) > max_len:
        return f"{value[:max_len]}... <truncated, total {len(value)} chars>"
    return value


def extract_first_url(search_payload: dict[str, Any]) -> str | None:
    """Extract the first URL from TinySearch response JSON."""
    results = search_payload.get("results")
    if isinstance(results, list) and results:
        first = results[0]
        if isinstance(first, dict) and isinstance(first.get("url"), str):
            return first["url"]
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="TinySearch & TinyFetch smoke test.")
    parser.add_argument(
        "--save-fixtures",
        action="store_true",
        help="Save raw JSON responses to tests/fixtures/search_response.json and fetch_response.json",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    env_path = project_root / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
    else:
        load_dotenv()

    api_key = os.getenv("TINYFISH_API_KEY", "").strip()
    if not api_key or api_key == "your_tinyfish_api_key_here":
        print(
            "ERROR: TINYFISH_API_KEY is missing or unset. "
            f"Create {env_path} from .env.example and set TINYFISH_API_KEY.",
            file=sys.stderr,
        )
        return 1

    headers = {"X-API-Key": api_key}

    print(f"=== 1. TinySearch: GET {SEARCH_URL} ===")
    print(f"Query: {TEST_QUERY!r}")
    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=SEARCH_TIMEOUT_S) as client:
            search_resp = client.get(
                SEARCH_URL,
                headers=headers,
                params={"query": TEST_QUERY},
            )
        search_latency_ms = (time.perf_counter() - t0) * 1000.0
    except httpx.HTTPError as exc:
        print(f"TinySearch request failed: {exc}", file=sys.stderr)
        return 1

    print(f"Status: {search_resp.status_code} | Latency: {search_latency_ms:.1f} ms")
    search_resp.raise_for_status()
    search_json = search_resp.json()

    print("\n-- TinySearch JSON Shape --")
    print(json.dumps(describe_shape(search_json), indent=2))
    print("\n-- TinySearch Raw Response (preview) --")
    preview_search = dict(search_json)
    if isinstance(preview_search.get("results"), list):
        preview_search["results"] = preview_search["results"][:2]
    print(json.dumps(truncate_strings(preview_search), indent=2))

    first_url = extract_first_url(search_json)
    if not first_url:
        print("\nERROR: No URL returned in TinySearch results; skipping TinyFetch.", file=sys.stderr)
        return 1

    print(f"\n=== 2. TinyFetch: POST {FETCH_URL} ===")
    print(f"URL: {first_url}")
    t1 = time.perf_counter()
    try:
        with httpx.Client(timeout=FETCH_TIMEOUT_S) as client:
            fetch_resp = client.post(
                FETCH_URL,
                headers={**headers, "Content-Type": "application/json"},
                json={"urls": [first_url], "format": "markdown"},
            )
        fetch_latency_ms = (time.perf_counter() - t1) * 1000.0
    except httpx.HTTPError as exc:
        print(f"TinyFetch request failed: {exc}", file=sys.stderr)
        return 1

    print(f"Status: {fetch_resp.status_code} | Latency: {fetch_latency_ms:.1f} ms")
    fetch_resp.raise_for_status()
    fetch_json = fetch_resp.json()

    print("\n-- TinyFetch JSON Shape --")
    print(json.dumps(describe_shape(fetch_json), indent=2))
    print("\n-- TinyFetch Raw Response (truncated text fields) --")
    print(json.dumps(truncate_strings(fetch_json, max_len=500), indent=2))

    if args.save_fixtures:
        fixtures_dir = project_root / "tests" / "fixtures"
        fixtures_dir.mkdir(parents=True, exist_ok=True)
        (fixtures_dir / "search_response.json").write_text(
            json.dumps(search_json, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (fixtures_dir / "fetch_response.json").write_text(
            json.dumps(fetch_json, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nSaved raw fixtures to {fixtures_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
