"""Async HTTP client wrappers for TinySearch, TinyFetch, and TinyAgent."""

from __future__ import annotations

import json
import logging
from types import TracebackType
from typing import Any, Self

import httpx
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.cost_ledger import BudgetExceededError, CostLedger
from app.models import (
    FetchAPIResponse,
    FetchErrorItem,
    SearchAPIResponse,
)

logger = logging.getLogger(__name__)


class TinyFishAPIError(RuntimeError):
    """Raised when a TinySearch, TinyFetch, or TinyAgent request fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class TinyFishClient:
    """Async TinyFish client with timeouts, batching, single 5xx/timeout retry, and CostLedger."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        ledger: CostLedger | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.ledger = ledger
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> Self:
        if self._external_client is None and self._owned_client is None:
            self._owned_client = httpx.AsyncClient()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owned_client is not None:
            await self._owned_client.aclose()
            self._owned_client = None

    def _client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None:
            self._owned_client = httpx.AsyncClient()
        return self._owned_client

    def _headers(self) -> dict[str, str]:
        api_key = self.settings.tinyfish_api_key
        if not api_key:
            raise TinyFishAPIError("TINYFISH_API_KEY is not configured")
        return {"X-API-Key": api_key}

    async def _request_with_single_retry(
        self,
        method: str,
        url: str,
        *,
        timeout_s: float,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        """Execute an HTTP request and retry once ONLY on 5xx or timeout/transport errors."""
        client = self._client()
        headers = self._headers()
        if json_body is not None:
            headers["Content-Type"] = "application/json"

        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                response = await client.request(
                    method,
                    url,
                    headers=headers,
                    params=params,
                    json=json_body,
                    timeout=httpx.Timeout(timeout_s),
                )
                if 500 <= response.status_code < 600 and attempt == 0:
                    logger.warning(
                        "TinyFish %s %s returned %s; retrying once",
                        method,
                        url,
                        response.status_code,
                    )
                    continue
                if response.status_code >= 400:
                    raise TinyFishAPIError(
                        f"TinyFish {method} {url} failed with HTTP {response.status_code}: "
                        f"{response.text[:300]}",
                        status_code=response.status_code,
                    )
                return response
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt == 0:
                    logger.warning(
                        "TinyFish %s %s transient error (%s); retrying once", method, url, exc
                    )
                    continue
                raise TinyFishAPIError(f"TinyFish {method} {url} failed: {exc}") from exc

        raise TinyFishAPIError(f"TinyFish {method} {url} failed: {last_exc}")

    async def search(
        self,
        query: str,
        *,
        page: int = 0,
        location: str | None = None,
        language: str | None = None,
    ) -> SearchAPIResponse:
        """Run a TinySearch query (GET https://api.search.tinyfish.ai)."""
        params: dict[str, Any] = {"query": query, "page": page}
        if location:
            params["location"] = location
        if language:
            params["language"] = language

        response = await self._request_with_single_retry(
            "GET",
            self.settings.tinyfish_search_url,
            timeout_s=self.settings.search_timeout_s,
            params=params,
        )
        if self.ledger is not None:
            self.ledger.record_search(1)
        return SearchAPIResponse.model_validate(response.json())

    async def fetch(
        self,
        urls: list[str],
        *,
        output_format: str = "html",
        include_html_head: bool = True,
        links: bool = True,
    ) -> FetchAPIResponse:
        """Fetch URLs via TinyFetch, auto-batching by 10 and enforcing daily fetch guards."""
        if not urls:
            return FetchAPIResponse(results=[], errors=[])

        allowed_urls = list(urls)
        clipped_errors: list[FetchErrorItem] = []
        if self.ledger is not None:
            allowed_count = self.ledger.check_fetch_budget(len(allowed_urls))
            if allowed_count < len(allowed_urls):
                for u in allowed_urls[allowed_count:]:
                    clipped_errors.append(
                        FetchErrorItem(url=u, error="daily_fetch_hard_limit_reached")
                    )
                allowed_urls = allowed_urls[:allowed_count]

        batch_size = max(1, min(10, self.settings.fetch_batch_size))
        all_results = []
        all_errors: list[FetchErrorItem] = list(clipped_errors)

        for idx in range(0, len(allowed_urls), batch_size):
            batch = allowed_urls[idx : idx + batch_size]
            body: dict[str, Any] = {
                "urls": batch,
                "format": output_format,
                "links": links,
            }
            if output_format == "html":
                body["include_html_head"] = include_html_head

            try:
                response = await self._request_with_single_retry(
                    "POST",
                    self.settings.tinyfish_fetch_url,
                    timeout_s=self.settings.fetch_timeout_s,
                    json_body=body,
                )
                if self.ledger is not None:
                    self.ledger.record_fetch(len(batch))
                parsed = FetchAPIResponse.model_validate(response.json())
                all_results.extend(parsed.results)
                all_errors.extend(parsed.errors)
            except (TinyFishAPIError, httpx.HTTPError, ValidationError, ValueError) as exc:
                logger.warning("TinyFetch batch %d..%d failed: %s", idx, idx + len(batch), exc)
                status_tag = (
                    f"HTTP {exc.status_code}: "
                    if isinstance(exc, TinyFishAPIError) and exc.status_code is not None
                    else ""
                )
                for bad_url in batch:
                    all_errors.append(FetchErrorItem(url=bad_url, error=f"{status_tag}{exc}"))

        return FetchAPIResponse(results=all_results, errors=all_errors)

    async def run_agent_sse(
        self,
        *,
        url: str,
        goal: str,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        """Run TinyAgent /run-sse with strict step budget & stream cancellation fallback."""
        cap = max_steps
        if self.ledger is not None:
            remaining = self.ledger.remaining_agent_steps()
            if remaining <= 0:
                raise BudgetExceededError(
                    "TinyAgent step/USD budget exhausted for this run."
                )
            cap = remaining if cap is None else min(cap, remaining)
        if cap is not None and cap <= 0:
            raise BudgetExceededError("TinyAgent max_steps must be > 0.")

        endpoint = f"{self.settings.tinyfish_agent_base_url.rstrip('/')}/run-sse"
        headers = {**self._headers(), "Content-Type": "application/json"}
        body: dict[str, Any] = {"url": url, "goal": goal}
        if cap is not None:
            body["agent_config"] = {"max_steps": cap}

        progress_steps = 0
        final_result: Any = None
        final_status = "UNKNOWN"
        error_detail = ""

        client = self._client()
        async with client.stream(
            "POST",
            endpoint,
            headers=headers,
            json=body,
            timeout=httpx.Timeout(self.settings.agent_timeout_s),
        ) as resp:
            if resp.status_code >= 400:
                text = (await resp.aread()).decode("utf-8", errors="replace")
                raise TinyFishAPIError(
                    f"TinyAgent /run-sse HTTP {resp.status_code}: {text[:300]}",
                    status_code=resp.status_code,
                )
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                payload_str = line.removeprefix("data:").strip()
                if not payload_str or payload_str == "[DONE]":
                    continue
                try:
                    event = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue
                etype = str(event.get("type", "")).upper()
                if etype == "PROGRESS":
                    progress_steps += 1
                    if cap is not None and progress_steps >= cap:
                        logger.warning(
                            "TinyAgent reached step cap (%d) on %s; closing SSE stream", cap, url
                        )
                        final_status = "CANCELLED_STEP_CAP"
                        break
                elif etype == "COMPLETE":
                    final_status = str(event.get("status", "COMPLETED"))
                    final_result = event.get("result") or event.get("result_json")
                    if event.get("error"):
                        error_detail = str(event["error"])
                    reported_steps = event.get("num_of_steps")
                    if isinstance(reported_steps, int) and reported_steps > progress_steps:
                        progress_steps = reported_steps
                    break

        steps_used = max(1, progress_steps) if final_status != "UNKNOWN" else progress_steps
        if self.ledger is not None and steps_used > 0:
            self.ledger.record_agent_steps(steps_used)

        return {
            "status": final_status,
            "result": final_result,
            "steps_used": steps_used,
            "error": error_detail,
        }
