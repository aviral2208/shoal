"""Shared Gemini structured-output helper with bounded concurrency, 429/503 retry, and ledger."""

from __future__ import annotations

import asyncio
import logging
from typing import TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.cost_ledger import CostLedger

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class GeminiClient:
    """Async Gemini wrapper enforcing semaphore, backoff retries, and CostLedger tracking."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        ledger: CostLedger | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.ledger = ledger
        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")
        self._client = genai.Client(
            api_key=self.settings.gemini_api_key,
            http_options=types.HttpOptions(timeout=30_000),
        )
        self._semaphore = asyncio.Semaphore(max(1, self.settings.llm_concurrency))

    async def generate_structured(
        self,
        *,
        prompt: str,
        response_schema: type[T],
        model: str | None = None,
        fallback_model: str | None = None,
        system_instruction: str | None = None,
        temperature: float = 0.1,
        max_retries: int = 2,
    ) -> T:
        """Call Gemini with structured JSON output validated against response_schema."""
        if self.ledger is not None:
            self.ledger.check_gemini_budget()

        primary_model = model or self.settings.gemini_flash_model
        fb_model = (
            fallback_model
            if fallback_model is not None
            else (
                self.settings.gemini_flash_fallback_model
                if primary_model == self.settings.gemini_flash_model
                else None
            )
        )
        models_to_try = [primary_model]
        if fb_model and fb_model != primary_model:
            models_to_try.append(fb_model)

        last_exc: Exception | None = None
        for current_model in models_to_try:
            config = types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=response_schema,
                temperature=temperature,
                system_instruction=system_instruction,
            )

            delay = 2.0
            for attempt in range(max_retries + 1):
                try:
                    async with self._semaphore:
                        response = await asyncio.wait_for(
                            self._client.aio.models.generate_content(
                                model=current_model,
                                contents=prompt,
                                config=config,
                            ),
                            timeout=35.0,
                        )
                    if self.ledger is not None:
                        usage = getattr(response, "usage_metadata", None)
                        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                        self.ledger.record_gemini_call(current_model, in_tok, out_tok)

                    if response.parsed is not None:
                        return response_schema.model_validate(response.parsed)
                    if response.text:
                        return response_schema.model_validate_json(response.text)
                    raise RuntimeError("Gemini returned empty response")
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc).lower()
                    is_transient = isinstance(exc, TimeoutError) or any(
                        tok in msg
                        for tok in (
                            "429",
                            "resource_exhausted",
                            "rate limit",
                            "503",
                            "unavailable",
                            "500",
                            "502",
                            "504",
                            "timeout",
                            "timed out",
                        )
                    )
                    if is_transient and attempt < max_retries:
                        logger.warning(
                            "Gemini transient error (%s) on attempt %d/%d; backing off %.1fs",
                            current_model,
                            attempt + 1,
                            max_retries,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        delay = min(delay * 2.0, 6.0)
                        continue
                    if is_transient and current_model != models_to_try[-1]:
                        logger.warning(
                            "Switching from %s to fallback model %s after transient error: %s",
                            current_model,
                            models_to_try[-1],
                            exc,
                        )
                        break
                    raise

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Gemini structured call exhausted retries")
