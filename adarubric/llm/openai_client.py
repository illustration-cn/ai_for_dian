"""OpenAI-compatible LLM client.

Works with any API that implements the OpenAI chat completions interface
(OpenAI, Azure OpenAI, vLLM with --api-key, LiteLLM proxy, etc.).
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, TypeVar, cast

from pydantic import BaseModel, ValidationError

from adarubric.core.exceptions import LLMClientError
from adarubric.llm.base import LLMClient
from adarubric.llm.json_extract import extract_json_substring, repair_json_substring

try:
    from openai import (
        APIConnectionError,
        APIError,
        APIStatusError,
        APITimeoutError,
        AsyncOpenAI,
        RateLimitError,
    )
except ImportError as e:
    raise ImportError(
        "openai package is required. Install with: pip install 'adarubric[openai]'"
    ) from e

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_RETRYABLE = (APIConnectionError, APITimeoutError, RateLimitError)
# 5xx status codes are transient server-side errors and should be retried.
_RETRYABLE_STATUS = frozenset({500, 502, 503, 504})


def _apply_parameter_compatibility_fallback(
    kwargs: dict[str, Any],
    exc: APIStatusError,
) -> str | None:
    """Adapt Chat Completions arguments for newer/restricted model families.

    OpenAI-compatible gateways are inconsistent here: older models accept
    ``max_tokens`` while newer reasoning models require
    ``max_completion_tokens``. Some reasoning models also reject an explicit
    temperature. We only change an argument after the server explicitly says
    it is unsupported, so existing compatible providers keep their old request.
    """

    if exc.status_code != 400:
        return None
    message = str(exc).lower()
    if (
        "max_tokens" in kwargs
        and "max_tokens" in message
        and "max_completion_tokens" in message
    ):
        kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
        return "max_tokens -> max_completion_tokens"
    if "temperature" in kwargs and "temperature" in message and (
        "unsupported" in message or "does not support" in message
    ):
        kwargs.pop("temperature")
        return "removed unsupported temperature"
    if "response_format" in kwargs and "response_format" in message and (
        "unsupported" in message or "does not support" in message
    ):
        # The prompt already contains an explicit JSON schema instruction, so
        # structured parsing can still work without transport-level JSON mode.
        kwargs.pop("response_format")
        return "removed unsupported response_format"
    return None


class OpenAIClient(LLMClient):
    """LLM client for OpenAI-compatible APIs.

    Parameters
    ----------
    model : str
        Model identifier (e.g. ``"gpt-4o"``).
    api_key : str | None
        API key. Falls back to ``OPENAI_API_KEY`` env var.
    base_url : str | None
        Override API base URL for compatible providers.
    max_retries : int
        Maximum retry attempts for transient failures.
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        max_retries: int = 3,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self._max_retries = max(1, max_retries)
        self._extra_body = extra_body
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    async def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool = False,
    ) -> str:
        """Chat completion with exponential backoff on transient errors."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self._extra_body:
            kwargs["extra_body"] = self._extra_body

        delay = 2.0
        last_exc: Exception | None = None
        attempt = 0
        while attempt < self._max_retries:
            try:
                response = await self._client.chat.completions.create(**kwargs)
                choice = response.choices[0]
                content = choice.message.content
                if content is not None and content.strip():
                    return cast(str, content)
                last_exc = LLMClientError(
                    "LLM returned blank content",
                    context={
                        "model": self.model,
                        "finish_reason": getattr(choice, "finish_reason", None),
                        "had_reasoning_content": bool(
                            getattr(choice.message, "reasoning_content", None)
                        ),
                    },
                )
            except _RETRYABLE as exc:
                last_exc = exc
            except APIStatusError as exc:
                fallback = _apply_parameter_compatibility_fallback(kwargs, exc)
                if fallback is not None:
                    logger.warning("OpenAI parameter compatibility fallback: %s", fallback)
                    # Parameter negotiation is not a transient retry and does
                    # not consume the configured retry budget.
                    continue
                # Only 5xx are transient; client errors (4xx) should not be retried.
                if exc.status_code not in _RETRYABLE_STATUS:
                    raise
                last_exc = exc
            except APIError:
                raise

            attempt += 1
            if attempt >= self._max_retries:
                break
            logger.warning(
                "OpenAI-compatible request failed (%s), retry %d/%d in %.1fs",
                type(last_exc).__name__,
                attempt,
                self._max_retries,
                delay,
            )
            await asyncio.sleep(delay)
            delay = min(delay * 2.0, 60.0)

        assert last_exc is not None
        raise last_exc

    async def generate_structured(
        self,
        messages: list[dict[str, str]],
        response_model: type[T],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> T:
        json_instruction = (
            f"\n\nYou MUST respond with valid JSON matching this schema:\n"
            f"{json.dumps(response_model.model_json_schema(), indent=2)}"
        )
        augmented_messages = list(messages)
        if augmented_messages and augmented_messages[-1]["role"] == "user":
            augmented_messages[-1] = {
                **augmented_messages[-1],
                "content": augmented_messages[-1]["content"] + json_instruction,
            }
        else:
            augmented_messages.append({"role": "user", "content": json_instruction})

        last_parse_error: ValidationError | json.JSONDecodeError | None = None
        last_raw = ""
        request_messages = augmented_messages
        for parse_attempt in range(1, self._max_retries + 1):
            try:
                raw = await self._chat(
                    request_messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=True,
                )
            except APIError as exc:
                raise LLMClientError(
                    f"OpenAI API error: {exc}",
                    context={"model": self.model},
                ) from exc

            last_raw = raw
            extracted = extract_json_substring(raw)
            try:
                return response_model.model_validate_json(extracted)
            except (ValidationError, json.JSONDecodeError) as exc:
                last_parse_error = exc
                repaired = repair_json_substring(extracted)
                if repaired != extracted:
                    try:
                        parsed = response_model.model_validate_json(repaired)
                    except (ValidationError, json.JSONDecodeError):
                        pass
                    else:
                        logger.warning(
                            "Accepted deterministically repaired structured response"
                        )
                        return parsed
                if parse_attempt >= self._max_retries:
                    break
                compact_error = str(exc).replace("\n", " ")[:800]
                request_messages = [
                    *augmented_messages,
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            "The JSON above is invalid or does not match the schema. "
                            f"Parser error: {compact_error}. Return the complete corrected "
                            "JSON object only. Preserve the requested step_ids, dimension "
                            "names, scores, and confidence fields; do not add prose."
                        ),
                    },
                ]
                delay = min(2.0 ** (parse_attempt - 1), 4.0)
                logger.warning(
                    "Structured response was invalid/truncated; retry %d/%d in %.1fs",
                    parse_attempt,
                    self._max_retries,
                    delay,
                )
                await asyncio.sleep(delay)

        assert last_parse_error is not None
        logger.warning(
            "Failed to parse LLM response after %d attempts, raw prefix:\n%s",
            self._max_retries,
            last_raw[:500],
        )
        raise LLMClientError(
            f"Failed to parse structured response after {self._max_retries} attempts: "
            f"{last_parse_error}",
            context={"raw_response": last_raw[:500]},
        ) from last_parse_error

    async def generate_text(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> str:
        try:
            return await self._chat(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except APIError as exc:
            raise LLMClientError(
                f"OpenAI API error: {exc}",
                context={"model": self.model},
            ) from exc

    async def close(self) -> None:
        await self._client.close()
