"""Structured JSON-schema output parsing with Pydantic validation and one repair retry."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, ValidationError

from proveit.llm.models import ChatMessage, LLMRequest, LLMResponse, MessageRole

if TYPE_CHECKING:
    from proveit.llm.client import LLMClient

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class StructuredOutputResult[T: BaseModel]:
    """Outcome of structured output generation (including drop/repair status)."""

    parsed: T | None
    attempts: int
    repaired: bool
    error: str | None
    responses: tuple[LLMResponse, ...]


def extract_json_payload(raw_text: str) -> str:
    """Extract raw JSON object/array text from a response (stripping markdown fences)."""
    stripped = raw_text.strip()
    fence_match = _FENCE_RE.search(stripped)
    if fence_match:
        stripped = fence_match.group(1).strip()

    if stripped.startswith(("{", "[")):
        return stripped

    first_obj = stripped.find("{")
    first_arr = stripped.find("[")
    candidates = [idx for idx in (first_obj, first_arr) if idx != -1]
    if not candidates:
        return stripped
    start = min(candidates)
    opener = stripped[start]
    closer = "}" if opener == "{" else "]"
    end = stripped.rfind(closer)
    if end > start:
        return stripped[start : end + 1]
    return stripped


def complete_structured[T: BaseModel](
    client: LLMClient,
    messages: Sequence[ChatMessage],
    response_model: type[T],
    *,
    model: str | None = None,
    prompt_version: str = "unversioned",
    temperature: float = 0.0,
    max_output_tokens: int = 1024,
) -> StructuredOutputResult[T]:
    """Request JSON matching `response_model`, retrying once with validation errors on failure."""
    target_model = model or client.strong_model
    schema = response_model.model_json_schema()
    schema_name = response_model.__name__

    base_request = LLMRequest(
        model=target_model,
        messages=tuple(messages),
        json_schema=schema,
        json_schema_name=schema_name,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        prompt_version=prompt_version,
    )
    resp1 = client.complete(base_request)
    try:
        payload1 = extract_json_payload(resp1.content)
        parsed1 = response_model.model_validate_json(payload1)
        return StructuredOutputResult(
            parsed=parsed1,
            attempts=1,
            repaired=False,
            error=None,
            responses=(resp1,),
        )
    except (ValidationError, ValueError, json.JSONDecodeError) as first_err:
        repair_instruction = (
            f"Your previous output did not validate against the `{schema_name}` JSON schema.\n"
            f"Validation error: {first_err}\n"
            f"Return ONLY valid JSON matching schema:\n{json.dumps(schema)}"
        )
        repair_messages = (
            *messages,
            ChatMessage(role=MessageRole.ASSISTANT, content=resp1.content),
            ChatMessage(role=MessageRole.USER, content=repair_instruction),
        )
        repair_request = LLMRequest(
            model=target_model,
            messages=repair_messages,
            json_schema=schema,
            json_schema_name=schema_name,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            prompt_version=f"{prompt_version}:repair",
        )
        resp2 = client.complete(repair_request)
        try:
            payload2 = extract_json_payload(resp2.content)
            parsed2 = response_model.model_validate_json(payload2)
            return StructuredOutputResult(
                parsed=parsed2,
                attempts=2,
                repaired=True,
                error=None,
                responses=(resp1, resp2),
            )
        except (ValidationError, ValueError, json.JSONDecodeError) as second_err:
            return StructuredOutputResult(
                parsed=None,
                attempts=2,
                repaired=False,
                error=str(second_err),
                responses=(resp1, resp2),
            )
