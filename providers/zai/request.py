"""Request builder for Z.AI (Zhipu GLM) provider."""

from typing import Any

from loguru import logger

from core.anthropic import ReasoningReplayMode, build_base_request_body
from core.anthropic.conversion import OpenAIConversionError
from providers.exceptions import InvalidRequestError


def build_request_body(request_data: Any, *, thinking_enabled: bool) -> dict:
    """Build OpenAI-format request body from Anthropic request.

    GLM models stream reasoning via ``reasoning_content`` deltas (the same
    contract Kimi and DeepSeek use), so replayed assistant reasoning is sent
    back through that field. The ``thinking`` toggle follows Z.AI's
    OpenAI-compatible extension: ``{"type": "enabled"|"disabled"}``.
    """
    logger.debug(
        "ZAI_REQUEST: conversion start model={} msgs={}",
        getattr(request_data, "model", "?"),
        len(getattr(request_data, "messages", [])),
    )
    try:
        body = build_base_request_body(
            request_data,
            reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
        )
    except OpenAIConversionError as exc:
        raise InvalidRequestError(str(exc)) from exc

    body["thinking"] = {"type": "enabled" if thinking_enabled else "disabled"}

    logger.debug(
        "ZAI_REQUEST: conversion done model={} msgs={} tools={}",
        body.get("model"),
        len(body.get("messages", [])),
        len(body.get("tools", [])),
    )
    return body
