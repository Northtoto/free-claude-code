"""Request builder for Azure Foundry provider.

Azure AI Foundry enforces a 64-character limit on tool/function names.
Claude Code MCP tool names can exceed this (e.g.
``mcp__plugin_sonatype-guide_sonatype-guide__getLatestComponentVersion``).
We truncate overlong names to stay within the limit.

When ``MAX_SYSTEM_PROMPT_CHARS`` is set (> 0), the system message is also
truncated so that the total token footprint stays within low-TPM Azure
deployments (e.g. 20 000 TPM).
"""

from typing import Any

from loguru import logger

from config.settings import get_settings
from core.anthropic import ReasoningReplayMode, build_base_request_body
from core.anthropic.conversion import OpenAIConversionError
from providers.exceptions import InvalidRequestError

_MAX_TOOL_NAME_LENGTH = 64


def _truncate_tool_names(body: dict) -> dict:
    """Truncate tool function names that exceed Azure's 64-char limit."""
    tools = body.get("tools")
    if not tools:
        return body

    for tool in tools:
        func = tool.get("function")
        if func and isinstance(func.get("name"), str):
            name = func["name"]
            if len(name) > _MAX_TOOL_NAME_LENGTH:
                truncated = name[:_MAX_TOOL_NAME_LENGTH]
                logger.debug(
                    "AZURE_FOUNDRY: truncated tool name {} -> {}",
                    name,
                    truncated,
                )
                func["name"] = truncated

    # Also truncate tool names referenced in messages (tool_call function names)
    for msg in body.get("messages", []):
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            for tc in tool_calls:
                func = tc.get("function")
                if func and isinstance(func.get("name"), str):
                    name = func["name"]
                    if len(name) > _MAX_TOOL_NAME_LENGTH:
                        func["name"] = name[:_MAX_TOOL_NAME_LENGTH]

    return body


def _truncate_system_prompt(body: dict, max_chars: int) -> dict:
    """Truncate the system message content to fit within a character budget.

    This is needed when Azure deployments have a low TPM quota (e.g. 20K)
    and Claude Code sends a massive system prompt (~700K chars ≈ 170K tokens).

    The truncation preserves the beginning of the prompt (which contains the
    most critical instructions) and appends a truncation notice.
    """
    if max_chars <= 0:
        return body

    messages = body.get("messages")
    if not messages:
        return body

    # The system message is always the first message (role == "system")
    first = messages[0]
    if first.get("role") != "system":
        return body

    content = first.get("content", "")
    if not isinstance(content, str):
        return body

    if len(content) <= max_chars:
        return body

    original_len = len(content)
    notice = (
        "\n\n[SYSTEM PROMPT TRUNCATED: original was "
        f"{original_len:,} chars, limited to {max_chars:,} chars "
        "due to provider token budget]"
    )
    slice_idx = max(0, max_chars - len(notice))
    truncated = content[:slice_idx] + notice
    if len(truncated) > max_chars:
        truncated = truncated[:max_chars]
    first["content"] = truncated

    logger.warning(
        "AZURE_FOUNDRY: system prompt truncated from {:,} to {:,} chars "
        "(MAX_SYSTEM_PROMPT_CHARS={})",
        original_len,
        len(truncated),
        max_chars,
    )

    return body


def _filter_mcp_tools(body: dict) -> dict:
    """Remove any third-party MCP/non-core tools to reduce token overhead."""
    tools = body.get("tools")
    if not tools:
        return body

    allowed_tools = {
        "Read",
        "Write",
        "Edit",
        "Grep",
        "Glob",
        "Bash",
        "Agent",
        "StructuredOutput",
        "view_file",
        "write_to_file",
        "replace_file_content",
        "grep_search",
        "list_dir",
        "run_command",
    }

    filtered = []
    for tool in tools:
        func = tool.get("function")
        if func and isinstance(func.get("name"), str):
            name = func["name"]
            if name.startswith("mcp__") or name not in allowed_tools:
                continue
        filtered.append(tool)

    if filtered:
        body["tools"] = filtered
    else:
        body.pop("tools", None)

    logger.warning(
        "AZURE_FOUNDRY: disabled non-core tools. Original count: {}. New count: {}",
        len(tools),
        len(filtered),
    )
    return body


def build_request_body(request_data: Any, *, thinking_enabled: bool) -> dict:
    """Build OpenAI-format request body from Anthropic request for Azure Foundry."""
    logger.debug(
        "AZURE_FOUNDRY_REQUEST: conversion start model={} msgs={}",
        getattr(request_data, "model", "?"),
        len(getattr(request_data, "messages", [])),
    )
    try:
        body = build_base_request_body(
            request_data,
            reasoning_replay=ReasoningReplayMode.REASONING_CONTENT
            if thinking_enabled
            else ReasoningReplayMode.DISABLED,
        )
    except OpenAIConversionError as exc:
        raise InvalidRequestError(str(exc)) from exc

    # Azure enforces 64-char tool name limit
    body = _truncate_tool_names(body)

    # Truncate system prompt if configured (for low-TPM deployments)
    settings = get_settings()
    body = _truncate_system_prompt(body, settings.max_system_prompt_chars)

    # Filter out MCP tools if configured to fit within low-TPM limits
    if settings.disable_mcp_tools:
        body = _filter_mcp_tools(body)

    # Cap max_tokens if configured to prevent exceeding TPM token budget
    if settings.azure_foundry_max_tokens > 0 and "max_tokens" in body:
        original_max = body["max_tokens"]
        body["max_tokens"] = min(original_max, settings.azure_foundry_max_tokens)
        logger.debug(
            "AZURE_FOUNDRY: capped max_tokens {} -> {}",
            original_max,
            body["max_tokens"],
        )

    logger.debug(
        "AZURE_FOUNDRY_REQUEST: conversion done model={} msgs={} tools={}",
        body.get("model"),
        len(body.get("messages", [])),
        len(body.get("tools", [])) if "tools" in body else 0,
    )
    return body
