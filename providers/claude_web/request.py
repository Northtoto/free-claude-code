"""Request builder for the Claude Pro Web provider.

Converts structured Anthropic Messages request formats (with tools, systems, thinking, etc.)
into a single flat text prompt for Claude.ai's internal completion API.
"""

from __future__ import annotations

import json
from typing import Any

from core.anthropic.native_messages_request import dump_raw_messages_request


def _extract_text_from_content(content: Any) -> str:
    """Extract and format content blocks (text, thinking, tool calls, tool results)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype == "text":
                    parts.append(block.get("text", ""))
                elif btype == "thinking":
                    parts.append(
                        f"<thinking>\n{block.get('thinking', '')}\n</thinking>"
                    )
                elif btype == "redacted_thinking":
                    parts.append("[Thinking Redacted]")
                elif btype == "tool_use":
                    name = block.get("name")
                    input_data = block.get("input")
                    # Format tool call so the history is clear
                    parts.append(
                        f'<tool_call name="{name}">\n'
                        f"{json.dumps(input_data, indent=2)}\n"
                        f"</tool_call>"
                    )
                elif btype == "tool_result":
                    tool_use_id = block.get("tool_use_id")
                    result_content = block.get("content")
                    is_error = block.get("is_error", False)
                    res_text = _extract_text_from_content(result_content)
                    status_prefix = "Error: " if is_error else ""
                    parts.append(
                        f'<tool_result id="{tool_use_id}">\n'
                        f"{status_prefix}{res_text}\n"
                        f"</tool_result>"
                    )
                else:
                    parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def format_tools_description(tools: list[dict[str, Any]]) -> str:
    """Format tools as a readable system prompt instruction."""
    if not tools:
        return ""

    instructions = [
        "You have access to the following tools that you can call when needed:",
    ]
    for tool in tools:
        name = tool.get("name", "")
        desc = tool.get("description", "")
        schema = tool.get("input_schema", {})
        instructions.append(f"\n--- TOOL: {name} ---")
        instructions.append(f"Description: {desc}")
        instructions.append(
            f"Parameters (JSON Schema):\n{json.dumps(schema, indent=2)}"
        )

    instructions.extend(
        [
            "\nTo call a tool, you MUST output a block using the exact XML tag format below:",
            '<tool_call name="tool_name">',
            "{",
            '  "arg1": "value1"',
            "}",
            "</tool_call>",
            "Make sure to output valid JSON within the tag, and output nothing else in that content block (no reasoning outside the tags unless needed, though you can use <thinking> blocks).",
            "Wait for the tool result to be returned in the next turn before completing your response.",
        ]
    )
    return "\n".join(instructions)


def build_web_prompt(request_data: Any) -> str:
    """Flatten an Anthropic messages request into a single text prompt."""
    data = dump_raw_messages_request(request_data)

    system_prompt = ""
    system_raw = data.get("system")
    if system_raw:
        system_prompt = _extract_text_from_content(system_raw)

    tools = data.get("tools") or []
    tools_prompt = format_tools_description(tools)

    # Combine system prompt and tools guidance
    full_system = ""
    if system_prompt or tools_prompt:
        parts = []
        if system_prompt:
            parts.append(f"System Instructions:\n{system_prompt}")
        if tools_prompt:
            parts.append(tools_prompt)
        full_system = "\n\n".join(parts)

    messages = data.get("messages") or []
    if not messages:
        return full_system

    # If there's only one message and it's a simple user prompt, we can optimize the format
    if len(messages) == 1 and messages[0].get("role") == "user":
        user_content = _extract_text_from_content(messages[0].get("content"))
        if full_system:
            return f"{full_system}\n\nUser Message:\n{user_content}"
        return user_content

    # Walk through messages and format conversation history
    history_lines = []
    if full_system:
        history_lines.append(full_system)
        history_lines.append("\n=== CONVERSATION HISTORY ===")

    for _i, msg in enumerate(messages[:-1]):
        role = msg.get("role", "").upper()
        content = _extract_text_from_content(msg.get("content"))
        history_lines.append(f"\n[{role}]\n{content}")

    # Format the last message (the one we want the assistant to reply to)
    last_msg = messages[-1]
    last_role = last_msg.get("role", "").upper()
    last_content = _extract_text_from_content(last_msg.get("content"))

    if history_lines:
        history_lines.append(f"\n[{last_role} (Current Turn)]\n{last_content}")
        history_lines.append("\n[ASSISTANT]")
        return "\n".join(history_lines)

    return last_content
