"""Claude Pro Web interface provider implementation using session cookie auth."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
from loguru import logger

from config.settings import Settings
from core.anthropic.sse import SSEBuilder
from providers.base import BaseProvider, ProviderConfig
from providers.exceptions import AuthenticationError, ProviderError
from providers.model_listing import ProviderModelInfo

from .request import build_web_prompt


class ClaudeWebProvider(BaseProvider):
    """Claude Pro Web provider using sessionKey cookies to proxy requests to claude.ai."""

    def __init__(self, config: ProviderConfig, settings: Settings):
        super().__init__(config)
        self._session_key = config.api_key  # the sessionKey cookie
        self._org_id = settings.claude_org_id or ""
        self._base_url = (config.base_url or "https://claude.ai").rstrip("/")

        # Format the cookie value correctly
        cookie_value = self._session_key
        if cookie_value and not cookie_value.startswith("sessionKey="):
            cookie_value = f"sessionKey={cookie_value}"

        self._headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/122.0.0.0 Safari/537.36"
            ),
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.9",
            "Cookie": cookie_value,
            "Origin": "https://claude.ai",
            "Referer": "https://claude.ai/",
        }

        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers=self._headers,
            proxy=config.proxy or None,
            timeout=httpx.Timeout(
                config.http_read_timeout,
                connect=config.http_connect_timeout,
                read=config.http_read_timeout,
                write=config.http_write_timeout,
            ),
        )

        # State machine for streaming response parsing
        self._state = "text"
        self._accumulator = ""
        self._tool_name = ""
        self._tool_id = ""
        self._tool_index = -1

    async def cleanup(self) -> None:
        """Release HTTP client resources."""
        await self._client.aclose()

    async def list_model_ids(self) -> frozenset[str]:
        """Return the model ids currently advertised by this provider."""
        return frozenset(
            {
                "claude-3-5-sonnet-20241022",
                "claude-3-opus-20240229",
                "claude-3-5-haiku-20241022",
            }
        )

    async def list_model_infos(self) -> frozenset[ProviderModelInfo]:
        """Return advertised model ids with optional provider capability metadata."""
        return frozenset(
            {
                ProviderModelInfo(
                    model_id="claude-3-5-sonnet-20241022", supports_thinking=True
                ),
                ProviderModelInfo(
                    model_id="claude-3-opus-20240229", supports_thinking=True
                ),
                ProviderModelInfo(
                    model_id="claude-3-5-haiku-20241022", supports_thinking=False
                ),
            }
        )

    def _map_model_id(self, gateway_model: str) -> str:
        """Map proxy requested model to a model name recognized by Claude.ai web interface."""
        model = gateway_model
        if "/" in model:
            model = model.split("/", 1)[1]

        if "opus" in model:
            return "claude-3-opus-20240229"
        if "haiku" in model:
            return "claude-3-5-haiku-20241022"
        # Default to Claude 3.5 Sonnet
        return "claude-3-5-sonnet-20241022"

    async def _discover_org_id(self) -> str:
        """Fetch the list of organizations from Claude.ai and cache the first active organization ID."""
        if self._org_id:
            return self._org_id

        url = "/api/organizations"
        try:
            response = await self._client.get(url)
            if response.status_code in (401, 403):
                raise AuthenticationError(
                    "Claude Web Auth failed: Your sessionKey is invalid or expired. "
                    "Please update CLAUDE_SESSION_KEY in your .env file."
                )
            response.raise_for_status()

            data = response.json()
            if not isinstance(data, list) or not data:
                raise ProviderError(
                    "Claude Web API returned empty or invalid organizations list."
                )

            self._org_id = data[0]["uuid"]
            return self._org_id
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"HTTP error during organization discovery: {exc}"
            ) from exc

    async def _create_conversation(self, org_id: str) -> str:
        """Create a new chat conversation in the given organization."""
        conv_id = str(uuid.uuid4())
        url = f"/api/organizations/{org_id}/chat_conversations"
        payload = {
            "uuid": conv_id,
            "name": "",
        }
        try:
            response = await self._client.post(url, json=payload)
            if response.status_code in (401, 403):
                raise AuthenticationError(
                    "Claude Web Auth failed: Your sessionKey is invalid or expired. "
                    "Please update CLAUDE_SESSION_KEY in your .env file."
                )
            response.raise_for_status()
            return conv_id
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"HTTP error creating Claude Web conversation: {exc}"
            ) from exc

    async def _delete_conversation(self, org_id: str, conv_id: str) -> None:
        """Delete the conversation in the background (fire-and-forget)."""
        url = f"/api/organizations/{org_id}/chat_conversations/{conv_id}"
        try:
            response = await self._client.delete(url)
            response.raise_for_status()
            logger.debug(f"Successfully deleted Claude Web conversation: {conv_id}")
        except Exception as exc:
            logger.warning(f"Failed to delete Claude Web conversation {conv_id}: {exc}")

    def _get_safe_text_split(self, text: str, state: str) -> tuple[str, str]:
        """Split text at the longest prefix of a tag to prevent streaming partial XML tags to client."""
        prefixes: list[str] = []
        if state == "text":
            prefixes = [
                "<thinking>",
                "<thinking",
                "<thinkin",
                "<thinki",
                "<think",
                "<thin",
                "<thi",
                "<th",
                "<t",
                "<tool_call>",
                "<tool_call",
                "<tool_cal",
                "<tool_ca",
                "<tool_c",
                "<tool_",
                "<tool",
                "<too",
                "<to",
                "<",
            ]
        elif state == "thinking":
            prefixes = [
                "</thinking>",
                "</thinking",
                "</thinkin",
                "</thinki",
                "</think",
                "</thin",
                "</thi",
                "</th",
                "</t",
                "</",
                "<",
            ]

        for prefix in prefixes:
            if text.endswith(prefix):
                split_idx = len(text) - len(prefix)
                return text[:split_idx], text[split_idx:]
        return text, ""

    def _process_text_chunk(self, chunk: str, builder: SSEBuilder) -> list[str]:
        """Process an incoming text chunk through the parser state machine and return SSE events."""
        events: list[str] = []
        self._accumulator += chunk

        while True:
            if self._state == "text":
                thinking_idx = self._accumulator.find("<thinking>")
                tool_idx = self._accumulator.find('<tool_call name="')

                found_thinking = thinking_idx != -1
                found_tool = tool_idx != -1

                if found_thinking and (not found_tool or thinking_idx < tool_idx):
                    before = self._accumulator[:thinking_idx]
                    if before:
                        events.extend(builder.ensure_text_block())
                        events.append(builder.emit_text_delta(before))

                    events.extend(builder.ensure_thinking_block())
                    self._state = "thinking"
                    self._accumulator = self._accumulator[
                        thinking_idx + len("<thinking>") :
                    ]
                    continue

                elif found_tool and (not found_thinking or tool_idx < thinking_idx):
                    before = self._accumulator[:tool_idx]
                    if before:
                        events.extend(builder.ensure_text_block())
                        events.append(builder.emit_text_delta(before))

                    remaining = self._accumulator[tool_idx + len('<tool_call name="') :]
                    quote_idx = remaining.find('">')
                    if quote_idx != -1:
                        self._tool_name = remaining[:quote_idx]
                        self._tool_index += 1
                        self._tool_id = f"toolu_{uuid.uuid4().hex[:12]}"
                        self._state = "tool_call"
                        self._accumulator = remaining[quote_idx + 2 :]

                        events.extend(builder.close_content_blocks())
                        events.append(
                            builder.start_tool_block(
                                self._tool_index, self._tool_id, self._tool_name
                            )
                        )
                        continue
                    else:
                        break
                else:
                    safe_text, reserved = self._get_safe_text_split(
                        self._accumulator, "text"
                    )
                    if safe_text:
                        events.extend(builder.ensure_text_block())
                        events.append(builder.emit_text_delta(safe_text))
                        self._accumulator = reserved
                    break

            elif self._state == "thinking":
                end_idx = self._accumulator.find("</thinking>")
                if end_idx != -1:
                    before = self._accumulator[:end_idx]
                    if before:
                        events.append(builder.emit_thinking_delta(before))
                    events.append(builder.stop_thinking_block())
                    self._state = "text"
                    self._accumulator = self._accumulator[
                        end_idx + len("</thinking>") :
                    ]
                    continue
                else:
                    safe_text, reserved = self._get_safe_text_split(
                        self._accumulator, "thinking"
                    )
                    if safe_text:
                        events.append(builder.emit_thinking_delta(safe_text))
                        self._accumulator = reserved
                    break

            elif self._state == "tool_call":
                end_idx = self._accumulator.find("</tool_call>")
                if end_idx != -1:
                    before = self._accumulator[:end_idx]
                    if before:
                        events.append(builder.emit_tool_delta(self._tool_index, before))
                    events.append(builder.stop_tool_block(self._tool_index))
                    self._state = "text"
                    self._accumulator = self._accumulator[
                        end_idx + len("</tool_call>") :
                    ]
                    continue
                else:
                    prefixes = [
                        "</tool_call>",
                        "</tool_call",
                        "</tool_cal",
                        "</tool_ca",
                        "</tool_c",
                        "</tool_",
                        "</tool",
                        "</too",
                        "</to",
                        "</",
                        "<",
                    ]
                    safe_json = self._accumulator
                    reserved_json = ""
                    for prefix in prefixes:
                        if self._accumulator.endswith(prefix):
                            split_idx = len(self._accumulator) - len(prefix)
                            safe_json = self._accumulator[:split_idx]
                            reserved_json = self._accumulator[split_idx:]
                            break
                    if safe_json:
                        events.append(
                            builder.emit_tool_delta(self._tool_index, safe_json)
                        )
                        self._accumulator = reserved_json
                    break

        return events

    def _flush_remainder(self, builder: SSEBuilder) -> list[str]:
        """Flush any leftover text buffer at the end of the stream."""
        events: list[str] = []
        if self._accumulator:
            if self._state == "text":
                events.extend(builder.ensure_text_block())
                events.append(builder.emit_text_delta(self._accumulator))
            elif self._state == "thinking":
                events.append(builder.emit_thinking_delta(self._accumulator))
            elif self._state == "tool_call":
                events.append(
                    builder.emit_tool_delta(self._tool_index, self._accumulator)
                )
            self._accumulator = ""
        return events

    async def stream_response(
        self,
        request: Any,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        thinking_enabled: bool | None = None,
    ) -> AsyncIterator[str]:
        """Route request through Claude Pro web interface and yield SSE events compatible with Anthropic Messages."""
        msg_id = f"msg_{uuid.uuid4().hex[:20]}"
        model_id = self._map_model_id(request.model)

        builder = SSEBuilder(
            message_id=msg_id,
            model=model_id,
            input_tokens=input_tokens,
            log_raw_events=self._config.log_raw_sse_events,
        )

        yield builder.message_start()

        conv_id = None
        org_id = None
        response = None
        try:
            # 1. Discover org ID
            org_id = await self._discover_org_id()

            # 2. Create conversation
            conv_id = await self._create_conversation(org_id)

            # 3. Build single flat prompt
            prompt_text = build_web_prompt(request)

            # 4. POST to internal completion API
            url = f"/api/organizations/{org_id}/chat_conversations/{conv_id}/completion"
            payload = {
                "prompt": prompt_text,
                "timezone": "UTC",
                "model": model_id,
                "attachments": [],
                "files": [],
                "rendering_mode": "raw",
            }

            req = self._client.build_request("POST", url, json=payload)
            response = await self._client.send(req, stream=True)

            if response.status_code != 200:
                body = await response.aread()
                try:
                    err_data = json.loads(body)
                    err_msg = err_data.get("error", {}).get(
                        "message", f"HTTP {response.status_code}"
                    )
                except Exception:
                    err_msg = f"HTTP {response.status_code}: {body.decode('utf-8', errors='replace')}"
                raise ProviderError(err_msg, status_code=response.status_code)

            # Reset state machine
            self._state = "text"
            self._accumulator = ""
            self._tool_name = ""
            self._tool_id = ""
            self._tool_index = -1

            async for line in response.aiter_lines():
                if isinstance(line, bytes):
                    line = line.decode("utf-8", errors="replace")
                line = line.strip()
                if not line.startswith("data:"):
                    continue

                data_str = line[len("data:") :].strip()
                if not data_str:
                    continue

                try:
                    data_json = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                text_chunk = data_json.get("completion", "")
                if text_chunk:
                    for event in self._process_text_chunk(text_chunk, builder):
                        yield event

                if data_json.get("stop_reason"):
                    break

            # Flush parsing buffers
            for event in self._flush_remainder(builder):
                yield event

            for event in builder.close_all_blocks():
                yield event

            output_tokens = builder.estimate_output_tokens()
            yield builder.message_delta(
                stop_reason="end_turn", output_tokens=output_tokens
            )
            yield builder.message_stop()

        except Exception as exc:
            self._log_stream_transport_error(
                "CLAUDE_WEB",
                f" request_id={request_id}" if request_id else "",
                exc,
                request_id=request_id,
            )

            error_message = str(exc)
            if isinstance(exc, AuthenticationError):
                error_message = exc.message

            for event in builder.emit_error(error_message):
                yield event
            yield builder.message_stop()

        finally:
            if response is not None:
                await response.aclose()
            # Clean up the conversation in background
            if org_id and conv_id:
                asyncio.create_task(self._delete_conversation(org_id, conv_id))
