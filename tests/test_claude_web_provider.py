"""Tests for Claude Pro Web provider."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from api.models.anthropic import Message, MessagesRequest, Tool
from config.settings import Settings
from providers.base import ProviderConfig
from providers.claude_web import ClaudeWebProvider
from providers.claude_web.request import build_web_prompt
from providers.exceptions import AuthenticationError


@pytest.fixture
def claude_web_config():
    return ProviderConfig(
        api_key="sk-ant-sid01-testkey",
        base_url="https://claude.ai",
        rate_limit=10,
        rate_window=60,
    )


@pytest.fixture
def mock_settings():
    settings = MagicMock(spec=Settings)
    settings.claude_org_id = ""
    return settings


@pytest.fixture
def claude_web_provider(claude_web_config, mock_settings):
    return ClaudeWebProvider(claude_web_config, settings=mock_settings)


def test_init_formats_cookie(claude_web_config, mock_settings):
    provider = ClaudeWebProvider(claude_web_config, settings=mock_settings)
    assert provider._session_key == "sk-ant-sid01-testkey"
    assert provider._headers["Cookie"] == "sessionKey=sk-ant-sid01-testkey"
    assert provider._headers["Origin"] == "https://claude.ai"


def test_init_formats_cookie_already_prefixed(mock_settings):
    config = ProviderConfig(
        api_key="sessionKey=sk-ant-sid01-testkey",
        base_url="https://claude.ai",
    )
    provider = ClaudeWebProvider(config, settings=mock_settings)
    assert provider._headers["Cookie"] == "sessionKey=sk-ant-sid01-testkey"


def test_map_model_id(claude_web_provider):
    assert (
        claude_web_provider._map_model_id("claude-opus-4-20250514")
        == "claude-3-opus-20240229"
    )
    assert (
        claude_web_provider._map_model_id("claude-haiku-4-20250514")
        == "claude-3-5-haiku-20241022"
    )
    assert (
        claude_web_provider._map_model_id("claude-3-5-sonnet-20241022")
        == "claude-3-5-sonnet-20241022"
    )
    assert (
        claude_web_provider._map_model_id("some-random-provider/claude-sonnet-4")
        == "claude-3-5-sonnet-20241022"
    )


@pytest.mark.asyncio
async def test_list_model_ids(claude_web_provider):
    ids = await claude_web_provider.list_model_ids()
    assert "claude-3-5-sonnet-20241022" in ids
    assert "claude-3-opus-20240229" in ids
    assert "claude-3-5-haiku-20241022" in ids


@pytest.mark.asyncio
async def test_list_model_infos(claude_web_provider):
    infos = await claude_web_provider.list_model_infos()
    infos_dict = {info.model_id: info.supports_thinking for info in infos}
    assert infos_dict["claude-3-5-sonnet-20241022"] is True
    assert infos_dict["claude-3-opus-20240229"] is True
    assert infos_dict["claude-3-5-haiku-20241022"] is False


def test_build_web_prompt_single_message():
    request = MessagesRequest(
        model="claude-3-5-sonnet-20241022",
        messages=[Message(role="user", content="Hello!")],
    )
    prompt = build_web_prompt(request)
    assert prompt == "Hello!"


def test_build_web_prompt_with_system():
    request = MessagesRequest(
        model="claude-3-5-sonnet-20241022",
        system="Be concise.",
        messages=[Message(role="user", content="Hello!")],
    )
    prompt = build_web_prompt(request)
    assert "System Instructions:\nBe concise." in prompt
    assert "User Message:\nHello!" in prompt


def test_build_web_prompt_with_history():
    request = MessagesRequest(
        model="claude-3-5-sonnet-20241022",
        messages=[
            Message(role="user", content="A"),
            Message(role="assistant", content="B"),
            Message(role="user", content="C"),
        ],
    )
    prompt = build_web_prompt(request)
    assert "[USER]\nA" in prompt
    assert "[ASSISTANT]\nB" in prompt
    assert "[USER (Current Turn)]\nC" in prompt
    assert "[ASSISTANT]" in prompt


def test_build_web_prompt_with_tools():
    request = MessagesRequest(
        model="claude-3-5-sonnet-20241022",
        messages=[Message(role="user", content="test")],
        tools=[
            Tool(
                name="get_weather",
                description="Get weather",
                input_schema={
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                },
            )
        ],
    )
    prompt = build_web_prompt(request)
    assert "get_weather" in prompt
    assert (
        "To call a tool, you MUST output a block using the exact XML tag format below:"
        in prompt
    )


def test_process_text_chunk_simple_text(claude_web_provider):
    builder = MagicMock()
    builder.ensure_text_block.return_value = ["event_text_start"]
    builder.emit_text_delta.side_effect = lambda t: f"delta:{t}"

    events = claude_web_provider._process_text_chunk("Hello world", builder)

    assert "event_text_start" in events
    assert "delta:Hello world" in events
    assert claude_web_provider._state == "text"
    assert claude_web_provider._accumulator == ""


def test_process_text_chunk_partial_tag(claude_web_provider):
    builder = MagicMock()
    builder.ensure_text_block.return_value = ["event_text_start"]
    builder.emit_text_delta.side_effect = lambda t: f"delta:{t}"

    events = claude_web_provider._process_text_chunk("Hello <think", builder)

    assert "event_text_start" in events
    assert "delta:Hello " in events
    assert claude_web_provider._accumulator == "<think"


def test_process_text_chunk_thinking_start_stop(claude_web_provider):
    builder = MagicMock()
    builder.ensure_text_block.return_value = ["text_start"]
    builder.emit_text_delta.side_effect = lambda t: f"text_delta:{t}"
    builder.ensure_thinking_block.return_value = ["think_start"]
    builder.emit_thinking_delta.side_effect = lambda t: f"think_delta:{t}"
    builder.stop_thinking_block.return_value = "think_stop"

    events = claude_web_provider._process_text_chunk(
        "Hi <thinking>reasoning</thinking> Done", builder
    )

    assert "text_start" in events
    assert "text_delta:Hi " in events
    assert "think_start" in events
    assert "think_delta:reasoning" in events
    assert "think_stop" in events
    assert "text_delta: Done" in events
    assert claude_web_provider._state == "text"


def test_process_text_chunk_tool_call_start_stop(claude_web_provider):
    builder = MagicMock()
    builder.ensure_text_block.return_value = ["text_start"]
    builder.emit_text_delta.side_effect = lambda t: f"text_delta:{t}"
    builder.close_content_blocks.return_value = ["close_blocks"]
    builder.start_tool_block.side_effect = lambda idx, tid, name: (
        f"tool_start:{name}:{tid}"
    )
    builder.emit_tool_delta.side_effect = lambda idx, val: f"tool_delta:{val}"
    builder.stop_tool_block.side_effect = lambda idx: f"tool_stop:{idx}"

    events = claude_web_provider._process_text_chunk(
        'Run <tool_call name="view_file">{"path": "x"}</tool_call> End', builder
    )

    assert "text_start" in events
    assert "text_delta:Run " in events
    assert "close_blocks" in events
    # The tool start should be emitted
    assert any("tool_start:view_file" in e for e in events)
    assert any('tool_delta:{"path": "x"}' in e for e in events)
    assert any("tool_stop:" in e for e in events)
    assert any("text_delta: End" in e for e in events)
    assert claude_web_provider._state == "text"


@pytest.mark.asyncio
async def test_discover_org_id_success(claude_web_provider):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = [{"uuid": "org_123", "name": "Test Org"}]

    with patch.object(
        claude_web_provider._client, "get", AsyncMock(return_value=mock_resp)
    ):
        org_id = await claude_web_provider._discover_org_id()
        assert org_id == "org_123"
        assert claude_web_provider._org_id == "org_123"


@pytest.mark.asyncio
async def test_discover_org_id_unauthorized(claude_web_provider):
    mock_resp = MagicMock()
    mock_resp.status_code = 401

    with (
        patch.object(
            claude_web_provider._client, "get", AsyncMock(return_value=mock_resp)
        ),
        pytest.raises(AuthenticationError, match="sessionKey is invalid or expired"),
    ):
        await claude_web_provider._discover_org_id()


@pytest.mark.asyncio
async def test_stream_response_flow(claude_web_provider):
    request = MessagesRequest(
        model="claude-3-5-sonnet-20241022",
        messages=[Message(role="user", content="Hello")],
    )

    mock_org_resp = MagicMock()
    mock_org_resp.status_code = 200
    mock_org_resp.json.return_value = [{"uuid": "org_123"}]

    mock_conv_resp = MagicMock()
    mock_conv_resp.status_code = 200

    # SSE stream helper
    async def fake_stream_generator():
        yield b'data: {"completion": "Hello", "stop_reason": null}\n'
        yield b'data: {"completion": "!", "stop_reason": "stop_sequence"}\n'

    mock_stream_resp = MagicMock()
    mock_stream_resp.status_code = 200
    mock_stream_resp.aiter_lines = fake_stream_generator
    mock_stream_resp.aclose = AsyncMock()

    mock_delete_resp = MagicMock()
    mock_delete_resp.status_code = 200

    # Setup client mocks
    claude_web_provider._client.get = AsyncMock(return_value=mock_org_resp)
    claude_web_provider._client.post = AsyncMock(return_value=mock_conv_resp)
    claude_web_provider._client.send = AsyncMock(return_value=mock_stream_resp)
    claude_web_provider._client.delete = AsyncMock(return_value=mock_delete_resp)

    events = [event async for event in claude_web_provider.stream_response(request)]

    # Verify the SSE structure was emitted
    assert any("message_start" in e for e in events)
    assert any("content_block_start" in e for e in events)
    assert any("Hello" in e for e in events)
    assert any("!" in e for e in events)
    assert any("message_delta" in e for e in events)
    assert any("message_stop" in e for e in events)
