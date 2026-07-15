from unittest.mock import patch

from config.settings import Settings
from providers.azure_foundry.request import build_request_body


class MockTool:
    def __init__(self, name):
        self.name = name
        self.type = "tool"
        self.description = "Mock tool description"
        self.input_schema = {}

    def model_dump(self, **kwargs):
        return {
            "name": self.name,
            "type": self.type,
            "description": self.description,
            "input_schema": self.input_schema,
        }


class MockMessage:
    def __init__(self, role, content):
        self.role = role
        self.content = content


class MockRequest:
    def __init__(self, system, tools=None):
        self.model = "Kimi-K2.6"
        self.messages = [MockMessage("user", "hi")]
        self.system = system
        self.max_tokens = 100
        self.stream = True
        self.tools = tools


def test_azure_foundry_converts_correctly():
    request = MockRequest(system="Test system prompt")
    body = build_request_body(request, thinking_enabled=False)

    assert body["model"] == "Kimi-K2.6"
    assert len(body["messages"]) == 2
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][0]["content"] == "Test system prompt"
    assert body["messages"][1]["role"] == "user"
    assert body["messages"][1]["content"] == "hi"


def test_azure_foundry_truncates_system_prompt():
    settings = Settings()
    settings.max_system_prompt_chars = 100
    settings.disable_mcp_tools = False

    request = MockRequest(system="A" * 500)
    with patch("providers.azure_foundry.request.get_settings", return_value=settings):
        body = build_request_body(request, thinking_enabled=False)

    system_content = body["messages"][0]["content"]
    assert len(system_content) <= 100
    assert "SYSTEM PROMPT TRUNCATED" in system_content


def test_azure_foundry_filters_mcp_tools():
    settings = Settings()
    settings.max_system_prompt_chars = 0
    settings.disable_mcp_tools = True

    tools = [
        MockTool("view_file"),
        MockTool("mcp__plugin_slack__post_message"),
        MockTool("write_to_file"),
        MockTool("mcp__plugin_stripe__charge"),
    ]

    request = MockRequest(system="System prompt", tools=tools)
    with patch("providers.azure_foundry.request.get_settings", return_value=settings):
        body = build_request_body(request, thinking_enabled=False)

    assert "tools" in body
    tool_names = [t["function"]["name"] for t in body["tools"]]
    assert "view_file" in tool_names
    assert "write_to_file" in tool_names
    assert "mcp__plugin_slack__post_message" not in tool_names
    assert "mcp__plugin_stripe__charge" not in tool_names
    assert len(tool_names) == 2


def test_azure_foundry_caps_max_tokens():
    settings = Settings()
    settings.max_system_prompt_chars = 0
    settings.disable_mcp_tools = False
    settings.azure_foundry_max_tokens = 2000

    request = MockRequest(system="System prompt")
    request.max_tokens = 32000
    with patch("providers.azure_foundry.request.get_settings", return_value=settings):
        body = build_request_body(request, thinking_enabled=False)

    assert body["max_tokens"] == 2000
