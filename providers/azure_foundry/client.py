"""Azure Foundry provider implementation (OpenAI-compatible Chat Completions).

Azure AI Foundry supports two endpoint styles:

- ``/models/chat/completions`` — older Models API, requires ``api-version``
  query parameter.
- ``/openai/v1/chat/completions`` — newer OpenAI-compatible API, rejects
  ``api-version`` (returns 400 "API version not supported").

The provider auto-detects the style from the configured base URL and
conditionally includes ``api-version`` only for ``/models`` endpoints.
"""

from __future__ import annotations

from typing import Any

import httpx
from loguru import logger
from openai import AsyncOpenAI

from providers.base import ProviderConfig
from providers.defaults import AZURE_FOUNDRY_DEFAULT_BASE
from providers.openai_compat import OpenAIChatTransport

from .request import build_request_body

AZURE_API_VERSION = "2024-05-01-preview"


def _needs_api_version(base_url: str) -> bool:
    """Return True when the endpoint requires the ``api-version`` query param.

    Azure AI Foundry Serverless endpoints (ending in /models) and
    OpenAI-compatible endpoints (ending in /openai/v1) reject api-version with HTTP 400.
    """
    normalised = base_url.rstrip("/").lower()
    if "/models" in normalised or normalised.endswith("/models"):
        return False
    # Assume True for legacy Azure ML endpoints or other custom routes
    return not ("/openai/" in normalised or normalised.endswith("/openai"))


class AzureFoundryProvider(OpenAIChatTransport):
    """Azure AI Foundry provider using OpenAI-compatible chat completions."""

    def __init__(self, config: ProviderConfig):
        base_url = config.base_url or AZURE_FOUNDRY_DEFAULT_BASE
        super().__init__(
            config,
            provider_name="AZURE_FOUNDRY",
            base_url=base_url,
            api_key=config.api_key,
        )
        # Re-create the OpenAI client with Azure-specific headers, and
        # conditionally add the api-version query param only for /models
        # endpoints (the older Azure AI Foundry style).
        http_client = None
        if config.proxy:
            http_client = httpx.AsyncClient(
                proxy=config.proxy,
                timeout=httpx.Timeout(
                    config.http_read_timeout,
                    connect=config.http_connect_timeout,
                    read=config.http_read_timeout,
                    write=config.http_write_timeout,
                ),
            )
        default_query: dict[str, str] = {}
        if _needs_api_version(base_url):
            default_query["api-version"] = AZURE_API_VERSION
            logger.debug("AZURE_FOUNDRY: using api-version={}", AZURE_API_VERSION)
        else:
            logger.debug(
                "AZURE_FOUNDRY: /openai/ endpoint detected, skipping api-version"
            )
        self._client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=base_url.rstrip("/"),
            max_retries=2,
            timeout=httpx.Timeout(
                config.http_read_timeout,
                connect=config.http_connect_timeout,
                read=config.http_read_timeout,
                write=config.http_write_timeout,
            ),
            http_client=http_client,
            default_query=default_query,
            default_headers={"api-key": config.api_key},
        )

    def _build_request_body(
        self, request: Any, thinking_enabled: bool | None = None
    ) -> dict:
        return build_request_body(
            request,
            thinking_enabled=self._is_thinking_enabled(request, thinking_enabled),
        )
