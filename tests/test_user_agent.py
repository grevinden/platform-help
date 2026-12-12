"""The embedding client identifies itself with a stable, explainable User-Agent."""

from __future__ import annotations

import platform_help
from platform_help.embed import EmbeddingService


def test_user_agent_is_built_from_the_package_version() -> None:
    assert platform_help.USER_AGENT.startswith(f"platform-help/{platform_help.__version__}")
    assert "github.com/grevinden/platform-help" in platform_help.USER_AGENT


def test_embedding_client_sends_the_user_agent() -> None:
    service = EmbeddingService("http://127.0.0.1:1")
    try:
        assert service._client.headers["user-agent"] == platform_help.USER_AGENT
    finally:
        service.close()
