import pytest
import os

@pytest.fixture(autouse=True)
def mock_env_vars(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    monkeypatch.setenv("LLM_API_KEY", "mock-key")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("QDRANT_IN_MEMORY", "true")

@pytest.fixture(autouse=True)
def mock_search_tools(monkeypatch):
    from app.tools.search import MockSearchTool
    monkeypatch.setattr("app.tools.search.TavilySearchTool", MockSearchTool)
    monkeypatch.setattr("app.tools.search.ArxivSearchTool", MockSearchTool)

@pytest.fixture(autouse=True)
def reset_settings(mock_env_vars):
    # Ensure pydantic doesn't cache across tests in some cases
    from app.core.config import get_llm_config
    get_llm_config.cache_clear = getattr(get_llm_config, 'cache_clear', lambda: None)
