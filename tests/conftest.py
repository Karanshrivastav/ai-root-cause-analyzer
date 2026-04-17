"""
tests/conftest.py
------------------
Shared pytest fixtures and configuration.
Sets a minimal set of environment variables so tests run without
real API keys or external services.
"""

import os
import pytest

# ---------------------------------------------------------------------------
# Inject safe test environment variables BEFORE any app modules are imported
# ---------------------------------------------------------------------------

os.environ.setdefault("OPENAI_API_KEY", "sk-test-key-not-real")
os.environ.setdefault("APP_ENV", "development")
os.environ.setdefault("APP_LOG_LEVEL", "WARNING")  # quieten logs during tests
os.environ.setdefault("CHROMA_PERSIST_DIR", "/tmp/test_chroma_db")
os.environ.setdefault("ELASTICSEARCH_URL", "http://localhost:9200")
os.environ.setdefault("ELASTICSEARCH_VERIFY_CERTS", "false")


@pytest.fixture(autouse=True)
def clear_settings_cache():
    """
    Clear the lru_cache on get_settings() between tests so that
    each test gets a fresh Settings instance reflecting any env changes.
    """
    from app.core.config import get_settings
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()