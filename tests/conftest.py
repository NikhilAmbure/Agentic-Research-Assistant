import os
import sys
from pathlib import Path

# Set dummy env vars before Django or agent modules are imported.
os.environ["DATABASE_URL"] = ""
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")
os.environ.setdefault("TAVILY_API_KEY", "test-tavily-key")
os.environ.setdefault("CHECKPOINT_DB_URI", "postgresql://test:test@localhost:5432/test")
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "Agentic_Research_Assistant.settings")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
from django.conf import settings
from django.core.cache import cache


def pytest_configure(config):
    settings.CACHES = {
        "default": {
            "BACKEND": "django.core.cache.backends.locmem.LocMemCache",
            "LOCATION": "test-cache",
        }
    }
    settings.REQUIRE_AUTH = False


@pytest.fixture(scope="session")
def django_db_modify_db_settings():
    from django.db import connections
    from asgiref.local import Local

    connections.close_all()
    connections.__dict__.pop("settings", None)
    connections.__dict__.pop("databases", None)
    settings.DATABASES["default"] = {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": ":memory:",
    }
    connections._connections = Local()


@pytest.fixture(autouse=True)
def _clear_cache():
    cache.clear()
    yield
    cache.clear()
