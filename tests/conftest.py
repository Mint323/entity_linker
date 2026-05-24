"""Shared fixtures for cross_linker_skill tests."""

import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

# Ensure the src package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

# Required env vars (must be set before any cross_linker_skill import)
_ENV_DEFAULTS = {
    "SCRAPE_DO_TOKEN": "test",
    "X_API_BEARER_TOKEN": "test",
    "SOCIAVAULT_API_KEY": "test",
    "SERPERAPI_KEY": "test",
    "CRAWL_API_URL": "http://localhost",
    "CRAWL_API_TOKEN": "test",
    "OPENROUTER_API_KEY": "test",
}

for k, v in _ENV_DEFAULTS.items():
    os.environ.setdefault(k, v)
