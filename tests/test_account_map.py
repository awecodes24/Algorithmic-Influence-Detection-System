import os
from pathlib import Path

import pytest

from coordinated_influence_detector import collector
from coordinated_influence_detector.config import BASE_DIR


def test_account_map_defaults_to_repository_root():
    if os.getenv("ACCOUNT_MAP_PATH"):
        pytest.skip("ACCOUNT_MAP_PATH overrides the default location")

    assert Path(collector.ACCOUNT_MAP_PATH) == BASE_DIR / ".account_map.json"
