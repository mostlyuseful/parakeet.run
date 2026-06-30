from __future__ import annotations

import os

import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    del config
    if os.environ.get("PARAKEET_RUN_LIVE_PERFORMANCE") == "1":
        return
    skip_live_performance = pytest.mark.skip(
        reason="set PARAKEET_RUN_LIVE_PERFORMANCE=1 to run hardware/power-sensitive live performance tests"
    )
    for item in items:
        if "live_performance" in item.keywords:
            item.add_marker(skip_live_performance)
