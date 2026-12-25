"""Registers the ``live`` marker, so projects that use --strict-markers accept generated tests."""

from __future__ import annotations

from typing import Any


def pytest_configure(config: Any) -> None:
    config.addinivalue_line(
        "markers", "live: calls a real model; runs only if NODEPROOF_LIVE is set"
    )
