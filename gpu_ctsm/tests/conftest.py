"""Require the source checkout for local regression results."""

from pathlib import Path

import pytest


def pytest_sessionstart(session: pytest.Session) -> None:
    import gpu_ctsm

    expected = Path(__file__).resolve().parents[1] / "src" / "gpu_ctsm" / "__init__.py"
    imported = Path(gpu_ctsm.__file__).resolve() if gpu_ctsm.__file__ else None
    if imported != expected:
        raise pytest.UsageError(
            f"Tests require gpu_ctsm from {expected}. Imported {imported}."
        )
