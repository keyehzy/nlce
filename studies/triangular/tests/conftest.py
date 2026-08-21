"""Shared fixtures for the triangular Bose-Hubbard study.

Every test that touches a cache or a result store is redirected into a
temporary directory, so a test run never reads stale state from a real run and
never writes into the user's caches.
"""

import pytest

from nlce.core.lattice import TRIANGULAR


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Point the geometry/PT cache and the result store at a fresh tmpdir."""
    monkeypatch.setenv("NLCE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("NLCE_RESULTS", str(tmp_path / "data"))
    monkeypatch.delenv("NLCE_REQUIRE_GEOMETRY", raising=False)
    return tmp_path


@pytest.fixture
def tri():
    return TRIANGULAR
