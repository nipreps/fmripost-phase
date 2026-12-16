"""Pytest configuration for the doctests in the package."""

import pytest


@pytest.fixture(autouse=True)
def _doctest_chdir(tmp_path, monkeypatch):
    """Run each doctest in a temporary directory, so its files stay out of the repository."""
    monkeypatch.chdir(tmp_path)
