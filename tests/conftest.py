import os
import sys

import pytest

# Add project root to sys.path to allow imports from src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


@pytest.fixture(autouse=True)
def _forget_warnings_shown_once():
    """`warn_once` is per process: without this, a warning asserted in one test would be DEBUG in the next."""
    from src.core.console import reset_warned

    reset_warned()
    yield
    reset_warned()
