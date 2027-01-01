"""Shared test fixtures."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest
import torch

import cattorch  # noqa: F401 - loads every module that holds the list limit

if os.environ.get("PYTEST_XDIST_WORKER"):
    # Parallel workers already use every core; PyTorch's own threads on top
    # of them oversubscribe the machine and make the run slower.
    torch.set_num_threads(1)


@pytest.fixture(scope="module")
def scratch_vm():
    """Skip the module's tests unless Node.js and scratch-vm are installed.

    With ``CATTORCH_REQUIRE_VM`` set, as in CI's scratch-vm job, they fail
    instead. A module of scratch-vm tests asks for it with
    ``pytest.mark.usefixtures("scratch_vm")`` in its ``pytestmark``.
    """
    modules = Path(__file__).resolve().parent.parent / "benchmarks" / "node_modules"
    if shutil.which("node") is None or not (modules / "@scratch" / "scratch-vm").is_dir():
        message = "needs Node.js and `npm ci` in benchmarks/"
        if os.environ.get("CATTORCH_REQUIRE_VM"):
            pytest.fail(message)
        pytest.skip(message)


@pytest.fixture
def small_list_limit(monkeypatch):
    """Lower Scratch's 200,000-item list limit to ``limit`` for one test.

    Sharding, banking and storage behave the same at any limit, so a test can
    cross list boundaries with a small model instead of 200,000 values. Every
    loaded cattorch module that imported the limit is patched.
    """

    def apply(limit: int) -> int:
        for name, module in list(sys.modules.items()):
            if not name.startswith("cattorch") or module is None:
                continue
            if hasattr(module, "SCRATCH_LIST_LIMIT"):
                monkeypatch.setattr(module, "SCRATCH_LIST_LIMIT", limit)
        return limit

    return apply


def pytest_configure(config):
    from hypothesis import settings

    settings.register_profile("standard", max_examples=24, derandomize=True, deadline=None)
    settings.register_profile("extended", max_examples=250, deadline=None, print_blob=True)
    settings.load_profile(os.environ.get("CATTORCH_TEST_PROFILE", "standard"))
