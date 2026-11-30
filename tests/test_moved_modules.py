"""Modules cattorch 1.0.1 moved into subpackages stay importable by their 1.0.0 paths."""

from __future__ import annotations

import importlib
import pkgutil
import subprocess
import sys
import warnings

import pytest

import cattorch
from cattorch._compat import MOVED


@pytest.mark.parametrize("old", sorted(MOVED))
def test_a_moved_module_imports_by_its_old_path_with_a_warning(old):
    new = importlib.import_module(f"cattorch.{MOVED[old]}")
    sys.modules.pop(f"cattorch.{old}", None)
    with pytest.warns(DeprecationWarning, match=f"cattorch.{MOVED[old]} in cattorch 1.0.1"):
        module = importlib.import_module(f"cattorch.{old}")
    assert module is new


def test_modules_that_became_packages_keep_their_names():
    # cattorch.storage and cattorch.sprite were modules in 1.0.0.
    from cattorch.sprite import assemble
    from cattorch.storage import codecs

    with pytest.warns(DeprecationWarning, match="cattorch.config.storage.StorageConfig"):
        from cattorch.storage import StorageConfig
    assert StorageConfig is cattorch.StorageConfig
    with pytest.warns(DeprecationWarning, match="cattorch.storage.codecs.encode_values"):
        from cattorch.storage import encode_values
    assert encode_values is codecs.encode_values
    with pytest.warns(DeprecationWarning, match="cattorch.sprite.assemble"):
        from cattorch.sprite import _remove_unused
    assert _remove_unused is assemble._remove_unused
    with pytest.raises(ImportError):
        from cattorch.storage import no_such_name  # noqa: F401
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("cattorch.no_such_module")
    # The experimental kernel language keeps its path.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from cattorch.scratch import item, set_var  # noqa: F401


def test_cattorch_itself_uses_no_old_path():
    names = [
        module.name for module in pkgutil.walk_packages(cattorch.__path__, "cattorch.")
        if not module.name.endswith("__main__")
    ]
    assert len(names) > 80
    code = "import importlib\n" + "".join(f"importlib.import_module({name!r})\n" for name in names)
    done = subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c", code],
        capture_output=True, text=True,
    )
    assert done.returncode == 0, done.stderr[-2000:]
