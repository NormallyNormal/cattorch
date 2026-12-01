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
    # cattorch.storage, cattorch.sprite and cattorch.tokenizer were modules in 1.0.0.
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
    # cattorch.tokenizer keeps its public names, and finds the others where they moved.
    from cattorch.tokenizer import added, char_bpe

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from cattorch.tokenizer import BPETokenizer, TEXT_VARIABLE, transpile_tokenizer  # noqa: F401
    assert BPETokenizer is cattorch.BPETokenizer is char_bpe.BPETokenizer
    with pytest.warns(DeprecationWarning, match="cattorch.tokenizer.added._sprite_matching"):
        from cattorch.tokenizer import _sprite_matching
    assert _sprite_matching is added._sprite_matching
    with pytest.raises(ImportError):
        from cattorch.storage import no_such_name  # noqa: F401
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("cattorch.no_such_module")
    # The experimental kernel language keeps its path.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from cattorch.scratch import item, set_var  # noqa: F401


# The public-looking names cattorch/storage.py defined in 1.0.0 that 1.0.1 still has; its
# reference decoder (build_unpack_program and the two helpers only it used) is in the tests.
STORAGE_NAMES = {
    "StorageConfig": "config.storage", "quantized_storage": "config.storage",
    "BASE92_ALPHABET": "storage.codecs", "EncodedList": "storage.codecs",
    "encode_values": "storage.codecs", "group_scales": "storage.codecs",
    "integer_storage_bytes": "storage.codecs", "power_table": "storage.codecs",
    "quantize_codebook_values": "storage.codecs", "quantize_values": "storage.codecs",
    "rounded_values": "storage.codecs",
    "build_decoder_programs": "storage.decoders",
    "build_shared_unpack_program": "storage.decoders",
}


@pytest.mark.parametrize("name", sorted(STORAGE_NAMES))
def test_a_name_of_the_old_storage_module_is_found_where_it_moved(name):
    import cattorch.storage

    home = f"cattorch.{STORAGE_NAMES[name]}"
    with pytest.warns(DeprecationWarning, match=f"cattorch.storage.{name} moved to {home}.{name} "):
        value = getattr(cattorch.storage, name)
    assert value is getattr(importlib.import_module(home), name)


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


def test_every_name_of_1_0_0_is_still_at_its_module_path():
    """``tests/names_1_0_0.json``: each 1.0.0 module's own public-looking names.

    Submodules are internal, but a patch release shouldn't break imports
    that worked. The few unused names 1.0.1 removed are left out of the file.
    """
    import json
    from pathlib import Path

    recorded = json.loads((Path(__file__).parent / "names_1_0_0.json").read_text())
    missing = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for path, names in recorded.items():
            module = importlib.import_module(path)
            missing += [f"{path}.{name}" for name in names if not hasattr(module, name)]
    assert not missing
