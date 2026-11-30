"""The exports of a fixed corpus must stay byte-identical.

``tests/export_hashes.py`` holds the corpus and the recorded hashes'
tooling; ``python tests/export_hashes.py --diff NAME`` shows what changed in
an entry, and ``--write`` records an intended change.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

import export_hashes


def _groups() -> dict[tuple[str, ...], list[str]]:
    """Corpus entries by the optional packages their output depends on."""
    groups: dict[tuple[str, ...], list[str]] = {}
    for name, entry in export_hashes.CORPUS.items():
        groups.setdefault(entry.needs, []).append(name)
    return groups


@pytest.mark.parametrize("needs", sorted(_groups()), ids=lambda needs: "+".join(needs) or "torch")
def test_exports_match_the_recorded_hashes(needs):
    if (reason := export_hashes.version_mismatch(needs)) is not None:
        pytest.skip(reason)
    # A process of its own: the hash seed and PyTorch's choice of kernels are
    # fixed when the interpreter starts.
    result = subprocess.run(
        [sys.executable, export_hashes.__file__, "--check", *_groups()[needs]],
        cwd=export_hashes.ROOT, env={**os.environ, **export_hashes.ENVIRONMENT},
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


def test_every_recorded_entry_is_in_the_corpus():
    assert sorted(export_hashes.recorded()["exports"]) == sorted(export_hashes.CORPUS)
