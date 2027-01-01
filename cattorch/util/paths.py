"""The one rule for the file an export, project or benchmark writes."""

from __future__ import annotations

import os
from pathlib import Path


# The suffixes cattorch writes. A name that is only one of them names no file.
_SUFFIXES = (".sprite3", ".sb3")


def output_file(
    path, suffix: str, *, parameter: str = "output_path", _check_fs: bool | None = None,
) -> Path:
    """The file ``path`` names, with ``suffix`` appended unless it already ends in it.

    The suffix is compared without regard to case, and other dots stay in the
    name (``net.v2`` → ``net.v2.sprite3``). A path that names no file raises
    ``ValueError`` naming ``parameter``: an empty path, one ending in a
    separator, ``.`` or ``..``, a name that is only a suffix (``.sprite3``,
    which would write a hidden ``.sprite3.sprite3``), or an existing
    directory.
    """
    if isinstance(path, bytes) or not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"{parameter} must be a str or path, not {type(path).__name__}")
    text = os.fspath(path)
    if not isinstance(text, str):
        raise TypeError(f"{parameter} must be a str or path, not {type(text).__name__}")
    separators = tuple(filter(None, (os.sep, os.altsep)))
    last = text
    for separator in separators:
        last = last.rsplit(separator, 1)[-1]
    if last in ("", ".", ".."):
        raise ValueError(f"{parameter} {text!r} doesn't name a file")
    if last.lower() in (*_SUFFIXES, suffix.lower()):
        raise ValueError(
            f"{parameter} {text!r} doesn't name a file, only its extension; give it a "
            f"name, such as 'model{suffix}'"
        )
    if _check_fs is None:
        from cattorch.scratch.finalize import is_capturing_sprite_in_memory

        check_fs = not is_capturing_sprite_in_memory()
    else:
        check_fs = _check_fs
    if check_fs and Path(text).is_dir():
        raise ValueError(f"{parameter} {text!r} is a directory; name a file in it")
    result = Path(text) if Path(text).suffix.lower() == suffix else Path(f"{text}{suffix}")
    if check_fs and result.is_dir():
        raise ValueError(f"{parameter} {str(result)!r} is a directory")
    return result


def input_file(path, suffix: str, *, parameter: str) -> Path:
    """The file to read for a ``path`` the user gave: as an export names it, else as given.

    ``suffix`` is added unless the path ends in it, as ``output_file`` names
    what an export writes, so the ``output_path`` given to an export names
    its file here too. When that file doesn't exist and the path exactly as
    given is a file, that one is read: a renamed file, or one of another
    kind passed by mistake, which the reader can then explain.
    """
    result = output_file(path, suffix, parameter=parameter, _check_fs=True)
    if not result.exists() and Path(path).is_file():
        return Path(path)
    return result
