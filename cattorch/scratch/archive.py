"""Read and write Scratch archives: ``.sprite3`` and ``.sb3`` zip files.

A ``.sprite3`` holds ``sprite.json`` and a ``.sb3`` holds ``project.json``,
each next to the costume and sound files it names.
"""

from __future__ import annotations

import io
import json
import math
import zipfile
from pathlib import Path

SPRITE_JSON = "sprite.json"
PROJECT_JSON = "project.json"


def json_safe_numbers(value):
    """Replace non-finite numbers with the strings Scratch uses for them.

    Python's ``json`` writes bare ``Infinity`` and ``NaN``, which aren't JSON
    and which the Scratch VM refuses to load. Scratch reads the strings
    ``"Infinity"``, ``"-Infinity"`` and ``"NaN"`` as those numbers wherever
    it expects a number.
    """
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {key: json_safe_numbers(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe_numbers(item) for item in value]
    return value


def dumps(data, **options) -> str:
    """``json.dumps`` that writes strict JSON, with non-finite numbers as strings."""
    return json.dumps(json_safe_numbers(data), allow_nan=False, **options)


def read_archive(path: str | Path, document: str = SPRITE_JSON) -> tuple[dict, dict[str, bytes]]:
    """The archive's JSON document, and its other files by name."""
    with zipfile.ZipFile(path) as archive:
        data = json.loads(archive.read(document))
        assets = {name: archive.read(name) for name in archive.namelist() if name != document}
    return data, assets


def read_user_archive(path, document: str, *, parameter: str) -> dict:
    """``read_json`` of a file the user named, explaining a file of the wrong kind.

    A missing file, a file that isn't a Scratch archive, and an archive of
    the other kind (a project for a sprite, or the reverse) raise
    ``ValueError`` naming ``parameter``.
    """
    kinds = {SPRITE_JSON: "sprite (.sprite3)", PROJECT_JSON: "project (.sb3)"}
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{parameter}: no such file: {str(path)!r}")
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            if document not in names:
                other = next((name for name in kinds if name in names), None)
                found = f"a Scratch {kinds[other]}" if other else "not a Scratch file"
                raise ValueError(
                    f"{parameter} {str(path)!r} is {found}, not a Scratch {kinds[document]}"
                )
            return json.loads(archive.read(document))
    except (zipfile.BadZipFile, json.JSONDecodeError, UnicodeDecodeError):
        raise ValueError(
            f"{parameter} {str(path)!r} is not a Scratch {kinds[document]}"
        ) from None


def read_json(path: str | Path, document: str = SPRITE_JSON) -> dict:
    """Only the archive's JSON document."""
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read(document))


def write_archive_bytes(
    data: dict, assets: dict[str, bytes], document: str = SPRITE_JSON,
) -> tuple[str, bytes]:
    """Serialize ``data`` and ``assets`` to an in-memory zip archive.

    Returns ``(json_text, archive_bytes)``.
    """
    text = dumps(data, separators=(",", ":"))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(document, text)
        for name, content in assets.items():
            archive.writestr(name, content)
    return text, buffer.getvalue()


def write_archive(
    path: str | Path, data: dict, assets: dict[str, bytes], document: str = SPRITE_JSON,
) -> str:
    """Write ``data`` as the archive's compact JSON document, with ``assets``.

    Returns the JSON text, whose size Scratch limits.
    """
    text = dumps(data, separators=(",", ":"))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(document, text)
        for name, content in assets.items():
            archive.writestr(name, content)
    return text


__all__ = [
    "PROJECT_JSON", "SPRITE_JSON", "dumps", "json_safe_numbers", "read_archive", "read_json",
    "read_user_archive", "write_archive", "write_archive_bytes",
]
