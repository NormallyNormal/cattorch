"""The parts of a ``project.json`` every project cattorch writes is made of.

``build_project``, ``add_to_project`` and the benchmark projects each decide
what goes on the stage and in the sprites; the stage and sprite targets
themselves, a costume entry, a monitor, the document around the targets and
writing it are the same for all of them and are here. Scratch does not care
about the order of a target's keys, but an unchanged export is byte for byte
what it was, so the order here is part of what these functions promise.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from cattorch.projects.templates import costume_file
from cattorch.scratch.archive import PROJECT_JSON, write_archive
from cattorch.scratch.finalize import online_json_size_warning


def svg_costume(name: str, data: bytes, *, center: tuple[int, int]) -> tuple[dict, str]:
    """A target's costume entry for the SVG ``data``, and the asset's file name."""
    asset = hashlib.md5(data).hexdigest()
    md5ext = f"{asset}.svg"
    return {
        "name": name, "bitmapResolution": 1, "dataFormat": "svg",
        "assetId": asset, "md5ext": md5ext,
        "rotationCenterX": center[0], "rotationCenterY": center[1],
    }, md5ext


def cat_costume(name: str, assets: dict[str, bytes]) -> dict:
    """A costume entry for the costume every cattorch sprite wears, added to ``assets``."""
    data = costume_file().read_bytes()
    costume, md5ext = svg_costume(name, data, center=(48, 50))
    assets[md5ext] = data
    return costume


def _target(is_stage: bool, name: str, costume: dict, layer: int) -> dict:
    return {
        "isStage": is_stage, "name": name, "variables": {}, "lists": {}, "broadcasts": {},
        "blocks": {}, "comments": {}, "currentCostume": 0, "costumes": [costume],
        "sounds": [], "volume": 100, "layerOrder": layer,
    }


def stage_target(backdrop: dict) -> dict:
    """An empty stage wearing the costume entry ``backdrop``."""
    return {
        **_target(True, "Stage", backdrop, 0),
        "tempo": 60, "videoTransparency": 50, "videoState": "on",
        "textToSpeechLanguage": None,
    }


def sprite_target(name: str, costume: dict, *, layer: int, x: int, y: int) -> dict:
    """An empty, visible sprite wearing ``costume`` at ``x``, ``y``."""
    return {
        **_target(False, name, costume, layer),
        "visible": True, "x": x, "y": y, "size": 100, "direction": 90,
        "draggable": False, "rotationStyle": "all around",
    }


def note_comment(text: str) -> dict:
    """A comment on a target's canvas, where a project opened on it shows it."""
    return {
        "blockId": None, "x": -400, "y": -300, "width": 400, "height": 280,
        "minimized": False, "text": text,
    }


def monitor(identifier: str, name: str, value, *, kind: str, x: int, y: int, **extra) -> dict:
    """A stage monitor of the global ``name`` with ID ``identifier``.

    ``kind`` is ``"list"`` or a variable monitor's mode; ``extra`` are a
    monitor's other fields, such as a size or a slider's range.
    """
    is_list = kind == "list"
    return {
        "id": identifier, "mode": kind,
        "opcode": "data_listcontents" if is_list else "data_variable",
        "params": {"LIST" if is_list else "VARIABLE": name},
        "spriteName": None, "value": value,
        "width": 0, "height": 0, "x": x, "y": y, "visible": True, **extra,
    }


def project_document(targets: list[dict], monitors: list[dict]) -> dict:
    """The ``project.json`` document of ``targets``, the stage first."""
    return {
        "targets": targets, "monitors": monitors, "extensions": [],
        "meta": {"semver": "3.0.0", "vm": "0.4.0-cattorch", "agent": "cattorch"},
    }


def write_project(
    path: Path, document: dict, assets: dict[str, bytes], *, subject: str = "project JSON",
) -> str | None:
    """Write a project archive; returns a warning when its JSON, called
    ``subject`` in it, is more than Scratch's website takes."""
    text = write_archive(path, document, assets, PROJECT_JSON)
    return online_json_size_warning(len(text.encode("utf-8")), subject)
