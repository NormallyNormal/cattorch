"""Configuration shared by cattorch's Scratch code generators."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from cattorch.errors import warn


_ID_NAMESPACE_RE = re.compile(r"[A-Za-z0-9_-]*\Z")


@dataclass(frozen=True)
class CodegenConfig:
    """Control generated-code size and Scratch identifier names.

    ``target_json_bytes`` is a soft budget used by automatic code generation.
    It is not Scratch's limit: the online editor rejects projects above about
    5 MB (5,000,000 bytes) of expanded JSON when saving, while loading a file
    locally can accept larger projects.

    Compact IDs always begin with ``ct`` so they cannot collide with Scratch's
    fixed toolbox IDs. ``id_namespace`` follows that marker and defaults to a
    random three-character namespace. Set it to exactly three Base64url
    characters for reproducible exports, or to ``""`` for the smallest safe
    IDs when the sprite will not be combined with another generated sprite.

    ``compact_internal_names`` shortens private variable, list, and procedure
    display names. Public model/tokenizer interfaces keep their documented
    names so other sprites can continue to call and inspect them.

    Redundant ``"shadow": false`` block defaults (for non-prototype blocks) are
    always omitted because the official Scratch VM preserves that omission on
    load and save. ``compact_schema`` is deprecated and kept only for backward
    compatibility (``None`` by default; stops working in 2.0).

    ``layer_sharing=True`` factors compatible repeated ``blocks.N`` layers
    into one procedure and banks their weights. Cached generation also
    interleaves equal-width per-layer K/V rows into shared banks. Sharing is
    all or nothing: if any layer doesn't fit, or there are no ``blocks.N``
    layers, the model is exported without it, with a warning that says why
    (in a program, per entry point that has layers; see
    ``docs/code-generation.md``).
    """

    target_json_bytes: int | None = 4 * 1024 * 1024
    unrolling: Literal["auto", "compact", "speed"] = "auto"
    id_namespace: str | None = None
    compact_internal_names: bool = False
    compact_schema: bool | None = None
    layer_sharing: bool = False

    def __post_init__(self) -> None:
        if self.target_json_bytes is not None and (
            isinstance(self.target_json_bytes, bool)
            or not isinstance(self.target_json_bytes, int)
            or self.target_json_bytes <= 0
        ):
            raise ValueError("target_json_bytes must be a positive integer or None")
        if self.unrolling not in {"auto", "compact", "speed"}:
            raise ValueError(
                "unrolling must be 'auto', 'compact', or 'speed', "
                f"got {self.unrolling!r}"
            )
        if self.id_namespace is not None:
            if not isinstance(self.id_namespace, str):
                raise TypeError("id_namespace must be a string or None")
            if _ID_NAMESPACE_RE.fullmatch(self.id_namespace) is None:
                raise ValueError(
                    "id_namespace may contain only Base64url characters "
                    "(A-Z, a-z, 0-9, '-' and '_')"
                )
            if self.id_namespace and len(self.id_namespace) != 3:
                raise ValueError(
                    "id_namespace must contain exactly three Base64url "
                    "characters, or be empty for a single-sprite export"
                )
        if not isinstance(self.compact_internal_names, bool):
            raise TypeError("compact_internal_names must be a bool")
        if self.compact_schema is not None:
            if not isinstance(self.compact_schema, bool):
                raise TypeError("compact_schema must be a bool or None")
            warn(
                "CodegenConfig(compact_schema=...) is deprecated because safe "
                "schema trimming is now always enabled; remove compact_schema= "
                "(it stops working in 2.0).",
                DeprecationWarning,
                stacklevel=3,
            )
        if not isinstance(self.layer_sharing, bool):
            raise TypeError("layer_sharing must be a bool")


__all__ = ["CodegenConfig"]
