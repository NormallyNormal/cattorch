"""Find the variables, lists and messages a sprite's blocks refer to.

Scratch names data in two places: a block's ``fields`` (``VARIABLE``,
``LIST`` and ``BROADCAST_OPTION``, each ``[name, id]``) and the typed
primitives ``[12, name, id]`` (variable), ``[13, name, id]`` (list) and
``[11, message, id]`` (broadcast), which sit in a block's inputs or, for a
loose reporter, in place of a block. ``remap.py`` rewrites these IDs
wholesale; this module only finds them.
"""

from __future__ import annotations

from collections.abc import Iterator

VARIABLES, LISTS, BROADCASTS = "variables", "lists", "broadcasts"

_PRIMITIVES = {12: VARIABLES, 13: LISTS, 11: BROADCASTS}
_FIELDS = (("VARIABLE", VARIABLES), ("LIST", LISTS), ("BROADCAST_OPTION", BROADCASTS))


def iter_references(blocks: dict) -> Iterator[tuple[str, list, int, dict | None]]:
    """Every variable, list and message reference in ``blocks``, in one pass.

    Yields ``(section, holder, at, block)``. ``section`` is ``"variables"``,
    ``"lists"`` or ``"broadcasts"``, as a target names them. ``holder`` is
    the field or primitive itself, so a caller can rewrite it: the name is
    ``holder[at]`` and the ID ``holder[at + 1]``. ``block`` is the block
    that holds the reference, or ``None`` for a loose reporter.

    Nothing is filtered: an ID may be ``None`` or empty, and callers differ
    in what they make of that.
    """
    for block in blocks.values():
        if not isinstance(block, dict):
            if isinstance(block, list) and len(block) >= 3 and block[0] in _PRIMITIVES:
                yield _PRIMITIVES[block[0]], block, 1, None
            continue
        fields = block.get("fields")
        if fields:
            for key, section in _FIELDS:
                field = fields.get(key)
                if field is not None and len(field) >= 2:
                    yield section, field, 0, block
        for value in block.get("inputs", {}).values():
            if isinstance(value, list):
                for part in value[1:]:
                    if isinstance(part, list) and len(part) >= 3 and part[0] in _PRIMITIVES:
                        yield _PRIMITIVES[part[0]], part, 1, block


__all__ = ["BROADCASTS", "LISTS", "VARIABLES", "iter_references"]
