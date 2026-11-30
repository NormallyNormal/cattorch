"""Checks of argument values that many modules make."""

from __future__ import annotations

from typing import TypeGuard


def is_int(value: object) -> TypeGuard[int]:
    """Whether ``value`` is a whole number given as an ``int``.

    ``True`` and ``False`` are ``int`` to Python, but a flag given where a
    count or an index belongs is a mistake, not a 1 or a 0.
    """
    return isinstance(value, int) and not isinstance(value, bool)


__all__ = ["is_int"]
