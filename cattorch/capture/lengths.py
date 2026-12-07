"""A variable-length input's bounds, and example inputs at another length."""

from __future__ import annotations

import math

import torch

from cattorch.errors import UnsupportedModelError
from cattorch.interface import input_name
from cattorch.util.validation import is_int


def normalize_dynamic(dynamic, flat_inputs, kwarg_names) -> dict[int, tuple[str, int, int, int]]:
    """``{flat input index: (dimension name, minimum, maximum, axis)}``.

    ``dynamic`` maps an input (its position, or the name of a tensor keyword)
    to ``(minimum, maximum)`` for its first dimension, or to
    ``{dimension: (minimum, maximum)}`` for another one.
    """
    if not isinstance(dynamic, dict) or not dynamic:
        raise TypeError("dynamic must be a non-empty dict, such as {0: (1, 64)}")
    positional = len(flat_inputs) - len(kwarg_names)
    result = {}
    for key, bounds in dynamic.items():
        if isinstance(key, str):
            if key not in kwarg_names:
                raise ValueError(f"dynamic names {key!r}, which isn't a tensor keyword input")
            index = positional + kwarg_names.index(key)
        elif is_int(key) and 0 <= key < len(flat_inputs):
            index = key
        else:
            raise ValueError(f"dynamic key {key!r} is not an input position or keyword name")
        value = flat_inputs[index]
        if isinstance(bounds, dict):
            if len(bounds) != 1:
                raise ValueError("each input can have one dynamic dimension")
            ((axis, bounds),) = bounds.items()
        else:
            axis = 0
        if not is_int(axis) or not 0 <= axis < value.ndim:
            raise ValueError(f"input {key!r} has no dimension {axis!r}")
        if math.prod(value.shape[:axis]) != 1:
            raise ValueError(
                f"input {key!r}'s dynamic dimension {axis} must come after dimensions of size 1"
            )
        if (
            not isinstance(bounds, tuple) or len(bounds) != 2
            or any(not is_int(item) for item in bounds)
            or not 1 <= bounds[0] <= bounds[1]
        ):
            raise ValueError(f"dynamic bounds for {key!r} must be (minimum, maximum) with 1 <= minimum <= maximum")
        name = input_name(index)
        result[index] = (name, bounds[0], bounds[1], axis)
    if len(result) > 1:
        raise UnsupportedModelError(
            "only one input can have a dynamic dimension; several independent "
            "lengths aren't supported yet"
        )
    return result


def at_length(value: torch.Tensor, axis: int, length: int) -> torch.Tensor:
    """``value`` with ``length`` items along ``axis``, repeating its rows."""
    rows = value.shape[axis]
    if rows == 0:
        raise ValueError("a dynamic example input needs at least one row")
    index = torch.arange(length) % rows
    return value.index_select(axis, index)


def varied_at_length(value: torch.Tensor, axis: int, length: int, seed: int = 0) -> torch.Tensor:
    """``value`` with ``length`` items along ``axis`` that differ from each other.

    Repeated rows would hide an operation that mixes items, such as a sort.
    Floats are drawn from the example's own values, and integers from the
    range it uses, so inputs stay in the range the model expects, and token
    IDs stay valid.
    """
    generator = torch.Generator().manual_seed(seed + length)
    repeated = at_length(value, axis, length)
    if value.dtype == torch.bool:
        return torch.rand(repeated.shape, generator=generator) > 0.5
    if value.is_floating_point():
        pool = value.flatten().unique()
        if pool.numel() == 1:
            # One value: vary it by its own size.
            scale = abs(float(pool[0])) or 1.0
            noise = torch.randn(repeated.shape, generator=generator, dtype=value.dtype)
            return pool[0] + 0.1 * scale * noise
        picks = torch.randint(0, pool.numel(), repeated.shape, generator=generator)
        return pool[picks]
    low, high = int(value.min()), int(value.max())
    if low == high:
        low = 0 if high > 0 else low
    return torch.randint(low, high + 1, repeated.shape, generator=generator, dtype=value.dtype)
