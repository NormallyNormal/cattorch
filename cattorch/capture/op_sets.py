"""Operation-name sets, PyTorch's own decompositions and small FX node helpers. Imports only
torch, so any module can use it."""

from __future__ import annotations

import functools
import re
from typing import Callable

import torch
from torch._decomp import core_aten_decompositions


# ── Op classification ────────────────────────────────────────────────────────

# Ops that change logical shape but don't move data in the flat array
_NOOP_OPS = {
    "aten.view.default",
    "aten.reshape.default",
    "aten._unsafe_view.default",
    "aten.flatten.using_ints",
    "aten.contiguous.default",
    "aten.clone.default",
    "aten.unsqueeze.default",
    "aten.alias.default",
    "aten.detach.default",
    "aten.detach_.default",
    "aten.lift_fresh_copy.default",
    "aten._assert_tensor_metadata.default",
    "aten.unflatten.int",
    "aten.squeeze.dim",
    "aten.squeeze.dims",
    "aten.squeeze.default",
}

# Ops that split a tensor into multiple outputs. The split itself is a no-op;
# each getitem on the result becomes the real copy operation.
_SPLIT_OPS = {
    "aten.split.Tensor",
    "aten.split_with_sizes.default",
    "aten.chunk.default",
}

# Ops that materialise a compile-time constant tensor as a static weight.
_TENSOR_GENERATORS = {
    "aten.arange.default": lambda args: torch.arange(args[0], dtype=torch.float32),
    "aten.arange.start": lambda args: torch.arange(args[0], args[1], dtype=torch.float32),
    "aten.ones.default": lambda args: torch.ones(args[0], dtype=torch.float32),
    "aten.zeros.default": lambda args: torch.zeros(args[0], dtype=torch.float32),
    "aten.full.default": lambda args: torch.full(args[0], args[1], dtype=torch.float32),
}


def _graph_handled_operations() -> frozenset[str]:
    """Operations graph analysis lowers itself, without a registry kernel."""
    return frozenset(
        _NOOP_OPS | _SPLIT_OPS | set(_TENSOR_GENERATORS) | {
            "aten.to.dtype", "aten.dropout.default", "aten.slice.Tensor",
            "aten.cat.default", "aten.ones_like.default", "aten.zeros_like.default",
            "aten.transpose.int", "aten.permute.default", "aten.numpy_T.default",
        }
    )


_CACHED_ATTENTION = "cattorch.cached_attention.default"
_SEQUENCE_ROW = "cattorch.sequence_row.default"
_ANCHORED_ROPE_PAIR = "cattorch.anchored_rope_pair.default"
_ADVANCE_POSITION = "cattorch.advance_position.default"


def _is_value_preserving_cast(source: torch.dtype, target: torch.dtype) -> bool:
    """Whether a conversion leaves every Scratch number unchanged.

    Scratch numbers are doubles, so conversions to a floating type, and from
    bool or integer to integer, keep the stored value. Float-to-integer
    truncation and conversion to bool need a kernel.
    """
    if source == target or target.is_floating_point:
        return True
    if target == torch.bool:
        return source == torch.bool
    return not source.is_floating_point


def _gelu_approximation(node) -> str:
    if len(node.args) > 1:
        return node.args[1]
    return node.kwargs.get("approximate", "none")


def _get_shape(arg) -> torch.Size:
    if hasattr(arg, 'meta') and 'val' in arg.meta:
        return arg.meta['val'].shape
    return torch.Size([])


def _get_dtype(arg) -> torch.dtype | None:
    if hasattr(arg, 'meta') and 'val' in arg.meta:
        return getattr(arg.meta['val'], 'dtype', None)
    return None


def _module_path(node) -> str | None:
    stack = node.meta.get("nn_module_stack", {}) or {}
    return next((entry[0] for entry in reversed(tuple(stack.values())) if entry[0]), None)


def _resolve_operator(name: str):
    """Return the ``OpOverload`` for a dispatcher name like ``aten::outer``."""
    qualified, _, overload = name.partition(".")
    packet_name = qualified.split("::", 1)[1]
    try:
        packet = getattr(torch.ops.aten, packet_name)
        return getattr(packet, overload or "default")
    except (AttributeError, RuntimeError):
        return None


@functools.lru_cache(maxsize=1)
def _available_decompositions() -> dict:
    """Every ATen decomposition PyTorch provides, by operator overload.

    Registered decompositions come first. Composite operations, which PyTorch
    implements in terms of other operations but keeps whole when capturing
    before autograd, decompose through ``OpOverload.decompose``.
    """
    table: dict[torch._ops.OpOverload, Callable] = {}
    for source in (core_aten_decompositions(), torch._decomp.decomposition_table):
        for operator, function in source.items():
            if isinstance(operator, torch._ops.OpOverload):
                table.setdefault(operator, function)
    for name in torch._C._dispatch_get_all_op_names():
        if not name.startswith("aten::") or not torch._C._dispatch_has_kernel_for_dispatch_key(
            name, "CompositeImplicitAutograd",
        ):
            continue
        operator = _resolve_operator(name)
        if operator is not None and operator not in table:
            table[operator] = operator.decompose
    return table


_LAYER_PATH = re.compile(r"(?:^|\.)(?:blocks|layers|layer|h)\.(\d+)(?:\.|$)")


def _layer_path(node) -> tuple[str, int] | None:
    """The layer list a node's module sits in (its outermost), and its index."""
    for entry in reversed(tuple(node.meta.get("nn_module_stack", {}).values())):
        if not entry or not entry[0]:
            continue
        match = _LAYER_PATH.search(entry[0])
        if match:
            return entry[0][:match.start(1) - 1].lstrip("."), int(match.group(1))
    return None
