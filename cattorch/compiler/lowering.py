"""What a per-operation lowering may use of the compiler.

A lowering is a function ``lower_x(c, node, ...)`` that turns one graph node
(or one fused group of them) into kernel instructions: it names the lists the
node reads, builds the kernel's arguments, lays out any weight the kernel
reads in rows and hands the instruction to ``c.emit``. The lowerings live in
``lower_fused`` (fused groups), ``lower_tensor`` (data movement) and
``lower_general`` (one registered kernel per operation); ``_Compiler`` picks
one for each node. ``_Lowering`` is everything they use of it.
"""

from collections import Counter
from typing import Protocol

import torch

from cattorch.capture.graph import _GraphInfo
from cattorch.compiler.scope import ScopeManager
from cattorch.compiler.weight_layout import _StaticStore, _WeightLayout
from cattorch.kernels.api import Argument


class _Lowering(Protocol):
    """The compiler, as its lowerings see it."""

    graph: _GraphInfo
    # Temporary lists: a lowering takes its node's output list here and
    # releases the lists of the values it was the last to read.
    scope: ScopeManager
    # Lists of stored values, and the layout of weights read in rows.
    statics: _StaticStore
    weights: _WeightLayout
    # Every ``T`` list in use, and sizes of lists that are larger than the
    # values of the node they are named for.
    dynamic_lists: set[str]
    logical_sizes: dict[str, int]
    # Operations lowered by an approximate kernel, counted for the result.
    approximate: Counter[str]

    def resolve_name(self, arg_name: str) -> str:
        """The Scratch list holding the graph value ``arg_name``."""
        ...

    def resolve_args(self, node) -> list[str]:
        """A list name for each positional argument of ``node``: the list of
        a graph value, ``C_<value>`` for a constant, ``_none`` for ``None``."""
        ...

    def argument(self, name: str, node) -> Argument:
        """The kernel argument for graph value ``node`` held in list ``name``."""
        ...

    def emit(self, instruction, input_lists, target_list, *, output_row=None) -> None:
        """Add ``instruction``'s blocks to the sprite, reading ``input_lists``
        and writing ``target_list``."""
        ...


def call_arguments(c: _Lowering, node_args, input_lists) -> list[Argument]:
    """Kernel arguments for a call's ``node_args`` held in ``input_lists``:
    graph values, constants and empty (``None``) slots."""
    args = []
    for node_arg, name in zip(node_args, input_lists):
        if node_arg is None:
            args.append(Argument(name, torch.Size([]), value=None))
        elif hasattr(node_arg, "name"):
            args.append(c.argument(name, node_arg))
        else:
            args.append(Argument(name, torch.Size([]), value=node_arg))
    return args
