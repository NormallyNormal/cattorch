"""What a sprite checks in its input lists before it runs, and the index inputs it checks as it runs."""

import math

import torch

from cattorch.capture.decompositions import INDEX_BOUND_META
from cattorch.capture.graph import _NOOP_OPS, _GraphInfo, _get_shape
from cattorch.errors import UnsupportedModelError
from cattorch.interface import (
    BOOLEANS, NUMBERS, OK, STATUS_VARIABLE, WHOLE_NUMBERS, input_name, item_checks, length_checks,
    shard_checks,
)
from cattorch.scratch.dsl import eq, if_, var


def _kinds_of_items(
    graph: _GraphInfo, flat_inputs,
) -> dict[int, tuple[str | None, tuple[int, int] | None]]:
    """What each input's items must be, by position, and the range of an index.

    Numbers in a floating-point list, whole numbers in an integer one, and,
    for an input the model uses as an index, whole numbers in the range
    every use takes (``_index_bounds``); true or false in a bool list
    (``interface.BOOLEANS``).
    """
    kinds: dict[int, tuple[str | None, tuple[int, int] | None]] = {}
    for index, example in enumerate(flat_inputs):
        if example.is_floating_point():
            kinds[index] = (NUMBERS, None)
        elif example.dtype == torch.bool:
            kinds[index] = (BOOLEANS, None)
        elif example.is_complex():
            kinds[index] = (None, None)
        else:
            kinds[index] = (WHOLE_NUMBERS, _index_bounds(graph, input_name(index)))
    return kinds


def _input_checks(graph: _GraphInfo, layouts, flat_inputs, *, unit_spec=None) -> list[tuple]:
    """What ``cattorch forward`` checks in each input list before it runs.

    The number of items: a fixed list's, or a variable-length list's whole
    rows within its bounds (``unit_spec`` gives them for an export run once
    per item); then the items, as ``_kinds_of_items`` says. Returns one group of
    statements per input.
    """
    groups: list[tuple] = []
    nodes = {graph.input_names[node.name]: node for node in graph.nodes if node.name in graph.input_names}
    kinds = _kinds_of_items(graph, flat_inputs)
    for index, example in enumerate(flat_inputs):
        name = input_name(index)
        node = nodes.get(name)
        shards = [shard.name for shard in layouts[name].shards] if name in layouts else [name]
        statements: list = []
        if unit_spec is not None and index in unit_spec:
            _, minimum, maximum, _ = unit_spec[index]
            width = example.numel()
            statements += length_checks(
                name, width=width, min_items=width * max(minimum, 1),
                max_items=width * maximum, lists=shards,
            )
        elif node is not None and node.name in graph.dynamic_bounds:
            shape = _get_shape(node)
            width = max(math.prod(shape) // max(shape[graph.dynamic_axes[node.name]], 1), 1)
            _, minimum, _ = graph.dynamic_bounds[node.name]
            statements += length_checks(
                name, width=width, min_items=width * max(minimum, 1),
                max_items=graph.runtime_capacity(node.name, shape), lists=shards,
            )
        else:
            statements += length_checks(name, numel=example.numel(), lists=shards)
        if len(shards) > 1:
            # Each shard's own length, after the total's.
            statements.append(if_(eq(var(STATUS_VARIABLE), OK), shard_checks(
                name, shards, layouts[name].shards[0].capacity,
            )))
        items = item_checks(name, *kinds[index], lists=shards)
        if items:
            statements.append(if_(eq(var(STATUS_VARIABLE), OK), items))
        groups.append(tuple(statements))
    return groups


def _input_lists(layouts, flat_inputs) -> list[str]:
    """Every physical list of the inputs, shards included."""
    names = []
    for index in range(len(flat_inputs)):
        name = input_name(index)
        names += [shard.name for shard in layouts[name].shards] if name in layouts else [name]
    return names


def _index_bounds(graph: _GraphInfo, list_name: str = "input") -> tuple[int, int] | None:
    """The range, ``(low, high)``, an input list's items must be in, if it is an index.

    Tracing records it on the input's placeholder for every operation that
    uses the input, whole, as an index (``decompositions._mark_index``): the
    intersection of their ranges. A graph traced from an already-traced one,
    as automatic generation's step is, keeps its embedding lookups, which
    give the rows of the smallest table the input looks up.
    """
    tokens = {name for name, value in graph.input_names.items() if value == list_name}
    bounds: tuple[int, int] | None = None

    def narrow(low: int, high: int) -> None:
        nonlocal bounds
        bounds = (low, high) if bounds is None else (max(bounds[0], low), min(bounds[1], high))

    for node in graph.nodes:
        if node.op == "placeholder" and node.name in tokens:
            recorded = node.meta.get(INDEX_BOUND_META)
            if recorded is not None:
                narrow(*recorded)
        if node.op != "call_function":
            continue
        if (
            str(node.target) == "aten.embedding.default"
            and getattr(node.args[1], "name", None) in tokens
        ):
            narrow(0, int(_get_shape(node.args[0])[0]))
        if (
            node.all_input_nodes
            and node.all_input_nodes[0].name in tokens
            and str(node.target) in _NOOP_OPS | {"aten.to.dtype", "aten._to_copy.default"}
        ):
            tokens.add(node.name)
    return bounds


def _checked_index_inputs(graph: _GraphInfo) -> frozenset[int]:
    """The inputs, by position, that indices checked as the sprite runs come from.

    ``cattorch::check_index`` names the input as ``input_name(position)``,
    in the status it sets.
    """
    return frozenset(
        int(node.args[3]) for node in graph.nodes
        if node.op == "call_function" and str(node.target) == "cattorch.check_index.default"
    )


def refuse_runtime_index_checks(nodes, kind: str, sources=None) -> None:
    """Refuse a generator whose step computes an index from its inputs.

    A generation step can't fail part way: its cache or states would keep
    part of the call. So an index the step computes from the token, such as
    ``table[token // 2]``, which only the running sprite could check
    (``cattorch::check_index``), isn't supported there. ``sources`` names
    the step's inputs by position, the token IDs by default.
    """
    from cattorch.capture.autoregressive import _module_path

    for node in nodes:
        if node.op == "call_function" and str(node.target) == "cattorch.check_index.default":
            path = _module_path(node)
            where = f" in module {path!r}" if path else ""
            source = (sources or {}).get(int(node.args[3]), "the token IDs")
            raise UnsupportedModelError(
                f"a {kind} can't use an index its model computes from {source}{where}: "
                "the sprite would have to check it part way through a step, which "
                "would leave the cache half updated. Index tables with the token IDs "
                "themselves, as an embedding does, or export the model with transpile"
            )


def _vocabulary(graph: _GraphInfo) -> int | None:
    """The token IDs a generation step takes, from 0, if its token is an index."""
    bounds = _index_bounds(graph)
    return None if bounds is None else bounds[1]
