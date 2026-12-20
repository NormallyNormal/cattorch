"""Fusion matching: the node patterns one fused kernel computes, and the checks of a fusion plan."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass, field
from typing import NamedTuple

import torch

from cattorch.capture.op_sets import _gelu_approximation, _get_shape, _layer_path


class _LinearEpilogue(NamedTuple):
    """A linear and the operations after it that its kernel applies."""

    final: torch.fx.Node  # the last fused node, whose list holds the result
    epilogue: tuple  # ``(operation, operand)`` steps, in order
    chain: tuple  # the fused nodes after the linear


class _CausalScore(NamedTuple):
    """``q @ k.T``, scaled and masked with ``-inf`` above the diagonal."""

    mask: torch.fx.Node  # the ``masked_fill``, whose list holds the scores
    query: torch.fx.Node
    key: torch.fx.Node  # before its transpose
    scale: float
    transposed_key: torch.fx.Node
    scale_node: torch.fx.Node | None


class _QKVProjection(NamedTuple):
    """A combined QKV linear whose output is read as Q, K and V in place."""

    query_heads: int
    kv_heads: int
    query: torch.fx.Node
    key: torch.fx.Node
    value: torch.fx.Node
    query_item: torch.fx.Node
    key_item: torch.fx.Node
    value_item: torch.fx.Node


class _PackedSwiGLU(NamedTuple):
    """A packed gate+up Linear split/sliced into gate and value before SwiGLU."""

    silu: torch.fx.Node
    linear: torch.fx.Node
    split: torch.fx.Node | None
    gate_view: torch.fx.Node
    value_view: torch.fx.Node
    gate_first: bool


@dataclass
class _Fusions:
    """Operations compiled together, filled in by the ``_match_*`` functions.

    ``fused_nodes`` holds the nodes a fusion emits as part of another, so the
    compiler skips them.
    """

    fused_nodes: set[str] = field(default_factory=set)
    linear: dict = field(default_factory=dict)
    paired_swiglu: dict = field(default_factory=dict)
    silu_mul: dict = field(default_factory=dict)
    embedding_add: dict = field(default_factory=dict)
    elementwise: dict = field(default_factory=dict)
    causal_scores: dict = field(default_factory=dict)
    causal_softmaxes: dict = field(default_factory=dict)
    causal_value_matmuls: set[str] = field(default_factory=set)
    causal_value_transposes: dict[str, torch.fx.Node] = field(default_factory=dict)
    qkv_linear: dict = field(default_factory=dict)
    qkv_offsets: dict = field(default_factory=dict)
    #: Operations running a kernel passed to the export, which no fusion
    #: may absorb.
    protected: frozenset[str] = frozenset()

    def allows(self, *nodes) -> bool:
        """Whether a fusion may compile ``nodes`` (``None`` entries skipped)."""
        return not any(
            node is not None and str(node.target) in self.protected for node in nodes
        )


class _FusionRecord(NamedTuple):
    """What one fusion compiles, in terms of graph nodes.

    The kernel runs where ``key`` is in the graph, reads the lists of
    ``operands``, and writes ``writes``'s list. The other ``covered`` nodes
    are absorbed: their values exist only inside the kernel.
    """

    kind: str
    key: torch.fx.Node
    writes: torch.fx.Node
    covered: tuple
    operands: tuple
    # QKV reads its absorbed items through view aliases, which its matcher
    # checks itself.
    direct_readers: bool = True
    # Only dense Linear lowering can consume interleaved weight rows.
    grouped_linear: bool = False

    @property
    def absorbed(self) -> tuple:
        return tuple(node for node in self.covered if node is not self.writes)


def _tensor_nodes(values) -> tuple:
    return tuple(value for value in values if isinstance(value, torch.fx.Node))


def _fusion_records(fusions, by_name) -> tuple[_FusionRecord, ...]:
    """Every fusion ``fusions`` holds, as a ``_FusionRecord``."""
    records = []
    for name, epilogue in fusions.linear.items():
        linear = by_name[name]
        residuals = _tensor_nodes(operand for _, operand in epilogue.epilogue)
        records.append(_FusionRecord(
            "linear", linear, epilogue.final, (linear, *epilogue.chain),
            (*linear.all_input_nodes, *residuals), grouped_linear=True,
        ))
    for name, entry in fusions.paired_swiglu.items():
        multiply = by_name[name]
        if isinstance(entry, _PackedSwiGLU):
            records.append(_FusionRecord(
                "paired SwiGLU",
                multiply,
                multiply,
                _tensor_nodes((
                    multiply, entry.silu, entry.gate_view, entry.value_view,
                    entry.split, entry.linear,
                )),
                tuple(entry.linear.all_input_nodes),
            ))
        else:
            silu, gate, other = entry
            records.append(_FusionRecord(
                "paired SwiGLU", multiply, multiply, (multiply, silu, gate, other),
                (*gate.all_input_nodes, *other.all_input_nodes),
            ))
    for name, (silu, gate, other) in fusions.silu_mul.items():
        multiply = by_name[name]
        records.append(_FusionRecord(
            "SiLU product", multiply, multiply, (multiply, silu), (gate, other),
        ))
    for name, (first, second) in fusions.embedding_add.items():
        add = by_name[name]
        records.append(_FusionRecord(
            "embedding add", add, add, (add, first, second),
            (*first.all_input_nodes, *second.all_input_nodes),
        ))
    for name, chain in fusions.elementwise.items():
        records.append(_FusionRecord(
            "elementwise chain", by_name[name], chain[-1], tuple(chain),
            tuple(dict.fromkeys(
                value for step in chain for value in _tensor_nodes(step.args)
                if value not in chain
            )),
        ))
    for name, score in fusions.causal_scores.items():
        product = by_name[name]
        records.append(_FusionRecord(
            "causal scores", product, score.mask,
            _tensor_nodes((product, score.transposed_key, score.scale_node, score.mask)),
            (score.query, score.key),
        ))
    for name, projection in fusions.qkv_linear.items():
        linear = by_name[name]
        records.append(_FusionRecord(
            "QKV projection", linear, linear,
            (linear, projection.query_item, projection.key_item, projection.value_item),
            tuple(linear.all_input_nodes), direct_readers=False,
        ))
    for name, transposed in fusions.causal_value_transposes.items():
        matmul = by_name[name]
        records.append(_FusionRecord(
            "causal value transpose", matmul, transposed,
            (matmul, transposed), tuple(matmul.all_input_nodes),
        ))
    return tuple(records)


def _check_fusions(records, fused_nodes, aliases) -> None:
    """Raise an internal error unless the fusions compute every value they skip.

    A fusion may absorb a node only if the fusion's own operations are its
    only readers, no fusion's kernel reads a node any fusion absorbed (its
    list is never written), no node is absorbed twice, and every node the
    compiler skips belongs to a fusion that runs.
    """
    def fail(record, problem):
        raise RuntimeError(
            f"cattorch internal error: the {record.kind} fusion at {record.key.name!r} "
            f"{problem}; please report this model"
        )

    def source(node):
        name = node.name
        seen = set()
        while name in aliases and name not in seen:
            seen.add(name)
            name = aliases[name]
        return name

    absorbed: dict[str, _FusionRecord] = {}
    keys: dict[str, _FusionRecord] = {}
    for record in records:
        if record.key.name in keys:
            fail(record, f"compiles at the same node as the {keys[record.key.name].kind} fusion")
        if record.grouped_linear and str(record.key.target) != "aten.linear.default":
            fail(record, "requests grouped Linear weights for a different operation")
        if record.key not in record.covered or record.writes not in record.covered:
            fail(record, "does not cover both its execution point and its output")
        keys[record.key.name] = record
        for node in record.absorbed:
            if node.name in absorbed:
                fail(record, f"absorbs {node.name!r}, which the {absorbed[node.name].kind} "
                             "fusion absorbs too")
            absorbed[node.name] = record
    skipped = set()
    for record in records:
        for operand in record.operands:
            if operand.name in absorbed or source(operand) in absorbed:
                fail(record, f"reads {operand.name!r}, whose value a fusion never writes")
        members = set(record.covered)
        for node in record.absorbed:
            if record.direct_readers and any(user not in members for user in node.users):
                fail(record, f"absorbs {node.name!r}, which is also read elsewhere")
        skipped.update(node.name for node in record.covered if node is not record.key)
    if set(fused_nodes) != skipped:
        names = sorted(set(fused_nodes) ^ skipped)
        raise RuntimeError(
            f"cattorch internal error: the nodes the fusions skip ({', '.join(names)}) "
            "don't match what they compute; please report this model"
        )


def _check_emission_plan(graph, coded, order, shared=frozenset()) -> None:
    """Raise an internal error if emitted code reads a value before it is computed.

    ``coded`` holds every node the compiler emitted code for, and ``order``
    the ones whose code is still in the sprite, in the order it runs.
    ``shared`` holds the nodes the calls of a shared layer compute: all of
    them are computed where the first of them runs. A value counts as
    computed once code writing it has run, or when it is an input, a weight
    or a constant; a node with no code of its own (a view) is available when
    what it reads is.
    """
    by_name = {node.name: node for node in graph.nodes}
    records = {record.key.name: record for record in graph.fusion_records}
    # Values only a fusion's kernel holds: no list of theirs is ever written.
    absorbed = (
        {node.name for record in records.values() for node in record.absorbed}
        | set(graph.fused_nodes)
    ) - {record.writes.name for record in records.values()}
    coded = set(coded)
    computed: set[str] = set()

    def source(name):
        seen = set()
        while name in graph.aliases and name not in seen:
            seen.add(name)
            name = graph.aliases[name]
        return name

    def available(name, seen=frozenset()) -> bool:
        name = source(name)
        if name in computed or name in seen:
            return True
        node = by_name.get(name)
        if node is None or node.op != "call_function":
            return True
        if name in graph.generated_weights or isinstance(graph.resolve_weight(name), torch.Tensor):
            return True
        if name in absorbed or name in coded:
            return False
        return all(available(value.name, seen | {name}) for value in node.all_input_nodes)

    def fail(name, value):
        raise RuntimeError(
            f"cattorch internal error: the code for {name!r} reads {value!r} before "
            "anything computes it; please report this model"
        )

    for name in dict.fromkeys(order):
        if name in shared:
            computed.update(shared)
        record = records.get(name)
        node = by_name.get(name)
        if node is None:
            continue
        reads = record.operands if record is not None else node.all_input_nodes
        for value in reads:
            if not available(value.name):
                fail(name, value.name)
        computed.add(name)
        if record is not None:
            computed.add(record.writes.name)
    for name, _, _ in graph.outputs:
        if not available(name):
            fail("the model's output", name)


def _match_linear_epilogues(fusions, nodes, node_order, generated_weights, dynamic_axes):
    """A linear followed by scalar arithmetic, a residual add or an activation."""
    linear_fusions = fusions.linear
    fused_nodes = fusions.fused_nodes

    scalar_ops = {
        "aten.mul.Tensor": "mul", "aten.div.Tensor": "div",
        "aten.add.Tensor": "add", "aten.sub.Tensor": "sub",
    }
    activation_ops = {
        "aten.relu.default": "relu", "aten.sigmoid.default": "sigmoid",
        "aten.tanh.default": "tanh", "aten.silu.default": "silu",
        "aten.gelu.default": "gelu",
    }
    for node in nodes:
        if (
            node.op != "call_function" or str(node.target) != "aten.linear.default"
            # A folded linear is never compiled, so it can't carry an epilogue.
            or node.name in generated_weights
        ):
            continue
        current = node
        epilogue = []
        chain = []
        while len(current.users) == 1:
            user = next(iter(current.users))
            if user.name in fused_nodes or user.op != "call_function" or not user.args:
                break
            target = str(user.target)
            if target in scalar_ops and (len(user.args) > 2 or user.kwargs):
                break  # ``alpha=`` or ``rounding_mode=``
            if user.args[0] is current and target in scalar_ops and len(user.args) > 1 and not hasattr(user.args[1], "name"):
                operand = user.args[1]
                if not isinstance(operand, (int, float)):
                    break
                if target == "aten.div.Tensor" and operand == 0:
                    break
                epilogue.append((scalar_ops[target], operand))
            elif target == "aten.add.Tensor" and len(user.args) > 1:
                if user.args[0] is current:
                    other = user.args[1]
                elif user.args[1] is current:
                    other = user.args[0]
                else:
                    break
                if (
                    not hasattr(other, "name")
                    or _get_shape(other) != _get_shape(user)
                    # Nor the Linear's output, which the add may broadcast.
                    or _get_shape(current) != _get_shape(user)
                    # A fixed row matches the one-row trace but must be
                    # broadcast at runtime. The epilogue reads item for item.
                    or dynamic_axes.get(other.name) != dynamic_axes.get(user.name)
                    or dynamic_axes.get(current.name) != dynamic_axes.get(user.name)
                    or node_order.get(other.name, -1) >= node_order[node.name]
                    # The linear kernel reads one residual list.
                    or any(operation == "tensor_add" for operation, _ in epilogue)
                ):
                    break
                epilogue.append(("tensor_add", other))
            elif target in activation_ops:
                if user.args[0] is not current:
                    break
                # The fused linear epilogue only implements tanh GELU;
                # exact GELU runs as its own elementwise kernel.
                if target == "aten.gelu.default" and _gelu_approximation(user) != "tanh":
                    break
                # Leave the SiLU to the SiLU-times-tensor fusion below when
                # that fusion takes it.
                if (
                    target == "aten.silu.default"
                    and _silu_product_other(fusions, user, node_order) is not None
                ):
                    break
                epilogue.append((activation_ops[target], None))
                chain.append(user)
                current = user
                break  # Activations terminate the simple expression epilogue.
            else:
                break
            chain.append(user)
            current = user
        if chain and fusions.allows(node, *chain):
            linear_fusions[node.name] = _LinearEpilogue(current, tuple(epilogue), tuple(chain))
            fused_nodes.update(item.name for item in chain)


def _silu_product_other(fusions, node, node_order):
    """For a SiLU the SiLU-times-tensor fusion absorbs, the product's other operand.

    The fusion computes ``silu(gate)`` inside the product's kernel, so the
    SiLU's one reader must be the product, reading it once: in ``s * s`` the
    other operand is the SiLU itself, whose list would never be written. In
    ``silu(a) * silu(b)`` the product absorbs the SiLU that comes first, and
    reads the other one's list.
    """
    other = _silu_product_candidate(fusions, node)
    if other is None:
        return None
    if (
        _silu_product_candidate(fusions, other) is not None
        and node_order[other.name] < node_order[node.name]
    ):
        return None
    return other


def _silu_product_candidate(fusions, node):
    """``_silu_product_other`` before choosing between two SiLU operands."""
    if node.op != "call_function" or str(node.target) != "aten.silu.default":
        return None
    if len(node.users) != 1:
        return None
    multiply = next(iter(node.users))
    if (
        multiply.op != "call_function" or str(multiply.target) != "aten.mul.Tensor"
        or len(multiply.args) != 2 or multiply.kwargs
    ):
        return None
    if multiply.args[0] is node:
        other = multiply.args[1]
    elif multiply.args[1] is node:
        other = multiply.args[0]
    else:
        return None
    if other is node or not hasattr(other, "name") or _get_shape(other) != _get_shape(multiply):
        return None
    gate = node.args[0]
    if not hasattr(gate, "name") or _get_shape(gate) != _get_shape(multiply):
        return None
    if not fusions.allows(node, multiply):
        return None
    return other


def _slice_half_index(node: torch.fx.Node, rank: int, half: int) -> int | None:
    """Return 0 or 1 when ``node`` slices the first or second half along the last axis."""
    if node.op != "call_function" or str(node.target) != "aten.slice.Tensor":
        return None
    dim = int(node.args[1] if len(node.args) > 1 else 0) % rank
    if dim != rank - 1:
        return None
    step = node.args[4] if len(node.args) > 4 else 1
    if step != 1:
        return None
    start = node.args[2] if len(node.args) > 2 else 0
    end = node.args[3] if len(node.args) > 3 else None
    bounds = slice(start, end, 1).indices(2 * half)[:2]
    if bounds == (0, half):
        return 0
    if bounds == (half, 2 * half):
        return 1
    return None


def _match_packed_swiglu(
    fusions,
    silu,
    gate,
    other,
    resolve_weight,
    generated_weights,
    row_loops,
) -> _PackedSwiGLU | None:
    fused_nodes = fusions.fused_nodes
    if gate.name in fused_nodes or other.name in fused_nodes:
        return None
    if len(gate.users) != 1 or len(other.users) != 1:
        return None

    split: torch.fx.Node | None = None
    gate_first = True
    if gate.target is operator.getitem and other.target is operator.getitem:
        split = gate.args[0]
        if (
            split is not other.args[0]
            or not isinstance(split, torch.fx.Node)
            or split.op != "call_function"
            or split.name in fused_nodes
            or len(split.users) != 2
            or {gate.args[1], other.args[1]} != {0, 1}
        ):
            return None
        linear = split.args[0]
        if not isinstance(linear, torch.fx.Node) or len(linear.users) != 1:
            return None
        lin_shape = _get_shape(linear)
        if not lin_shape or lin_shape[-1] % 2 != 0:
            return None
        half = lin_shape[-1] // 2
        if half < 1:
            return None
        dim = int(split.args[2] if len(split.args) > 2 else 0) % len(lin_shape)
        if dim != len(lin_shape) - 1:
            return None
        split_target = str(split.target)
        valid_split = (
            (split_target == "aten.chunk.default" and split.args[1] == 2)
            or (split_target == "aten.split.Tensor" and split.args[1] == half)
            or (split_target == "aten.split_with_sizes.default" and list(split.args[1]) == [half, half])
        )
        if not valid_split:
            return None
        gate_first = gate.args[1] == 0
    else:
        linear = gate.args[0] if gate.args else None
        if not isinstance(linear, torch.fx.Node) or not other.args or other.args[0] is not linear:
            return None
        if len(linear.users) != 2:
            return None
        lin_shape = _get_shape(linear)
        if not lin_shape or lin_shape[-1] % 2 != 0:
            return None
        half = lin_shape[-1] // 2
        if half < 1:
            return None
        idx_g = _slice_half_index(gate, len(lin_shape), half)
        idx_u = _slice_half_index(other, len(lin_shape), half)
        if idx_g is None or idx_u is None or {idx_g, idx_u} != {0, 1}:
            return None
        gate_first = idx_g == 0

    if (
        linear.op != "call_function"
        or str(linear.target) != "aten.linear.default"
        or linear.name in fused_nodes
        or linear.name in fusions.linear
        or linear.name in generated_weights
        or linear.name in row_loops
        or not linear.args
    ):
        return None
    input_shape = _get_shape(linear.args[0])
    if not input_shape:
        return None
    weight_arg = linear.args[1] if len(linear.args) > 1 else None
    weight = resolve_weight(weight_arg.name) if hasattr(weight_arg, "name") else None
    if not isinstance(weight, torch.Tensor) or tuple(weight.shape) != (2 * half, input_shape[-1]):
        return None
    if len(linear.args) > 2 and linear.args[2] is not None:
        bias_arg = linear.args[2]
        bias = resolve_weight(bias_arg.name) if hasattr(bias_arg, "name") else None
        if not isinstance(bias, torch.Tensor) or tuple(bias.shape) != (2 * half,):
            return None
    if not fusions.allows(linear, split, gate, other):
        return None
    return _PackedSwiGLU(silu, linear, split, gate, other, gate_first)


def _match_swiglu(
    fusions, nodes, node_order, resolve_weight=None, generated_weights=frozenset(), row_loops=frozenset(),
):
    """``silu(a) * b``, and paired forms where one input feeds gate and value projections."""
    paired_swiglu_fusions, silu_mul_fusions = fusions.paired_swiglu, fusions.silu_mul
    fused_nodes = fusions.fused_nodes

    for node in nodes:
        other = _silu_product_other(fusions, node, node_order)
        if other is None or node.name in fused_nodes:
            continue
        multiply = next(iter(node.users))
        if multiply.name in silu_mul_fusions or multiply.name in paired_swiglu_fusions:
            continue
        gate = node.args[0]
        if (
            fusions.allows(gate, other)
            and gate.op == "call_function"
            and str(gate.target) == "aten.linear.default"
            and other.op == "call_function"
            and str(other.target) == "aten.linear.default"
            and gate.args[0] is other.args[0]
            and len(gate.users) == 1
            and len(other.users) == 1
        ):
            paired_swiglu_fusions[multiply.name] = (node, gate, other)
            fused_nodes.update((node.name, gate.name, other.name))
        elif resolve_weight is not None and (
            packed := _match_packed_swiglu(
                fusions, node, gate, other, resolve_weight, generated_weights, row_loops,
            )
        ) is not None:
            paired_swiglu_fusions[multiply.name] = packed
            covered = [node.name, packed.linear.name, gate.name, other.name]
            if packed.split is not None:
                covered.append(packed.split.name)
            fused_nodes.update(covered)
        else:
            silu_mul_fusions[multiply.name] = (node, gate, other)
            fused_nodes.add(node.name)


def _match_embedding_adds(fusions, nodes):
    """Two embedding lookups added together, such as token and position."""
    embedding_add_fusions, fused_nodes = fusions.embedding_add, fusions.fused_nodes

    for node in nodes:
        if (
            node.op != "call_function"
            or str(node.target) != "aten.add.Tensor"
            or len(node.args) < 2
        ):
            continue
        first, second = node.args[:2]
        if first is second:
            # ``e + e``: the one lookup is read twice; computed once, it is
            # added to itself by the ordinary kernel.
            continue
        if not all(
            hasattr(value, "name")
            and value.op == "call_function"
            and str(value.target) == "aten.embedding.default"
            and len(value.users) == 1
            for value in (first, second)
        ):
            continue
        if (
            math.prod(_get_shape(first)) != math.prod(_get_shape(node))
            or math.prod(_get_shape(second)) != math.prod(_get_shape(node))
            or math.prod(_get_shape(first.args[1]))
            != math.prod(_get_shape(second.args[1]))
            or _get_shape(first.args[0])[1:] != _get_shape(second.args[0])[1:]
        ):
            continue
        if not fusions.allows(node, first, second):
            continue
        embedding_add_fusions[node.name] = (first, second)
        fused_nodes.update((first.name, second.name))


_UNARY_ARITHMETIC_OPS = frozenset({
    "aten.neg.default",
    "aten.rsqrt.default",
    "aten.sqrt.default",
    "aten.exp.default",
    "aten.log.default",
    "aten.log10.default",
    "aten.abs.default",
    "aten.floor.default",
    "aten.ceil.default",
    "aten.reciprocal.default",
    "aten.sigmoid.default",
    "aten.tanh.default",
    "aten.relu.default",
})
_BINARY_ARITHMETIC_OPS = frozenset({
    "aten.add.Tensor",
    "aten.sub.Tensor",
    "aten.mul.Tensor",
    "aten.div.Tensor",
})


def _can_broadcast_to(arg_shape, output_shape) -> bool:
    if arg_shape is None or len(arg_shape) > len(output_shape):
        return False
    padded = (1,) * (len(output_shape) - len(arg_shape)) + tuple(arg_shape)
    return all(a == b or a == 1 for a, b in zip(padded, output_shape))


def _broadcast_needs_map(arg_shape, output_shape) -> bool:
    arg_shape = tuple(arg_shape)
    output_shape = tuple(output_shape)
    if arg_shape == output_shape or math.prod(arg_shape) == 1:
        return False
    trimmed = arg_shape
    while trimmed and trimmed[0] == 1:
        trimmed = trimmed[1:]
    return not (trimmed and len(trimmed) <= len(output_shape) and trimmed == output_shape[-len(trimmed):])


def _match_elementwise_chains(fusions, nodes, row_loops, dynamic_axes=None, node_order=None):
    from cattorch.scratch.sharding import SCRATCH_LIST_LIMIT

    elementwise_fusions, fused_nodes = fusions.elementwise, fusions.fused_nodes
    linear_fusions, paired_swiglu_fusions = fusions.linear, fusions.paired_swiglu
    silu_mul_fusions, embedding_add_fusions = fusions.silu_mul, fusions.embedding_add
    dynamic_axes = dynamic_axes or {}
    if node_order is None:
        node_order = {node.name: index for index, node in enumerate(nodes)}
    layer_scopes = [_layer_path(node) for node in nodes]

    # Collapse straight-line elementwise chains (including unary math ops and
    # broadcastable operands like [H] on [B, S, H]) into one traversal.  Each
    # intermediate step must have a single reader with a single use of that step
    # so reporter ASTs never duplicate intermediate expressions.  Never cross
    # ``blocks.N`` layer boundaries so layer sharing stays intact.
    arithmetic_ops = _BINARY_ARITHMETIC_OPS | _UNARY_ARITHMETIC_OPS
    claimed = (
        set(fused_nodes)
        | set(linear_fusions)
        | set(paired_swiglu_fusions)
        | set(silu_mul_fusions)
        | set(embedding_add_fusions)
        | set(fusions.causal_scores)
        | set(fusions.causal_softmaxes)
        | set(fusions.causal_value_matmuls)
    )
    for root in nodes:
        if (
            root.name in claimed
            or root.op != "call_function"
            or str(root.target) not in arithmetic_ops
            or root.kwargs
        ):
            continue
        shape = _get_shape(root)
        if not shape:
            continue
        shape_tuple = tuple(shape)
        has_dynamic = root.name in dynamic_axes
        root_scope = layer_scopes[node_order[root.name]]
        chain = []
        current = root
        while (
            current.name not in claimed
            # A row-looped step broadcasts over the runtime extent.
            and current.name not in row_loops
            and current.op == "call_function"
            and str(current.target) in arithmetic_ops
            and not current.kwargs
            and _get_shape(current) == shape
        ):
            tensor_args = [arg for arg in current.args if hasattr(arg, "name")]
            scalar_args = [arg for arg in current.args if not hasattr(arg, "name")]
            target = str(current.target)
            expected_args = 1 if target in _UNARY_ARITHMETIC_OPS else 2
            if len(current.args) != expected_args:
                break
            if any(
                not _can_broadcast_to(_get_shape(arg), shape_tuple)
                or (arg.name in dynamic_axes and _get_shape(arg) != shape)
                or (
                    _broadcast_needs_map(_get_shape(arg), shape_tuple)
                    and (has_dynamic or math.prod(shape_tuple) > SCRATCH_LIST_LIMIT)
                )
                for arg in tensor_args
            ):
                break
            if any(
                not isinstance(arg, (int, float)) or isinstance(arg, bool)
                for arg in scalar_args
            ):
                break
            chain.append(current)
            # ReLU and rsqrt lower with a branch on output, so they only end a chain.
            if target in {"aten.relu.default", "aten.rsqrt.default"} or len(current.users) != 1:
                break
            user = next(iter(current.users))
            if current not in user.args or user.args.count(current) != 1:
                break
            user_index = node_order[user.name]
            if layer_scopes[user_index] != root_scope:
                break
            if root_scope is None and any(
                layer_scopes[i] is not None
                for i in range(node_order[current.name] + 1, user_index)
            ):
                break
            current = user

        if len(chain) < 2 or not fusions.allows(*chain):
            continue
        final = chain[-1]
        elementwise_fusions[final.name] = tuple(chain)
        claimed.update(item.name for item in chain)
        fused_nodes.update(item.name for item in chain[:-1])


def _match_causal_attention(fusions, nodes, aliases, resolve_weight):
    causal_score_fusions, causal_softmaxes = fusions.causal_scores, fusions.causal_softmaxes
    causal_value_matmuls, fused_nodes = fusions.causal_value_matmuls, fusions.fused_nodes

    # Recognize the standard exact causal-attention chain.  The specialized
    # score kernel consumes K before its final transpose, folds the scalar
    # scale and -inf mask, and exposes enough metadata for softmax and A@V to
    # skip the known upper triangle as well.
    def static_tensor(candidate):
        if not hasattr(candidate, "name"):
            return None
        name = candidate.name
        while name in aliases:
            name = aliases[name]
        value = resolve_weight(name)
        return value if isinstance(value, torch.Tensor) else None

    def _is_causal_additive_mask(tensor: torch.Tensor, length: int) -> bool:
        if not tensor.is_floating_point() or tensor.ndim < 2:
            return False
        if any(size != 1 for size in tensor.shape[:-2]) or tuple(tensor.shape[-2:]) != (length, length):
            return False
        view = tensor.reshape(length, length)
        upper = torch.triu(torch.ones((length, length), dtype=torch.bool, device=tensor.device), diagonal=1)
        lower = ~upper
        return bool(torch.all(view[lower] == 0) and torch.all(view[upper] <= -1e9))

    def _causal_mask_node(node):
        target = str(node.target)
        if (
            target == "aten.masked_fill.Scalar"
            and len(node.args) >= 3
            and isinstance(node.args[2], (int, float))
            and not isinstance(node.args[2], bool)
            and float(node.args[2]) <= -1e9
        ):
            mask = static_tensor(node.args[1])
            output_shape = _get_shape(node)
            if (
                mask is None or mask.dtype != torch.bool or mask.ndim != 2
                or len(output_shape) < 3
                or output_shape[-1] != output_shape[-2]
                or tuple(mask.shape) != tuple(output_shape[-2:])
            ):
                return None
            length = output_shape[-1]
            expected_mask = torch.triu(
                torch.ones((length, length), dtype=torch.bool, device=mask.device),
                diagonal=1,
            )
            if not torch.equal(mask, expected_mask):
                return None
            return node.args[0], output_shape, length
        if target == "aten.add.Tensor" and len(node.args) == 2 and not node.kwargs:
            output_shape = _get_shape(node)
            if len(output_shape) < 3 or output_shape[-1] != output_shape[-2]:
                return None
            length = output_shape[-1]
            for score_idx, mask_idx in ((0, 1), (1, 0)):
                mask = static_tensor(node.args[mask_idx])
                if mask is not None and _is_causal_additive_mask(mask, length):
                    return node.args[score_idx], output_shape, length
        return None

    for mask_node in nodes:
        if mask_node.op != "call_function":
            continue
        matched = _causal_mask_node(mask_node)
        if matched is None:
            continue
        score_value, output_shape, length = matched
        if length < 2:
            # A one-token causal mask masks nothing; the generic lowering is
            # exact, while the causal kernels assume a triangle to skip.
            continue

        scale = 1.0
        scale_node = None
        if hasattr(score_value, "name") and score_value.op == "call_function":
            target = str(score_value.target)
            if (
                target in {"aten.mul.Tensor", "aten.div.Tensor"}
                and len(score_value.args) > 1
                and not hasattr(score_value.args[1], "name")
            ):
                operand = score_value.args[1]
                if not isinstance(operand, (int, float)) or operand == 0:
                    continue
                scale = float(operand) if target == "aten.mul.Tensor" else 1.0 / float(operand)
                scale_node = score_value
                score_value = score_value.args[0]
        if (
            not hasattr(score_value, "name")
            or score_value.op != "call_function"
            or str(score_value.target) not in {
                "aten.matmul.default", "aten.mm.default", "aten.bmm.default",
            }
            or len(score_value.users) != 1
        ):
            continue
        qk = score_value
        q, transposed_k = qk.args[:2]
        if (
            scale_node is None
            and hasattr(q, "name") and q.op == "call_function"
            and len(q.users) == 1
            and str(q.target) in {"aten.mul.Tensor", "aten.div.Tensor"}
            and len(q.args) > 1
            and hasattr(q.args[0], "name")
            and not hasattr(q.args[1], "name")
            and isinstance(q.args[1], (int, float))
            and not isinstance(q.args[1], bool)
            and q.args[1] != 0
            and _get_shape(q.args[0]) == _get_shape(q)
        ):
            operand = float(q.args[1])
            scale = operand if str(q.target) == "aten.mul.Tensor" else 1.0 / operand
            scale_node = q
            q = q.args[0]
        if (
            not hasattr(q, "name") or not hasattr(transposed_k, "name")
            or transposed_k.op != "call_function"
            or str(transposed_k.target) != "aten.transpose.int"
            or len(transposed_k.users) != 1
        ):
            continue
        if q is transposed_k:
            # ``t @ t``: the kernel reads ``q``'s list, which the fusion absorbs.
            continue
        k = transposed_k.args[0]
        k_shape = _get_shape(k)
        q_shape = _get_shape(q)
        if (
            len(q_shape) < 3 or len(k_shape) != len(q_shape)
            or q_shape[:-3] != k_shape[:-3]
            or q_shape[-1] != k_shape[-1]
            or q_shape[-2] != length or k_shape[-2] != length
            or k_shape[-3] < 1 or q_shape[-3] % k_shape[-3] != 0
            or _get_shape(qk)[-2:] != torch.Size((length, length))
        ):
            continue
        ndim = len(k_shape)
        dim0 = transposed_k.args[1] % ndim
        dim1 = transposed_k.args[2] % ndim
        if {dim0, dim1} != {ndim - 2, ndim - 1}:
            continue
        if scale_node is not None and len(scale_node.users) != 1:
            continue
        if not fusions.allows(qk, transposed_k, mask_node, scale_node):
            continue

        causal_score_fusions[qk.name] = _CausalScore(
            mask_node, q, k, scale, transposed_k, scale_node,
        )
        fused_nodes.add(mask_node.name)
        fused_nodes.add(transposed_k.name)
        if scale_node is not None:
            fused_nodes.add(scale_node.name)

        for softmax in mask_node.users:
            if (
                softmax.op == "call_function"
                and str(softmax.target) == "aten.softmax.int"
                and softmax.args[0] is mask_node
                and softmax.args[1] in {-1, len(output_shape) - 1}
                and fusions.allows(softmax)
            ):
                causal_softmaxes[softmax.name] = length

    for node in nodes:
        if (
            node.op == "call_function"
            and str(node.target) in {
                "aten.matmul.default", "aten.mm.default", "aten.bmm.default",
            }
            and hasattr(node.args[0], "name")
            and node.args[0].name in causal_softmaxes
            and fusions.allows(node)
        ):
            left_shape = _get_shape(node.args[0])
            right_shape = _get_shape(node.args[1])
            if (
                len(left_shape) >= 3 and len(right_shape) == len(left_shape)
                and left_shape[:-3] == right_shape[:-3]
                and right_shape[-3] >= 1
                and left_shape[-3] % right_shape[-3] == 0
                and left_shape[-1] == right_shape[-2]
            ):
                causal_value_matmuls.add(node.name)
                if len(node.users) == 1 and left_shape[-3] == right_shape[-3]:
                    user = next(iter(node.users))
                    rank = len(left_shape)
                    if (
                        user.op == "call_function"
                        and str(user.target) == "aten.transpose.int"
                        and len(user.args) >= 3
                        and user.args[0] is node
                        and _swaps_heads_and_sequence(user, rank)
                        and user.name not in fused_nodes
                        and user.name not in aliases
                        and fusions.allows(node, user)
                    ):
                        fusions.causal_value_transposes[node.name] = user
                        fused_nodes.add(user.name)


def _swaps_heads_and_sequence(transpose, rank: int) -> bool:
    return {d % rank for d in transpose.args[1:3]} == {rank - 3, rank - 2}


def _only_used_by(node, consumers, aliases, by_name) -> bool:
    """Whether every user of ``node``, through aliasing views, is in ``consumers``."""
    for user in node.users:
        if user in consumers:
            continue
        if user.name in aliases and by_name.get(aliases[user.name]) is not None:
            # A view aliased to ``node``'s list; its own users must qualify.
            if _only_used_by(user, consumers, aliases, by_name):
                continue
        return False
    return True


def _match_qkv(fusions, nodes, aliases):
    causal_score_fusions, causal_softmaxes = fusions.causal_scores, fusions.causal_softmaxes
    causal_value_matmuls, fused_nodes = fusions.causal_value_matmuls, fusions.fused_nodes
    qkv_linear_fusions, qkv_offsets = fusions.qkv_linear, fusions.qkv_offsets

    # Collapse the canonical combined-QKV split/view/transposes into one
    # projection whose output is [Q head-major, K head-major, V head-major].
    # The causal kernels use offsets into that shared list.
    by_name = {node.name: node for node in nodes}

    def alias_source(candidate):
        while hasattr(candidate, "name") and candidate.name in aliases:
            candidate = by_name.get(aliases[candidate.name], candidate)
            if candidate.name not in aliases:
                break
        return candidate

    for qk_name, fusion in causal_score_fusions.items():
        mask_node, q, k = fusion.mask, fusion.query, fusion.key
        # Reordered QKV emission adds outer-loop dispatch.  Official-VM
        # A/B runs show the removed copies pay for that only once the
        # sequence is moderately long.
        if _get_shape(q)[-2] < 16:
            continue
        q_item = alias_source(q.args[0]) if str(q.target) == "aten.transpose.int" else None
        k_item = alias_source(k.args[0]) if str(k.target) == "aten.transpose.int" else None
        if (
            q_item is None or k_item is None
            or q_item.target is not operator.getitem
            or k_item.target is not operator.getitem
            or q_item.args[1] != 0 or k_item.args[1] != 1
            or q_item.args[0] is not k_item.args[0]
        ):
            continue
        split = q_item.args[0]
        softmax = next(
            (candidate for candidate in mask_node.users if candidate.name in causal_softmaxes),
            None,
        )
        value_matmul = next(
            (
                candidate for candidate in nodes
                if candidate.name in causal_value_matmuls
                and softmax is not None and candidate.args[0] is softmax
            ),
            None,
        )
        if value_matmul is None:
            continue
        v = value_matmul.args[1]
        if not hasattr(v, "name") or str(v.target) != "aten.transpose.int":
            continue
        # Equal extents can hide a different permutation. The projection
        # kernel only implements [..., sequence, head, width] -> head-major.
        if not all(_swaps_heads_and_sequence(t, len(_get_shape(t))) for t in (q, k, v)):
            continue
        v_item = alias_source(v.args[0])
        if (
            v_item.target is not operator.getitem
            or v_item.args[1] != 2
            or v_item.args[0] is not split
        ):
            continue
        linear_name = aliases.get(split.name)
        linear = by_name.get(linear_name)
        q_shape = _get_shape(q)
        k_shape = _get_shape(k)
        v_shape = _get_shape(v)
        q_embed = q_shape[-3] * q_shape[-1]
        k_embed = k_shape[-3] * k_shape[-1]
        v_embed = v_shape[-3] * v_shape[-1]
        if (
            linear is None or str(linear.target) != "aten.linear.default"
            or len(linear.users) != 1
            or q_shape[-1] != k_shape[-1] or q_shape[-1] != v_shape[-1]
            or k_shape[-3] != v_shape[-3]
            or _get_shape(linear)[-1] != q_embed + k_embed + v_embed
        ):
            continue
        # The kernel writes [projection head, sequence, width] for one batch
        # item, and Q, K and V are read in place: nothing else may read them.
        if math.prod(q_shape[:-3]) != 1 or not fusions.allows(linear, split, q, k, v):
            continue
        consumers = {
            by_name[qk_name], q, k, v, fusion.transposed_key, value_matmul,
            q_item, k_item, v_item,
        }
        if not all(
            _only_used_by(node, consumers, aliases, by_name)
            for node in (q_item, k_item, v_item, q, k, v, fusion.transposed_key)
        ):
            continue
        q_heads = q_shape[-3]
        kv_heads = k_shape[-3]
        q_size = math.prod(q_shape)
        k_size = math.prod(k_shape)
        qkv_linear_fusions[linear.name] = _QKVProjection(
            q_heads, kv_heads, q, k, v, q_item, k_item, v_item,
        )
        qkv_offsets.update({q.name: 0, k.name: q_size, v.name: q_size + k_size})
        aliases[q.name] = linear.name
        aliases[k.name] = linear.name
        aliases[v.name] = linear.name
        fused_nodes.update((q_item.name, k_item.name, v_item.name))
