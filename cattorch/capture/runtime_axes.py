"""Variable-length inputs: which axis of each node follows a runtime length, and how."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch

from cattorch.capture.frontend import capture_model, flat_example_inputs
from cattorch.capture.lengths import at_length
from cattorch.capture.normalize import (
    _broadcasts_along, _dynamic_placeholders, _insert, _normalize_graph, _row_separable_axis,
    _user_kernel,
)
from cattorch.capture.op_sets import _NOOP_OPS, _get_shape
from cattorch.errors import UnsupportedModelError
from cattorch.kernels.registry import ELEMENTWISE_OPS, MATMUL_OPS


_RUNTIME_END = 2**63 - 1


def _length_literals(
    model, example_inputs, example_kwargs, dynamic_inputs, captured, items=2,
    protected=frozenset(), varied=None,
):
    """Literal arguments that change when a dynamic input has ``items`` items.

    The graph is traced with one item, where ``x[-1]`` and ``x[0]`` are the
    same slice. A second trace with two items tells them apart. ``varied``
    is the index of the one input to lengthen, the others keeping one item;
    every dynamic input by default. Returns ``{node name: {location:
    value}}``, with the value at ``items`` items, or ``None`` if the trace
    fails or has another structure.
    """

    if isinstance(example_inputs, torch.Tensor):
        example_inputs = (example_inputs,)
    example_inputs = tuple(example_inputs)
    values = list(flat_example_inputs(example_inputs, example_kwargs))
    for index, bound in dynamic_inputs.items():
        axis = bound[3] if len(bound) > 3 else 0
        if index >= len(values) or values[index].shape[axis] != 1:
            return None
        if varied is None or index == varied:
            values[index] = at_length(values[index], axis, items)
    keywords = dict(example_kwargs or {})
    names = [key for key, value in keywords.items() if isinstance(value, torch.Tensor)]
    keywords.update(zip(names, values[len(example_inputs):]))
    try:
        longer = capture_model(
            model, tuple(values[:len(example_inputs)]), example_kwargs=keywords or None,
        )
    except Exception:  # noqa: BLE001 - without a second trace, literals stay as traced
        return None
    _normalize_graph(longer.graph, protected, _dynamic_placeholders(longer, dynamic_inputs))
    first, second = list(captured.graph.nodes), list(longer.graph.nodes)
    if len(first) != len(second) or any(
        (a.op, str(a.target)) != (b.op, str(b.target)) for a, b in zip(first, second)
    ):
        return None
    result: dict[str, dict[tuple, object]] = {}

    def walk(node, a, b, location) -> bool:
        if isinstance(a, torch.fx.Node) or isinstance(b, torch.fx.Node):
            return isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node)
        if isinstance(a, (list, tuple)):
            return (
                isinstance(b, (list, tuple)) and len(a) == len(b)
                and all(walk(node, x, y, (*location, i)) for i, (x, y) in enumerate(zip(a, b)))
            )
        if isinstance(a, (int, float)) and not isinstance(a, bool) and a != b:
            result.setdefault(node.name, {})[location] = b
        return True

    for a, b in zip(first, second):
        if a.op == "call_function" and not (
            walk(a, a.args, b.args, ("args",))
            and walk(a, dict(a.kwargs), dict(b.kwargs), ("kwargs",))
        ):
            return None
    return result


def _reduction(node) -> tuple[str, tuple[int, ...] | None, bool] | None:
    """``(kind, dimensions or None for all, keepdim)`` of a reduction node."""
    target = str(node.target)
    kinds = {
        "aten.sum.dim_IntList": "sum", "aten.sum.default": "sum",
        "aten.mean.dim": "mean", "aten.mean.default": "mean",
        "aten.amax.default": "amax", "aten.amin.default": "amin",
        "aten.prod.dim_int": "prod", "aten.prod.default": "prod",
    }
    if target not in kinds:
        return None
    if target.endswith(".default") and target not in {"aten.amax.default", "aten.amin.default"}:
        return kinds[target], None, False
    raw = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    keepdim = bool(node.args[2] if len(node.args) > 2 else node.kwargs.get("keepdim", False))
    if raw is None or (isinstance(raw, (list, tuple)) and not raw):
        return kinds[target], None, keepdim
    dims = tuple(raw) if isinstance(raw, (list, tuple)) else (raw,)
    return kinds[target], tuple(int(value) for value in dims), keepdim


_REDUCE_ONE = {
    "sum": (torch.ops.aten.sum.dim_IntList, True),
    "mean": (torch.ops.aten.mean.dim, True),
    "amax": (torch.ops.aten.amax.default, True),
    "amin": (torch.ops.aten.amin.default, True),
    "prod": (torch.ops.aten.prod.dim_int, False),
}
_SOFTMAXES = {
    "aten._softmax.default": False, "aten.softmax.int": False,
    "aten._log_softmax.default": True, "aten.log_softmax.int": True,
}


def _mix_runtime_axis(
    node, target, parent, axis, offset, input_shape, output_shape, *,
    graph, runtime, dynamic_axes, dynamic_units, dynamic_offsets, literals, shortest, mark,
) -> bool:
    """Rewrite an operation that mixes values along the runtime axis.

    Reductions, softmax, matmul contraction, ``cat`` and slices along the
    axis become ``cattorch::runtime_*`` operations, whose kernels read the
    extent from the list's length. Returns whether ``node`` was handled.
    """
    dtype = node.meta["val"].dtype
    reshape = torch.ops.aten.reshape.default
    # Fixed items before the runtime axis, as in the [3, n, 5] of
    # [n, 4] @ [3, 4, 5]: each item isn't one contiguous block, so the
    # operation can't run once per item, and runtime kernels that read the
    # layout around the axis from the list's length take it instead.
    inside = math.prod(input_shape[:axis]) != 1
    reduction = _reduction(node)
    if reduction is not None:
        kind, dims, keepdim = reduction
        rank = max(len(input_shape), 1)
        dims = tuple(range(len(input_shape))) if dims is None else tuple(
            sorted({value % rank for value in dims})
        )
        if axis not in dims and inside and not offset and not (
            # The mean kernel takes trailing dimensions after the axis.
            target == "aten.mean.dim" and axis < min(dims)
        ):
            # Reduce the fixed dimensions one at a time, keeping them, then
            # view the result as the operation's.
            kept = list(input_shape)
            last = parent
            for dim in dims:
                kept[dim] = 1
                last = _insert(graph, node, runtime.runtime_reduce.default, (last, dim, kind), kept, dtype)
                mark(last.name, axis, parent.name, 0)
            if not keepdim:
                node.target, node.args, node.kwargs = reshape, (last, list(output_shape)), {}
                mark(node.name, axis - sum(dim < axis for dim in dims), parent.name, 0)
            else:
                node.target, node.args, node.kwargs = torch.ops.aten.alias.default, (last,), {}
                mark(node.name, axis, parent.name, 0)
            return True
        if axis not in dims:
            return False
        kept = list(input_shape)
        kept[axis] = 1
        last = _insert(graph, node, runtime.runtime_reduce.default, (parent, axis, kind), kept, dtype)
        # Other dimensions are static after the runtime one, one at a time.
        operation, listed = _REDUCE_ONE[kind]
        for dim in dims:
            if dim != axis:
                kept[dim] = 1
                last = _insert(graph, node, operation, (last, [dim] if listed else dim, True), kept, dtype)
        node.target, node.args, node.kwargs = reshape, (last, list(output_shape)), {}
        return True
    if target in _SOFTMAXES:
        dim = int(node.args[1]) % len(input_shape)
        if dim != axis and not (inside and dim < axis and not offset):
            return False
        # Along the runtime axis, or along a fixed one before it, whose
        # positions are a runtime number of items apart.
        node.target = runtime.runtime_softmax.default
        node.args, node.kwargs = (parent, dim, _SOFTMAXES[target]), {}
        mark(node.name, axis, parent.name, offset)
        return True
    if (
        target in _RUNTIME_POINTWISE and inside and not offset
        and output_shape == input_shape and len(output_shape) > axis
    ):
        # A fixed operand that repeats along the runtime axis, such as a
        # per-head bias [3, 1, 5] after [n, 4] @ [3, 4, 5]: repeat it to the
        # runtime extent, so the operands line up item for item.
        fixed = [
            value for value in node.all_input_nodes
            if value.name not in dynamic_axes and _broadcasts_along(value, axis, output_shape)
        ]
        if not fixed or any(
            tuple(_get_shape(value)) != output_shape
            for value in node.all_input_nodes if value.name in dynamic_axes
        ):
            return False
        for value in fixed:
            shape = (1,) * (len(output_shape) - len(_get_shape(value))) + tuple(_get_shape(value))
            if shape[axis] != 1:
                return False
        expand = torch.ops.aten.expand.default
        for value in fixed:
            whole = _insert(
                graph, node, expand, (value, list(output_shape)), output_shape,
                value.meta["val"].dtype,
            )
            repeated = _insert(
                graph, node, runtime.runtime_expand.default, (whole, parent, axis),
                output_shape, value.meta["val"].dtype,
            )
            mark(repeated.name, axis, parent.name, 0)
            node.replace_input_with(value, repeated)
        return False
    if target in MATMUL_OPS:
        left, right = node.args[0], node.args[1]
        left_shape, right_shape = _get_shape(left), _get_shape(right)
        left_axis = dynamic_axes.get(left.name)
        right_axis = dynamic_axes.get(right.name)
        contraction = (
            left_axis == len(left_shape) - 1 and right_axis == max(len(right_shape) - 2, 0)
        )
        columns = left_axis is None and len(right_shape) >= 2 and right_axis == len(right_shape) - 1
        if not (contraction or columns):
            return False
        if any(dynamic_units.get(value.name, 1) != 1 for value in (left, right)):
            raise UnsupportedModelError(
                "matmul over a runtime extent folded into another dimension isn't supported"
            )
        batches = [tuple(shape[:-2]) for shape in (left_shape, right_shape) if len(shape) > 2]
        if len(batches) == 2 and batches[0] != batches[1]:
            raise UnsupportedModelError(
                "a matmul over a runtime extent needs operands with the same batch dimensions"
            )
        node.target, node.args, node.kwargs = runtime.runtime_matmul.default, (left, right), {}
        if columns:
            mark(node.name, len(output_shape) - 1, right.name, dynamic_offsets.get(right.name, 0))
        return True
    if target == "aten.cat.default":
        pieces = list(node.args[0])
        dim = int(node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0))
        dim %= len(output_shape)
        if dim != axis or len(pieces) < 2:
            return False
        moving = [piece for piece in pieces if piece.name in dynamic_axes]
        if len(moving) != 1 or dynamic_units.get(moving[0].name, 1) != 1:
            raise UnsupportedModelError(
                "cat along the runtime extent can join one variable-length tensor "
                "with fixed-size ones, not several variable-length tensors"
            )
        (source,) = moving

        def extent(piece):
            return dynamic_offsets.get(source.name, 0) if piece is source else _get_shape(piece)[dim]

        # Joined in pairs; ``extra`` counts the fixed items joined so far,
        # which become the offset once the variable-length piece is in.
        joined, holds, extra = pieces[0], pieces[0] is source, extent(pieces[0])
        for position in range(1, len(pieces)):
            piece = pieces[position]
            holds = holds or piece is source
            extra += extent(piece)
            if position == len(pieces) - 1:
                node.target = runtime.runtime_cat.default
                node.args, node.kwargs = (joined, piece, dim), {}
                mark(node.name, dim, source.name, extra)
                break
            shape = list(_get_shape(joined))
            shape[dim] += _get_shape(piece)[dim]
            joined = _insert(graph, node, runtime.runtime_cat.default, (joined, piece, dim), shape, dtype)
            if holds:
                mark(joined.name, dim, source.name, extra)
        return True
    if target in {"aten.slice.Tensor", "aten.select.int"}:
        if int(node.args[1]) % len(input_shape) != axis:
            return False
        traced = input_shape[axis]

        def place(value, location):
            """``(counts from the end, position)`` for a traced bound."""
            if value is None or value >= _RUNTIME_END:
                return True, 0
            if value < 0:
                return True, value
            if location in literals and literals[location] != value:
                return True, value - traced
            return False, value

        if target == "aten.select.int":
            first_from_end, first = place(int(node.args[2]), ("args", 2))
            last_from_end, last = first_from_end, first + 1
        else:
            start = node.args[2] if len(node.args) > 2 else 0
            end = node.args[3] if len(node.args) > 3 else None
            if start in {0, None} and (end is None or end >= _RUNTIME_END):
                return False
            if (node.args[4] if len(node.args) > 4 else 1) != 1:
                raise UnsupportedModelError(
                    "slicing a runtime extent with a step isn't supported"
                )
            first_from_end, first = place(start or 0, ("args", 2))
            last_from_end, last = place(end, ("args", 3))
        if first_from_end and not last_from_end:
            raise UnsupportedModelError(
                "a slice from the end of a runtime extent to a fixed position isn't supported"
            )
        fewest = shortest(parent.name)
        end = last
        if first_from_end == last_from_end:
            size = end - first
            reach = -first if first_from_end else last
            if reach > traced:
                raise UnsupportedModelError(
                    f"a fixed slice of a runtime extent reaches {reach} items, but the "
                    f"export traces it with {traced}"
                )
            if size <= 0 or reach > fewest:
                raise UnsupportedModelError(
                    f"a fixed slice of a runtime extent reaches {reach} items, but it can "
                    f"hold as few as {fewest}"
                )
            extent = None
        else:
            extent = traced - first + end
            if extent <= 0 or fewest - first + end < 0:
                raise UnsupportedModelError(
                    "slicing the runtime extent leaves no items in the one-item trace; "
                    "it can't follow the length"
                )
        expected = size if extent is None else extent
        sliced_shape = list(input_shape)
        sliced_shape[axis] = expected
        if target == "aten.slice.Tensor" and tuple(sliced_shape) != output_shape:
            raise UnsupportedModelError(
                "a slice of the runtime extent doesn't match its traced shape"
            )
        encoded_end = _RUNTIME_END if last_from_end and last == 0 else last
        args = (parent, axis, first, encoded_end)
        if target == "aten.select.int":
            sliced = _insert(graph, node, runtime.runtime_slice.default, args, sliced_shape, dtype)
            node.target, node.args, node.kwargs = reshape, (sliced, list(output_shape)), {}
        else:
            node.target, node.args, node.kwargs = runtime.runtime_slice.default, args, {}
            if extent is not None:
                mark(node.name, axis, parent.name, offset - first + end)
        return True
    return False


# In-place operations that change a tensor's shape or layout, not its values.
_SHAPE_IN_PLACE = frozenset({
    "t_", "transpose_", "swapdims_", "swapaxes_", "squeeze_", "unsqueeze_",
    "as_strided_", "resize_", "resize_as_", "set_",
})

_ARITHMETIC = {"aten.add.Tensor", "aten.sub.Tensor", "aten.mul.Tensor", "aten.div.Tensor"}


class JointLengthError(UnsupportedModelError):
    """A constant computed from the lengths of several variable-length inputs."""


class _LengthSource(NamedTuple):
    """How one variable-length input changes the graph's literal arguments.

    ``at_two`` and ``at_three`` hold the literals that change when only this
    input has two or three items, as ``_length_literals`` returns them.
    """

    name: str
    placeholder: object
    axis: int
    at_two: dict
    at_three: dict


def _follow_length_literals(node, sources, graph, runtime) -> None:
    """Replace arithmetic constants computed from a length by its runtime value.

    A constant that changes between the traces with one, two and three items
    is rebuilt from ``n``, read from the list's length, when it is ``a + b n``
    (the ``n - 1`` in a variance, ``x.shape[0]`` in a hand-written mean) or
    ``a + b / n`` (``1 / x.shape[0]``). Without a third trace it is taken to
    be ``a + b n``. ``sources`` are the variable-length inputs, each traced
    longer on its own, so each constant is rebuilt from the length of the
    input it depends on; one that depends on several is rejected.
    """
    for position in (0, 1):
        location = ("args", position)
        one = node.args[position] if position < len(node.args) else None
        if isinstance(one, (bool, torch.fx.Node)):
            continue
        changing = [source for source in sources if location in source.at_two.get(node.name, {})]
        if not changing:
            continue
        if len(changing) > 1:
            names = ", ".join(repr(source.name) for source in changing)
            raise JointLengthError(
                f"computes a number from the lengths of {names} together, which "
                "cattorch can't follow: it rebuilds a number computed from one "
                "variable length at run time, not from several. Use one length at "
                "a time (divide by each length separately), or keep the count you "
                "need in a state of its own, such as a buffer the entry point "
                "increments"
            )
        (source,) = changing
        two = source.at_two[node.name][location]
        three = source.at_three.get(node.name, {}).get(location)
        slope = two - one
        # ``a + b / n`` through one and two items.
        scale = 2 * (one - two)
        if three is None or math.isclose(three, one + 2 * slope, rel_tol=1e-9, abs_tol=1e-12):
            reciprocal = False
        elif math.isclose(three, one - scale + scale / 3, rel_tol=1e-9, abs_tol=1e-12):
            reciprocal = True
        else:
            raise UnsupportedModelError(
                f"{node.target} uses a value computed from the variable length that "
                "cattorch can't follow; it follows a + b * n and a + b / n"
            )
        count = _insert(
            graph, node, runtime.runtime_length.default, (source.placeholder, source.axis), (),
            torch.float32,
        )
        if reciprocal:
            count = _insert(
                graph, node, torch.ops.aten.pow.Tensor_Scalar, (count, -1), (), torch.float32,
            )
            factor, constant = scale, one - scale
        else:
            factor, constant = slope, one - slope
        if factor != 1:
            count = _insert(graph, node, torch.ops.aten.mul.Tensor, (count, factor), (), torch.float32)
        if constant:
            count = _insert(
                graph, node, torch.ops.aten.add.Tensor, (count, constant), (), torch.float32,
            )
        arguments = list(node.args)
        arguments[position] = count
        node.args = tuple(arguments)


# Operations whose kernels follow a runtime length on their own, by reading
# the list's length; pointwise ones also broadcast their other operands.
_RUNTIME_ELEMENTWISE = {
    "aten.add.Tensor", "aten.sub.Tensor", "aten.mul.Tensor", "aten.div.Tensor",
    "aten.neg.default", "aten.relu.default", "aten.sigmoid.default",
    "aten.tanh.default", "aten.gelu.default", "aten.silu.default",
    "aten.leaky_relu.default", "aten.elu.default", "aten.pow.Tensor_Scalar",
    "aten.rsqrt.default", "aten.linear.default", "aten.layer_norm.default",
    "aten.native_layer_norm.default", "aten._softmax.default", "aten.softmax.int",
    "aten.mean.dim", "aten.embedding.default",
    # Checks each index it copies, over the whole list.
    "cattorch.check_index.default",
} | ELEMENTWISE_OPS
_RUNTIME_POINTWISE = _RUNTIME_ELEMENTWISE - {
    "aten.linear.default", "aten.layer_norm.default", "aten.native_layer_norm.default",
    "aten._softmax.default", "aten.softmax.int", "aten.mean.dim", "aten.embedding.default",
}
_SHAPE_ONLY = _NOOP_OPS | {"aten.to.dtype", "aten.dropout.default"}


def _follow_runtime_axis(
    node, target, parent, dynamic_parents, axis, unit, offset, input_shape, output_shape, *,
    dynamic_axes, dynamic_units, row_loops, registry, fast, fast_config, runtime,
    literals=None,
) -> tuple[int, int] | None:
    """Where an operation puts its input's runtime axis: ``(axis, unit)``.

    ``unit`` is how many items along the axis make one unit of runtime
    length. Operations that treat items independently are added to
    ``row_loops``; ones that can't follow the axis raise. ``None`` means the
    result has no runtime axis. ``literals`` are the node's arguments that
    change with the length, from a trace at another length.
    """
    if target == "aten.transpose.int":
        left = int(node.args[1]) % len(input_shape)
        right = int(node.args[2]) % len(input_shape)
        if axis == left:
            axis = right
        elif axis == right:
            axis = left
    elif target == "aten.permute.default":
        permutation = [int(value) % len(input_shape) for value in node.args[1]]
        axis = permutation.index(axis)
    elif target == "aten.numpy_T.default":
        axis = len(input_shape) - axis - 1
    elif target in {
        "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default",
        "aten.unflatten.int",
    }:
        if offset or math.prod(input_shape[:axis]) != 1:
            # With fixed items along the axis, or items before it, the
            # view must keep the axis whole, with the same items before
            # and after it.
            before = math.prod(input_shape[:axis])
            after = math.prod(input_shape[axis + 1:])
            axis = next((
                position for position, extent in enumerate(output_shape)
                if extent == input_shape[axis]
                and math.prod(output_shape[:position]) == before
                and math.prod(output_shape[position + 1:]) == after
            ), None)
            if axis is None or unit != 1:
                raise UnsupportedModelError(
                    f"{target} reshapes across a runtime extent that isn't leading"
                )
            return axis, unit
        # One unit of runtime length is the whole traced tensor; a view
        # keeps it as a contiguous block, on a dimension of its own when
        # one fits, or folded into the first dimension that holds it.
        block = math.prod(output_shape)
        candidates = [
            position for position, extent in enumerate(output_shape)
            if extent == 1 and math.prod(output_shape[position + 1:]) == block
        ]
        # Traced with one item, several size-1 dimensions can hold it, as
        # [1] viewed as [1, 1, 1] can. The shape argument traced at another
        # length shows which one grows.
        grown = [
            location[2] for location in (literals or {})
            if len(location) == 3 and location[:2] == ("args", 1)
        ]
        if len(grown) == 1 and grown[0] in candidates:
            axis, unit = grown[0], 1
        elif candidates:
            axis, unit = candidates[-1], 1
        else:
            axis = next(
                (position for position, extent in enumerate(output_shape) if extent != 1), 0,
            )
            unit = output_shape[axis] if output_shape else 1
    elif target == "aten.unsqueeze.default":
        inserted = int(node.args[1]) % len(output_shape)
        if inserted <= axis:
            axis += 1
    elif target in {"aten.squeeze.dim", "aten.squeeze.dims", "aten.squeeze.default"}:
        if target == "aten.squeeze.default":
            candidates = range(len(input_shape))
        elif target == "aten.squeeze.dim":
            candidates = (int(node.args[1]),)
        else:
            candidates = tuple(int(value) for value in node.args[1])
        removed = {
            value % len(input_shape) for value in candidates
            if input_shape[value % len(input_shape)] == 1
        }
        if axis in removed:
            raise UnsupportedModelError("can't squeeze the runtime extent")
        axis -= sum(value < axis for value in removed)
    elif _user_kernel(registry, target, fast, fast_config):
        # A user's kernel may handle only the traced item: it runs once per
        # item, if the operation treats items independently.
        unsplittable = (
            f"the kernel passed for {target} gets a variable-length input "
            "that can't be split into items; read the length from "
            "ctx.inputs[...].dynamic_axis, or export without the kernel"
        )
        if target in _RUNTIME_ELEMENTWISE:
            if offset or any(
                math.prod(_get_shape(value)[:dynamic_axes[value.name]]) != 1
                for value in dynamic_parents
            ):
                raise UnsupportedModelError(unsplittable)
        else:
            separable = _row_separable_axis(node, dynamic_axes, dynamic_units)
            if separable is None:
                raise UnsupportedModelError(unsplittable)
            axis, unit = separable
        row_loops.add(node.name)
    elif target in {
        "aten.conv1d.default", "aten.conv2d.default",
        "aten.max_pool1d.default", "aten.max_pool2d.default",
        "aten.avg_pool1d.default", "aten.avg_pool2d.default",
        "aten.adaptive_avg_pool2d.default",
        "aten.batch_norm.default",
    }:
        if axis != 0:
            raise UnsupportedModelError(
                "convolution and pooling support only a dynamic batch extent"
            )
    elif target in {
        "aten._softmax.default", "aten.softmax.int",
        "aten._log_softmax.default", "aten.log_softmax.int",
    }:
        dimension = int(node.args[1]) % len(input_shape)
        if axis >= dimension or math.prod(input_shape[dimension + 1:]) != 1:
            raise UnsupportedModelError(
                "dynamic softmax requires the runtime extent before a contiguous reduction"
            )
    elif target == "aten.mean.dim":
        raw_dims = node.args[1]
        dims = {
            int(value) % len(input_shape)
            for value in (raw_dims if isinstance(raw_dims, (list, tuple)) else (raw_dims,))
        }
        if axis in dims or axis > min(dims):
            raise UnsupportedModelError(
                "mean can't reduce or move a runtime extent into its reduction geometry"
            )
        axis -= sum(value < axis for value in dims)
    elif target in {"aten.layer_norm.default", "aten.native_layer_norm.default"}:
        normalized_rank = len(node.args[1])
        if axis >= len(input_shape) - normalized_rank:
            raise UnsupportedModelError("layer normalization can't normalize the runtime extent")
    elif target in MATMUL_OPS:
        if len(dynamic_parents) > 1:
            raise UnsupportedModelError(
                "matmul between two tensors that both vary along the runtime extent, "
                "as in self-attention over it, gives two runtime dimensions, which "
                "aren't supported"
            )
        if parent is not node.args[0] or axis == len(input_shape) - 1:
            raise UnsupportedModelError("matmul can't use the runtime extent as a contraction dimension")
        if len(_get_shape(node.args[1])) > 2:
            # The batched kernel takes its batches and rows from the traced
            # shapes.
            raise UnsupportedModelError(
                "matmul with a batched right side can't take a variable-length left "
                "side, except one that varies along its rows with no batch "
                "dimensions of its own, such as [n, 4] @ [3, 4, 5]"
            )
    elif target in {"cattorch.recurrent_scan.default", "cattorch.recurrent_final.default"}:
        if len(dynamic_parents) != 1 or parent is not node.args[0] or axis != 0 or unit != 1:
            raise UnsupportedModelError(
                "a recurrent layer takes a runtime extent only along its sequence"
            )
        if target == "cattorch.recurrent_final.default":
            # The final state has no runtime extent.
            return None
    elif target == "aten.slice.Tensor":
        dimension = int(node.args[1]) % len(input_shape)
        start = int(node.args[2]) if len(node.args) > 2 else 0
        end = node.args[3] if len(node.args) > 3 else None
        if dimension == axis and (start != 0 or end not in {None, _RUNTIME_END}):
            raise UnsupportedModelError("partial slicing of a runtime extent is not supported")
        if output_shape != input_shape:
            # A fixed slice of another dimension.
            size = input_shape[dimension]
            first, last, _ = slice(
                int(node.args[2]) if len(node.args) > 2 and node.args[2] is not None else 0,
                min(int(end), size) if end is not None else size,
            ).indices(size)
            if (node.args[4] if len(node.args) > 4 else 1) != 1:
                raise UnsupportedModelError(
                    "slicing a variable-length tensor with a step isn't supported"
                )
            node.target = runtime.runtime_slice.default
            node.args, node.kwargs = (parent, dimension, first, last), {}
    elif target in _RUNTIME_ELEMENTWISE and not (
        # These kernels size their rows from the list's length.
        target == "aten.linear.default" and dynamic_parents == [node.args[0]]
        and axis < len(input_shape) - 1
        or target == "aten.embedding.default" and dynamic_parents == [node.args[1]]
    ) and (
        any(tuple(_get_shape(value)) != output_shape for value in dynamic_parents)
        # Elementwise kernels size their loop from the first operand.
        or not (node.args and getattr(node.args[0], "name", None) in dynamic_axes)
        or (target in _RUNTIME_POINTWISE and any(
            _broadcasts_along(value, axis, output_shape)
            for value in node.all_input_nodes if value.name not in dynamic_axes
        ))
    ):
        # Broadcasting the runtime-length operand: the kernel's broadcast
        # tables describe one row.
        row_loops.add(node.name)
    elif target not in _SHAPE_ONLY and target not in _RUNTIME_ELEMENTWISE:
        # Any other operation that treats rows independently runs its
        # one-row kernel once per row.
        axis, unit = _row_separable_axis(node, dynamic_axes, dynamic_units) or (None, 1)
        if axis is None:
            raise UnsupportedModelError(
                f"{target} mixes values across the runtime extent, or doesn't "
                "keep it as a dimension of its own, so it can't take a "
                "variable-length input"
            )
        row_loops.add(node.name)
    return axis, unit


@dataclass
class _RuntimeAxes:
    """Where each node's variable-length dimension is, from ``dynamic=`` inputs."""

    axes: dict[str, int]
    bounds: dict[str, tuple[str, int, int]]
    offsets: dict[str, int]
    row_loops: set[str]


def _propagate_runtime_axes(
    captured, nodes, dynamic_inputs, *, model, example_inputs, example_kwargs,
    registry, fast, fast_config,
) -> _RuntimeAxes:
    """Follow each variable-length input through the graph.

    Operations that mix values along the runtime axis are rewritten to
    runtime kernels, ones that treat items independently are marked to run
    once per item, and the rest are rejected.
    """
    from cattorch.models.experts import _expert_family_context

    dynamic_inputs = dynamic_inputs or {}
    placeholders = [
        node for node in nodes
        if node.op == "placeholder" and node.name in captured.user_input_names
    ]
    dynamic_axes: dict[str, int] = {}
    dynamic_bounds: dict[str, tuple[str, int, int]] = {}
    row_loops: set[str] = set()
    # Items along a node's dynamic axis per unit of runtime length: 1, or
    # more once a view folds the length into a larger dimension.
    dynamic_units: dict[str, int] = {}
    for index, bound in dynamic_inputs.items():
        if index >= len(placeholders):
            raise UnsupportedModelError("dynamic input index is outside the captured signature")
        node = placeholders[index]
        # ``(name, minimum, maximum)``, with an optional fourth item for the
        # axis; the leading one by default.
        axis = bound[3] if len(bound) > 3 else 0
        if len(_get_shape(node)) <= axis:
            raise UnsupportedModelError("a dynamic input must have the dynamic dimension")
        dynamic_axes[node.name] = axis
        dynamic_bounds[node.name] = tuple(bound[:3])
    # Items along a node's dynamic axis beyond the runtime length, from a
    # ``cat`` with static tensors along it; a slice can make it negative.
    dynamic_offsets: dict[str, int] = {}
    # Each variable-length input is traced longer on its own, so every
    # literal that changes is attributed to the input whose length it
    # depends on.
    sources: dict[str, _LengthSource] = {}
    protected = registry.replaced_targets(fast=fast, config=fast_config) if dynamic_inputs else ()

    def trace(index, items):
        with _expert_family_context(registry.expert_families):
            return _length_literals(
                model, example_inputs, example_kwargs, dynamic_inputs, captured,
                items=items, protected=protected, varied=index,
            )

    for index, bound in dynamic_inputs.items():
        node = placeholders[index]
        at_two = trace(index, 2) or {}
        # A third trace tells how arithmetic constants depend on the length.
        arithmetic = any(
            str(value.target) in _ARITHMETIC and value.name in at_two for value in nodes
        )
        sources[bound[0]] = _LengthSource(
            bound[0], node, dynamic_axes[node.name], at_two,
            (trace(index, 3) or {}) if arithmetic else {},
        )
    graph = captured.graph
    import cattorch.kernels.ops  # noqa: F401 - registers the runtime operations
    runtime = torch.ops.cattorch

    def mark(name, axis, origin, offset):
        dynamic_axes[name] = axis
        dynamic_bounds[name] = dynamic_bounds[origin]
        if offset:
            dynamic_offsets[name] = offset

    def shortest(name) -> int:
        """The fewest items the runtime axis of ``name`` can hold."""
        return dynamic_bounds[name][1] + dynamic_offsets.get(name, 0)

    for node in nodes:
        if node.op != "call_function":
            continue
        if str(node.target) in _ARITHMETIC:
            _follow_length_literals(node, sources.values(), graph, runtime)
        dynamic_parents = [
            value for value in node.all_input_nodes if value.name in dynamic_axes
        ]
        if not dynamic_parents:
            continue
        origins = {dynamic_bounds[value.name][0] for value in dynamic_parents}
        if len(origins) != 1:
            raise UnsupportedModelError(
                f"{node.target} combines multiple independent runtime extents"
            )
        parent = dynamic_parents[0]
        # Literals that change with the length this operation follows.
        literals = sources[next(iter(origins))].at_two.get(node.name, {})
        axis = dynamic_axes[parent.name]
        unit = dynamic_units.get(parent.name, 1)
        target = str(node.target)
        if not isinstance(node.meta.get("val"), torch.Tensor):
            raise UnsupportedModelError(
                f"{target} returns several tensors from a runtime-length input"
            )
        input_shape = tuple(_get_shape(parent))
        output_shape = tuple(_get_shape(node))
        offset = dynamic_offsets.get(parent.name, 0)
        if unit == 1 and not _user_kernel(registry, target, fast, fast_config) and _mix_runtime_axis(
            node, target, parent, axis, offset, input_shape, output_shape,
            graph=graph, runtime=runtime, dynamic_axes=dynamic_axes,
            dynamic_units=dynamic_units, dynamic_offsets=dynamic_offsets,
            literals=literals, shortest=shortest, mark=mark,
        ):
            continue
        followed = _follow_runtime_axis(
            node, target, parent, dynamic_parents, axis, unit, offset, input_shape,
            output_shape, dynamic_axes=dynamic_axes, dynamic_units=dynamic_units,
            row_loops=row_loops, registry=registry, fast=fast, fast_config=fast_config,
            runtime=runtime, literals=literals,
        )
        if followed is None:
            continue
        axis, unit = followed
        if unit != 1 and math.prod(output_shape[:axis]) != 1:
            raise UnsupportedModelError(
                f"{target} moves a folded runtime extent away from the front"
            )
        if node.name in row_loops and (offset or any(
            math.prod(_get_shape(value)[:dynamic_axes[value.name]]) != 1
            for value in dynamic_parents
        )):
            if offset:
                raise UnsupportedModelError(
                    f"{target} runs once per item of the runtime extent, which needs "
                    "the extent to lead its tensor, without fixed items joined to it"
                )
            raise UnsupportedModelError(
                f"{target} would run once per item of the variable-length dimension, "
                "but fixed dimensions come before it, so its items aren't contiguous. "
                "There, a fixed operand can repeat along that dimension (a per-head "
                "bias after [n, 4] @ [3, 4, 5]), but a variable-length operand can't "
                "be broadcast, and only reductions and softmax can mix values; "
                "transpose the variable-length dimension to the front first"
            )
        mark(node.name, axis, parent.name, offset)
        if unit != 1:
            dynamic_units[node.name] = unit
    nodes = list(graph.nodes)
    for name in captured.user_output_names:
        if dynamic_units.get(name, 1) != 1:
            raise UnsupportedModelError(
                "an output keeps the runtime extent folded into another dimension; "
                "reshape it back so the extent has a dimension of its own"
            )
    return _RuntimeAxes(dynamic_axes, dynamic_bounds, dynamic_offsets, row_loops)
