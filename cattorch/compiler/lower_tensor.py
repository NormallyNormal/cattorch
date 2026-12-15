"""Lowerings of data movement: ``cat``, slices, split pieces and static index maps.

None of these reads a weight in rows or has a registered kernel to choose:
each works out, from shapes alone, the runs of items to copy.
"""

import logging
import math
import operator
from collections.abc import Callable

import torch

from cattorch.capture.graph import _GraphInfo, _unsupported_operation
from cattorch.capture.op_sets import _get_shape
from cattorch.compiler.lowering import _Lowering
from cattorch.kernels.api import Argument, _kernel_instruction
from cattorch.kernels.generic import INDEX_MAP_KERNEL, index_map
from cattorch.kernels.registry import INDEX_MAP_OPS
from cattorch.kernels.tensor import CAT_KERNEL, CAT_MULTI_KERNEL, STRIDED_SLICE_KERNEL, copy_instruction

log = logging.getLogger(__name__)


def tensor_lowering(graph: _GraphInfo, node) -> Callable[[_Lowering, object, str], None] | None:
    """The data-movement lowering for ``node``, or ``None`` when the
    operation's registered kernel runs it."""
    aten_op = str(node.target)
    if aten_op == "aten.cat.default":
        return lower_cat
    if aten_op == "aten.slice.Tensor":
        return lower_slice
    if (
        node.target is operator.getitem
        and hasattr(node.args[0], "name")
        and node.args[0].name in graph.split_meta
    ):
        return lower_split_item
    if aten_op in INDEX_MAP_OPS and not _runtime_gather(graph, node):
        return lower_index_map
    return None


def _runtime_gather(graph: _GraphInfo, node) -> bool:
    """A ``gather`` whose indices are computed at run time."""
    if str(node.target) != "aten.gather.default":
        return False
    index = node.args[2] if len(node.args) > 2 else node.kwargs.get("index")
    name = getattr(index, "name", None)
    while name in graph.aliases:
        name = graph.aliases[name]
    return name is not None and not isinstance(
        graph.resolve_weight(name),
        torch.Tensor,
    )


def is_full_slice(node) -> bool:
    """True if the slice covers the full dimension (i.e. is a no-op)."""
    dim = node.args[1] if len(node.args) > 1 else 0
    start = node.args[2] if len(node.args) > 2 else 0
    end = node.args[3] if len(node.args) > 3 else None
    step = node.args[4] if len(node.args) > 4 else 1
    input_shape = _get_shape(node.args[0])
    if dim < 0:
        dim = len(input_shape) + dim
    dim_size = input_shape[dim]
    start, end, step = slice(start, end, step).indices(dim_size)
    return start == 0 and end == dim_size and step == 1


def lower_index_map(c: _Lowering, node, target_list: str) -> None:
    """Lower a data-movement operation through a static index table."""
    source = node.args[0]

    def static(value):
        if hasattr(value, "name"):
            name = value.name
            while name in c.graph.aliases:
                name = c.graph.aliases[name]
            tensor = c.graph.resolve_weight(name)
            if not isinstance(tensor, torch.Tensor):
                raise _unsupported_operation(
                    node,
                    "only the first argument can vary at runtime",
                )
            # Aliases are views such as reshapes; keep this value's shape.
            return tensor.reshape(_get_shape(value))
        if isinstance(value, (list, tuple)):
            return type(value)(static(entry) for entry in value)
        return value

    if not hasattr(source, "name"):
        raise _unsupported_operation(node, "the first argument must be a tensor")
    if node.name not in c.graph.row_loops and (
        node.name in c.graph.dynamic_axes or source.name in c.graph.dynamic_axes
    ):
        raise _unsupported_operation(
            node,
            "data movement on a runtime extent is not supported",
        )
    try:
        indices, fill = index_map(
            node.target,
            tuple(_get_shape(source)),
            static(tuple(node.args[1:])),
            static(dict(node.kwargs)),
        )
    except ValueError as error:
        raise _unsupported_operation(node, str(error)) from error
    if len(indices) != math.prod(_get_shape(node)):
        raise _unsupported_operation(node, "unexpected output size")
    input_list = c.resolve_name(source.name)
    instruction = INDEX_MAP_KERNEL.instruction_class()(
        INDEX_MAP_KERNEL.target_name,
        target_list,
        c.argument(input_list, source),
    )
    instruction.options = {"indices": indices, "fill": fill}
    c.emit(instruction, [input_list], target_list)


def lower_cat(c: _Lowering, node, target_list: str) -> None:
    """Concatenate two tensors at a time, through temporary lists."""
    tensor_list = node.args[0]
    dim = node.args[1] if len(node.args) > 1 else 0

    resolved = [(c.resolve_name(t.name), _get_shape(t)) for t in tensor_list]
    if dim < 0:
        dim = len(resolved[0][1]) + dim

    if len(resolved) == 1:
        source_list, source_shape = resolved[0]
        instruction = copy_instruction(
            target_list, Argument(source_list, source_shape), chunk=math.prod(source_shape)
        )
        c.emit(instruction, [source_list], target_list)
        return

    if len(resolved) >= 3:
        num_outer = math.prod(resolved[0][1][:dim]) if dim > 0 else 1
        chunks = tuple(math.prod(shape[dim:]) for _, shape in resolved)
        cat_inputs = [lst for lst, _ in resolved]
        cat_args = [Argument(lst, shape) for lst, shape in resolved]
        instruction = _kernel_instruction(
            CAT_MULTI_KERNEL,
            target_list,
            *cat_args,
            options={"outer": num_outer, "chunks": chunks},
        )
        c.emit(instruction, cat_inputs, target_list)
        return

    cur_list, cur_shape = resolved[0]
    accumulator_temp_id = None
    for pair_idx in range(1, len(resolved)):
        next_list, next_shape = resolved[pair_idx]
        is_last = pair_idx == len(resolved) - 1

        if is_last:
            cat_target = target_list
        else:
            temp_id = c.scope.acquire_list()
            cat_target = f"T{temp_id}"
            c.dynamic_lists.add(cat_target)

        num_outer = math.prod(cur_shape[:dim]) if dim > 0 else 1
        chunk_1 = math.prod(cur_shape[dim:])
        chunk_2 = math.prod(next_shape[dim:])
        output_size = math.prod(cur_shape) + math.prod(next_shape)
        c.logical_sizes[cat_target] = max(
            c.logical_sizes.get(cat_target, 0),
            output_size,
        )
        cat_inputs = [cur_list, next_list]

        log.info(
            "cat(dim=%d) [%d/%d] -> %s (%s) (Inputs: %s)",
            dim,
            pair_idx,
            len(resolved) - 1,
            cat_target,
            node.name,
            cat_inputs,
        )

        # Under a row loop each pair runs once per row: a running result
        # holds that many items per row of the variable-length axis.
        row_axis = c.graph.dynamic_axes.get(node.name) if pair_idx > 1 else None
        cat_args = [
            Argument(cur_list, cur_shape, dynamic_axis=row_axis),
            Argument(next_list, next_shape),
            Argument("C_num_outer", torch.Size([]), value=num_outer),
            Argument("C_chunk_1", torch.Size([]), value=chunk_1),
            Argument("C_chunk_2", torch.Size([]), value=chunk_2),
        ]
        instruction = _kernel_instruction(CAT_KERNEL, cat_target, *cat_args)
        c.emit(instruction, cat_inputs, cat_target, output_row=output_size)

        out_shape = list(cur_shape)
        out_shape[dim] = cur_shape[dim] + next_shape[dim]
        out_shape = torch.Size(out_shape)

        previous_temp_id = accumulator_temp_id
        if not is_last:
            accumulator_temp_id = temp_id
        cur_list, cur_shape = cat_target, out_shape

        if previous_temp_id is not None:
            c.scope.release_list(previous_temp_id)


def lower_slice(c: _Lowering, node, target_list: str) -> None:
    """A slice along one dimension: runs of adjacent items, or strided ones."""
    source = node.args[0]
    dim = node.args[1] if len(node.args) > 1 else 0
    start = node.args[2] if len(node.args) > 2 else 0
    end = node.args[3] if len(node.args) > 3 else None
    step = node.args[4] if len(node.args) > 4 else 1
    input_shape = _get_shape(source)

    if dim < 0:
        dim = len(input_shape) + dim
    dim_size = input_shape[dim]
    start, end, step = slice(start, end, step).indices(dim_size)
    src_list = c.resolve_name(source.name)
    trailing = math.prod(input_shape[dim + 1 :]) if dim + 1 < len(input_shape) else 1
    if step != 1:
        selected = len(range(start, end, step))
        num_rows = math.prod(input_shape[:dim]) if dim > 0 else 1
        row_stride = math.prod(input_shape[dim:])
        input_lists = [src_list]
        args = [
            Argument(src_list, input_shape),
            Argument("C_num_rows", torch.Size([]), value=num_rows),
            Argument("C_selected", torch.Size([]), value=selected),
            Argument("C_trailing", torch.Size([]), value=trailing),
            Argument("C_row_stride", torch.Size([]), value=row_stride),
            Argument("C_offset", torch.Size([]), value=start * trailing),
            Argument("C_step_skip", torch.Size([]), value=(step - 1) * trailing),
        ]
        instruction = _kernel_instruction(STRIDED_SLICE_KERNEL, target_list, *args)
        c.emit(instruction, input_lists, target_list)
        return

    chunk_size = max(0, end - start) * trailing
    num_rows = math.prod(input_shape[:dim]) if dim > 0 else 1
    row_stride = math.prod(input_shape[dim:])
    skip = row_stride - chunk_size
    offset = start * trailing

    input_lists = [src_list]
    log.info(
        "slice(dim=%d, %d:%d) -> %s (%s) (Inputs: %s)",
        dim,
        start,
        end,
        target_list,
        node.name,
        input_lists,
    )

    instruction = copy_instruction(
        target_list,
        Argument(src_list, input_shape),
        chunk=chunk_size,
        rows=num_rows,
        skip=skip,
        offset=offset,
    )
    c.emit(instruction, input_lists, target_list)


def lower_split_item(c: _Lowering, node, target_list: str) -> None:
    """One piece of a ``split`` or ``chunk``, copied from the tensor that was split."""
    split_node = node.args[0]
    chunk_index = node.args[1]
    input_shape, split_size, dim = c.graph.split_meta[split_node.name]

    source_name = c.graph.aliases[split_node.name]
    src_list = c.resolve_name(source_name)

    trailing = math.prod(input_shape[dim + 1 :]) if dim + 1 < len(input_shape) else 1
    row_stride = math.prod(input_shape[dim:])
    if isinstance(split_size, (list, tuple)):
        output_count = len(split_size)
        if chunk_index < 0:
            chunk_index += output_count
        chunk_size = split_size[chunk_index]
        offset = sum(split_size[:chunk_index])
    else:
        dimension_size = input_shape[dim]
        output_count = math.ceil(dimension_size / split_size)
        if chunk_index < 0:
            chunk_index += output_count
        chunk_size = min(
            split_size,
            dimension_size - chunk_index * split_size,
        )
        offset = chunk_index * split_size
    num_rows = math.prod(input_shape[:dim]) if dim > 0 else 1
    chunk_size *= trailing
    offset *= trailing
    skip = row_stride - chunk_size

    input_lists = [src_list]
    log.info(
        "getitem[%d] -> %s (%s) (Inputs: %s)", chunk_index, target_list, node.name, input_lists
    )

    instruction = copy_instruction(
        target_list,
        Argument(src_list, input_shape),
        chunk=chunk_size,
        rows=num_rows,
        skip=skip,
        offset=offset,
    )
    c.emit(instruction, input_lists, target_list)
