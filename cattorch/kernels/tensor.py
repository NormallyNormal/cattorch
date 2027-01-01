"""Embedding, layout, masking, concatenation, and slicing kernels."""

import math

import torch

from cattorch.kernels.api import Argument, Kernel, KernelContext, _kernel_instruction
from cattorch.scratch.sharding import SCRATCH_LIST_LIMIT
from cattorch.scratch.dsl import (
    add,
    append,
    change_var,
    clear,
    div,
    eq,
    for_each,
    if_else,
    item,
    length,
    lt,
    mathop,
    mod,
    mul,
    repeat,
    set_var,
    sub,
    var,
)
from cattorch.kernels.common import (
    _broadcast_index,
    _chunked_index_statements,
    _static_unrolled_repeat,
    _unrolled_copy_statements,
)


def _token_count(tokens):
    # A runtime-length token list sets the count when the code runs.
    return length(tokens.list) if tokens.dynamic_axis is not None else tokens.numel


def _weight_start(token, width: int, interleaved: bool):
    """The first list position of ``token``'s embedding row.

    An interleaved table, shared with a tied output head, stores four rows
    side by side.
    """
    if not interleaved:
        return add(mul(token, width), 1)
    return add(add(mul(mathop("floor", div(token, 4)), 4 * width), mod(token, 4)), 1)


def _emit_embedding(ctx: KernelContext):
    """Embedding lookup that computes the weight-row offset once per token.

    ``ctx.options["interleaved_weight"]`` says the table is interleaved.
    """
    weight, tokens = ctx.inputs["weight"], ctx.inputs["indices"]
    interleaved = bool(ctx.options.get("interleaved_weight"))
    width = weight.shape[1]
    token, weight_index = ctx.temp_var("token"), ctx.temp_var("weight_index")
    out = ctx.output.list
    step = 4 if interleaved else 1
    row_copy = _chunked_index_statements(
        width,
        lambda offset: (
            append(out, item(weight.list, add(var(weight_index), offset * step) if offset else var(weight_index))),
        ),
        advances=lambda n: (change_var(weight_index, n * step),),
    )
    return (
        clear(out),
        set_var(token, 1),
        repeat(_token_count(tokens), (
            set_var(weight_index, _weight_start(item(tokens.list, var(token)), width, interleaved)),
            *row_copy,
            change_var(token, 1),
        )),
    )


EMBEDDING_KERNEL = Kernel("aten.embedding.default", _emit_embedding, name="embedding_optimized")


def _emit_embedding_shard_tree(token_expr, shards, emit_row, row_offset: int = 0):
    """Balanced binary ``if/else`` tree picking the row shard containing ``token_expr``."""
    if len(shards) == 1:
        shard = shards[0]
        local_token = sub(token_expr, row_offset) if row_offset else token_expr
        return emit_row(shard.list, local_token)
    mid = len(shards) // 2
    split = row_offset + sum(shard.shape[0] for shard in shards[:mid])
    return (
        if_else(
            lt(token_expr, split),
            _emit_embedding_shard_tree(token_expr, shards[:mid], emit_row, row_offset),
            _emit_embedding_shard_tree(token_expr, shards[mid:], emit_row, split),
        ),
    )


def _emit_sharded_embedding(ctx: KernelContext):
    """Embedding lookup over whole-row shards with binary-tree dispatch per token.

    Arguments are the row shards followed by the token indices tensor.
    ``ctx.options["interleaved_weight"]`` says each shard uses the four-row
    interleaved layout shared with a tied grouped output head.
    """
    names = ctx.argument_names
    shards = [ctx.inputs[name] for name in names[:-1]]
    tokens = ctx.inputs[names[-1]]
    interleaved = bool(ctx.options.get("interleaved_weight"))
    width = shards[0].shape[1]
    token = ctx.temp_var("token")
    token_id = ctx.temp_var("token_id")
    weight_index = ctx.temp_var("weight_index")
    out = ctx.output.list
    step = 4 if interleaved else 1
    compact_loop = len(shards) > 4

    def emit_row(shard_list: str, local_token):
        if compact_loop:
            row_copy = (
                repeat(width, (
                    append(out, item(shard_list, var(weight_index))),
                    change_var(weight_index, step),
                )),
            )
        else:
            row_copy = _chunked_index_statements(
                width,
                lambda offset: (
                    append(out, item(
                        shard_list,
                        add(var(weight_index), offset * step) if offset else var(weight_index),
                    )),
                ),
                advances=lambda n: (change_var(weight_index, n * step),),
            )
        return (
            set_var(weight_index, _weight_start(local_token, width, interleaved)),
            *row_copy,
        )

    dispatch = _emit_embedding_shard_tree(var(token_id), shards, emit_row)
    return (
        clear(out),
        set_var(token, 1),
        repeat(_token_count(tokens), (
            set_var(token_id, item(tokens.list, var(token))),
            *dispatch,
            change_var(token, 1),
        )),
    )


SHARDED_EMBEDDING_KERNEL = Kernel(
    "cattorch.sharded_embedding", _emit_sharded_embedding, name="sharded_embedding_optimized",
)


def _emit_embedding_add(ctx: KernelContext):
    """Fuse two equal-width embedding lookups and their elementwise add.

    ``ctx.options["interleaved_sides"]`` says which tables are interleaved.
    """
    first_table, first_tokens = ctx.inputs["first_weight"], ctx.inputs["first_indices"]
    second_table, second_tokens = ctx.inputs["second_weight"], ctx.inputs["second_indices"]
    interleaved = ctx.options.get("interleaved_sides", (False, False))
    width = first_table.shape[1]
    token = ctx.temp_var("token")
    first, second = ctx.temp_var("first_weight"), ctx.temp_var("second_weight")
    out = ctx.output.list
    step0 = 4 if interleaved[0] else 1
    step1 = 4 if interleaved[1] else 1
    row_add = _chunked_index_statements(
        width,
        lambda offset: (
            append(out, add(
                item(first_table.list, add(var(first), offset * step0) if offset else var(first)),
                item(second_table.list, add(var(second), offset * step1) if offset else var(second)),
            )),
        ),
        advances=lambda n: (change_var(first, n * step0), change_var(second, n * step1)),
    )
    return (
        clear(out),
        set_var(token, 1),
        repeat(_token_count(first_tokens), (
            set_var(first, _weight_start(item(first_tokens.list, var(token)), width, interleaved[0])),
            set_var(second, _weight_start(
                item(second_tokens.list, var(token)), width, interleaved[1],
            )),
            *row_add,
            change_var(token, 1),
        )),
    )


EMBEDDING_ADD_KERNEL = Kernel(
    "cattorch.embedding_add", _emit_embedding_add, name="embedding_add_optimized",
    arguments=("first_weight", "first_indices", "second_weight", "second_indices"),
)


def _permutation(ctx: KernelContext, rank: int) -> list[int]:
    if ctx.target == "aten.numpy_T.default":
        return list(reversed(range(rank)))
    if ctx.target == "aten.transpose.int":
        dim0, dim1 = ctx.scalars["dim0"] % rank, ctx.scalars["dim1"] % rank
        permutation = list(range(rank))
        permutation[dim0], permutation[dim1] = permutation[dim1], permutation[dim0]
        return permutation
    if ctx.target == "aten.permute.default":
        return [dim % rank for dim in ctx.scalars["dims"]]
    raise NotImplementedError(ctx.target)


def _computed_input_index(source, permutation, index):
    """The input position of output position ``index``, from strides.

    For a runtime-length input, the extent of its runtime axis comes from
    the list's length.
    """
    input_shape = list(source.shape)
    if source.dynamic_axis is not None:
        static_width = math.prod(
            extent for axis, extent in enumerate(input_shape) if axis != source.dynamic_axis
        )
        input_shape[source.dynamic_axis] = div(length(source.list), static_width)
    output_shape = [input_shape[axis] for axis in permutation]

    def product(values):
        result = 1
        for value in values:
            result = mul(result, value)
        return result

    flat = sub(var(index), 1)
    input_index = 0
    for output_axis, input_axis in enumerate(permutation):
        coordinate = mod(
            mathop("floor", div(flat, product(output_shape[output_axis + 1:]))),
            output_shape[output_axis],
        )
        input_index = add(input_index, mul(coordinate, product(input_shape[input_axis + 1:])))
    return add(input_index, 1)


def _emit_transpose(ctx: KernelContext):
    """Transpose by appending in output order.

    A static input of at most one Scratch list reads through a table of
    input positions; otherwise each position is computed from strides.
    """
    source = ctx.inputs["self"]
    permutation = _permutation(ctx, len(source.shape))
    index = ctx.temp_var("index")
    out = ctx.output.list
    trailing = 0
    while trailing < len(permutation) and permutation[len(permutation) - 1 - trailing] == len(permutation) - 1 - trailing:
        trailing += 1
    block_size = math.prod(source.shape[len(permutation) - trailing:]) if trailing else 1
    if source.dynamic_axis is None and block_size >= 4 and (source.numel // block_size) <= SCRATCH_LIST_LIMIT:
        outer_shape = source.shape[:len(permutation) - trailing]
        outer_perm = permutation[:len(permutation) - trailing]
        outer_count = source.numel // block_size
        order = torch.arange(outer_count).reshape(outer_shape).permute(outer_perm).flatten()
        table = ctx.static_list("_transpose_input_order", (order * block_size + 1).tolist())
        src_index = ctx.temp_var("transpose_src")
        block_copy = _unrolled_copy_statements(
            source.list,
            src_index,
            block_size,
            destination=out,
        )
        return (
            clear(out),
            set_var(index, 1),
            repeat(outer_count, (
                set_var(src_index, item(table, var(index))),
                *block_copy,
                change_var(index, 1),
            )),
        )
    if source.dynamic_axis is None and source.numel <= SCRATCH_LIST_LIMIT:
        order = torch.arange(source.numel).reshape(source.shape).permute(permutation).flatten() + 1
        table = ctx.static_list("_transpose_input_order", order.tolist())
        return (
            clear(out),
            set_var(index, 1),
            *_static_unrolled_repeat(source.numel, (
                append(out, item(source.list, item(table, var(index)))),
                change_var(index, 1),
            )),
        )
    total = length(source.list) if source.dynamic_axis is not None else source.numel
    return (
        clear(out),
        set_var(index, 1),
        repeat(total, (
            append(out, item(source.list, _computed_input_index(source, permutation, index))),
            change_var(index, 1),
        )),
    )


TRANSPOSE_KERNELS = tuple(
    Kernel(target, _emit_transpose, name="transpose_optimized")
    for target in ("aten.numpy_T.default", "aten.transpose.int", "aten.permute.default")
)


def _emit_masked_fill(ctx: KernelContext):
    """Masked fill specialized to avoid broadcasting math when shapes match."""
    source, mask = ctx.inputs["self"], ctx.inputs["mask"]
    index = ctx.temp_var("index")
    mask_index, mask_map = _broadcast_index(
        mask.shape, source.shape, "_mask_broadcast_map", var(index),
    )
    out = ctx.output.list
    if mask_map is not None:
        ctx.static_list("_mask_broadcast_map", mask_map)
    value = ctx.scalars["value"]
    if (
        isinstance(value, (bool, int, float)) and math.isfinite(value)
        and source.dtype is not None and not source.dtype.is_floating_point
    ):
        # The tensor keeps its dtype: 1.5 fills an integer tensor with 1,
        # and a boolean one with 1 (true).
        value = int(torch.tensor(value).to(source.dtype).item())
    return (
        clear(out),
        set_var(index, 1),
        *_static_unrolled_repeat(source.numel, (
            if_else(
                eq(item(mask.list, mask_index), 1),
                (append(out, value),),
                (append(out, item(source.list, var(index))),),
            ),
            change_var(index, 1),
        )),
    )


MASKED_FILL_KERNEL = Kernel(
    "aten.masked_fill.Scalar", _emit_masked_fill, name="masked_fill_optimized",
)


def _emit_cat(ctx: KernelContext):
    """Pairwise concatenation with partially unrolled contiguous copies.

    Each of ``outer`` rows copies ``first_chunk`` values from the first input,
    then ``second_chunk`` from the second.
    """
    first, second = ctx.inputs["first"], ctx.inputs["second"]
    first_index, second_index = ctx.temp_var("first_index"), ctx.temp_var("second_index")
    out = ctx.output.list
    return (
        clear(out),
        set_var(first_index, 1),
        set_var(second_index, 1),
        repeat(ctx.scalars["outer"], (
            *_unrolled_copy_statements(first.list, first_index, ctx.scalars["first_chunk"], destination=out),
            *_unrolled_copy_statements(second.list, second_index, ctx.scalars["second_chunk"], destination=out),
        )),
    )


def _emit_cat_multi(ctx: KernelContext):
    """Concatenate three or more inputs in a single pass without accumulators."""
    chunks = tuple(ctx.options["chunks"])
    outer = int(ctx.options["outer"])
    indices = [ctx.temp_var(f"cat_index_{i}") for i in range(len(chunks))]
    out = ctx.output.list
    copy_body = tuple(
        stmt
        for name, index, chunk in zip(ctx.argument_names, indices, chunks)
        for stmt in _unrolled_copy_statements(
            ctx.inputs[name].list, index, chunk, destination=out,
        )
    )
    inits = tuple(set_var(index, 1) for index in indices)
    if outer == 1:
        return (clear(out), *inits, *copy_body)
    return (clear(out), *inits, repeat(outer, copy_body))


CAT_KERNEL = Kernel(
    "cattorch.cat_pair", _emit_cat, name="cat_optimized",
    arguments=("first", "second", "outer", "first_chunk", "second_chunk"),
)
CAT_MULTI_KERNEL = Kernel(
    "cattorch.cat_multi", _emit_cat_multi, name="cat_multi_optimized",
)


def _emit_getitem(ctx: KernelContext):
    """Static slice or split: ``rows`` runs of ``chunk`` values, ``skip`` apart.

    The copy starts ``offset`` values in. A runtime-length input copied whole
    copies its whole list.
    """
    source = ctx.inputs["source"]
    chunk, rows = ctx.scalars["chunk"], ctx.scalars["rows"]
    skip, offset = ctx.scalars["skip"], ctx.scalars["offset"]
    source_index = ctx.temp_var("source_index")
    out = ctx.output.list
    if source.dynamic_axis is not None and rows == 1 and not skip and not offset:
        count = ctx.temp_var("source count")
        return (
            clear(out),
            set_var(count, length(source.list)),
            for_each(source_index, var(count), (
                append(out, item(source.list, var(source_index))),
            )),
        )
    copy = ()
    if chunk:
        copy = _unrolled_copy_statements(source.list, source_index, chunk, destination=out)
        if skip:
            copy += (change_var(source_index, skip),)
    traversal = (repeat(rows, copy),) if copy and rows else ()
    return (clear(out), set_var(source_index, offset + 1), *traversal)


GETITEM_KERNEL = Kernel(
    "cattorch.getitem", _emit_getitem, name="getitem_optimized",
    arguments=("source", "chunk", "rows", "skip", "offset"),
)


def copy_instruction(output, source: Argument, *, chunk: int, rows=1, skip=0, offset=0):
    """``GETITEM_KERNEL`` copying runs of ``source`` into ``output``: ``rows``
    runs of ``chunk`` items, the first at ``offset`` and ``skip`` items between
    one run and the next. The defaults copy one run from the start."""
    scalar = torch.Size([])
    return _kernel_instruction(
        GETITEM_KERNEL,
        output,
        source,
        Argument("C_chunk_size", scalar, value=chunk),
        Argument("C_num_rows", scalar, value=rows),
        Argument("C_skip", scalar, value=skip),
        Argument("C_offset", scalar, value=offset),
    )


def _emit_strided_slice(ctx: KernelContext):
    """Copy a fixed positive-step slice of one dimension without index maps.

    Each of ``rows`` outer rows, ``row_stride`` apart, copies ``selected``
    runs of ``trailing`` values, ``step_skip`` apart, starting ``offset`` in.
    """
    source = ctx.inputs["source"]
    outer, index = ctx.temp_var("outer start"), ctx.temp_var("source index")
    out = ctx.output.list
    return (
        clear(out),
        set_var(outer, ctx.scalars["offset"] + 1),
        repeat(ctx.scalars["rows"], (
            set_var(index, var(outer)),
            repeat(ctx.scalars["selected"], (
                *_unrolled_copy_statements(source.list, index, ctx.scalars["trailing"], destination=out),
                change_var(index, ctx.scalars["step_skip"]),
            )),
            change_var(outer, ctx.scalars["row_stride"]),
        )),
    )


STRIDED_SLICE_KERNEL = Kernel(
    "cattorch.strided_slice", _emit_strided_slice, name="slice_strided",
    arguments=("source", "rows", "selected", "trailing", "row_stride", "offset", "step_skip"),
)


__all__ = [
    "CAT_KERNEL", "CAT_MULTI_KERNEL", "EMBEDDING_ADD_KERNEL", "EMBEDDING_KERNEL",
    "SHARDED_EMBEDDING_KERNEL",
    "GETITEM_KERNEL", "MASKED_FILL_KERNEL", "STRIDED_SLICE_KERNEL", "TRANSPOSE_KERNELS",
]
