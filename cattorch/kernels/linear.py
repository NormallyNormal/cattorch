"""Linear, matmul, and attention production kernels."""

import math

import torch

from cattorch.kernels import numerics
from cattorch.kernels.api import Argument, Kernel, KernelContext, _kernel_instruction
from cattorch.scratch.dsl import (
    add,
    append,
    change_var,
    clear,
    current_unroll_limit,
    div,
    gt,
    if_,
    if_else,
    item,
    length,
    mathop,
    mod,
    mul,
    repeat,
    set_var,
    sub,
    var,
)


from cattorch.kernels.common import (
    _batched_sum_statements,
    _chunked_index_statements,
    _unrolled_dot_statements,
    argument_at,
    _unrolled_offset_dot_statements,
    sigmoid_of,
    tanh_gelu_inner,
    tanh_of,
)

# Weight interleaving activates at GROUPED_MIN_MACS (49,152) to preserve storage
# and quantization invariants, while batched grouped execution (four or eight
# outputs sharing activation reads) already beats single-row dots from 512 MACs.
GROUPED_MIN_MACS = 49_152
_BATCHED_GROUPED_MIN_MACS = 512
_MATMUL_GROUPED_MIN_MACS = 256
_GROUP_SUM_NAMES = tuple(f"sum {chr(ord('a') + i)}" for i in range(16))


def _batched_grouped_dot(
    *,
    source_list: str,
    weight_list: str,
    inner: int,
    rows_in_group: int,
    chunk_size: int,
    tap_stride: int,
    col_stride: int,
    w_var: str = "weight",
    interleaved_w0_w1: bool = False,
):
    """Emit batched MAC chunks sharing activation loads ``v0..v(chunk_size-1)``."""
    chunks, remainder = divmod(inner, chunk_size)
    loads = tuple(
        set_var(
            f"v{t}",
            item(source_list, add(var("left_index"), t) if t else var("left_index")),
        )
        for t in range(chunk_size)
    )

    def acc_row(svar: str, ptr_var: str, col_off: int, width: int):
        expr = var(svar)
        for t in range(width):
            off = t * tap_stride + col_off * col_stride
            w_pos = add(var(ptr_var), off) if off else var(ptr_var)
            expr = add(expr, mul(var(f"v{t}"), item(weight_list, w_pos)))
        return set_var(svar, expr)

    def body_for(width: int):
        if interleaved_w0_w1 and rows_in_group == 8:
            updates = (
                *(acc_row(_GROUP_SUM_NAMES[c], "w0", c, width) for c in range(4)),
                *(acc_row(_GROUP_SUM_NAMES[4 + c], "w1", c, width) for c in range(4)),
            )
        else:
            updates = tuple(
                acc_row(_GROUP_SUM_NAMES[c], w_var, c, width)
                for c in range(rows_in_group)
            )
        return (*loads[:width], *updates)

    stmts = []
    if chunks:
        w_step = chunk_size * tap_stride
        w_adv = (
            (change_var("w0", w_step), change_var("w1", w_step))
            if (interleaved_w0_w1 and rows_in_group == 8)
            else (change_var(w_var, w_step),)
        )
        chunk_body = (*body_for(chunk_size), *w_adv, change_var("left_index", chunk_size))
        if chunks == 1:
            stmts.extend(chunk_body)
        else:
            stmts.append(repeat(chunks, chunk_body))
    if remainder:
        stmts.extend(body_for(remainder))
    return tuple(stmts), remainder


def grouped_linear(columns: int, inner: int) -> bool:
    """Whether a ``columns`` x ``inner`` Linear runs four outputs at a time."""
    return columns % 4 == 0 and inner * columns >= GROUPED_MIN_MACS


def _zero_blocks(weight, columns: int, inner: int, column_of):
    """Starts, counts and offsets of each column's nonzero four-wide blocks.

    ``column_of(weight, column, start)`` is a column's block at ``start``.
    ``None`` unless at least a quarter of the blocks are zero: sparse
    indexing has overhead.
    """
    full_width = inner - inner % 4
    starts, counts, offsets = [], [], []
    for column in range(columns):
        starts.append(len(offsets) + 1)
        before = len(offsets)
        for start in range(0, full_width, 4):
            if bool(torch.any(column_of(weight, column, start) != 0)):
                offsets.append(start)
        counts.append(len(offsets) - before)
    total = columns * (full_width // 4)
    if total and len(offsets) <= total * 0.75:
        return starts, counts, offsets
    return None


_LINEAR_VARIABLES = (
    "sum", "left_start", "left_index", "weight_start",
    "weight_index", "weight_offset", "bias_index", "output_index", "value",
    "inner", "exponential",
    "column_index", "block_map_index", "block_offset",
    "sum a", "sum b", "sum c", "sum d", "input value",
    "weight", "weight a", "weight b", "weight c", "weight d",
)


def _linear_epilogue(epilogue, sum_name, out, residual):
    """Statements applying ``epilogue`` to ``sum_name`` and appending it."""
    result = var(sum_name)
    setup = []
    terminal_activation = None
    for operation, operand in epilogue:
        if operation == "mul":
            result = mul(result, operand)
        elif operation == "div":
            result = mul(result, 1.0 / operand)
        elif operation == "add":
            result = add(result, operand)
        elif operation == "sub":
            result = add(result, -operand)
        elif operation == "relu":
            if result != var(sum_name):
                setup.append(set_var("value", result))
                result = var("value")
            terminal_activation = "relu"
        elif operation == "sigmoid":
            result = sigmoid_of(result)
        elif operation == "tanh":
            result = tanh_of(result)
        elif operation == "silu":
            if result != var(sum_name):
                setup.append(set_var("value", result))
                result = var("value")
            result = mul(result, sigmoid_of(result))
        elif operation == "gelu":
            setup.append(set_var("value", result))
            result = var("value")
            setup.append(set_var("inner", tanh_gelu_inner(result)))
            result = mul(mul(0.5, result), add(1, tanh_of(var("inner"))))
        elif operation == "tensor_add":
            result = add(result, item(residual, var("output_index")))
    if terminal_activation == "relu":
        output = if_else(gt(result, 0), (append(out, result),), (append(out, 0),))
    else:
        output = append(out, result)
    return (*setup, output)


def _emit_linear(ctx: KernelContext):
    """``aten.linear`` on the original [M, K] weight, with fused epilogues.

    The arguments are the input, one or more weight shards of whole output
    rows, the bias, and a residual added by the epilogue. Options:
    ``epilogue`` (``(operation, operand)`` pairs applied to each output), and
    ``interleaved`` (four-row groups stored side by side). The bias
    initializes each dot product.
    """
    names = ctx.argument_names
    source = ctx.inputs[names[0]]
    weights = [ctx.inputs[name] for name in names[1:-2]]
    bias, residual = ctx.inputs.get(names[-2]), ctx.inputs.get(names[-1])
    epilogue = tuple(ctx.options.get("epilogue", ()))
    interleaved = bool(ctx.options.get("interleaved"))
    input_shape = source.shape
    inner = input_shape[-1]
    rows = (
        div(length(source.list), inner) if source.dynamic_axis is not None
        else (math.prod(input_shape[:-1]) if len(input_shape) > 1 else 1)
    )
    shard_rows = tuple(weight.shape[0] for weight in weights)
    columns = sum(shard_rows)
    first_weight = weights[0]
    sparse = None
    value = first_weight.value
    if (
        not interleaved and len(weights) == 1 and isinstance(value, torch.Tensor)
        and value.ndim == 2 and inner >= 4
    ):
        sparse = _zero_blocks(
            value, columns, inner, lambda weight, column, start: weight[column, start:start + 4],
        )

    for name in _LINEAR_VARIABLES:
        ctx.temp_var(name)
    out = ctx.output.list
    residual_list = residual.list if residual else None
    accumulator = item(bias.list, var("bias_index")) if bias else 0
    epilogue_output = _linear_epilogue(epilogue, "sum", out, residual_list)
    advance_bias = (change_var("bias_index", 1),) if bias else ()
    advance_output = (change_var("output_index", 1),) if residual else ()
    start_output = (set_var("output_index", 1),) if residual else ()
    start_bias = (set_var("bias_index", 1),) if bias else ()

    batched_threshold = (
        GROUPED_MIN_MACS
        if GROUPED_MIN_MACS > 49_152
        else min(GROUPED_MIN_MACS, _BATCHED_GROUPED_MIN_MACS)
    )
    can_group = (
        sparse is None
        and columns >= 4
        and inner * columns >= batched_threshold
        and (
            (not interleaved and current_unroll_limit() >= 2 and inner >= 2)
            or (columns % 4 == 0 and all(count % 4 == 0 for count in shard_rows))
        )
    )
    if can_group:
        limit = current_unroll_limit()
        batch = min(limit, inner, 8)
        group4_names = _GROUP_SUM_NAMES[:4]
        group8_names = _GROUP_SUM_NAMES[:8]

        def group_setup(names):
            setup = []
            for offset, name in enumerate(names):
                if bias:
                    position = add(var("bias_index"), offset) if offset else var("bias_index")
                    setup.append(set_var(name, item(bias.list, position)))
                else:
                    setup.append(set_var(name, 0))
            setup.append(set_var("left_index", var("left_start")))
            return tuple(setup)

        def group_outputs(names):
            outputs = []
            for name in names:
                outputs.extend(_linear_epilogue(epilogue, name, out, residual_list))
                outputs.extend((*advance_bias, *advance_output))
            return tuple(outputs)

        def batched_grouped(weight_list: str, rows_in_group: int, chunk_size: int):
            return _batched_grouped_dot(
                source_list=source.list,
                weight_list=weight_list,
                inner=inner,
                rows_in_group=rows_in_group,
                chunk_size=chunk_size,
                tap_stride=4 if interleaved else 1,
                col_stride=1 if interleaved else inner,
                w_var="weight",
                interleaved_w0_w1=interleaved,
            )

        grouped_shards = []
        if limit == 1 or batch == 1:
            setup4 = group_setup(group4_names)
            outputs4 = group_outputs(group4_names)
            for weight, count in zip(weights, shard_rows):
                if interleaved:
                    step = (
                        set_var("input value", item(source.list, var("left_index"))),
                        *(
                            change_var(name, mul(
                                item(weight.list, add(var("weight"), offset) if offset else var("weight")),
                                var("input value"),
                            ))
                            for offset, name in enumerate(group4_names)
                        ),
                        change_var("weight", 4),
                        change_var("left_index", 1),
                    )
                    shard_setup, shard_finish = (set_var("weight", 1),), ()
                else:
                    step = [set_var("input value", item(source.list, var("left_index")))]
                    for suffix in "abcd":
                        step.extend((
                            change_var(f"sum {suffix}", mul(
                                item(weight.list, var(f"weight {suffix}")), var("input value"),
                            )),
                            change_var(f"weight {suffix}", 1),
                        ))
                    step = (*step, change_var("left_index", 1))
                    shard_setup = tuple(
                        set_var(f"weight {suffix}", offset * inner + 1)
                        for offset, suffix in enumerate("abcd")
                    )
                    shard_finish = tuple(change_var(f"weight {suffix}", 3 * inner) for suffix in "abcd")
                grouped_shards.extend((
                    *shard_setup,
                    repeat(count // 4, (
                        *setup4,
                        repeat(inner, step),
                        *outputs4,
                        *shard_finish,
                    )),
                ))
        else:
            for t in range(batch):
                ctx.temp_var(f"v{t}")
            use_pairs = limit >= 4 and any(count >= 8 for count in shard_rows)
            if use_pairs:
                if interleaved:
                    ctx.temp_var("w0")
                    ctx.temp_var("w1")
                for name in group8_names[4:]:
                    ctx.temp_var(name)
                setup8 = group_setup(group8_names)
                outputs8 = group_outputs(group8_names)
            setup4 = group_setup(group4_names)
            outputs4 = group_outputs(group4_names)
            for weight, count in zip(weights, shard_rows):
                pair_count, rem_rows = divmod(count, 8) if limit >= 4 else (0, count)
                four_count, tail_rows = divmod(rem_rows, 4)
                if interleaved:
                    if pair_count:
                        grouped_shards.extend((set_var("w0", 1), set_var("w1", 1 + 4 * inner)))
                    else:
                        grouped_shards.append(set_var("weight", 1))
                else:
                    grouped_shards.append(set_var("weight", 1))

                if pair_count:
                    body8, rem = batched_grouped(weight.list, 8, batch)
                    if interleaved:
                        finish8 = (
                            change_var("w0", 4 * inner + 4 * rem),
                            change_var("w1", 4 * inner + 4 * rem),
                        )
                    else:
                        need_adv = pair_count > 1 or four_count > 0 or tail_rows > 0
                        finish8 = (change_var("weight", 7 * inner + rem),) if need_adv else ()
                    pair_loop = (*setup8, *body8, *outputs8, *finish8)
                    grouped_shards.extend(
                        (repeat(pair_count, pair_loop),) if pair_count > 1 else pair_loop
                    )

                if four_count:
                    body4, rem = batched_grouped(weight.list, 4, batch)
                    if interleaved:
                        finish4 = (change_var("weight", 4 * rem),) if (rem and four_count > 1) else ()
                        tail_ptr = (set_var("weight", var("w0")),) if pair_count else ()
                    else:
                        need_advance = four_count > 1 or tail_rows > 0
                        finish4 = (change_var("weight", 3 * inner + rem),) if need_advance else ()
                        tail_ptr = ()
                    four_loop = (*setup4, *body4, *outputs4, *finish4)
                    grouped_shards.extend(tail_ptr)
                    grouped_shards.extend(
                        (repeat(four_count, four_loop),) if four_count > 1 else four_loop
                    )

                if tail_rows == 1:
                    grouped_shards.extend((
                        set_var("sum", accumulator),
                        set_var("left_index", var("left_start")),
                        set_var("weight_index", var("weight")),
                        *_unrolled_dot_statements(
                            inner, left_list=source.list, right_list=weight.list,
                            right_index="weight_index", right_step=1,
                        ),
                        *epilogue_output,
                        *advance_bias,
                        *advance_output,
                    ))
                elif tail_rows > 1:
                    tail_names = group8_names[:tail_rows]
                    body_tail, _ = batched_grouped(weight.list, tail_rows, batch)
                    grouped_shards.extend((
                        *group_setup(tail_names),
                        *body_tail,
                        *group_outputs(tail_names),
                    ))
        row = (*start_bias, *grouped_shards, change_var("left_start", inner))
    elif sparse is not None:
        starts, counts, offsets = sparse
        block_starts = ctx.static_list("_linear_block_starts", starts)
        block_counts = ctx.static_list("_linear_block_counts", counts)
        block_offsets = ctx.static_list("_linear_block_offsets", offsets)
        remainder = inner % 4
        remainder_dot = ()
        if remainder:
            remainder_start = inner - remainder
            remainder_dot = (
                set_var("left_index", add(var("left_start"), remainder_start)),
                set_var("weight_index", add(var("weight_start"), remainder_start)),
                *_unrolled_dot_statements(
                    remainder, left_list=source.list, right_list=first_weight.list,
                    right_index="weight_index", right_step=1,
                ),
            )
        row = (
            set_var("weight_start", 1),
            set_var("column_index", 1),
            *start_bias,
            repeat(columns, (
                set_var("sum", accumulator),
                set_var("block_map_index", item(block_starts, var("column_index"))),
                repeat(item(block_counts, var("column_index")), (
                    set_var("block_offset", item(block_offsets, var("block_map_index"))),
                    set_var("left_index", add(var("left_start"), var("block_offset"))),
                    set_var("weight_index", add(var("weight_start"), var("block_offset"))),
                    *_unrolled_dot_statements(
                        4, left_list=source.list, right_list=first_weight.list,
                        right_index="weight_index", right_step=1,
                    ),
                    change_var("block_map_index", 1),
                )),
                *remainder_dot,
                *epilogue_output,
                change_var("weight_start", inner),
                *advance_bias,
                *advance_output,
                change_var("column_index", 1),
            )),
            change_var("left_start", inner),
        )
    else:
        dense_shards = []
        use_two_index = current_unroll_limit() >= 4
        for weight, count in zip(weights, shard_rows):
            if use_two_index:
                dot = _unrolled_dot_statements(
                    inner, left_list=source.list, right_list=weight.list,
                    right_index="weight_index", right_step=1,
                )
                dense_shards.extend((
                    set_var("weight_start", 1),
                    repeat(count, (
                        set_var("sum", accumulator),
                        set_var("left_index", var("left_start")),
                        set_var("weight_index", var("weight_start")),
                        *dot,
                        *epilogue_output,
                        change_var("weight_start", inner),
                        *advance_bias,
                        *advance_output,
                    )),
                ))
            else:
                dense_shards.extend((
                    set_var("weight_offset", sub(1, var("left_start"))),
                    repeat(count, (
                        set_var("sum", accumulator),
                        set_var("left_index", var("left_start")),
                        *_unrolled_offset_dot_statements(
                            inner, left_list=source.list, right_list=weight.list,
                            right_offset="weight_offset",
                        ),
                        *epilogue_output,
                        change_var("weight_offset", inner),
                        *advance_bias,
                        *advance_output,
                    )),
                ))
        row = (*start_bias, *dense_shards, change_var("left_start", inner))
    return (clear(out), set_var("left_start", 1), *start_output, repeat(rows, row))


LINEAR_KERNEL = Kernel("cattorch.linear", _emit_linear, name="linear_optimized")


def linear_instruction(output, args, *, interleaved=False, epilogue=()):
    """The library Linear kernel on ``args``: the input, each weight
    shard, the bias, and a residual for the epilogue."""
    return _kernel_instruction(
        LINEAR_KERNEL,
        output,
        *args,
        options={"interleaved": interleaved, "epilogue": tuple(epilogue)},
    )


def weight_shards(names, shard_rows, inner):
    """Arguments for weight lists of ``shard_rows`` whole rows each."""
    return [
        Argument(name, torch.Size((rows, inner)), static=name.startswith("W_"))
        for name, rows in zip(names, shard_rows)
    ]


def linear_arguments(args, input_lists, shard_rows):
    """Linear's arguments after the compiler laid out its weight.

    ``args`` are the input, weight, bias and residual; ``input_lists``
    holds one list per weight shard in place of the weight.
    """
    source, weight, *rest = args
    shard_count = len(input_lists) - len(rest) - 1
    names = input_lists[1 : 1 + shard_count]
    if len(names) == 1:
        shards = [Argument(names[0], weight.shape, static=names[0].startswith("W_"))]
    else:
        shards = weight_shards(names, shard_rows, weight.shape[-1])
    return [source, *shards, *rest]


class _MatMulLayout:
    def __init__(self, ctx: KernelContext):
        self.left, self.right = argument_at(ctx, 0), argument_at(ctx, 1)
        left_shape, right_shape = self.left.shape, self.right.shape
        self.inner = left_shape[-1]
        self.tensor_rhs = len(right_shape) > 2
        # A stored right side kept as [batch, columns, inner], each matrix
        # transposed, so integer storage groups it over its inputs.
        self.transposed = bool(ctx.options.get("transposed_right", False))
        if self.tensor_rhs:
            self.batches = math.prod(right_shape[:-2])
            self.rows = left_shape[-2]
            self.columns = right_shape[-2] if self.transposed else right_shape[-1]
        else:
            self.batches = 1
            self.rows = (
                div(length(self.left.list), self.inner) if self.left.dynamic_axis is not None
                else (math.prod(left_shape[:-1]) if len(left_shape) > 1 else 1)
            )
            self.columns = right_shape[-1] if len(right_shape) > 1 else 1


def _emit_matmul(ctx: KernelContext):
    """Matmul whose innermost loops use running flat indices."""
    layout = _MatMulLayout(ctx)
    for name in (
        "sum", "left_start", "right_start", "right_batch_start",
        "left_index", "right_index", "right_offset",
    ):
        ctx.temp_var(name)
    out = ctx.output.list
    left, right, inner = layout.left.list, layout.right.list, layout.inner
    columns = layout.columns
    limit = current_unroll_limit()
    batch = min(limit, inner, 8)
    can_group = (
        columns >= 4
        and inner * columns >= _MATMUL_GROUPED_MIN_MACS
        and limit >= 2
        and batch >= 2
    )
    if can_group:
        for t in range(batch):
            ctx.temp_var(f"v{t}")
        g16_count, rem_cols = divmod(columns, 16) if limit >= 8 else (0, columns)
        g8_count, rem_cols = divmod(rem_cols, 8) if limit >= 4 else (0, rem_cols)
        g4_count, tail_cols = divmod(rem_cols, 4)
        max_group = 16 if g16_count else (8 if g8_count else (4 if g4_count else tail_cols))
        for name in _GROUP_SUM_NAMES[:max_group]:
            ctx.temp_var(name)

        transposed = bool(layout.transposed)
        tap_stride = 1 if transposed else columns
        col_stride = inner if transposed else 1
        ptr_var = "right_start" if transposed else "right_index"

        def row_columns_grouped():
            parts = []

            def group_loop(cols: int, repeats: int, need_advance: bool):
                names = _GROUP_SUM_NAMES[:cols]
                body_dot, rem = _batched_grouped_dot(
                    source_list=left,
                    weight_list=right,
                    inner=inner,
                    rows_in_group=cols,
                    chunk_size=batch,
                    tap_stride=tap_stride,
                    col_stride=col_stride,
                    w_var=ptr_var,
                )
                setup = (
                    *(set_var(name, 0) for name in names),
                    set_var("left_index", var("left_start")),
                    *((set_var("right_index", var("right_start")),) if not transposed else ()),
                )
                writes = tuple(append(out, var(name)) for name in names)
                if not need_advance:
                    finish = ()
                elif transposed:
                    finish = (change_var("right_start", (cols - 1) * inner + rem),)
                else:
                    finish = (change_var("right_start", cols),)
                loop = (*setup, *body_dot, *writes, *finish)
                return (repeat(repeats, loop),) if repeats > 1 else loop

            if g16_count:
                parts.extend(group_loop(16, g16_count, g16_count > 1 or g8_count > 0 or g4_count > 0 or tail_cols > 0))
            if g8_count:
                parts.extend(group_loop(8, g8_count, g8_count > 1 or g4_count > 0 or tail_cols > 0))
            if g4_count:
                parts.extend(group_loop(4, g4_count, g4_count > 1 or tail_cols > 0))
            if tail_cols == 1:
                parts.extend((
                    set_var("sum", 0),
                    set_var("left_index", var("left_start")),
                    set_var("right_index", var("right_start")),
                    *_unrolled_dot_statements(
                        inner, left_list=left, right_list=right,
                        right_index="right_index", right_step=tap_stride,
                    ),
                    append(out, var("sum")),
                ))
            elif tail_cols > 1:
                parts.extend(group_loop(tail_cols, 1, False))
            return tuple(parts)

        cols_body = row_columns_grouped()
        if layout.tensor_rhs:
            return (
                clear(out),
                set_var("left_start", 1),
                set_var("right_batch_start", 1),
                repeat(layout.batches, (
                    repeat(layout.rows, (
                        set_var("right_start", var("right_batch_start")),
                        *cols_body,
                        change_var("left_start", inner),
                    )),
                    change_var("right_batch_start", inner * columns),
                )),
            )
        return (
            clear(out),
            set_var("left_start", 1),
            repeat(layout.rows, (
                set_var("right_start", 1),
                *cols_body,
                change_var("left_start", inner),
            )),
        )

    def dot_body(right_step, advance=1):
        setup = (
            set_var("left_index", var("left_start")),
            set_var("right_index", var("right_start")),
        )
        dot = _unrolled_dot_statements(
            inner, left_list=left, right_list=right, right_index="right_index",
            right_step=right_step,
        )
        return (
            set_var("sum", 0), *setup, *dot, append(out, var("sum")),
            change_var("right_start", advance),
        )

    if layout.tensor_rhs:
        return (
            clear(out),
            set_var("left_start", 1),
            set_var("right_batch_start", 1),
            repeat(layout.batches, (
                repeat(layout.rows, (
                    set_var("right_start", var("right_batch_start")),
                    repeat(
                        layout.columns,
                        dot_body(1, inner) if layout.transposed else dot_body(layout.columns),
                    ),
                    change_var("left_start", inner),
                )),
                change_var("right_batch_start", inner * layout.columns),
            )),
        )
    right_step = layout.columns if len(layout.right.shape) > 1 else 1
    return (
        clear(out),
        set_var("left_start", 1),
        repeat(layout.rows, (
            set_var("right_start", 1),
            repeat(layout.columns, dot_body(right_step)),
            change_var("left_start", inner),
        )),
    )


def matmul_kernel(target: str) -> Kernel:
    """The matmul kernel for ``target``, such as ``aten.mm.default``."""
    return Kernel(target, _emit_matmul, name="matmul_optimized")


def pruned_matmul_blocks(weight: torch.Tensor):
    """The nonzero four-row blocks of a static [inner, columns] right side.

    ``None`` when too few blocks are zero for the pruned kernel to pay off.
    """
    inner, columns = weight.shape
    return _zero_blocks(
        weight, columns, inner, lambda value, column, start: value[start:start + 4, column],
    )


def _emit_pruned_matmul(ctx: KernelContext):
    """Static right side matmul that skips its zero four-wide reduction blocks."""
    layout = _MatMulLayout(ctx)
    starts, counts, offsets = pruned_matmul_blocks(layout.right.value)
    for name in (
        "sum", "left_start", "right_start", "left_index", "right_index",
        "column_index", "block_map_index", "block_offset",
    ):
        ctx.temp_var(name)
    out = ctx.output.list
    block_starts = ctx.static_list("_matmul_block_starts", starts)
    block_counts = ctx.static_list("_matmul_block_counts", counts)
    block_offsets = ctx.static_list("_matmul_block_offsets", offsets)
    left, right = layout.left.list, layout.right.list
    inner, columns = layout.inner, layout.columns

    def block_dot(count):
        return _unrolled_dot_statements(
            count, left_list=left, right_list=right, right_index="right_index", right_step=columns,
        )

    remainder = inner % 4
    remainder_dot = ()
    if remainder:
        offset = inner - remainder
        remainder_dot = (
            set_var("left_index", add(var("left_start"), offset)),
            set_var("right_index", add(var("right_start"), offset * columns)),
            *block_dot(remainder),
        )
    dot = (
        set_var("sum", 0),
        set_var("block_map_index", item(block_starts, var("column_index"))),
        repeat(item(block_counts, var("column_index")), (
            set_var("block_offset", item(block_offsets, var("block_map_index"))),
            set_var("left_index", add(var("left_start"), var("block_offset"))),
            set_var("right_index", add(var("right_start"), mul(var("block_offset"), columns))),
            *block_dot(4),
            change_var("block_map_index", 1),
        )),
        *remainder_dot,
        append(out, var("sum")),
    )
    return (
        clear(out),
        set_var("left_start", 1),
        repeat(layout.rows, (
            set_var("right_start", 1),
            set_var("column_index", 1),
            repeat(columns, (*dot, change_var("right_start", 1), change_var("column_index", 1))),
            change_var("left_start", inner),
        )),
    )


def pruned_matmul_kernel(target: str) -> Kernel:
    """The pruned matmul kernel for ``target``; its right side is stored."""
    return Kernel(target, _emit_pruned_matmul, name="matmul_pruned")


def _emit_low_rank_matmul(ctx: KernelContext):
    """Static right side matmul lowered as two smaller dense matmuls."""
    source, first, second = ctx.inputs["input"], ctx.inputs["first"], ctx.inputs["second"]
    left_shape = source.shape
    traced_rows = math.prod(left_shape[:-1]) if len(left_shape) > 1 else 1
    inner, rank, columns = left_shape[-1], first.shape[1], second.shape[1]
    # A variable-length input sets the rows when the code runs;
    # ``ctx.options["most_rows"]`` bounds them.
    rows = div(length(source.list), inner) if source.dynamic_axis is not None else traced_rows
    for name in ("sum", "left_start", "right_start", "left_index", "right_index"):
        ctx.temp_var(name)
    out = ctx.output.list
    low_rank = ctx.temp_list(
        "_matmul_low_rank", ctx.options.get("most_rows", traced_rows) * rank,
    )

    def dot(count, left_list, right_list, right_step, destination):
        return (
            set_var("sum", 0),
            set_var("left_index", var("left_start")),
            set_var("right_index", var("right_start")),
            *_unrolled_dot_statements(
                count, left_list=left_list, right_list=right_list,
                right_index="right_index", right_step=right_step,
            ),
            append(destination, var("sum")),
        )

    def product(width, count, left_list, right_list, destination):
        return (
            clear(destination),
            set_var("left_start", 1),
            repeat(rows, (
                set_var("right_start", 1),
                repeat(width, (
                    *dot(count, left_list, right_list, width, destination),
                    change_var("right_start", 1),
                )),
                change_var("left_start", count),
            )),
        )

    return (
        *product(rank, inner, source.list, first.list, low_rank),
        *product(columns, rank, low_rank, second.list, out),
    )


LOW_RANK_MATMUL_KERNEL = Kernel(
    "cattorch.low_rank_matmul", _emit_low_rank_matmul, name="matmul_low_rank",
    arguments=("input", "first", "second"),
)


def _emit_causal_score(ctx: KernelContext):
    """Exact QK score matmul specialized for an upper-triangular ``-inf`` mask.

    Queries and keys may start ``query_offset`` and ``key_offset`` values
    into their lists, as in a combined QKV projection.
    """
    query, key = ctx.inputs["query"], ctx.inputs["key"]
    shape = query.shape
    groups, sequence, width = math.prod(shape[:-2]), shape[-2], shape[-1]
    scale = ctx.scalars["scale"]
    for name in ("query_start", "left_index", "key_group_start", "key_row", "key_index", "valid", "sum"):
        ctx.temp_var(name)
    out = ctx.output.list
    dot = _unrolled_dot_statements(
        width, left_list=query.list, right_list=key.list, right_index="key_index", right_step=1,
    )
    return (
        clear(out),
        set_var("query_start", ctx.scalars.get("query_offset", 0) + 1),
        set_var("key_group_start", ctx.scalars.get("key_offset", 0) + 1),
        repeat(groups, (
            set_var("valid", 1),
            repeat(sequence, (
                set_var("key_row", var("key_group_start")),
                repeat(var("valid"), (
                    set_var("sum", 0),
                    set_var("left_index", var("query_start")),
                    set_var("key_index", var("key_row")),
                    *dot,
                    append(out, mul(var("sum"), scale)),
                    change_var("key_row", width),
                )),
                repeat(sub(sequence, var("valid")), (append(out, float("-inf")),)),
                change_var("query_start", width),
                change_var("valid", 1),
            )),
            change_var("key_group_start", sequence * width),
        )),
    )


CAUSAL_SCORE_KERNEL = Kernel(
    "cattorch.causal_score", _emit_causal_score, name="causal_score_optimized",
    arguments=("query", "key", "scale", "query_offset", "key_offset"),
)


def _causal_rows(ctx: KernelContext):
    source = argument_at(ctx, 0)
    return source, math.prod(source.shape[:-2]), source.shape[-1]


def _emit_causal_softmax(ctx: KernelContext):
    """Stable softmax that skips known ``-inf`` causal positions."""
    source, groups, sequence = _causal_rows(ctx)
    for name in ("row_start", "index", "valid", "max", "sum"):
        ctx.temp_var(name)
    out = ctx.output.list
    batch_factor = 8 if sequence >= 48 else 4
    sum_batch = min(current_unroll_limit(), batch_factor)

    def pos_at(offset: int):
        return add(var("index"), offset) if offset else var("index")

    def val_at(offset: int):
        return item(source.list, pos_at(offset))

    max_scan = _chunked_index_statements(
        sub(var("valid"), 1),
        lambda off: (if_(gt(val_at(off), var("max")), (set_var("max", val_at(off)),)),),
        advances=lambda step: (change_var("index", step),),
        factor=batch_factor,
    )
    sum_scan = _batched_sum_statements(
        var("valid"),
        lambda off: mathop("e ^", sub(val_at(off), var("max"))),
        accumulator="sum",
        advances=lambda step: (change_var("index", step),),
        batch=sum_batch,
    )
    write_scan = _chunked_index_statements(
        var("valid"),
        lambda off: (append(out, div(mathop("e ^", sub(val_at(off), var("max"))), var("sum"))),),
        advances=lambda step: (change_var("index", step),),
        factor=batch_factor,
    )
    return (
        clear(out),
        set_var("row_start", 1),
        repeat(groups, (
            set_var("valid", 1),
            repeat(sequence, (
                set_var("index", var("row_start")),
                set_var("max", item(source.list, var("index"))),
                change_var("index", 1),
                *max_scan,
                set_var("index", var("row_start")),
                set_var("sum", 0),
                if_else(numerics.finite(var("max")), (
                    *sum_scan,
                    set_var("index", var("row_start")),
                    *write_scan,
                    repeat(sub(sequence, var("valid")), (append(out, 0),)),
                ), (repeat(sequence, (append(out, numerics.nan()),)),)),
                change_var("row_start", sequence),
                change_var("valid", 1),
            )),
        )),
    )


CAUSAL_SOFTMAX_KERNEL = Kernel(
    "aten.softmax.int", _emit_causal_softmax, name="causal_softmax_optimized",
)


def _emit_causal_value_matmul(ctx: KernelContext):
    """Exact attention-probability @ V matmul skipping causal zero entries."""
    probabilities, values = ctx.inputs["probabilities"], ctx.inputs["values"]
    groups = math.prod(probabilities.shape[:-2])
    sequence, width = probabilities.shape[-1], values.shape[-1]
    for name in (
        "probability_row", "probability_index", "value_group_start",
        "value_index", "feature", "valid", "sum",
    ):
        ctx.temp_var(name)
    out = ctx.output.list
    limit = current_unroll_limit()
    if limit == 1:
        product = change_var("sum", mul(
            item(probabilities.list, var("probability_index")), item(values.list, var("value_index")),
        ))
        feature_loop = repeat(width, (
            set_var("sum", 0),
            set_var("probability_index", var("probability_row")),
            set_var("value_index", add(var("value_group_start"), var("feature"))),
            repeat(var("valid"), (
                product,
                change_var("probability_index", 1),
                change_var("value_index", width),
            )),
            append(out, var("sum")),
            change_var("feature", 1),
        ))
    else:
        for name in ("chunks4", "rem4"):
            ctx.temp_var(name)
        chunks4 = var("chunks4")
        rem4 = var("rem4")

        def single_feature_dot4():
            expr = var("sum")
            for t in range(4):
                pi = add(var("probability_index"), t) if t else var("probability_index")
                vi = add(var("value_index"), t * width) if t else var("value_index")
                expr = add(expr, mul(item(probabilities.list, pi), item(values.list, vi)))
            return (
                set_var("sum", expr),
                change_var("probability_index", 4),
                change_var("value_index", 4 * width),
            )

        single_feature_body = (
            set_var("sum", 0),
            set_var("probability_index", var("probability_row")),
            set_var("value_index", add(var("value_group_start"), var("feature"))),
            repeat(chunks4, single_feature_dot4()),
            repeat(rem4, (
                change_var("sum", mul(
                    item(probabilities.list, var("probability_index")),
                    item(values.list, var("value_index")),
                )),
                change_var("probability_index", 1),
                change_var("value_index", width),
            )),
            append(out, var("sum")),
            change_var("feature", 1),
        )
        def make_grouped_value(group_width: int):
            sum_names = tuple(f"sum {chr(ord('a') + i)}" for i in range(group_width))
            for name in (*sum_names, "p0", "p1", "p2", "p3"):
                ctx.temp_var(name)

            def f_expr(svar: str, f_off: int):
                expr = var(svar)
                for t in range(4):
                    off = t * width + f_off
                    vi = add(var("value_index"), off) if off else var("value_index")
                    expr = add(expr, mul(var(f"p{t}"), item(values.list, vi)))
                return set_var(svar, expr)

            return (
                *(set_var(name, 0) for name in sum_names),
                set_var("probability_index", var("probability_row")),
                set_var("value_index", add(var("value_group_start"), var("feature"))),
                repeat(chunks4, (
                    *(
                        set_var(
                            f"p{t}",
                            item(probabilities.list, add(var("probability_index"), t) if t else var("probability_index")),
                        )
                        for t in range(4)
                    ),
                    *(f_expr(sum_names[c], c) for c in range(group_width)),
                    change_var("probability_index", 4),
                    change_var("value_index", 4 * width),
                )),
                repeat(rem4, (
                    set_var("p0", item(probabilities.list, var("probability_index"))),
                    *(
                        change_var(
                            sum_names[c],
                            mul(var("p0"), item(values.list, add(var("value_index"), c) if c else var("value_index"))),
                        )
                        for c in range(group_width)
                    ),
                    change_var("probability_index", 1),
                    change_var("value_index", width),
                )),
                *(append(out, var(name)) for name in sum_names),
                change_var("feature", group_width),
            )

        feature_steps = []
        remaining = width
        if limit >= 8 and remaining >= 8:
            groups8, remaining = divmod(remaining, 8)
            grouped8 = make_grouped_value(8)
            if groups8 == 1:
                feature_steps.extend(grouped8)
            else:
                feature_steps.append(repeat(groups8, grouped8))
        if limit >= 4 and remaining >= 4:
            groups4, remaining = divmod(remaining, 4)
            grouped4 = make_grouped_value(4)
            if groups4 == 1:
                feature_steps.extend(grouped4)
            else:
                feature_steps.append(repeat(groups4, grouped4))
        if remaining == 1:
            feature_steps.extend(single_feature_body)
        elif remaining > 1:
            feature_steps.append(repeat(remaining, single_feature_body))
        feature_loop = tuple(feature_steps)
    features = feature_loop if isinstance(feature_loop, tuple) else (feature_loop,)
    if ctx.options.get("transposed"):
        batches = math.prod(probabilities.shape[:-3])
        heads = probabilities.shape[-3]
        ctx.temp_var("batch_prob_row")
        ctx.temp_var("batch_val_start")
        head_prob_stride = sequence * sequence
        head_val_stride = sequence * width
        chunk_setup = (
            set_var("chunks4", mathop("floor", div(var("valid"), 4))),
            set_var("rem4", mod(var("valid"), 4)),
        ) if limit != 1 else ()
        token_loop = repeat(sequence, (
            set_var("probability_row", var("batch_prob_row")),
            set_var("value_group_start", var("batch_val_start")),
            *chunk_setup,
            repeat(heads, (
                set_var("feature", 0),
                *features,
                change_var("probability_row", head_prob_stride),
                change_var("value_group_start", head_val_stride),
            )),
            change_var("batch_prob_row", sequence),
            change_var("valid", 1),
        ))
        if batches == 1:
            return (
                clear(out),
                set_var("batch_prob_row", 1),
                set_var("batch_val_start", ctx.scalars.get("value_offset", 0) + 1),
                set_var("valid", 1),
                token_loop,
            )
        return (
            clear(out),
            set_var("batch_prob_row", 1),
            set_var("batch_val_start", ctx.scalars.get("value_offset", 0) + 1),
            repeat(batches, (
                set_var("valid", 1),
                token_loop,
                change_var("batch_prob_row", (heads - 1) * head_prob_stride),
                change_var("batch_val_start", heads * head_val_stride),
            )),
        )
    return (
        clear(out),
        set_var("probability_row", 1),
        set_var("value_group_start", ctx.scalars.get("value_offset", 0) + 1),
        repeat(groups, (
            set_var("valid", 1),
            repeat(sequence, (
                *(
                    (
                        set_var("chunks4", mathop("floor", div(var("valid"), 4))),
                        set_var("rem4", mod(var("valid"), 4)),
                    )
                    if limit != 1
                    else ()
                ),
                set_var("feature", 0),
                *features,
                change_var("probability_row", sequence),
                change_var("valid", 1),
            )),
            change_var("value_group_start", sequence * width),
        )),
    )


CAUSAL_VALUE_MATMUL_KERNEL = Kernel(
    "cattorch.causal_value_matmul", _emit_causal_value_matmul,
    name="causal_value_matmul_optimized",
    arguments=("probabilities", "values", "value_offset"),
)


def _emit_qkv_linear(ctx: KernelContext):
    """Write a combined MHA/GQA/MQA QKV projection in head-major segments."""
    source, weight, bias = ctx.inputs["input"], ctx.inputs["weight"], ctx.inputs.get("bias")
    input_shape = source.shape
    batches = math.prod(input_shape[:-2]) if len(input_shape) > 2 else 1
    sequence, embed = input_shape[-2], input_shape[-1]
    query_heads, kv_heads = ctx.scalars["query_heads"], ctx.scalars["kv_heads"]
    projection_heads = query_heads + 2 * kv_heads
    if (
        projection_heads <= 0
        or len(weight.shape) != 2
        or weight.shape[1] != embed
        or weight.shape[0] % projection_heads != 0
    ):
        raise ValueError("QKV projection weight must match query and KV head counts")
    head_width = weight.shape[0] // projection_heads
    limit = current_unroll_limit()
    if limit >= 4 and head_width % 4 == 0:
        batch = min(limit, embed, 8)
        group_rows = 8 if (head_width % 8 == 0 and limit >= 4) else 4
        sum_names = tuple(f"sum {c}" for c in "abcdefgh"[:group_rows])
        for name in (
            "segment_weight", "segment_bias", "batch_input", "token_input",
            "weight_start", "bias_index", "left_index", *sum_names,
            *(f"v{t}" for t in range(batch)),
        ):
            ctx.temp_var(name)
        out = ctx.output.list
        chunks, remainder = divmod(embed, batch)
        loads = tuple(
            set_var(
                f"v{t}",
                item(source.list, add(var("token_input"), t) if t else var("token_input")),
            )
            if chunks == 1 and not remainder
            else set_var(
                f"v{t}",
                item(source.list, add(var("left_index"), t) if t else var("left_index")),
            )
            for t in range(batch)
        )

        def acc_row(svar: str, row_offset: int, width: int):
            expr = var(svar)
            for t in range(width):
                off = row_offset * embed + t
                w_pos = add(var("weight_start"), off) if off else var("weight_start")
                expr = add(expr, mul(var(f"v{t}"), item(weight.list, w_pos)))
            return set_var(svar, expr)

        def body_for(width: int):
            return (
                *loads[:width],
                *(acc_row(sum_names[c], c, width) for c in range(group_rows)),
            )

        dot_stmts = []
        if chunks:
            if chunks == 1 and not remainder:
                dot_stmts.extend(body_for(batch))
            else:
                chunk_body = (
                    *body_for(batch),
                    change_var("weight_start", batch),
                    change_var("left_index", batch),
                )
                if chunks == 1:
                    dot_stmts.extend(chunk_body)
                else:
                    dot_stmts.append(repeat(chunks, chunk_body))
        if remainder:
            rem_loads = tuple(
                set_var(
                    f"v{t}",
                    item(source.list, add(var("left_index"), t) if t else var("left_index")),
                )
                for t in range(remainder)
            )
            dot_stmts.extend((*rem_loads, *(acc_row(sum_names[c], c, remainder) for c in range(group_rows))))
        setup = tuple(
            set_var(
                sum_names[c],
                item(bias.list, add(var("bias_index"), c) if c else var("bias_index")) if bias else 0,
            )
            for c in range(group_rows)
        )
        group_count = head_width // group_rows
        group_body = (
            *setup,
            *((set_var("left_index", var("token_input")),) if not (chunks == 1 and not remainder) else ()),
            *dot_stmts,
            *(append(out, var(name)) for name in sum_names),
            change_var("weight_start", group_rows * embed - (chunks * batch if chunks and (chunks > 1 or remainder) else 0)),
            *((change_var("bias_index", group_rows),) if bias else ()),
        )
        group_loop = repeat(group_count, group_body) if group_count > 1 else group_body
        return (
            clear(out),
            set_var("segment_weight", 1),
            set_var("segment_bias", 1),
            repeat(projection_heads, (
                set_var("batch_input", 1),
                repeat(batches, (
                    set_var("token_input", var("batch_input")),
                    repeat(sequence, (
                        set_var("weight_start", var("segment_weight")),
                        *((set_var("bias_index", var("segment_bias")),) if bias else ()),
                        *(group_loop if isinstance(group_loop, tuple) else (group_loop,)),
                        change_var("token_input", embed),
                    )),
                    change_var("batch_input", sequence * embed),
                )),
                change_var("segment_weight", head_width * embed),
                *((change_var("segment_bias", head_width),) if bias else ()),
            )),
        )

    for name in (
        "segment_weight", "segment_bias", "batch_input", "token_input",
        "weight_start", "weight_index", "bias_index", "left_index", "sum",
    ):
        ctx.temp_var(name)
    out = ctx.output.list
    accumulator = item(bias.list, var("bias_index")) if bias else 0
    dot = _unrolled_dot_statements(
        embed, left_list=source.list, right_list=weight.list, right_index="weight_index", right_step=1,
    )
    return (
        clear(out),
        set_var("segment_weight", 1),
        set_var("segment_bias", 1),
        repeat(projection_heads, (
            set_var("batch_input", 1),
            repeat(batches, (
                set_var("token_input", var("batch_input")),
                repeat(sequence, (
                    set_var("weight_start", var("segment_weight")),
                    set_var("bias_index", var("segment_bias")),
                    repeat(head_width, (
                        set_var("sum", accumulator),
                        set_var("left_index", var("token_input")),
                        set_var("weight_index", var("weight_start")),
                        *dot,
                        append(out, var("sum")),
                        change_var("weight_start", embed),
                        change_var("bias_index", 1),
                    )),
                    change_var("token_input", embed),
                )),
                change_var("batch_input", sequence * embed),
            )),
            change_var("segment_weight", head_width * embed),
            change_var("segment_bias", head_width),
        )),
    )


QKV_LINEAR_KERNEL = Kernel(
    "cattorch.qkv_linear", _emit_qkv_linear, name="qkv_linear_head_major",
    arguments=("input", "weight", "bias", "query_heads", "kv_heads"),
)


__all__ = [
    "CAUSAL_SCORE_KERNEL", "CAUSAL_SOFTMAX_KERNEL", "CAUSAL_VALUE_MATMUL_KERNEL",
    "GROUPED_MIN_MACS", "LINEAR_KERNEL",
    "LOW_RANK_MATMUL_KERNEL", "QKV_LINEAR_KERNEL", "grouped_linear", "matmul_kernel",
    "pruned_matmul_blocks", "pruned_matmul_kernel",
]
