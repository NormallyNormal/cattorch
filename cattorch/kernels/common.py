"""Building blocks shared by the library's kernels."""

import math

import torch

from cattorch.scratch.dsl import (
    add,
    append,
    change_var,
    current_unroll_limit,
    div,
    item,
    mathop,
    mod,
    mul,
    repeat,
    set_var,
    static_unrolled_repeat,
    sub,
    var,
)


# Activation formulas shared by the elementwise, linear-epilogue and expert
# kernels, so their results agree exactly.

def sigmoid_of(value):
    """``1 / (1 + e^-x)``."""
    return div(1, add(1, mathop("e ^", mul(-1, value))))


def tanh_of(value):
    """``2 / (1 + e^-2x) - 1``, which doesn't overflow for large ``x``."""
    return sub(div(2, add(1, mathop("e ^", mul(-2, value)))), 1)


def tanh_gelu_inner(value):
    """``sqrt(2 / pi) * (x + 0.044715 x^3)``; tanh GELU is
    ``0.5 x (1 + tanh(inner))``."""
    return mul(0.7978845608028654, add(value, mul(0.044715, mul(mul(value, value), value))))


def _batched_sum_statements(
    count: int,
    term_at,
    *,
    accumulator: str,
    advances,
    batch: int,
):
    """Sum ``count`` terms into ``accumulator`` in left-to-right order.

    Each batch of ``batch`` terms executes one ``set_var`` and one index
    update per running index instead of a ``change_var`` per MAC, while
    preserving exact left-to-right float64 addition order.
    """
    if not isinstance(count, int):
        if batch <= 1:
            return (repeat(count, (change_var(accumulator, term_at(0)), *advances(1))),)
        expr = var(accumulator)
        for offset in range(batch):
            expr = add(expr, term_at(offset))
        return (
            repeat(mathop("floor", div(count, batch)), (set_var(accumulator, expr), *advances(batch))),
            repeat(mod(count, batch), (change_var(accumulator, term_at(0)), *advances(1))),
        )
    chunks, remainder = divmod(count, batch)
    statements = []
    if chunks:
        expr = var(accumulator)
        for offset in range(batch):
            expr = add(expr, term_at(offset))
        chunk_body = (set_var(accumulator, expr), *advances(batch))
        if chunks == 1:
            statements.extend(chunk_body if remainder else (set_var(accumulator, expr),))
        else:
            statements.append(repeat(chunks, chunk_body))
    if remainder == 1:
        statements.append(change_var(accumulator, term_at(0)))
    elif remainder > 1:
        expr = var(accumulator)
        for offset in range(remainder):
            expr = add(expr, term_at(offset))
        statements.append(set_var(accumulator, expr))
    return tuple(statements)


def _unrolled_dot_statements(
    inner: int,
    *,
    left_list: str,
    right_list: str,
    right_index: str,
    right_step: int,
    factor: int = 8,
):
    """Build a batched/unrolled dot product with no dead final increments."""
    if inner <= 0:
        return ()
    batch = min(factor, current_unroll_limit(), inner)
    if batch <= 1:
        product = change_var(
            "sum",
            mul(
                item(left_list, var("left_index")),
                item(right_list, var(right_index)),
            ),
        )
        advancing_step = (
            product,
            change_var("left_index", 1),
            change_var(right_index, right_step),
        )
        return (static_unrolled_repeat(
            inner,
            advancing_step,
            max_factor=1,
            final_step=(product,),
            priority=3,
        ),)

    def term_at(offset: int):
        li = var("left_index") if offset == 0 else add(var("left_index"), offset)
        ri = (
            var(right_index) if offset == 0
            else add(var(right_index), offset * right_step)
        )
        return mul(item(left_list, li), item(right_list, ri))

    return _batched_sum_statements(
        inner,
        term_at,
        accumulator="sum",
        advances=lambda step: (
            change_var("left_index", step),
            change_var(right_index, step * right_step),
        ),
        batch=batch,
    )


def _unrolled_offset_dot_statements(
    inner: int,
    *,
    left_list: str,
    right_list: str,
    right_offset: str,
    factor: int = 8,
):
    """Build a contiguous dot using ``right_offset + left_index`` addressing."""
    if inner <= 0:
        return ()
    batch = min(factor, current_unroll_limit(), inner)
    if batch <= 1:
        product = change_var(
            "sum",
            mul(
                item(left_list, var("left_index")),
                item(right_list, add(var(right_offset), var("left_index"))),
            ),
        )
        return (static_unrolled_repeat(
            inner,
            (product, change_var("left_index", 1)),
            max_factor=1,
            final_step=(product,),
            priority=3,
        ),)

    def term_at(offset: int):
        li = var("left_index") if offset == 0 else add(var("left_index"), offset)
        return mul(
            item(left_list, li),
            item(right_list, add(var(right_offset), li)),
        )

    return _batched_sum_statements(
        inner,
        term_at,
        accumulator="sum",
        advances=lambda step: (change_var("left_index", step),),
        batch=batch,
    )


def _chunked_index_statements(
    count,
    step_at,
    *,
    advances,
    factor: int = 8,
    advance_remainder: bool = False,
):
    """Run ``count`` steps in chunks of ``batch``, advancing pointers once per chunk."""
    limit = min(factor, current_unroll_limit())
    if isinstance(count, int):
        if count <= 0:
            return ()
        batch = min(limit, count)
        if batch <= 1:
            if count == 1 and not advance_remainder:
                return tuple(step_at(0))
            step = (*step_at(0), *advances(1))
            return (repeat(count, step),) if count > 1 else step
        chunks, remainder = divmod(count, batch)
        statements = []
        if chunks:
            need_advance = advance_remainder or chunks > 1 or remainder > 0
            chunk_body = tuple(stmt for off in range(batch) for stmt in step_at(off))
            if need_advance:
                chunk_body = (*chunk_body, *advances(batch))
            if chunks == 1:
                statements.extend(chunk_body)
            else:
                statements.append(repeat(chunks, chunk_body))
        if remainder:
            statements.extend(stmt for off in range(remainder) for stmt in step_at(off))
            if advance_remainder:
                statements.extend(advances(remainder))
        return tuple(statements)

    if limit <= 1:
        return (repeat(count, (*step_at(0), *advances(1))),)
    chunk_body = (
        *(stmt for off in range(limit) for stmt in step_at(off)),
        *advances(limit),
    )
    tail_body = (*step_at(0), *advances(1))
    return (
        repeat(mathop("floor", div(count, limit)), chunk_body),
        repeat(mod(count, limit), tail_body),
    )


def _unrolled_copy_statements(
    source: str,
    index: str,
    count: int,
    factor: int = 8,
    *,
    destination: str,
):
    """Append a contiguous span with one pointer update per chunk."""
    return _chunked_index_statements(
        count,
        lambda offset: (
            append(destination, item(source, add(var(index), offset) if offset else var(index))),
        ),
        advances=lambda step: (change_var(index, step),),
        factor=factor,
        advance_remainder=True,
    )


def _static_unrolled_repeat(count: int, step, factor: int = 4):
    """Lower a static repeat count with fewer Scratch loop dispatches."""
    return (static_unrolled_repeat(
        count, tuple(step), max_factor=factor, priority=2,
    ),)


def argument_at(ctx, position: int, default=None):
    """The tensor or value a kernel's call passed at ``position``.

    ``default`` if the call passed fewer arguments.
    """
    if position >= len(ctx.argument_names):
        return default
    name = ctx.argument_names[position]
    return ctx.inputs[name] if name in ctx.inputs else ctx.scalars.get(name)


def _broadcast_index(shape, output_shape, map_name: str, index=None):
    """Return a cheap exact flat index and any required export-time map."""
    index = var("index") if index is None else index
    shape = tuple(shape)
    output_shape = tuple(output_shape)
    size = math.prod(shape)
    if size == 1:
        return 1, None
    if shape == output_shape:
        return index, None

    # A suffix tensor repeats as one contiguous flat span, covering common
    # bias and causal-mask broadcasting without an auxiliary list lookup.
    trimmed = shape
    while trimmed and trimmed[0] == 1:
        trimmed = trimmed[1:]
    if trimmed and len(trimmed) <= len(output_shape) and trimmed == output_shape[-len(trimmed):]:
        return add(mod(sub(index, 1), math.prod(trimmed)), 1), None

    padded = (1,) * (len(output_shape) - len(shape)) + shape
    indices = torch.arange(size).reshape(padded).expand(output_shape).reshape(-1)
    values = (indices + 1).tolist()
    return item(map_name, index), values
