"""Built-in kernels written against the private context interface.

These double as the proof that ``cattorch.kernels.api`` is sufficient: rotary
embedding uses a custom operator and optional index tables, and top-k uses
static tables, private scratch lists and a layout-dependent epilogue.
"""

from __future__ import annotations

import math
from functools import partial

import torch

from cattorch import interface
from cattorch.kernels import numerics
from cattorch.kernels.api import Kernel, KernelContext
from cattorch.kernels.generic import _reduction_layout
from cattorch.kernels.common import (
    _batched_sum_statements,
    _broadcast_index,
    _static_unrolled_repeat,
    _unrolled_offset_dot_statements,
    sigmoid_of,
    tanh_of,
)
from cattorch.scratch.dsl import current_unroll_limit
from cattorch.scratch import (
    add,
    append,
    change_var,
    clear,
    div,
    eq,
    for_each,
    gt,
    if_,
    if_else,
    item,
    length,
    lt,
    mathop,
    mod,
    mul,
    repeat,
    repeat_until,
    replace,
    set_var,
    static_unrolled_repeat,
    sub,
    var,
)


def _validate_rotary_embedding(ctx: KernelContext) -> str | None:
    value_shape = ctx.inputs["value"].shape
    if not value_shape or value_shape[-1] % 2:
        return "Rotary embedding requires an even final dimension"
    try:
        output_shape = torch.broadcast_shapes(
            value_shape, ctx.inputs["cosine"].shape, ctx.inputs["sine"].shape,
        )
    except RuntimeError:
        return "Rotary cosine and sine must broadcast with the input"
    if tuple(output_shape) != tuple(value_shape):
        return "Rotary cosine and sine may not expand the input shape"
    return None


def _rotary_trig_indices(
    ctx: KernelContext,
    cosine,
    sine,
    output_shape: tuple[int, ...],
    first_index,
    second_index,
):
    """Build cosine/sine index expressions and share one table when shapes match."""
    same_shape = tuple(cosine.shape) == tuple(sine.shape)
    shared_table = False
    indices = {}
    for name, tensor in (("cos", cosine), ("sin", sine)):
        map_name = "_rope index map" if same_shape else f"_rope {name} map"
        low, low_table = _broadcast_index(tensor.shape, output_shape, map_name, first_index)
        high, high_table = _broadcast_index(tensor.shape, output_shape, map_name, second_index)
        table = low_table if low_table is not None else high_table
        if table is not None and not (same_shape and shared_table):
            ctx.static_list(map_name, table)
            shared_table = same_shape
        indices[name] = (low, high)
    return indices["cos"], indices["sin"]


def _emit_rotary_embedding(ctx: KernelContext):
    """Fused exact pairwise rotary embedding application."""
    value, cosine, sine = ctx.inputs["value"], ctx.inputs["cosine"], ctx.inputs["sine"]
    output_shape = value.shape
    if not output_shape or output_shape[-1] % 2:
        raise ValueError("rotary embedding requires an even final dimension")
    index = ctx.temp_var("index")
    out = ctx.output.list
    even = var(index)
    odd = add(var(index), 1)
    (cos_even, cos_odd), (sin_even, sin_odd) = _rotary_trig_indices(
        ctx, cosine, sine, output_shape, even, odd,
    )
    pair = (
        append(out, sub(
            mul(item(value.list, even), item(cosine.list, cos_even)),
            mul(item(value.list, odd), item(sine.list, sin_even)),
        )),
        append(out, add(
            mul(item(value.list, odd), item(cosine.list, cos_odd)),
            mul(item(value.list, even), item(sine.list, sin_odd)),
        )),
        change_var(index, 2),
    )
    return (
        clear(out),
        set_var(index, 1),
        static_unrolled_repeat(
            math.prod(output_shape) // 2, pair, max_factor=4, priority=3,
        ),
    )


def _emit_rotary_half(ctx: KernelContext):
    """Fused exact Hugging Face RoPE, pairing position ``i`` with ``i + half``.

    Each row writes its first half, then its second half, so the output is
    appended in order.
    """
    value, cosine, sine = ctx.inputs["value"], ctx.inputs["cosine"], ctx.inputs["sine"]
    output_shape = value.shape
    if not output_shape or output_shape[-1] % 2:
        raise ValueError("rotary embedding requires an even final dimension")
    half = output_shape[-1] // 2
    index = ctx.temp_var("index")
    out = ctx.output.list
    first = var(index)
    second = add(var(index), half)
    (cos_low, cos_high), (sin_low, sin_high) = _rotary_trig_indices(
        ctx, cosine, sine, output_shape, first, second,
    )
    low_half = _static_unrolled_repeat(half, (
        append(out, sub(
            mul(item(value.list, first), item(cosine.list, cos_low)),
            mul(item(value.list, second), item(sine.list, sin_low)),
        )),
        change_var(index, 1),
    ))
    high_half = _static_unrolled_repeat(half, (
        append(out, add(
            mul(item(value.list, second), item(cosine.list, cos_high)),
            mul(item(value.list, first), item(sine.list, sin_high)),
        )),
        change_var(index, 1),
    ))
    row = (*low_half, change_var(index, -half), *high_half, change_var(index, half))
    rows = math.prod(output_shape) // output_shape[-1]
    return (
        clear(out),
        set_var(index, 1),
        *(row if rows == 1 else (repeat(rows, row),)),
    )


def _emit_topk(ctx: KernelContext, *, values: bool):
    """Select the ``k`` largest or smallest entries along one dimension.

    Each group runs in one pass: ``k == 1`` tracks the best item in scalar
    variables, and ``k > 1`` maintains a sorted length-``k`` buffer whose
    threshold filters out non-candidates in a single comparison. Ties keep the
    lower position. The ``cattorch.topk_values`` target writes values and
    ``cattorch.topk_indices`` writes zero-based positions.
    """
    source = ctx.inputs["value"]
    shape = source.shape
    k = int(ctx.scalars["k"])
    dim = int(ctx.scalars["dim"]) % max(len(shape), 1)
    compare = gt if ctx.scalars["largest"] else lt
    extent = shape[dim] if shape else 1
    if not 0 <= k <= extent:
        raise ValueError(f"topk: selected index k out of range (k={k}, extent={extent})")
    out = ctx.output.list
    if not shape:
        # PyTorch returns a scalar even for topk(scalar, k=0).
        return (clear(out), append(out, item(source.list, 1) if values else 0))
    stride = math.prod(shape[dim + 1:])
    groups = math.prod(shape) // extent if extent else 0
    if k <= 0 or extent <= 0 or groups <= 0:
        return (clear(out),)
    _, _, bases, _ = _reduction_layout(shape, (dim,))
    bases_list = ctx.static_list("topk_bases", [base + 1 for base in bases]) if groups > 1 else None
    if groups > 1:
        ctx.temp_var("group")
    order_list = scratch = None
    order = []
    if stride != 1:
        # Results are group-major; permute them into PyTorch's layout.
        outer = groups // stride
        for block in range(outer):
            for rank in range(k):
                for offset in range(stride):
                    group = block * stride + offset
                    order.append(group * k + rank + 1)
        order_list = ctx.static_list("topk_order", order)
        scratch = ctx.temp_list("topk_scratch", len(order))

    base_expr = item(bases_list, var("group")) if bases_list is not None else bases[0] + 1
    candidate = item(source.list, var("index"))
    if k == 1:
        for name in ("base", "index", "position", "best", "acc"):
            ctx.temp_var(name)
        body = (
            set_var("base", base_expr),
            set_var("best", 1),
            set_var("acc", item(source.list, var("base"))),
            set_var("index", add(var("base"), stride) if stride != 1 else add(var("base"), 1)),
            set_var("position", 2),
            repeat(extent - 1, (
                if_(compare(candidate, var("acc")), (
                    set_var("best", var("position")), set_var("acc", candidate),
                )),
                change_var("index", stride),
                change_var("position", 1),
            )),
            append(out, var("acc") if values else sub(var("best"), 1)),
            *((change_var("group", 1),) if groups > 1 else ()),
        )
    else:
        initial = k
        rest = extent - initial
        direct_out = groups == 1 and stride == 1
        vals = out if direct_out and values else ctx.temp_list("topk_vals", initial)
        ids = (
            None if values
            else (out if direct_out else ctx.temp_list("topk_ids", initial))
        )
        for name in ("index", "position", "cand", "pos", "probe", "done"):
            ctx.temp_var(name)
        if initial > 1:
            ctx.temp_var("filled")
        if rest > 0:
            ctx.temp_var("threshold")

        def insert_sorted(start_pos):
            shift_body = [
                replace(vals, add(var("pos"), 1), var("probe")),
                *((replace(ids, add(var("pos"), 1), item(ids, var("pos"))),) if not values else ()),
                change_var("pos", -1),
            ]
            return (
                set_var("pos", start_pos),
                set_var("done", 0),
                repeat_until(eq(var("done"), 1), (
                    if_else(
                        gt(var("pos"), 0),
                        (
                            set_var("probe", item(vals, var("pos"))),
                            if_else(
                                compare(var("cand"), var("probe")),
                                tuple(shift_body),
                                (set_var("done", 1),),
                            ),
                        ),
                        (set_var("done", 1),),
                    ),
                )),
                replace(vals, add(var("pos"), 1), var("cand")),
                *((replace(ids, add(var("pos"), 1), sub(var("position"), 1)),) if not values else ()),
            )

        body_steps: list = []
        if vals != out:
            body_steps.append(clear(vals))
        if ids is not None and ids != out:
            body_steps.append(clear(ids))
        body_steps.extend((
            set_var("index", base_expr),
            set_var("position", 1),
            append(vals, candidate),
            *((append(ids, 0),) if not values else ()),
        ))
        if initial > 1:
            body_steps.extend((
                change_var("index", stride),
                set_var("position", 2),
                set_var("filled", 1),
                repeat(initial - 1, (
                    append(vals, 0),
                    *((append(ids, 0),) if not values else ()),
                    set_var("cand", candidate),
                    *insert_sorted(var("filled")),
                    change_var("filled", 1),
                    change_var("index", stride),
                    change_var("position", 1),
                )),
            ))
        if rest > 0:
            body_steps.extend((
                set_var("threshold", item(vals, initial)),
                repeat(rest, (
                    set_var("cand", candidate),
                    if_(compare(var("cand"), var("threshold")), (
                        *insert_sorted(initial - 1),
                        set_var("threshold", item(vals, initial)),
                    )),
                    change_var("index", stride),
                    change_var("position", 1),
                )),
            ))
        if not direct_out:
            src_list = vals if values else ids
            body_steps.extend((
                set_var("pos", 1),
                repeat(initial, (
                    append(out, item(src_list, var("pos"))),
                    change_var("pos", 1),
                )),
            ))
        if groups > 1:
            body_steps.append(change_var("group", 1))
        body = tuple(body_steps)
    if groups == 1:
        program_body = [clear(out), *body]
    else:
        program_body = [clear(out), set_var("group", 1), repeat(groups, body)]
    if stride != 1:
        program_body += [
            clear(scratch),
            set_var("index", 1),
            repeat(len(order), (
                append(scratch, item(out, item(order_list, var("index")))),
                change_var("index", 1),
            )),
            clear(out),
            set_var("index", 1),
            repeat(len(order), (
                append(out, item(scratch, var("index"))),
                change_var("index", 1),
            )),
        ]
    return tuple(program_body)


# ── Automatic generation ────────────────────────────────────────────────────
# ``cattorch::sequence_row`` and ``cattorch::cached_attention`` come from
# ``cattorch.capture.autoregressive``. The compiler binds their cache inputs to the
# ``cattorch K/V cache n`` lists and drops their ``position`` input: both
# kernels read the position from ``cattorch cache length``, which the
# generation wrapper keeps equal to the number of cached tokens.

_POSITION = interface.CACHE_LENGTH


def _attention_geometry(shapes):
    q, k, v, cache_k, cache_v = shapes
    headless = len(q) == 3
    heads = 1 if headless else q[-3]
    kv_heads = 1 if headless else k[-3]
    return headless, heads, kv_heads, q[-1], v[-1], cache_k[-2]


def _validate_cached_attention(ctx: KernelContext) -> str | None:
    names = ("q", "k", "v", "k_cache", "v_cache")
    if any(name not in ctx.inputs for name in names):
        return "cached attention needs q, k, v and both caches"
    q, k, v, cache_k, cache_v = (ctx.inputs[name].shape for name in names)
    if len(q) not in (3, 4) or not (len(q) == len(k) == len(v) == len(cache_k) == len(cache_v)):
        return "cached attention takes [B, H, 1, D] (or [B, 1, D]) tensors"
    if q[0] != 1 or q[-2] != 1 or k[-2] != 1 or v[-2] != 1:
        return "cached attention processes one token of one sequence"
    headless, heads, kv_heads, width, value_width, capacity = _attention_geometry(
        (q, k, v, cache_k, cache_v),
    )
    groups = int(ctx.scalars["kv_groups"])
    if k[-1] != width or cache_k[-1] != width or cache_v[-1] != value_width:
        return "cached attention key and value widths do not match the caches"
    if groups < 1 or heads != kv_heads * groups:
        return f"{heads} query heads are not {groups} x {kv_heads} key/value heads"
    if cache_v[-2] != capacity:
        return "the key and value caches differ in length"
    return None


def _emit_cached_attention(ctx: KernelContext):
    """One causal attention step over the generation K/V cache lists.

    Appends the new key and value rows to their caches, then for each query
    head scores it against every cached key (``cache_tokens`` of them),
    softmaxes and applies the cached values. Grouped-query heads share the key
    and value head ``head // kv_groups``.

    A positive ``window`` attends only to the last ``window`` cached tokens.
    ``slopes`` adds ``slope * (key - query)`` per head (ALiBi), and ``sinks``
    adds a per-head logit to the softmax denominator only (GPT-OSS).
    """
    q, k, v = ctx.inputs["q"], ctx.inputs["k"], ctx.inputs["v"]
    k_cache, v_cache = ctx.inputs["k_cache"], ctx.inputs["v_cache"]
    _, heads, kv_heads, width, value_width, capacity = _attention_geometry(
        tuple(info.shape for info in (q, k, v, k_cache, v_cache)),
    )
    groups = int(ctx.scalars["kv_groups"])
    scale = float(ctx.scalars["scale"])
    window = int(ctx.scalars.get("window") or 0)
    slopes, sinks = ctx.inputs.get("slopes"), ctx.inputs.get("sinks")
    key_row = kv_heads * width
    value_row = kv_heads * value_width
    stride = int(ctx.options.get("cache_stride", 0))
    key_stride = stride or key_row
    value_stride = stride or value_row
    k_cache_shards = tuple(ctx.options.get("k_cache_shards", ()))
    v_cache_shards = tuple(ctx.options.get("v_cache_shards", ()))
    tokens_per_shard = int(ctx.options.get("cache_tokens_per_shard", 0))
    sharded_cache = tokens_per_shard > 0 and len(k_cache_shards) > 1 and len(v_cache_shards) == len(k_cache_shards)
    if sharded_cache:
        k_shard_lists = (k_cache.list, *k_cache_shards[1:])
        v_shard_lists = (v_cache.list, *v_cache_shards[1:])
        for extra_list in (*k_cache_shards[1:], *v_cache_shards[1:]):
            if extra_list not in ctx._lists:
                ctx._lists.append(extra_list)
        shard_slices = tuple(
            (idx * tokens_per_shard, min((idx + 1) * tokens_per_shard, capacity), k_list, v_list)
            for idx, (k_list, v_list) in enumerate(zip(k_shard_lists, v_shard_lists))
        )
    else:
        k_shard_lists = (k_cache.list,)
        v_shard_lists = (v_cache.list,)
        shard_slices = ((0, capacity, k_cache.list, v_cache.list),)
    base_name = ctx.options.get("cache_base_variable")
    base = 0
    if base_name:
        base = var(ctx.temp_var(str(base_name)))
    position = ctx.temp_var(_POSITION)
    for name in (
        "copy_index", "cache_tokens", "query_start", "left_index", "key_offset",
        "key_head", "value_head", "heads_on_key", "feature", "value_index",
        "score_index", "sum", "denominator", "score", "maximum",
        *(("attend_tokens", "first_token") if window else ()),
        *(("shard_tok",) if sharded_cache else ()),
        *(("shard_start", "shard_end") if sharded_cache and window else ()),
        *(("head_number",) if slopes is not None or sinks is not None else ()),
        *(("key_distance",) if slopes is not None else ()),
    ):
        ctx.temp_var(name)
    scores = ctx.temp_list("attention scores", capacity)
    out = ctx.output.list

    def append_row(source: str, cache: str, count: int):
        return (
            set_var("copy_index", 1),
            *_static_unrolled_repeat(count, (
                append(cache, item(source, var("copy_index"))),
                change_var("copy_index", 1),
            )),
        )

    def _for_each_cache_shard(build_body):
        statements = []
        for s_start, s_end, k_list, v_list in shard_slices:
            if window:
                start_setup = (
                    set_var("shard_start", s_start),
                    if_(gt(var("first_token"), s_start), (set_var("shard_start", var("first_token")),)),
                    set_var("shard_end", s_end),
                    if_(lt(var("cache_tokens"), s_end), (set_var("shard_end", var("cache_tokens")),)),
                    set_var("shard_tok", sub(var("shard_end"), var("shard_start"))),
                )
                guard = gt(var("shard_tok"), 0)
                offset_from_shard = lambda expr, st: add(expr, mul(sub(var("shard_start"), s_start), st))
                statements.extend((
                    *start_setup,
                    if_(guard, build_body(k_list, v_list, var("shard_tok"), offset_from_shard)),
                ))
            else:
                tok_setup = (
                    set_var("shard_tok", s_end - s_start),
                    if_(lt(var("cache_tokens"), s_end), (set_var("shard_tok", sub(var("cache_tokens"), s_start)),)),
                )
                statements.append(if_(
                    gt(var("cache_tokens"), s_start),
                    (*tok_setup, *build_body(k_list, v_list, var("shard_tok"), lambda expr, _st: expr)),
                ))
        return tuple(statements)

    def _append_dispatch(slices):
        if len(slices) == 1:
            _s_start, _s_end, k_list, v_list = slices[0]
            return (*append_row(k.list, k_list, key_row), *append_row(v.list, v_list, value_row))
        mid = len(slices) // 2
        split = slices[mid][0]
        return (if_else(
            lt(var(position), split),
            _append_dispatch(slices[:mid]),
            _append_dispatch(slices[mid:]),
        ),)

    dot = _unrolled_offset_dot_statements(
        width, left_list=q.list, right_list=k_cache.list, right_offset="key_offset",
    )
    if slopes is not None:
        ctx.temp_var("slope")
    logit = mul(var("sum"), scale)
    if slopes is not None:
        logit = add(logit, mul(var("slope"), var("key_distance")))
    sink = None if sinks is None else item(sinks.list, var("head_number"))
    # Without a window every cached token is attended, from the first.
    tokens = var("attend_tokens") if window else var("cache_tokens")

    def from_first(start, stride):
        return add(start, mul(var("first_token"), stride)) if window else start

    score_step = (
        set_var("score", logit),
        append(scores, var("score")),
        if_(gt(var("score"), var("maximum")), (set_var("maximum", var("score")),)),
    )
    if slopes is not None:
        score_step += (change_var("key_distance", 1),)
    sink_term = () if sink is None else (
        change_var("denominator", mathop("e ^", sub(sink, var("maximum")))),
    )
    limit = current_unroll_limit()
    if sharded_cache:
        def _build_score_shard(k_list, _v_list, tok_expr, shift_offset):
            shard_dot = _unrolled_offset_dot_statements(
                width, left_list=q.list, right_list=k_list, right_offset="key_offset",
            )
            return (
                set_var("key_offset", shift_offset(sub(var("key_head"), var("query_start")), key_stride)),
                repeat(tok_expr, (
                    set_var("sum", 0),
                    set_var("left_index", var("query_start")),
                    *shard_dot,
                    *score_step,
                    change_var("key_offset", key_stride),
                )),
            )

        score_loop = _for_each_cache_shard(_build_score_shard)
    else:
        score_loop = (
            repeat(tokens, (
                set_var("sum", 0),
                set_var("left_index", var("query_start")),
                *dot,
                *score_step,
                change_var("key_offset", key_stride),
            )),
        )
    if limit >= 4:
        for name in ("tokens4", "tokens_rem"):
            ctx.temp_var(name)
        tokens4 = var("tokens4")
        tokens_rem = var("tokens_rem")
        norm_step = lambda off: (
            set_var(
                "score",
                mathop("e ^", sub(
                    item(scores, add(var("score_index"), off) if off else var("score_index")),
                    var("maximum"),
                )),
            ),
            replace(scores, add(var("score_index"), off) if off else var("score_index"), var("score")),
            change_var("denominator", var("score")),
        )
        normalize = (
            set_var("denominator", 0),
            set_var("score_index", 1),
            repeat(tokens4, (
                *(stmt for off in range(4) for stmt in norm_step(off)),
                change_var("score_index", 4),
            )),
            repeat(tokens_rem, (
                *norm_step(0),
                change_var("score_index", 1),
            )),
            *sink_term,
        )
    else:
        normalize = (
            set_var("denominator", 0),
            set_var("score_index", 1),
            repeat(tokens, (
                set_var("score", mathop("e ^", sub(item(scores, var("score_index")), var("maximum")))),
                replace(scores, var("score_index"), var("score")),
                change_var("denominator", var("score")),
                change_var("score_index", 1),
            )),
            *sink_term,
        )
    if limit >= 4:
        for name in ("tokens4", "tokens_rem", *(("shard_tokens4", "shard_tokens_rem") if sharded_cache else ())):
            ctx.temp_var(name)
        tokens4 = var("tokens4")
        tokens_rem = var("tokens_rem")
        if sharded_cache:
            shard_tokens4 = var("shard_tokens4")
            shard_tokens_rem = var("shard_tokens_rem")

            def _build_single_value_shard(_k_list, v_list, tok_expr, shift_offset):
                return (
                    set_var("shard_tokens4", mathop("floor", div(tok_expr, 4))),
                    set_var("shard_tokens_rem", mod(tok_expr, 4)),
                    set_var("value_index", shift_offset(add(var("value_head"), var("feature")), value_stride)),
                    repeat(shard_tokens4, (
                        set_var("sum", add(
                            add(
                                add(
                                    add(
                                        var("sum"),
                                        mul(item(scores, var("score_index")), item(v_list, var("value_index"))),
                                    ),
                                    mul(item(scores, add(var("score_index"), 1)), item(v_list, add(var("value_index"), value_stride))),
                                ),
                                mul(item(scores, add(var("score_index"), 2)), item(v_list, add(var("value_index"), 2 * value_stride))),
                            ),
                            mul(item(scores, add(var("score_index"), 3)), item(v_list, add(var("value_index"), 3 * value_stride))),
                        )),
                        change_var("score_index", 4),
                        change_var("value_index", 4 * value_stride),
                    )),
                    repeat(shard_tokens_rem, (
                        change_var("sum", mul(
                            item(scores, var("score_index")),
                            item(v_list, var("value_index")),
                        )),
                        change_var("score_index", 1),
                        change_var("value_index", value_stride),
                    )),
                )

            single_value_loop = (
                set_var("sum", 0),
                set_var("score_index", 1),
                *_for_each_cache_shard(_build_single_value_shard),
                append(out, div(var("sum"), var("denominator"))),
                change_var("feature", 1),
            )
        else:
            single_value_loop = (
                set_var("sum", 0),
                set_var("score_index", 1),
                set_var("value_index", from_first(
                    add(var("value_head"), var("feature")), value_stride,
                )),
                repeat(tokens4, (
                    set_var("sum", add(
                        add(
                            add(
                                add(
                                    var("sum"),
                                    mul(item(scores, var("score_index")), item(v_cache.list, var("value_index"))),
                                ),
                                mul(item(scores, add(var("score_index"), 1)), item(v_cache.list, add(var("value_index"), value_stride))),
                            ),
                            mul(item(scores, add(var("score_index"), 2)), item(v_cache.list, add(var("value_index"), 2 * value_stride))),
                        ),
                        mul(item(scores, add(var("score_index"), 3)), item(v_cache.list, add(var("value_index"), 3 * value_stride))),
                    )),
                    change_var("score_index", 4),
                    change_var("value_index", 4 * value_stride),
                )),
                repeat(tokens_rem, (
                    change_var("sum", mul(
                        item(scores, var("score_index")),
                        item(v_cache.list, var("value_index")),
                    )),
                    change_var("score_index", 1),
                    change_var("value_index", value_stride),
                )),
                append(out, div(var("sum"), var("denominator"))),
                change_var("feature", 1),
            )
        def make_grouped_value(group_width: int):
            sum_names = tuple(f"sum {chr(ord('a') + i)}" for i in range(group_width))
            for name in (*sum_names, "p0", "p1", "p2", "p3"):
                ctx.temp_var(name)

            def v_expr(v_list: str, svar: str, f_off: int):
                expr = var(svar)
                for t in range(4):
                    off = t * value_stride + f_off
                    vi = add(var("value_index"), off) if off else var("value_index")
                    expr = add(expr, mul(var(f"p{t}"), item(v_list, vi)))
                return set_var(svar, expr)

            if sharded_cache:
                def _build_grouped_shard(_k_list, v_list, tok_expr, shift_offset):
                    return (
                        set_var("shard_tokens4", mathop("floor", div(tok_expr, 4))),
                        set_var("shard_tokens_rem", mod(tok_expr, 4)),
                        set_var("value_index", shift_offset(add(var("value_head"), var("feature")), value_stride)),
                        repeat(shard_tokens4, (
                            *(
                                set_var(
                                    f"p{t}",
                                    item(scores, add(var("score_index"), t) if t else var("score_index")),
                                )
                                for t in range(4)
                            ),
                            *(v_expr(v_list, sum_names[c], c) for c in range(group_width)),
                            change_var("score_index", 4),
                            change_var("value_index", 4 * value_stride),
                        )),
                        repeat(shard_tokens_rem, (
                            set_var("p0", item(scores, var("score_index"))),
                            *(
                                change_var(
                                    sum_names[c],
                                    mul(var("p0"), item(v_list, add(var("value_index"), c) if c else var("value_index"))),
                                )
                                for c in range(group_width)
                            ),
                            change_var("score_index", 1),
                            change_var("value_index", value_stride),
                        )),
                    )

                return (
                    *(set_var(name, 0) for name in sum_names),
                    set_var("score_index", 1),
                    *_for_each_cache_shard(_build_grouped_shard),
                    *(append(out, div(var(name), var("denominator"))) for name in sum_names),
                    change_var("feature", group_width),
                )

            return (
                *(set_var(name, 0) for name in sum_names),
                set_var("score_index", 1),
                set_var("value_index", from_first(
                    add(var("value_head"), var("feature")), value_stride,
                )),
                repeat(tokens4, (
                    *(
                        set_var(
                            f"p{t}",
                            item(scores, add(var("score_index"), t) if t else var("score_index")),
                        )
                        for t in range(4)
                    ),
                    *(v_expr(v_cache.list, sum_names[c], c) for c in range(group_width)),
                    change_var("score_index", 4),
                    change_var("value_index", 4 * value_stride),
                )),
                repeat(tokens_rem, (
                    set_var("p0", item(scores, var("score_index"))),
                    *(
                        change_var(
                            sum_names[c],
                            mul(var("p0"), item(v_cache.list, add(var("value_index"), c) if c else var("value_index"))),
                        )
                        for c in range(group_width)
                    ),
                    change_var("score_index", 1),
                    change_var("value_index", value_stride),
                )),
                *(append(out, div(var(name), var("denominator"))) for name in sum_names),
                change_var("feature", group_width),
            )

        value_loop = []
        remaining = value_width
        if limit >= 8 and remaining >= 8:
            groups8, remaining = divmod(remaining, 8)
            grouped8 = make_grouped_value(8)
            if groups8 == 1:
                value_loop.extend(grouped8)
            else:
                value_loop.append(repeat(groups8, grouped8))
        if remaining >= 4:
            groups4, remaining = divmod(remaining, 4)
            grouped4 = make_grouped_value(4)
            if groups4 == 1:
                value_loop.extend(grouped4)
            else:
                value_loop.append(repeat(groups4, grouped4))
        if remaining == 1:
            value_loop.extend(single_value_loop)
        elif remaining > 1:
            value_loop.append(repeat(remaining, single_value_loop))
        value_projection = tuple(value_loop)
    elif sharded_cache:
        def _build_compact_value_shard(_k_list, v_list, tok_expr, shift_offset):
            return (
                set_var("value_index", shift_offset(add(var("value_head"), var("feature")), value_stride)),
                repeat(tok_expr, (
                    change_var("sum", mul(
                        item(scores, var("score_index")),
                        item(v_list, var("value_index")),
                    )),
                    change_var("score_index", 1),
                    change_var("value_index", value_stride),
                )),
            )

        value_projection = (repeat(value_width, (
            set_var("sum", 0),
            set_var("score_index", 1),
            *_for_each_cache_shard(_build_compact_value_shard),
            append(out, div(var("sum"), var("denominator"))),
            change_var("feature", 1),
        )),)
    else:
        value_projection = (repeat(value_width, (
            set_var("sum", 0),
            set_var("score_index", 1),
            set_var("value_index", from_first(
                add(var("value_head"), var("feature")), value_stride,
            )),
            repeat(tokens, (
                change_var("sum", mul(
                    item(scores, var("score_index")),
                    item(v_cache.list, var("value_index")),
                )),
                change_var("score_index", 1),
                change_var("value_index", value_stride),
            )),
            append(out, div(var("sum"), var("denominator"))),
            change_var("feature", 1),
        )),)
    head = (
        clear(scores),
        # A sink takes part in the maximum, so the shifted exponents stay small.
        set_var("maximum", "-Infinity" if sink is None else sink),
        set_var("key_offset", from_first(
            sub(var("key_head"), var("query_start")), key_stride,
        )),
        *(() if slopes is None else (
            set_var("slope", item(slopes.list, var("head_number"))),
            set_var("key_distance", sub(
                var("first_token") if window else 0, var(position),
            )),
        )),
        *score_loop,
        *normalize,
        set_var("feature", 0),
        if_else(numerics.finite(var("maximum")), tuple(value_projection),
                (repeat(width, (append(out, numerics.nan()),)),)),
        change_var("query_start", width),
        *(() if slopes is None and sinks is None else (change_var("head_number", 1),)),
        change_var("heads_on_key", 1),
        if_(gt(var("heads_on_key"), groups - 1), (
            set_var("heads_on_key", 0),
            change_var("key_head", width),
            change_var("value_head", value_width),
        )),
    )
    attend = (
        clear(out),
        set_var("cache_tokens", add(var(position), 1)),
        *(() if not window else (
            set_var("first_token", 0),
            if_(gt(var("cache_tokens"), window), (
                set_var("first_token", sub(var("cache_tokens"), window)),
            )),
            set_var("attend_tokens", sub(var("cache_tokens"), var("first_token"))),
        )),
        *(
            (
                set_var("tokens4", mathop("floor", div(tokens, 4))),
                set_var("tokens_rem", mod(tokens, 4)),
            )
            if limit >= 4
            else ()
        ),
        *(() if slopes is None and sinks is None else (set_var("head_number", 1),)),
        set_var("query_start", 1),
        set_var("key_head", add(base, 1)),
        set_var("value_head", add(base, 1)),
        set_var("heads_on_key", 0),
        repeat(heads, head),
    )
    gate = ctx.options.get("hidden_prefill_gate")
    if gate:
        # The final layer's attention output only feeds the logits, which a
        # hidden prefill token never reads: keep the cache append, skip the rest.
        attend = (if_(eq(var(ctx.temp_var(str(gate))), 1), attend),)
    return (
        *(_append_dispatch(shard_slices) if sharded_cache else (
            *append_row(k.list, k_cache.list, key_row),
            *append_row(v.list, v_cache.list, value_row),
        )),
        *attend,
    )


def _validate_sequence_row(ctx: KernelContext) -> str | None:
    shape = ctx.inputs["table"].shape
    axis = int(ctx.scalars["axis"])
    if not shape or not -len(shape) <= axis < len(shape):
        return "sequence_row axis is outside the table"
    return None


def _emit_sequence_row(ctx: KernelContext):
    """Copy row ``cattorch cache length`` of a position table along one axis."""
    table = ctx.inputs["table"]
    shape = table.shape
    axis = int(ctx.scalars["axis"]) % len(shape)
    rows = shape[axis]
    inner = math.prod(shape[axis + 1:])
    outer = math.prod(shape[:axis])
    position = ctx.temp_var(_POSITION)
    index = ctx.temp_var("row_index")
    out = ctx.output.list
    copy = _static_unrolled_repeat(inner, (
        append(out, item(table.list, var(index))),
        change_var(index, 1),
    ))
    if outer == 1:
        loop = copy
    else:
        gap = (rows - 1) * inner
        loop = (repeat(outer, (*copy, *((change_var(index, gap),) if gap else ()))),)
    return (
        clear(out),
        set_var(index, add(mul(var(position), inner), 1)),
        *loop,
    )


def _validate_anchored_rope_pair(ctx: KernelContext) -> str | None:
    anchor_cos = ctx.inputs["anchor_cos"].shape
    anchor_sin = ctx.inputs["anchor_sin"].shape
    if len(anchor_cos) != 2 or anchor_cos != anchor_sin:
        return "anchored_rope_pair anchors must be matching 2D tables"
    freqs = anchor_cos[-1]
    if freqs < 1:
        return "anchored_rope_pair requires at least one frequency"
    if int(ctx.scalars["stride"]) < 1:
        return "anchored_rope_pair stride must be positive"
    if int(ctx.scalars["layout"]) not in (0, 1):
        return "anchored_rope_pair layout must be 0 (half) or 1 (pair)"
    if len(ctx.scalars["delta_cos"]) != freqs or len(ctx.scalars["delta_sin"]) != freqs:
        return "anchored_rope_pair delta vectors must match the anchor width"
    return None


def _emit_anchored_rope_pair(ctx: KernelContext):
    """Reconstruct a ``(cos, sin)`` RoPE row pair via bounded angle-addition steps."""
    anchor_cos = ctx.inputs["anchor_cos"]
    anchor_sin = ctx.inputs["anchor_sin"]
    freqs = anchor_cos.shape[-1]
    stride = int(ctx.scalars["stride"])
    layout = int(ctx.scalars["layout"])
    delta_cos = [float(value) for value in ctx.scalars["delta_cos"]]
    delta_sin = [float(value) for value in ctx.scalars["delta_sin"]]
    dc_list = ctx.static_list("rope delta cos", delta_cos)
    ds_list = ctx.static_list("rope delta sin", delta_sin)
    sin_buf = ctx.temp_list("rope sin row", freqs if layout == 0 else freqs * 2)
    position = ctx.temp_var(_POSITION)
    anchor_idx = ctx.temp_var("anchor_index")
    steps = ctx.temp_var("steps")
    freq_i = ctx.temp_var("freq")
    c = ctx.temp_var("cos")
    s = ctx.temp_var("sin")
    dc = ctx.temp_var("dc")
    ds = ctx.temp_var("ds")
    nc = ctx.temp_var("nc")
    out = ctx.output.list

    if layout == 0:
        emit_pair = (
            append(out, var(c)),
            append(sin_buf, var(s)),
        )
        finish = (
            for_each(freq_i, freqs, (append(out, item(out, var(freq_i))),)),
            repeat(2, (
                for_each(freq_i, freqs, (append(out, item(sin_buf, var(freq_i))),)),
            )),
        )
    else:
        emit_pair = (
            append(out, var(c)),
            append(out, var(c)),
            append(sin_buf, var(s)),
            append(sin_buf, var(s)),
        )
        finish = (
            for_each(freq_i, freqs * 2, (append(out, item(sin_buf, var(freq_i))),)),
        )

    return (
        clear(out),
        clear(sin_buf),
        set_var(anchor_idx, add(mul(mathop("floor", div(var(position), stride)), freqs), 1)),
        set_var(steps, mod(var(position), stride)),
        for_each(freq_i, freqs, (
            set_var(c, item(anchor_cos.list, var(anchor_idx))),
            set_var(s, item(anchor_sin.list, var(anchor_idx))),
            set_var(dc, item(dc_list, var(freq_i))),
            set_var(ds, item(ds_list, var(freq_i))),
            if_(gt(var(steps), 0), (
                repeat(var(steps), (
                    set_var(nc, sub(mul(var(c), var(dc)), mul(var(s), var(ds)))),
                    set_var(s, add(mul(var(s), var(dc)), mul(var(c), var(ds)))),
                    set_var(c, var(nc)),
                )),
            )),
            *emit_pair,
            change_var(anchor_idx, 1),
        )),
        *finish,
    )


def _index_bases(index_shape, target_shape, dim: int) -> list[int]:
    """One-based flat positions in ``target_shape`` of each index entry, with
    the ``dim`` coordinate set to zero."""
    strides = [math.prod(target_shape[axis + 1:]) for axis in range(len(target_shape))]
    bases = []
    for position in range(math.prod(index_shape)):
        offset, remainder = 0, position
        for axis in reversed(range(len(index_shape))):
            coordinate = remainder % index_shape[axis]
            remainder //= index_shape[axis]
            if axis != dim:
                offset += coordinate * strides[axis]
        bases.append(offset + 1)
    return bases


def _validate_runtime_index(ctx: KernelContext) -> str | None:
    source, index = ctx.inputs["self"], ctx.inputs["index"]
    # PyTorch treats a scalar as a length-one vector for indexing.
    source_shape, index_shape = source.shape or (1,), index.shape or (1,)
    if len(index_shape) != len(source_shape):
        return "index must have as many dimensions as the input"
    dim = int(ctx.scalars["dim"]) % len(source_shape)
    if any(
        index_shape[axis] > source_shape[axis]
        for axis in range(len(source_shape)) if axis != dim
    ):
        return "index may not be larger than the input outside dim"
    src = ctx.inputs.get("src")
    if src is not None:
        src_shape = src.shape or (1,)
        if len(index_shape) != len(src_shape) or any(
            size > available for size, available in zip(index_shape, src_shape)
        ):
            return "index may not be larger than src"
    return None


def _validate_scatter(ctx: KernelContext) -> str | None:
    if ctx.scalars.get("reduce") not in (None, "none"):
        return "this scatter takes no reduction"
    return _validate_runtime_index(ctx)


# The identity each reduction starts a target from without ``include_self``.
_SCATTER_REDUCTIONS = {
    "sum": 0, "add": 0, "mean": 0, "prod": 1, "multiply": 1,
    "amax": -math.inf, "amin": math.inf,
}


def _validate_scatter_reduce(ctx: KernelContext) -> str | None:
    reduce = ctx.scalars.get("reduce", "sum")
    if reduce not in _SCATTER_REDUCTIONS:
        return f"scatter reduction {reduce!r} is not supported"
    return _validate_runtime_index(ctx)


def _emit_check_index(ctx: KernelContext):
    """Copy indices the model computed, failing the call on one out of range.

    ``cattorch::check_index``: an index outside ``low`` to ``high - 1`` sets
    the status to ``invalid item`` for the input it came from, unless an
    earlier one did, and the block then writes no output.
    """
    index = ctx.inputs["index"]
    low, high = int(ctx.scalars["low"]), int(ctx.scalars["high"])
    status = ctx.temp_var(interface.STATUS_VARIABLE)
    position = ctx.temp_var("index")
    count = ctx.temp_var("index count")
    invalid = interface.invalid_item(interface.input_name(int(ctx.scalars["position"])))
    value = item(index.list, var(position))
    out = ctx.output.list
    return (
        clear(out),
        set_var(count, length(index.list)),
        for_each(position, var(count), (
            *interface._index_checks(value, low, high, (
                if_(eq(var(status), interface.OK), (set_var(status, invalid),)),
            )),
            append(out, value),
        )),
    )


def _emit_gather(ctx: KernelContext):
    """``gather`` whose indices are computed at run time: one read per output."""
    source, index = ctx.inputs["self"], ctx.inputs["index"]
    dim = int(ctx.scalars["dim"]) % max(len(source.shape), 1)
    stride = math.prod(source.shape[dim + 1:])
    bases = ctx.static_list("gather_bases", _index_bases(index.shape, source.shape, dim))
    position = ctx.temp_var("index")
    out = ctx.output.list
    return (
        clear(out),
        set_var(position, 1),
        repeat(index.numel, (
            append(out, item(source.list, add(
                item(bases, var(position)), mul(item(index.list, var(position)), stride),
            ))),
            change_var(position, 1),
        )),
    )


def _emit_scatter_reduce(ctx: KernelContext, *, scalar: bool, default: str | None = None):
    """``scatter_add`` and ``scatter_reduce``: combine each entry into its target.

    Targets start from the input, or from the reduction's identity without
    ``include_self``. A mean also counts the values reaching each position.
    """
    source, index = ctx.inputs["self"], ctx.inputs["index"]
    dim = int(ctx.scalars["dim"]) % max(len(source.shape), 1)
    stride = math.prod(source.shape[dim + 1:])
    reduce = default or ctx.scalars.get("reduce") or "sum"
    include_self = bool(ctx.scalars.get("include_self", True))
    targets = ctx.static_list("scatter_targets", _index_bases(index.shape, source.shape, dim))
    position = ctx.temp_var("index")
    target = ctx.temp_var("target")
    if scalar:
        written = ctx.scalars["value"]
    else:
        src = ctx.inputs["src"]
        sources = ctx.static_list(
            "scatter_sources", _index_bases(index.shape, src.shape, len(src.shape)),
        )
        written = item(src.list, item(sources, var(position)))
    out = ctx.output.list
    current = item(out, var(target))
    if reduce in {"amax", "amin"}:
        better = gt if reduce == "amax" else numerics.smaller
        combine = (if_(better(written, current), (replace(out, var(target), written),)),)
    elif reduce in {"prod", "multiply"}:
        combine = (replace(out, var(target), mul(current, written)),)
    else:
        combine = (replace(out, var(target), add(current, written)),)

    def each_entry(*statements):
        return (
            set_var(position, 1),
            repeat(index.numel, (
                set_var(target, add(
                    item(targets, var(position)), mul(item(index.list, var(position)), stride),
                )),
                *statements,
                change_var(position, 1),
            )),
        )

    body = [
        clear(out),
        set_var(position, 1),
        repeat(source.numel, (
            append(out, item(source.list, var(position))),
            change_var(position, 1),
        )),
    ]
    if not include_self:
        body += each_entry(replace(out, var(target), _SCATTER_REDUCTIONS[reduce]))
    if reduce == "mean":
        counts = ctx.temp_list("scatter_counts", source.numel)
        body += [
            clear(counts),
            repeat(source.numel, (append(counts, 1 if include_self else 0),)),
        ]
        body += each_entry(
            *combine,
            replace(counts, var(target), add(item(counts, var(target)), 1)),
        )
        body += [
            set_var(position, 1),
            repeat(source.numel, (
                if_(gt(item(counts, var(position)), 0), (replace(
                    out, var(position),
                    div(item(out, var(position)), item(counts, var(position))),
                ),)),
                change_var(position, 1),
            )),
        ]
    else:
        body += each_entry(*combine)
    return tuple(body)


def _emit_scatter(ctx: KernelContext, *, scalar: bool):
    """``scatter`` whose indices are computed at run time: copy, then write."""
    source, index = ctx.inputs["self"], ctx.inputs["index"]
    dim = int(ctx.scalars["dim"]) % max(len(source.shape), 1)
    stride = math.prod(source.shape[dim + 1:])
    targets = ctx.static_list("scatter_targets", _index_bases(index.shape, source.shape, dim))
    position = ctx.temp_var("index")
    if scalar:
        written = ctx.scalars["value"]
    else:
        src = ctx.inputs["src"]
        # Each index entry reads ``src`` at its own coordinates; no axis is
        # replaced, so pass a ``dim`` past the last axis.
        sources = ctx.static_list(
            "scatter_sources", _index_bases(index.shape, src.shape, len(src.shape)),
        )
        written = item(src.list, item(sources, var(position)))
    out = ctx.output.list
    return (
        clear(out),
        set_var(position, 1),
        repeat(source.numel, (
            append(out, item(source.list, var(position))),
            change_var(position, 1),
        )),
        set_var(position, 1),
        repeat(index.numel, (
            replace(out, add(
                item(targets, var(position)), mul(item(index.list, var(position)), stride),
            ), written),
            change_var(position, 1),
        )),
    )


_GATES = {"gru": 3, "lstm": 4, "rnn_tanh": 1, "rnn_relu": 1}


def _sigmoid(value):
    return sigmoid_of(value)


def _tanh(value):
    # Matches the elementwise tanh kernel.
    return tanh_of(value)


def _emit_recurrent_scan(ctx: KernelContext):
    """Step a GRU, LSTM or RNN layer through time in one Scratch loop.

    Each step takes the hidden-to-hidden product into a scratch list, applies
    the gates unit by unit while updating a private copy of the state, then
    appends the state to the output. The cost is one ``G * H * P`` product per
    step and batch item, and the generated program does not grow with the
    sequence length.
    """
    gates, state_in, weight = ctx.inputs["gates"], ctx.inputs["state"], ctx.inputs["weight"]
    bias, projection = ctx.inputs.get("bias"), ctx.inputs.get("projection")
    kind = str(ctx.scalars["kind"])
    steps, batch, gate_width = gates.shape
    width = state_in.shape[-1]
    hidden = gate_width // _GATES[kind]
    previous = weight.shape[1]
    for name in ("scan_gate", "scan_state", "scan_weight", "scan_unit", "scan_index", "scan_acc",
                 "scan_cell"):
        ctx.temp_var(name)
    state = ctx.temp_list("scan_state", batch * width)
    recurrent = ctx.temp_list("scan_recurrent", gate_width)
    raw = ctx.temp_list("scan_raw", hidden) if projection is not None else None
    out = ctx.output.list

    def gate(number):
        offset = add(var("scan_unit"), number * hidden)
        return add(item(gates.list, add(var("scan_gate"), offset)), item(recurrent, offset))

    def state_at(offset):
        return add(var("scan_state"), offset)

    scan_batch = min(current_unroll_limit(), 8)
    if scan_batch >= 2 and previous >= 2:
        product_dot = _batched_sum_statements(
            previous,
            lambda offset: mul(
                item(weight.list, add(var("scan_weight"), add(var("scan_index"), offset) if offset else var("scan_index"))),
                item(state, state_at(add(var("scan_index"), offset) if offset else var("scan_index"))),
            ),
            accumulator="scan_acc",
            advances=lambda step: (change_var("scan_index", step),),
            batch=min(scan_batch, previous),
        )
    else:
        product_dot = (static_unrolled_repeat(previous, (
            change_var("scan_acc", mul(
                item(weight.list, add(var("scan_weight"), var("scan_index"))),
                item(state, state_at(var("scan_index"))),
            )),
            change_var("scan_index", 1),
        ), max_factor=4, priority=3),)
    product = (
        set_var("scan_acc", 0 if bias is None else item(bias.list, var("scan_unit"))),
        set_var("scan_index", 1),
        *product_dot,
        append(recurrent, var("scan_acc")),
        change_var("scan_weight", previous),
        change_var("scan_unit", 1),
    )
    unit = var("scan_unit")
    if kind == "gru":
        # ``scan_cell`` holds the candidate state n, ``scan_acc`` the update gate z.
        update = (
            set_var("scan_acc", _sigmoid(gate(1))),
            set_var("scan_cell", _tanh(add(
                item(gates.list, add(var("scan_gate"), add(unit, 2 * hidden))),
                mul(_sigmoid(gate(0)), item(recurrent, add(unit, 2 * hidden))),
            ))),
            replace(state, state_at(unit), add(var("scan_cell"), mul(
                var("scan_acc"), sub(item(state, state_at(unit)), var("scan_cell")),
            ))),
        )
    elif kind == "lstm":
        cell = state_at(add(unit, previous))
        hidden_value = mul(_sigmoid(gate(3)), _tanh(var("scan_cell")))
        update = (
            set_var("scan_cell", add(
                mul(_sigmoid(gate(1)), item(state, cell)),
                mul(_sigmoid(gate(0)), _tanh(gate(2))),
            )),
            replace(state, cell, var("scan_cell")),
            replace(raw, unit, hidden_value) if raw is not None
            else replace(state, state_at(unit), hidden_value),
        )
    elif kind == "rnn_tanh":
        update = (replace(state, state_at(unit), _tanh(gate(0))),)
    else:
        update = (
            set_var("scan_acc", gate(0)),
            if_else(gt(var("scan_acc"), 0), (
                replace(state, state_at(unit), var("scan_acc")),
            ), (replace(state, state_at(unit), 0),)),
        )
    project = ()
    if raw is not None:
        if scan_batch >= 2 and hidden >= 2:
            project_dot = _batched_sum_statements(
                hidden,
                lambda offset: mul(
                    item(projection.list, add(var("scan_weight"), add(var("scan_index"), offset) if offset else var("scan_index"))),
                    item(raw, add(var("scan_index"), offset) if offset else var("scan_index")),
                ),
                accumulator="scan_acc",
                advances=lambda step: (change_var("scan_index", step),),
                batch=min(scan_batch, hidden),
            )
        else:
            project_dot = (static_unrolled_repeat(hidden, (
                change_var("scan_acc", mul(
                    item(projection.list, add(var("scan_weight"), var("scan_index"))),
                    item(raw, var("scan_index")),
                )),
                change_var("scan_index", 1),
            ), max_factor=4, priority=3),)
        # The projected hidden state replaces the first ``previous`` entries.
        project = (
            set_var("scan_weight", 0),
            set_var("scan_unit", 1),
            repeat(previous, (
                set_var("scan_acc", 0),
                set_var("scan_index", 1),
                *project_dot,
                replace(state, state_at(unit), var("scan_acc")),
                change_var("scan_weight", hidden),
                change_var("scan_unit", 1),
            )),
        )
    reverse = bool(ctx.scalars["reverse"])
    if reverse:
        # Steps run from the last to the first but are written in time order.
        write = (replace(out, add(var("scan_out"), var("scan_index")),
                         item(state, state_at(var("scan_index")))),)
    else:
        write = (append(out, item(state, state_at(var("scan_index")))),)
    per_item = (
        clear(recurrent),
        set_var("scan_weight", 0),
        set_var("scan_unit", 1),
        repeat(gate_width, product),
        set_var("scan_unit", 1),
        repeat(hidden, (*update, change_var("scan_unit", 1))),
        *project,
        set_var("scan_index", 1),
        repeat(width, (*write, change_var("scan_index", 1))),
        change_var("scan_state", width),
        change_var("scan_gate", gate_width),
        change_var("scan_out", width),
    )
    if raw is not None:
        per_item = (clear(raw), repeat(hidden, (append(raw, 0),)), *per_item)
    ctx.temp_var("scan_out")
    count = (
        div(length(gates.list), batch * gate_width) if gates.dynamic_axis is not None else steps
    )
    step = (set_var("scan_state", 0), repeat(batch, per_item))
    if reverse:
        start = (
            set_var("scan_gate", mul(sub(count, 1), batch * gate_width)),
            set_var("scan_out", mul(sub(count, 1), batch * width)),
            repeat(mul(count, batch * width), (append(out, 0),)),
        )
        step += (
            change_var("scan_gate", -2 * batch * gate_width),
            change_var("scan_out", -2 * batch * width),
        )
    else:
        start = (set_var("scan_gate", 0), set_var("scan_out", 0))
    return (
        clear(out),
        clear(state),
        set_var("scan_index", 1),
        repeat(batch * width, (
            append(state, item(state_in.list, var("scan_index"))),
            change_var("scan_index", 1),
        )),
        *start,
        repeat(count, step),
    )


def _emit_recurrent_final(ctx: KernelContext):
    """Copy the first or last step of ``recurrent_scan``'s output."""
    steps = ctx.inputs["steps"]
    size = math.prod(steps.shape[1:])
    position = ctx.temp_var("index")
    if ctx.scalars["reverse"]:
        first = 1
    else:
        first = sub(length(steps.list), size - 1) if steps.dynamic_axis is not None else (
            steps.numel - size + 1
        )
    out = ctx.output.list
    return (
        clear(out),
        set_var(position, first),
        repeat(size, (append(out, item(steps.list, var(position))), change_var(position, 1))),
    )


def _runtime_layout(tensor, dim: int):
    """``(outer, extent, inner)`` item counts before, along and after ``dim``.

    The count that holds a runtime axis is an expression the list's length
    gives; the others are integers.
    """
    shape = tensor.shape
    counts = [math.prod(shape[:dim]), shape[dim], math.prod(shape[dim + 1:])]
    axis = tensor.dynamic_axis
    if axis is not None:
        part = 0 if axis < dim else 1 if axis == dim else 2
        others = math.prod(count for index, count in enumerate(counts) if index != part)
        counts[part] = length(tensor.list) if others == 1 else div(length(tensor.list), others)
    return tuple(counts)


def _emit_runtime_length(ctx: KernelContext):
    """The number of items along a runtime axis."""
    value = ctx.inputs["value"]
    _, extent, _ = _runtime_layout(value, int(ctx.scalars["dim"]) % len(value.shape))
    out = ctx.output.list
    return (clear(out), append(out, extent))


def _emit_runtime_expand(ctx: KernelContext):
    """Repeat a fixed tensor's one item along ``dim`` to a runtime extent."""
    value, like = ctx.inputs["value"], ctx.inputs["like"]
    dim = int(ctx.scalars["dim"]) % len(like.shape)
    outer, extent, inner = _runtime_layout(like, dim)
    base, position = ctx.temp_var("expand base"), ctx.temp_var("expand position")
    out = ctx.output.list
    return (
        clear(out),
        set_var(base, 1),
        repeat(outer, (
            repeat(extent, (
                set_var(position, var(base)),
                repeat(inner, (
                    append(out, item(value.list, var(position))),
                    change_var(position, 1),
                )),
            )),
            change_var(base, inner),
        )),
    )


def _emit_runtime_reduce(ctx: KernelContext):
    """Reduce along a runtime axis, one output per position around it."""
    value = ctx.inputs["value"]
    dim = int(ctx.scalars["dim"]) % len(value.shape)
    kind = ctx.scalars["kind"]
    outer, extent, inner = _runtime_layout(value, dim)
    count, base, column, position, total = (
        ctx.temp_var(f"reduce {name}") for name in ("count", "base", "column", "position", "total")
    )
    current = item(value.list, var(position))
    if kind in {"amax", "amin"}:
        start = (set_var(total, current), change_var(position, inner))
        steps = sub(var(count), 1)
        better = gt(current, var(total)) if kind == "amax" else lt(current, var(total))
        combine = if_(better, (set_var(total, current),))
    elif kind == "prod":
        start, steps = (set_var(total, 1),), var(count)
        combine = set_var(total, mul(var(total), current))
    else:
        start, steps = (set_var(total, 0),), var(count)
        combine = change_var(total, current)
    result = div(var(total), var(count)) if kind == "mean" else var(total)
    out = ctx.output.list
    return (
        clear(out),
        set_var(count, extent),
        set_var(base, 0),
        repeat(outer, (
            set_var(column, 1),
            repeat(inner, (
                set_var(position, add(var(base), var(column))),
                *start,
                repeat(steps, (combine, change_var(position, inner))),
                append(out, result),
                change_var(column, 1),
            )),
            change_var(base, mul(var(count), inner)),
        )),
    )


def _emit_scan(ctx: KernelContext, *, product: bool):
    """Running sum or product along ``dim``, in one pass over the values.

    The output starts as a copy of the input; then each value past the first
    along ``dim`` is combined with the one ``inner`` places before it.
    """
    value = ctx.inputs["self"]
    if not value.shape:
        return (clear(ctx.output.list), append(ctx.output.list, item(value.list, 1)))
    dim = int(ctx.scalars["dim"]) % len(value.shape)
    outer, extent, inner = _runtime_layout(value, dim)
    out = ctx.output.list
    index, position = ctx.temp_var("scan index"), ctx.temp_var("scan position")
    combine = mul if product else add
    return (
        clear(out),
        set_var(index, 1),
        repeat(length(value.list), (
            append(out, item(value.list, var(index))),
            change_var(index, 1),
        )),
        set_var(position, add(inner, 1)),
        repeat(outer, (
            repeat(mul(sub(extent, 1), inner), (
                replace(out, var(position), combine(
                    item(out, var(position)), item(out, sub(var(position), inner)),
                )),
                change_var(position, 1),
            )),
            change_var(position, inner),
        )),
    )


def _emit_runtime_softmax(ctx: KernelContext):
    """Softmax along a runtime axis: maximum, sum of exponentials, then scale."""
    value = ctx.inputs["value"]
    dim = int(ctx.scalars["dim"]) % len(value.shape)
    outer, extent, inner = _runtime_layout(value, dim)
    count, base, column, start, position, peak, total = (
        ctx.temp_var(f"softmax {name}")
        for name in ("count", "base", "column", "start", "position", "peak", "total")
    )
    current = item(value.list, var(position))
    shifted = sub(current, var(peak))
    if ctx.scalars["log"]:
        result = sub(shifted, mathop("ln", var(total)))
    else:
        result = div(mathop("e ^", shifted), var(total))
    out = ctx.output.list
    # Positions along the axis are ``inner`` apart, so with ``inner > 1`` the
    # output is filled first and written in place.
    write = append(out, result) if inner == 1 else replace(out, var(position), result)
    invalid = append(out, numerics.nan()) if inner == 1 else replace(out, var(position), numerics.nan())
    prefill = () if inner == 1 else (repeat(length(value.list), (append(out, 0),)),)
    return (
        clear(out),
        *prefill,
        set_var(count, extent),
        set_var(base, 0),
        repeat(outer, (
            set_var(column, 1),
            repeat(inner, (
                set_var(start, add(var(base), var(column))),
                set_var(position, var(start)),
                set_var(peak, current),
                repeat(sub(var(count), 1), (
                    change_var(position, inner),
                    if_(gt(current, var(peak)), (set_var(peak, current),)),
                )),
                set_var(total, 0),
                set_var(position, var(start)),
                repeat(var(count), (
                    change_var(total, mathop("e ^", shifted)),
                    change_var(position, inner),
                )),
                set_var(position, var(start)),
                if_else(numerics.finite(var(peak)),
                        (repeat(var(count), (write, change_var(position, inner))),),
                        (repeat(var(count), (invalid, change_var(position, inner))),)),
                change_var(column, 1),
            )),
            change_var(base, mul(var(count), inner)),
        )),
    )


def _matrix(tensor, side: str):
    """``(batch, rows, columns, runtime)`` of a matmul operand.

    A vector is a row on the left and a column on the right. ``runtime`` is
    ``rows`` or ``columns`` when that dimension holds the runtime extent.
    """
    shape = tensor.shape
    if len(shape) == 1:
        shape = (1, shape[0]) if side == "left" else (shape[0], 1)
        axis = None if tensor.dynamic_axis is None else (1 if side == "left" else 0)
    else:
        axis = None if tensor.dynamic_axis is None else tensor.dynamic_axis - (len(shape) - 2)
    batch = math.prod(shape[:-2])
    runtime = {0: "rows", 1: "columns"}.get(axis) if axis is not None else None
    if axis is not None and runtime is None:
        raise ValueError("a runtime matmul extent must be a matrix dimension")
    return batch, shape[-2], shape[-1], runtime


def _emit_runtime_matmul(ctx: KernelContext):
    """``left @ right`` whose contraction, or right's columns, have a runtime extent."""
    left, right = ctx.inputs["left"], ctx.inputs["right"]
    left_batch, rows, inner, left_runtime = _matrix(left, "left")
    right_batch, _, columns, right_runtime = _matrix(right, "right")
    batch = max(left_batch, right_batch)
    if {left_batch, right_batch} - {1, batch}:
        raise ValueError("runtime matmul operands need the same batch dimensions")
    size, width, left_base, right_base, row, column, left_position, right_position, total = (
        ctx.temp_var(f"matmul {name}") for name in (
            "inner", "columns", "left base", "right base", "row", "column",
            "left position", "right position", "total",
        )
    )
    contraction = inner
    if left_runtime == "columns":
        contraction = div(length(left.list), left_batch * rows) if left_batch * rows != 1 else (
            length(left.list)
        )
    elif left_runtime is not None:
        raise ValueError("the left operand's rows can't have a runtime extent here")
    if right_runtime == "columns":
        columns = div(length(right.list), mul(right_batch, var(size)) if right_batch != 1 else var(
            size,
        ))
    out = ctx.output.list
    return (
        clear(out),
        set_var(size, contraction),
        set_var(width, columns),
        set_var(left_base, 0),
        set_var(right_base, 0),
        repeat(batch, (
            set_var(row, 0),
            repeat(rows, (
                set_var(column, 1),
                repeat(var(width), (
                    set_var(total, 0),
                    set_var(left_position, add(add(var(left_base), var(row)), 1)),
                    set_var(right_position, add(var(right_base), var(column))),
                    repeat(var(size), (
                        change_var(total, mul(
                            item(left.list, var(left_position)),
                            item(right.list, var(right_position)),
                        )),
                        change_var(left_position, 1),
                        change_var(right_position, var(width)),
                    )),
                    append(out, var(total)),
                    change_var(column, 1),
                )),
                change_var(row, var(size)),
            )),
            *((change_var(left_base, mul(rows, var(size))),) if left_batch > 1 else ()),
            *((change_var(right_base, mul(var(size), var(width))),) if right_batch > 1 else ()),
        )),
    )


def _emit_runtime_cat(ctx: KernelContext):
    """Join two tensors along an axis where either has a runtime extent."""
    first, second = ctx.inputs["first"], ctx.inputs["second"]
    dim = int(ctx.scalars["dim"]) % len(first.shape)
    outer, first_extent, inner = _runtime_layout(first, dim)
    _, second_extent, _ = _runtime_layout(second, dim)
    first_width, second_width, first_position, second_position = (
        ctx.temp_var(f"cat {name}")
        for name in ("first width", "second width", "first position", "second position")
    )
    out = ctx.output.list
    return (
        clear(out),
        set_var(first_width, mul(first_extent, inner)),
        set_var(second_width, mul(second_extent, inner)),
        set_var(first_position, 1),
        set_var(second_position, 1),
        repeat(outer, (
            repeat(var(first_width), (
                append(out, item(first.list, var(first_position))),
                change_var(first_position, 1),
            )),
            repeat(var(second_width), (
                append(out, item(second.list, var(second_position))),
                change_var(second_position, 1),
            )),
        )),
    )


_END = 2**63 - 1


def _emit_runtime_slice(ctx: KernelContext):
    """Copy ``start:end`` along a runtime axis, counting negatives from its end."""
    value = ctx.inputs["value"]
    dim = int(ctx.scalars["dim"]) % len(value.shape)
    outer, extent, inner = _runtime_layout(value, dim)
    count, first, last, base, position = (
        ctx.temp_var(f"slice {name}") for name in ("count", "first", "last", "base", "position")
    )

    def bound(name, offset):
        if offset >= _END:
            return (set_var(name, var(count)),)
        place = add(var(count), offset) if offset < 0 else offset
        return (
            set_var(name, place),
            if_(lt(var(name), 0), (set_var(name, 0),)),
            if_(gt(var(name), var(count)), (set_var(name, var(count)),)),
        )

    out = ctx.output.list
    return (
        clear(out),
        set_var(count, extent),
        *bound(first, int(ctx.scalars["start"])),
        *bound(last, int(ctx.scalars["end"])),
        if_(lt(var(last), var(first)), (set_var(last, var(first)),)),
        set_var(base, 0),
        repeat(outer, (
            set_var(position, add(add(var(base), mul(var(first), inner)), 1)),
            repeat(mul(sub(var(last), var(first)), inner), (
                append(out, item(value.list, var(position))),
                change_var(position, 1),
            )),
            change_var(base, mul(var(count), inner)),
        )),
    )


BUILTIN_KERNELS = (
    Kernel(
        "cattorch.runtime_length.default", _emit_runtime_length, name="runtime_length",
    ),
    Kernel(
        "cattorch.runtime_reduce.default", _emit_runtime_reduce, name="runtime_reduce",
    ),
    Kernel(
        "cattorch.runtime_expand.default", _emit_runtime_expand, name="runtime_expand",
    ),
    Kernel(
        "cattorch.runtime_softmax.default", _emit_runtime_softmax, name="runtime_softmax",
    ),
    Kernel(
        "cattorch.runtime_matmul.default", _emit_runtime_matmul, name="runtime_matmul",
    ),
    Kernel("cattorch.runtime_cat.default", _emit_runtime_cat, name="runtime_cat"),
    Kernel("cattorch.runtime_slice.default", _emit_runtime_slice, name="runtime_slice"),
    Kernel(
        "cattorch.recurrent_scan.default", _emit_recurrent_scan, name="recurrent_scan",
    ),
    Kernel(
        "cattorch.recurrent_final.default", _emit_recurrent_final, name="recurrent_final",
    ),
    Kernel("cattorch.check_index.default", _emit_check_index, name="check_index"),
    Kernel(
        "aten.gather.default", _emit_gather, name="gather_runtime",
        validator=_validate_runtime_index,
    ),
    Kernel(
        "aten.scatter.src", partial(_emit_scatter, scalar=False), name="scatter_runtime",
        validator=_validate_scatter,
    ),
    Kernel(
        "aten.scatter.value", partial(_emit_scatter, scalar=True), name="scatter_runtime",
        validator=_validate_scatter,
    ),
    Kernel(
        "aten.scatter_add.default", partial(_emit_scatter_reduce, scalar=False, default="sum"),
        name="scatter_reduce", validator=_validate_runtime_index,
    ),
    Kernel(
        "aten.scatter_reduce.two", partial(_emit_scatter_reduce, scalar=False),
        name="scatter_reduce", validator=_validate_scatter_reduce,
    ),
    Kernel(
        "aten.scatter.reduce", partial(_emit_scatter_reduce, scalar=False),
        name="scatter_reduce", validator=_validate_scatter_reduce,
    ),
    Kernel(
        "aten.scatter.value_reduce", partial(_emit_scatter_reduce, scalar=True),
        name="scatter_reduce", validator=_validate_scatter_reduce,
    ),
    Kernel("aten.cumsum.default", partial(_emit_scan, product=False), name="cumsum"),
    Kernel("aten.cumprod.default", partial(_emit_scan, product=True), name="cumprod"),
    Kernel(
        "cattorch.rotary_embedding.default",
        _emit_rotary_embedding,
        name="rotary_embedding_fused",
        validator=_validate_rotary_embedding,
    ),
    Kernel(
        "cattorch.rotary_half.default",
        _emit_rotary_half,
        name="rotary_half_fused",
        validator=_validate_rotary_embedding,
    ),
    Kernel(
        "cattorch.topk_values.default",
        partial(_emit_topk, values=True),
        name="topk_generic",
    ),
    Kernel(
        "cattorch.topk_indices.default",
        partial(_emit_topk, values=False),
        name="topk_generic",
    ),
    Kernel(
        "cattorch.sequence_row.default",
        _emit_sequence_row,
        name="sequence_row",
        validator=_validate_sequence_row,
    ),
    Kernel(
        "cattorch.anchored_rope_pair.default",
        _emit_anchored_rope_pair,
        name="anchored_rope_pair",
        validator=_validate_anchored_rope_pair,
    ),
    Kernel(
        "cattorch.cached_attention.default",
        _emit_cached_attention,
        name="cached_attention",
        validator=_validate_cached_attention,
    ),
)
