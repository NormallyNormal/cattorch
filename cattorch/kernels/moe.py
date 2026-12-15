"""Scratch-native banked sparse mixture-of-experts executors."""

from __future__ import annotations

import math



from cattorch.kernels.api import Kernel, KernelContext
from cattorch.kernels.common import (
    _static_unrolled_repeat,
)
from cattorch.scratch.dsl import (
    add, append, change_var, clear, current_unroll_limit, div, eq, gt, if_, if_else, index_of, item,
    mathop, mul, not_, repeat, replace, set_var, sub, var,
)
from cattorch.kernels.expert_program import _EXPERT_VARIABLES, ExpertProgram, expert_program


def _moe_batched_dot(inner: int, tap, rows: tuple[dict, ...], advances, batch: int):
    """Build batched shared-tap MACs for MoE router and expert projections."""
    chunks, remainder = divmod(inner, batch)
    loads = tuple(set_var(f"v{t}", tap(t)) for t in range(batch))

    def body_for(count: int):
        updates = []
        for spec in rows:
            expr = var(spec["sum"])
            right_list = spec["right_list"]
            r_var = spec["right_index"]
            r_off = spec["right_offset"]
            for t in range(count):
                off = r_off + t
                pos = add(var(r_var), off) if off else var(r_var)
                expr = add(expr, mul(var(f"v{t}"), item(right_list, pos)))
            updates.append(set_var(spec["sum"], expr))
        return (*loads[:count], *updates)

    stmts = []
    if chunks:
        chunk_body = (*body_for(batch), *advances(batch))
        if chunks == 1:
            stmts.extend(chunk_body if remainder else body_for(batch))
        else:
            stmts.append(repeat(chunks, chunk_body))
    if remainder:
        stmts.extend(body_for(remainder))
    return tuple(stmts)


def _emit_stacked_swiglu_moe(ctx: KernelContext):
    """Generic top-k, full-softmax router with banked SwiGLU experts."""
    inputs = ctx.inputs
    value, router = inputs["value"].list, inputs["router_weight"].list
    gate, up, down = inputs["gate_weight"].list, inputs["up_weight"].list, inputs["down_weight"].list
    value_shape = inputs["value"].shape
    width = value_shape[-1]
    tokens = math.prod(value_shape[:-1]) if len(value_shape) > 1 else 1
    experts = inputs["router_weight"].shape[0]
    hidden_size = inputs["gate_weight"].shape[1]
    output_width = inputs["down_weight"].shape[1]
    top_k = int(ctx.scalars["top_k"])
    normalize_selected = bool(ctx.scalars["normalize_selected"])
    limit = current_unroll_limit()
    for name in (
        "token", "input start", "expert", "left index", "weight index",
        "sum", "maximum", "denominator", "route", "best", "selected",
        "hidden row", "gate index", "gate sum", "up sum",
        "feature", "hidden index", "down index", "output index",
        "selected denominator", "gate expert base", "down expert base", "route weight",
        *(f"v{i}" for i in range(8)),
        *(f"gate sum {offset}" for offset in range(1, 5)),
        *(f"up sum {offset}" for offset in range(1, 5)),
        *(f"down sum {offset}" for offset in range(1, 5)),
    ):
        ctx.temp_var(name)
    out = ctx.output.list
    logits = ctx.temp_list("_moe logits", experts)
    route_ids = ctx.temp_list("_moe route ids", top_k) if top_k > 1 else None
    route_weights = ctx.temp_list("_moe route weights", top_k) if top_k > 1 else None
    hidden = ctx.temp_list("_moe hidden", hidden_size)
    if limit >= 2 and width >= 2:
        router_dot_batch = min(limit, width, 8)
        router_loop = _moe_batched_dot(
            width,
            lambda tap_idx: item(value, add(var("left index"), tap_idx) if tap_idx else var("left index")),
            ({"sum": "sum", "right_list": router, "right_index": "weight index", "right_offset": 0},),
            lambda step: (change_var("left index", step), change_var("weight index", step)),
            router_dot_batch,
        )
    else:
        router_loop = _static_unrolled_repeat(width, (
            change_var("sum", mul(item(value, var("left index")), item(router, var("weight index")))),
            change_var("left index", 1),
            change_var("weight index", 1),
        ))
    gate_up_dot = (
        change_var("gate sum", mul(item(value, var("left index")), item(gate, var("gate index")))),
        change_var("up sum", mul(item(value, var("left index")), item(up, var("gate index")))),
        change_var("left index", 1),
        change_var("gate index", 1),
    )
    down_dot = (
        change_var("sum", mul(item(hidden, var("hidden index")), item(down, var("down index")))),
        change_var("hidden index", 1),
        change_var("down index", 1),
    )
    normalize = ()
    if normalize_selected and top_k > 1:
        normalize = (
            set_var("selected denominator", 0),
            set_var("route", 1),
            repeat(top_k, (
                change_var(
                    "selected denominator", item(route_weights, var("route")),
                ),
                change_var("route", 1),
            )),
            set_var("route", 1),
            repeat(top_k, (
                replace(
                    route_weights,
                    var("route"),
                    div(
                        item(route_weights, var("route")),
                        var("selected denominator"),
                    ),
                ),
                change_var("route", 1),
            )),
        )
    router_softmax = ()
    route_weight = 1
    if not normalize_selected:
        router_softmax = (
            set_var("denominator", 0),
            set_var("expert", 1),
            repeat(experts, (
                set_var(
                    "sum", mathop("e ^", sub(
                        item(logits, var("expert")), var("maximum"),
                    )),
                ),
                replace(logits, var("expert"), var("sum")),
                change_var("denominator", var("sum")),
                change_var("expert", 1),
            )),
        )
        route_weight = div(var("best"), var("denominator"))
    elif top_k > 1:
        # Renormalizing selected softmax probabilities cancels the global
        # denominator. Select raw logits, exponentiate only the winners,
        # then normalize those k values.
        route_weight = mathop("e ^", sub(var("best"), var("maximum")))
    silu_products = tuple(
        append(hidden, mul(
            div(
                var(f"gate sum {offset}"),
                add(1, mathop(
                    "e ^", mul(-1, var(f"gate sum {offset}")),
                )),
            ),
            var(f"up sum {offset}"),
        ))
        for offset in range(1, 5)
    )
    grouped_hidden = ()
    grouped_hidden_rows = hidden_size - hidden_size % 4
    if grouped_hidden_rows:
        if limit >= 2 and width >= 2:
            gu_batch = min(limit, width, 4)
            gate_up_rows = (
                *(
                    {"sum": f"gate sum {offset}", "right_list": gate, "right_index": "gate index", "right_offset": (offset - 1) * width}
                    for offset in range(1, 5)
                ),
                *(
                    {"sum": f"up sum {offset}", "right_list": up, "right_index": "gate index", "right_offset": (offset - 1) * width}
                    for offset in range(1, 5)
                ),
            )
            grouped_gate_up_loop = _moe_batched_dot(
                width,
                lambda tap_idx: item(value, add(var("left index"), tap_idx) if tap_idx else var("left index")),
                gate_up_rows,
                lambda step: (change_var("left index", step), change_var("gate index", step)),
                gu_batch,
            )
        else:
            grouped_gate_up_dot = tuple(
                statement
                for offset in range(1, 5)
                for statement in (
                    change_var(f"gate sum {offset}", mul(
                        item(value, var("left index")),
                        item(gate, add(var("gate index"), (offset - 1) * width) if offset > 1 else var("gate index")),
                    )),
                    change_var(f"up sum {offset}", mul(
                        item(value, var("left index")),
                        item(up, add(var("gate index"), (offset - 1) * width) if offset > 1 else var("gate index")),
                    )),
                )
            ) + (
                change_var("left index", 1),
                change_var("gate index", 1),
            )
            grouped_gate_up_loop = _static_unrolled_repeat(width, grouped_gate_up_dot)

        grouped_hidden = (
            repeat(grouped_hidden_rows // 4, (
                set_var("left index", var("input start")),
                set_var("gate index", add(
                    var("gate expert base"),
                    add(mul(var("hidden row"), width), 1),
                )),
                *(set_var(f"gate sum {offset}", 0) for offset in range(1, 5)),
                *(set_var(f"up sum {offset}", 0) for offset in range(1, 5)),
                *grouped_gate_up_loop,
                *silu_products,
                change_var("hidden row", 4),
            )),
        )
    scalar_hidden = ()
    if grouped_hidden_rows < hidden_size:
        scalar_hidden = (
            repeat(hidden_size - grouped_hidden_rows, (
                set_var("left index", var("input start")),
                set_var("gate index", add(
                    var("gate expert base"),
                    add(mul(var("hidden row"), width), 1),
                )),
                set_var("gate sum", 0),
                set_var("up sum", 0),
                *_static_unrolled_repeat(width, gate_up_dot),
                append(hidden, mul(
                    div(
                        var("gate sum"),
                        add(1, mathop("e ^", mul(-1, var("gate sum")))),
                    ),
                    var("up sum"),
                )),
                change_var("hidden row", 1),
            )),
        )

    def store_output(sum_name, feature_offset=0):
        contribution = mul(var(sum_name), var("route weight"))
        if top_k == 1:
            return (append(out, contribution),)
        output_index = add(
            mul(var("token"), output_width),
            add(var("feature"), feature_offset + 1),
        )
        return (
            set_var("output index", output_index),
            replace(out, var("output index"), add(
                item(out, var("output index")), contribution,
            )),
        )

    grouped_output = ()
    grouped_output_rows = output_width - output_width % 4
    if grouped_output_rows:
        if limit >= 2 and hidden_size >= 2:
            down_batch = min(limit, hidden_size, 8)
            down_rows = tuple(
                {"sum": f"down sum {offset}", "right_list": down, "right_index": "down index", "right_offset": (offset - 1) * hidden_size}
                for offset in range(1, 5)
            )
            grouped_down_loop = _moe_batched_dot(
                hidden_size,
                lambda tap_idx: item(hidden, add(var("hidden index"), tap_idx) if tap_idx else var("hidden index")),
                down_rows,
                lambda step: (change_var("hidden index", step), change_var("down index", step)),
                down_batch,
            )
        else:
            grouped_down_dot = tuple(
                change_var(f"down sum {offset}", mul(
                    item(hidden, var("hidden index")),
                    item(down, add(var("down index"), (offset - 1) * hidden_size) if offset > 1 else var("down index")),
                ))
                for offset in range(1, 5)
            ) + (
                change_var("hidden index", 1),
                change_var("down index", 1),
            )
            grouped_down_loop = _static_unrolled_repeat(hidden_size, grouped_down_dot)
        grouped_output = (
            repeat(grouped_output_rows // 4, (
                set_var("hidden index", 1),
                set_var("down index", add(
                    var("down expert base"),
                    add(mul(var("feature"), hidden_size), 1),
                )),
                *(set_var(f"down sum {offset}", 0) for offset in range(1, 5)),
                *grouped_down_loop,
                *(statement
                  for offset in range(1, 5)
                  for statement in store_output(f"down sum {offset}", offset - 1)),
                change_var("feature", 4),
            )),
        )
    scalar_output = ()
    if grouped_output_rows < output_width:
        scalar_output = (
            repeat(output_width - grouped_output_rows, (
                set_var("hidden index", 1),
                set_var("down index", add(
                    var("down expert base"),
                    add(mul(var("feature"), hidden_size), 1),
                )),
                set_var("sum", 0),
                *_static_unrolled_repeat(hidden_size, down_dot),
                *store_output("sum"),
                change_var("feature", 1),
            )),
        )

    initialize_output = (
        () if top_k == 1
        else (repeat(output_width, (append(out, 0),)),)
    )
    expert_execution = (
        set_var(
            "gate expert base",
            mul(var("expert"), hidden_size * width),
        ),
        set_var(
            "down expert base",
            mul(var("expert"), output_width * hidden_size),
        ),
        clear(hidden),
        set_var("hidden row", 0),
        *grouped_hidden,
        *scalar_hidden,
        set_var("feature", 0),
        *grouped_output,
        *scalar_output,
    )
    if top_k == 1:
        route_and_execute = (
            set_var("expert", 1),
            set_var("best", "-Infinity"),
            set_var("selected", 1),
            repeat(experts, (
                if_(gt(item(logits, var("expert")), var("best")), (
                    set_var("best", item(logits, var("expert"))),
                    set_var("selected", var("expert")),
                )),
                change_var("expert", 1),
            )),
            set_var("expert", sub(var("selected"), 1)),
            set_var("route weight", route_weight),
            *expert_execution,
        )
    else:
        route_and_execute = (
            clear(route_ids),
            clear(route_weights),
            set_var("route", 0),
            repeat(top_k, (
                set_var("expert", 1),
                set_var("best", "-Infinity"),
                set_var("selected", 1),
                repeat(experts, (
                    if_(eq(index_of(route_ids, var("expert")), 0), (
                        if_(gt(item(logits, var("expert")), var("best")), (
                            set_var("best", item(logits, var("expert"))),
                            set_var("selected", var("expert")),
                        )),
                    )),
                    change_var("expert", 1),
                )),
                append(route_ids, var("selected")),
                append(route_weights, route_weight),
                change_var("route", 1),
            )),
            *normalize,
            *initialize_output,
            set_var("route", 1),
            repeat(top_k, (
                set_var("expert", sub(item(route_ids, var("route")), 1)),
                set_var("route weight", item(route_weights, var("route"))),
                *expert_execution,
                change_var("route", 1),
            )),
        )
    return (
        clear(out),
        set_var("token", 0),
        set_var("input start", 1),
        repeat(tokens, (
            clear(logits),
            set_var("expert", 0),
            set_var("maximum", "-Infinity"),
            repeat(experts, (
                set_var("left index", var("input start")),
                set_var("weight index", add(mul(var("expert"), width), 1)),
                set_var("sum", 0),
                *router_loop,
                append(logits, var("sum")),
                *(
                    ()
                    if (normalize_selected and top_k == 1)
                    else (
                        if_(gt(var("sum"), var("maximum")), (
                            set_var("maximum", var("sum")),
                        )),
                    )
                ),
                change_var("expert", 1),
            )),
            *router_softmax,
            *route_and_execute,
            change_var("token", 1),
            change_var("input start", width),
        )),
    )


STACKED_SWIGLU_MOE_KERNEL = Kernel(
    "cattorch.stacked_swiglu_moe.default", _emit_stacked_swiglu_moe, name="stacked_swiglu_moe",
)


def _selected_routes(ctx, routes, weights, top_k, experts):
    """Fill ``routes`` (one-based expert numbers) and ``weights`` for ``token``
    from the router's selection scores and combination weights."""
    selection = ctx.inputs[ctx.argument_names[1]].list
    combination = ctx.inputs[ctx.argument_names[2]].list
    normalize = ()
    if ctx.options.get("normalize_selected"):
        normalize = (
            set_var("selected denominator", 0),
            set_var("route", 1),
            repeat(top_k, (
                change_var("selected denominator", item(weights, var("route"))),
                change_var("route", 1),
            )),
            if_else(
                not_(eq(var("selected denominator"), 0)),
                (
                    set_var("route", 1),
                    repeat(top_k, (
                        replace(weights, var("route"), div(
                            item(weights, var("route")), var("selected denominator"),
                        )),
                        change_var("route", 1),
                    )),
                ),
                (
                    set_var("route", 1),
                    repeat(top_k, (
                        replace(weights, var("route"), 0),
                        change_var("route", 1),
                    )),
                ),
            ),
        )
    candidate = var("candidate score")
    return (
        set_var("route", 0),
        repeat(top_k, (
            set_var("expert", 1), set_var("best", "-Infinity"),
            set_var("selected", 0),
            repeat(experts, (
                if_(eq(index_of(routes, var("expert")), 0), (
                    set_var("candidate score", item(
                        selection, add(mul(var("token"), experts), var("expert")),
                    )),
                    if_else(
                        eq(var("selected"), 0),
                        (
                            set_var("best", candidate),
                            set_var("selected", var("expert")),
                        ),
                        (if_else(
                            not_(eq(candidate, candidate)),
                            (if_(eq(var("best"), var("best")), (
                                set_var("best", candidate),
                                set_var("selected", var("expert")),
                            )),),
                            (if_(eq(var("best"), var("best")), (
                                if_(gt(candidate, var("best")), (
                                    set_var("best", candidate),
                                    set_var("selected", var("expert")),
                                )),
                            )),),
                        ),),
                    ),
                )),
                change_var("expert", 1),
            )),
            append(routes, var("selected")),
            append(weights, item(
                combination, add(mul(var("token"), experts), var("selected")),
            )),
            change_var("route", 1),
        )),
        *normalize,
    )


def _given_routes(ctx, routes, weights, top_k, _experts):
    """Copy ``token``'s zero-based expert IDs and weights from the inputs."""
    ids = ctx.inputs[ctx.argument_names[1]].list
    given = ctx.inputs[ctx.argument_names[2]].list
    position = add(mul(var("token"), top_k), var("route"))
    return (
        set_var("route", 1),
        repeat(top_k, (
            append(routes, add(item(ids, position), 1)),
            append(weights, item(given, position)),
            change_var("route", 1),
        )),
    )


def _emit_expert_family(ctx: KernelContext, *, routed: bool):
    """Topology-independent routed executor for a canonical expert FX graph.

    The arguments are the value, the routing inputs, then each state bank,
    stored expert-major. The generated program is independent of the number
    of experts: choosing another expert changes only the base index used by
    static-list reporters. Options: ``family``, ``top_k`` and
    ``normalize_selected`` (router-selected routes).
    """
    names = ctx.argument_names
    value = ctx.inputs[names[0]]
    family = ctx.options["family"]
    program = expert_program(family, [ctx.inputs[name].list for name in names[3:]])
    width = value.shape[-1]
    tokens = math.prod(value.shape[:-1])
    output_width = family.output_width
    top_k = ctx.inputs[names[1]].shape[-1] if routed else int(ctx.options["top_k"])
    for name in (*_EXPERT_VARIABLES, *program.extra_variables):
        ctx.temp_var(name)
    out = ctx.output.list
    routes = ctx.temp_list("_moe route ids", top_k)
    weights = ctx.temp_list("_moe route weights", top_k)
    for name in program.lists:
        if name in program.list_values:
            ctx.static_list(name, program.list_values[name])
        else:
            ctx.temp_list(name, program.sizes[name])
    route_statements = (_given_routes if routed else _selected_routes)(
        ctx, routes, weights, top_k, family.expert_count,
    )
    return (
        clear(out),
        set_var("token", 0),
        repeat(tokens, (
            repeat(output_width, (append(out, 0),)),
            clear(routes), clear(weights),
            *route_statements,
            set_var("route", 1),
            repeat(top_k, (
                set_var("active expert", sub(item(routes, var("route")), 1)),
                clear("_expert input"),
                set_var("input index", add(mul(var("token"), width), 1)),
                repeat(width, (
                    append("_expert input", item(value.list, var("input index"))),
                    change_var("input index", 1),
                )),
                *program.statements,
                set_var("expert index", 1),
                set_var("output index", add(mul(var("token"), output_width), 1)),
                repeat(output_width, (
                    replace(out, var("output index"), add(
                        item(out, var("output index")),
                        mul(item(program.output, var("expert index")), item(weights, var("route"))),
                    )),
                    change_var("expert index", 1),
                    change_var("output index", 1),
                )),
                change_var("route", 1),
            )),
            change_var("token", 1),
        )),
    )


EXPERT_FAMILY_MOE_KERNEL = Kernel(
    "cattorch.expert_family_moe.default",
    lambda ctx: _emit_expert_family(ctx, routed=False),
    name="expert_family_moe", arguments=("value", "selection", "combination"),
)
ROUTED_EXPERTS_KERNEL = Kernel(
    "cattorch.routed_experts.default",
    lambda ctx: _emit_expert_family(ctx, routed=True),
    name="routed_experts", arguments=("value", "expert_ids", "weights"),
)


__all__ = [
    "EXPERT_FAMILY_MOE_KERNEL", "ExpertProgram", "ROUTED_EXPERTS_KERNEL",
    "STACKED_SWIGLU_MOE_KERNEL", "expert_program",
]
