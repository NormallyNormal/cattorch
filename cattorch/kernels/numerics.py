"""Tensor semantics at boundaries where Scratch coerces NaN to zero or text."""
from cattorch.scratch.dsl import (
    add, append, change_var, contains, div, eq, gt, if_, if_else, item, lt, mul,
    not_, repeat, set_var, var,
)
from cattorch.scratch.semantics import NAN_TEXT, NEG_INF_TEXT, POS_INF_TEXT


def nan():
    return div(0, 0)


def is_nan(value):
    # Scratch falls back to a text comparison when one operand is NaN.
    return eq(value, NAN_TEXT)


def finite(value):
    return eq(mul(lt(value, POS_INF_TEXT), gt(value, NEG_INF_TEXT)), 1)


def smaller(candidate, current):
    """Strict minimum with the first NaN winning, including for argmin."""
    return gt(mul(not_(is_nan(current)), add(is_nan(candidate), lt(candidate, current))), 0)


def normalized_write(ctx, norm, index, out, writes, *, reject_inf: bool = False):
    """Only scan individual rows for non-finite values when the input contains one."""
    any_bad = ctx.temp_var("has nan")
    bad = ctx.temp_var("bad row")
    offset = ctx.temp_var("row offset")
    has_bad = contains(norm.source.list, NAN_TEXT)
    bad_item = (lambda value: not_(finite(value))) if reject_inf else is_nan
    if reject_inf:
        has_bad = gt(add(
            has_bad,
            add(contains(norm.source.list, POS_INF_TEXT), contains(norm.source.list, NEG_INF_TEXT)),
        ), 0)
    prefix = set_var(any_bad, has_bad)
    return prefix, (
        set_var(bad, 0),
        if_(eq(var(any_bad), 1), (
            set_var(offset, 0),
            repeat(norm.size, (
                if_(bad_item(item(norm.source.list, add(var(index), var(offset)))), (set_var(bad, 1),)),
                change_var(offset, 1),
            )),
        )),
        if_else(eq(var(bad), 1), (
            repeat(norm.size, (append(out, nan()),)), change_var(index, norm.size),
        ), tuple(writes)),
    )
