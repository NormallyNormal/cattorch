"""Elementwise and fused-activation production kernels."""

import math

import torch

from cattorch.kernels import numerics
from cattorch.kernels.api import Kernel, KernelContext, TensorInfo
from cattorch.scratch.dsl import (
    add,
    append,
    change_var,
    clear,
    current_unroll_limit,
    div,
    eq,
    gt,
    if_,
    if_else,
    item,
    length,
    lt,
    mathop,
    mul,
    not_,
    for_each,
    repeat,
    round_,
    set_var,
    sub,
    var,
)


from cattorch.kernels.common import (
    _broadcast_index,
    _chunked_index_statements,
    _static_unrolled_repeat,
    argument_at,
    sigmoid_of,
    tanh_gelu_inner,
    tanh_of,
)

# Numerical Recipes ``erfcc`` coefficients: fractional error below 1.2e-7
# everywhere, so the negative GELU tail keeps its relative accuracy.
_ERFC_COEFFICIENTS = (
    -1.26551223, 1.00002368, 0.37409196, 0.09678418, -0.18628806,
    0.27886807, -1.13520398, 1.48851587, -0.82215223, 0.17087277,
)


def _erfc_statements(value, target: str):
    """Set variable ``target`` to ``erfc(|value|)``; ``value`` is evaluated twice."""
    magnitude = mathop("abs", value)
    t = var(target)
    polynomial = _ERFC_COEFFICIENTS[-1]
    for coefficient in reversed(_ERFC_COEFFICIENTS[:-1]):
        polynomial = add(coefficient, mul(t, polynomial))
    return (
        set_var(target, div(1, add(1, mul(0.5, magnitude)))),
        set_var(target, mul(t, mathop(
            "e ^", sub(polynomial, mul(magnitude, magnitude)),
        ))),
    )


# Lanczos approximation, g = 7 and n = 9 (Godfrey's coefficients): for z > 0,
# Gamma(z) = sqrt(2 pi) t^(z - 1/2) e^-t A(z), with t = z + 6.5 and
# A(z) = c0 + sum c_i / (z + i - 1). Dividing by the same formula at z = 1
# gives lgamma(z) = (z - 1)(ln t - 1) + ln(A(z) / A(1) sqrt(t / 7.5)), whose
# terms all vanish at z = 1. ``A(z) / A(1) - 1`` is ``(z - 1)`` times the
# series below, so lgamma keeps its relative accuracy near its zero at 1.
_LANCZOS = (
    0.99999999999980993, 676.5203681218851, -1259.1392167224028,
    771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
)
_LANCZOS_AT_ONE = _LANCZOS[0] + sum(c / i for i, c in enumerate(_LANCZOS[1:], 1))
_LGAMMA_SERIES = tuple(-c / (i * _LANCZOS_AT_ONE) for i, c in enumerate(_LANCZOS[1:], 1))
# sin(pi r) / (pi r) as a polynomial in r^2 for |r| <= 1/2, within 4e-16.
_SINE_RATIO = (
    1.0, -1.6449340668481678, 0.8117424252784269, -0.19075182396433998,
    0.026147845336487233, -0.002346059829910968, 0.00014832827396380304,
    -6.7270425170826265e-06,
)


_LGAMMA_VARIABLES = (
    "lgamma z", "lgamma shift", "lgamma delta", "lgamma series", "lgamma log", "lgamma sine",
)


def _lgamma_statements(value, out):
    """Statements appending ``lgamma(value)`` to ``out``, the last one a branch.

    ``value`` is a variable; the statements use ``inner`` and the variables
    in ``_LGAMMA_VARIABLES``. Arguments below 1/2 use the reflection formula
    ``lgamma(x) = ln(pi / |sin(pi x)|) - lgamma(1 - x)``, with the sine as a
    polynomial (Scratch rounds its own to ten decimal places). Arguments
    within 1/2 of 2 step down to ``lgamma(z - 1) + ln(z - 1)`` so the zero at
    2 is exact as well. Poles, and -Infinity, give Infinity.
    """
    z, shift, delta, series, log, reflected = (var(name) for name in _LGAMMA_VARIABLES)
    terms = div(_LGAMMA_SERIES[-1], add(z, len(_LGAMMA_SERIES) - 1))
    for offset in reversed(range(len(_LGAMMA_SERIES) - 1)):
        terms = add(terms, div(_LGAMMA_SERIES[offset], add(z, offset) if offset else z))
    # sqrt(t / 7.5) - 1, without cancellation for z near 1.
    scaled = div(delta, 7.5)
    root = div(scaled, add(mathop("sqrt", add(1, scaled)), 1))
    sine = _SINE_RATIO[-1]
    for coefficient in reversed(_SINE_RATIO[:-1]):
        sine = add(coefficient, mul(log, sine))
    return (
        set_var("lgamma z", value),
        if_(lt(value, 0.5), (set_var("lgamma z", sub(1, value)),)),
        if_else(
            lt(mathop("abs", sub(z, 2)), 0.5),
            (set_var("lgamma shift", mathop("ln", sub(z, 1))), change_var("lgamma z", -1)),
            (set_var("lgamma shift", 0),),
        ),
        set_var("lgamma delta", sub(z, 1)),
        # A(z) / A(1) - 1, then A(z) / A(1) sqrt(t / 7.5) - 1.
        set_var("lgamma series", mul(delta, terms)),
        set_var("lgamma series", add(series, mul(root, add(1, series)))),
        # ln(1 + series), corrected for the rounding of 1 + series.
        set_var("lgamma log", add(1, series)),
        set_var("inner", add(add(
            mul(delta, sub(mathop("ln", add(z, 6.5)), 1)),
            add(mathop("ln", log), div(sub(series, sub(log, 1)), log)),
        ), shift)),
        if_else(
            lt(value, 0.5),
            (
                set_var("lgamma sine", sub(value, round_(value))),
                set_var("lgamma log", mul(reflected, reflected)),
                set_var("lgamma sine", mathop("abs", mul(reflected, sine))),
                if_else(
                    eq(reflected, 0),
                    (append(out, math.inf),),
                    (append(out, mul(-1, add(mathop("ln", reflected), var("inner")))),),
                ),
            ),
            (append(out, var("inner")),),
        ),
    )


def _is_tensor(value) -> bool:
    return isinstance(value, TensorInfo)


_BINARY = {
    "aten.add.Tensor": add,
    "aten.sub.Tensor": sub,
    "aten.mul.Tensor": mul,
    "aten.div.Tensor": div,
}

# Binary operations whose result is chosen by a condition. Each maps to
# ``(condition(left, right), value_if_true, value_if_false)`` where the values
# are "left", "right", or a constant.
_SELECT = {
    "aten.eq.Tensor": (eq, 1, 0), "aten.eq.Scalar": (eq, 1, 0),
    "aten.ne.Tensor": (eq, 0, 1), "aten.ne.Scalar": (eq, 0, 1),
    "aten.gt.Tensor": (gt, 1, 0), "aten.gt.Scalar": (gt, 1, 0),
    "aten.lt.Tensor": (lt, 1, 0), "aten.lt.Scalar": (lt, 1, 0),
    "aten.ge.Tensor": (lt, 0, 1), "aten.ge.Scalar": (lt, 0, 1),
    "aten.le.Tensor": (gt, 0, 1), "aten.le.Scalar": (gt, 0, 1),
    "aten.maximum.default": (gt, "left", "right"),
    "aten.minimum.default": (lt, "left", "right"),
}
_WHERE = frozenset({
    "aten.where.self", "aten.where.ScalarSelf", "aten.where.ScalarOther",
    "aten.where.Scalar",
})
_MATHOP = {
    "aten.exp.default": "e ^",
    "aten.log.default": "ln",
    "aten.log10.default": "log",
    "aten.sqrt.default": "sqrt",
    "aten.abs.default": "abs",
    "aten.floor.default": "floor",
    "aten.ceil.default": "ceiling",
}
_CLAMP = frozenset({
    "aten.clamp.default", "aten.clamp_min.default", "aten.clamp_max.default",
    "aten.hardtanh.default", "aten.relu6.default",
})


def _clamp_statements(name, low, high):
    """Clamp a cached value in place, leaving NaN unchanged."""
    if any(isinstance(bound, float) and math.isnan(bound) for bound in (low, high)):
        return (set_var(name, div(0, 0)),)
    cached = var(name)
    limits = []
    if low is not None:
        limits.append(if_(lt(cached, low), (set_var(name, low),)))
    if high is not None:
        # Scratch compares NaN as text, which sorts above every number.
        # Only check for it when the upper bound would replace the value.
        limits.append(if_(gt(cached, high), (
            if_(not_(eq(cached, "NaN")), (set_var(name, high),)),
        )))
    return tuple(limits)


class _Elementwise:
    """One-based, shape-specialized elementwise lowering.

    Equal-shape binary tensors index both lists directly, without the modulo
    that broadcasting needs, and list values are cached in a variable only
    when an expression reuses them.
    """

    def __init__(self, ctx: KernelContext):
        self.ctx = ctx
        self.op = ctx.target
        self.args = [argument_at(ctx, position) for position in range(len(ctx.argument_names))]
        tensors = [argument for argument in self.args if _is_tensor(argument)]
        if self._is_nary():
            self.output_shape = torch.broadcast_shapes(*(tensor.shape for tensor in tensors))
        else:
            self.output_shape = self.args[0].shape
        self.size = math.prod(self.output_shape)
        dynamic = [tensor for tensor in tensors if tensor.dynamic_axis is not None]
        if dynamic:
            # The output repeats this many values for each one of the runtime
            # input, when broadcasting adds dimensions to it.
            per_value = self.size // max(math.prod(dynamic[0].shape), 1)
            self.size = length(dynamic[0].list)
            if per_value != 1:
                self.size = mul(self.size, per_value)
        self._declared_maps: set[str] = set()

    def _is_nary(self):
        return self.op in _WHERE or (
            (self.op in _BINARY or self.op in _SELECT) and _is_tensor(self.args[1])
        )

    def operand(self, position, map_name, *, index=None):
        """Expression for argument ``position`` at ``index``."""
        argument = self.args[position]
        if not _is_tensor(argument):
            return argument
        idx = var("index") if index is None else index
        if argument.dynamic_axis is not None and tuple(argument.shape) == tuple(self.output_shape):
            # One item may trace as one value; the list grows with the length.
            return item(argument.list, idx)
        mapped, values = _broadcast_index(argument.shape, self.output_shape, map_name, index=idx)
        if values is not None and map_name not in self._declared_maps:
            self.ctx.static_list(map_name, values)
            self._declared_maps.add(map_name)
        return item(argument.list, mapped)

    def emit(self):
        ctx, op = self.ctx, self.op
        out = ctx.output.list
        if op in _BINARY:
            ctx.temp_var("index")
            def step_at(idx):
                return (append(out, self._binary(idx)),)
        else:
            for name in ("index", "value", "inner"):
                ctx.temp_var(name)
            def step_at(idx):
                if op in _SELECT:
                    setup, output = self._select(idx)
                elif op in _WHERE:
                    setup, output = self._where(idx)
                else:
                    setup, output = self._unary(idx)
                return (*setup, output)

        heavy_for_each = (
            isinstance(self.size, int)
            and op in {"aten.gelu.default", "aten.erf.default", "aten.lgamma.default"}
        )
        if heavy_for_each:
            # GELU/erf/lgamma's large reporter trees regressed when unrolled,
            # while the palette-hidden loop removes one index mutation.
            traversal = (for_each("index", self.size, step_at(var("index"))),)
        else:
            lightweight = op in _BINARY or op in {
                "aten.neg.default", "aten.relu.default", "aten.leaky_relu.default",
            }
            traversal = (
                set_var("index", 1),
                *_chunked_index_statements(
                    self.size,
                    lambda offset: step_at(add(var("index"), offset) if offset else var("index")),
                    advances=lambda step: (change_var("index", step),),
                    factor=8 if lightweight else 4,
                ),
            )
        return (clear(out), *traversal)

    def _select(self, index=None):
        condition, if_true, if_false = _SELECT[self.op]
        left = self.operand(0, "_left_broadcast_map", index=index)
        right = self.operand(1, "_right_broadcast_map", index=index)
        choices = {"left": left, "right": right}
        out = self.ctx.output.list
        if self.op == "aten.minimum.default":
            condition = numerics.smaller
        branch = if_else(
            condition(left, right),
            (append(out, choices.get(if_true, if_true)),),
            (append(out, choices.get(if_false, if_false)),),
        )

        if isinstance(if_true, int):
            unordered = 1 if self.op.startswith("aten.ne.") else 0
            # Scratch orders NaN above all numbers. Only a NaN on the
            # greater side can falsely win. For equality both must be NaN.
            value = right if self.op.split(".")[1] in {"lt", "le"} else left
            if not isinstance(value, (float, int)) or math.isnan(value):
                branch = if_else(numerics.is_nan(value), (append(out, unordered),), (branch,))
        return (), branch

    def _where(self, index=None):
        condition = self.operand(0, "_condition_broadcast_map", index=index)
        left = self.operand(1, "_left_broadcast_map", index=index)
        right = self.operand(2, "_right_broadcast_map", index=index)
        out = self.ctx.output.list
        return (), if_else(eq(condition, 0), (append(out, right),), (append(out, left),))

    def _binary(self, index=None):
        operation = _BINARY[self.op]
        left, right = self.args[0], self.args[1]
        idx = var("index") if index is None else index
        if not _is_tensor(right):
            return operation(item(left.list, idx), right)
        if not _is_tensor(left):
            # A constant left operand, as in ``1 - x``.
            return operation(left, self.operand(1, "_right_broadcast_map", index=idx))
        return operation(
            self.operand(0, "_left_broadcast_map", index=idx),
            self.operand(1, "_right_broadcast_map", index=idx),
        )

    def _unary(self, index=None):
        op = self.op
        out = self.ctx.output.list
        idx = var("index") if index is None else index
        direct = item(self.args[0].list, idx)
        cached = var("value")
        setup = ()
        output = None

        def choose(condition, if_true, if_false):
            return if_else(condition, (append(out, if_true),), (append(out, if_false),))

        if op == "aten.neg.default":
            result = mul(-1, direct)
        elif op == "aten.sigmoid.default":
            result = sigmoid_of(direct)
        elif op == "aten.rsqrt.default":
            output = choose(lt(direct, 0), numerics.nan(), div(1, mathop("sqrt", direct)))
        elif op == "aten.tanh.default":
            result = tanh_of(direct)
        elif op == "aten.relu.default":
            output = choose(gt(direct, 0), direct, 0)
        elif op == "aten.silu.default":
            setup = (set_var("value", direct),)
            result = mul(cached, sigmoid_of(cached))
        elif op == "aten.gelu.default" and argument_at(self.ctx, 1, "none") != "tanh":
            # 0.5 x (1 + erf(x / sqrt(2))), using erfc for accuracy in the
            # negative tail: 1 + erf(z) is 2 - erfc(|z|) or erfc(|z|).
            setup = (
                set_var("value", direct),
                *_erfc_statements(mul(cached, 0.7071067811865476), "inner"),
            )
            output = choose(
                lt(cached, 0),
                mul(mul(0.5, cached), var("inner")),
                mul(cached, sub(1, mul(0.5, var("inner")))),
            )
        elif op == "aten.gelu.default":
            setup = (
                set_var("value", direct),
                set_var("inner", tanh_gelu_inner(cached)),
            )
            result = mul(mul(0.5, cached), add(1, tanh_of(var("inner"))))
        elif op == "aten.leaky_relu.default":
            slope = argument_at(self.ctx, 1, 0.01)
            # Scratch orders NaN above 0, so it passes through unchanged.
            # Scaling only the nonpositive branch avoids inf - inf.
            scaled = (
                div(0, 0) if isinstance(slope, float) and math.isnan(slope) else mul(direct, slope)
            )
            output = choose(gt(direct, 0), direct, scaled)
        elif op == "aten.elu.default":
            # scale * x, or scale * alpha * (exp(input_scale * x) - 1); SELU
            # and CELU use the scale arguments.
            alpha, scale, input_scale = (
                argument_at(self.ctx, position, 1.0) for position in (1, 2, 3)
            )
            exponent = direct if input_scale == 1 else mul(input_scale, direct)
            output = choose(
                gt(direct, 0),
                direct if scale == 1 else mul(scale, direct),
                mul(alpha * scale, add(mathop("e ^", exponent), -1)),
            )
        elif op == "aten.pow.Tensor_Scalar":
            setup, result, output = self._power(direct, cached, choose)
        elif op in _MATHOP:
            result = mathop(_MATHOP[op], direct)
        elif op in {"aten.sin.default", "aten.cos.default", "aten.tan.default"}:
            # Scratch's trigonometry takes degrees.
            result = mathop(op.split(".")[1], mul(direct, 57.29577951308232))
        elif op in {"aten.asin.default", "aten.acos.default", "aten.atan.default"}:
            # ... and returns them.
            result = mul(mathop(op.split(".")[1], direct), 0.017453292519943295)
            if op != "aten.atan.default":
                output = choose(gt(mathop("abs", direct), 1), numerics.nan(), result)
        elif op == "aten.exp2.default":
            result = mathop("e ^", mul(direct, 0.6931471805599453))
        elif op == "aten.log2.default":
            output = choose(lt(direct, 0), numerics.nan(), mul(mathop("ln", direct), 1.4426950408889634))
        elif op == "aten.lgamma.default":
            for name in _LGAMMA_VARIABLES:
                self.ctx.temp_var(name)
            *statements, output = _lgamma_statements(cached, out)
            setup = (set_var("value", direct), *statements)
            output = if_else(numerics.is_nan(cached), (append(out, numerics.nan()),), (output,))
        elif op == "aten.erfc.default":
            setup = (set_var("value", direct), *_erfc_statements(cached, "inner"))
            output = choose(lt(cached, 0), sub(2, var("inner")), var("inner"))
        elif op == "aten.reciprocal.default":
            result = div(1, direct)
        elif op == "aten.erf.default":
            setup = (set_var("value", direct), *_erfc_statements(cached, "inner"))
            output = choose(lt(cached, 0), sub(var("inner"), 1), sub(1, var("inner")))
        elif op in {"aten.logical_not.default", "aten.bitwise_not.default"}:
            output = choose(eq(direct, 0), 1, 0)
        elif op in _CLAMP:
            setup = (set_var("value", direct), *_clamp_statements("value", *self._clamp_bounds()))
            result = cached
        elif op == "aten.to.dtype":
            # Only value-changing conversions reach the kernel; graph analysis
            # aliases conversions to floating point and same-dtype ones.
            if self.args[1] == torch.bool:
                output = choose(eq(direct, 0), 0, 1)
            else:
                # Integer conversion truncates toward zero like PyTorch.
                output = choose(lt(direct, 0), mathop("ceiling", direct), mathop("floor", direct))
        else:
            raise NotImplementedError(op)

        if output is None:
            output = append(out, result)
        return setup, output

    def _power(self, direct, cached, choose):
        exponent = self.args[1]
        if exponent == 0:
            return (), 1, None
        if exponent == 0.5:
            return (), mathop("sqrt", direct), None
        if exponent == -0.5:
            return (), None, choose(lt(direct, 0), numerics.nan(), div(1, mathop("sqrt", direct)))
        if float(exponent).is_integer() and 1 <= abs(exponent) <= 4:
            result = cached
            for _ in range(int(abs(exponent)) - 1):
                result = mul(result, cached)
            if exponent < 0:
                result = div(1, result)
            return (set_var("value", direct),), result, None
        if float(exponent).is_integer() and abs(exponent) <= 64:
            # Square and multiply: exact for integer results, unlike e^(n ln x).
            magnitude = int(abs(exponent))
            setup = [set_var("value", direct), set_var("inner", cached)]
            for bit in bin(magnitude)[3:]:
                setup.append(set_var("inner", mul(var("inner"), var("inner"))))
                if bit == "1":
                    setup.append(set_var("inner", mul(var("inner"), cached)))
            result = var("inner") if exponent > 0 else div(1, var("inner"))
            return tuple(setup), result, None
        if float(exponent).is_integer():
            # |x| ^ n, negated for a negative base and an odd exponent.
            setup = (set_var("value", direct),)
            magnitude = mathop("e ^", mul(exponent, mathop("ln", mathop("abs", cached))))
            if int(exponent) % 2:
                return setup, None, choose(lt(cached, 0), mul(-1, magnitude), magnitude)
            return setup, magnitude, None
        result = mathop("e ^", mul(exponent, mathop("ln", direct)))
        return (), None, choose(lt(direct, 0), numerics.nan(), result)

    def _clamp_bounds(self):
        values = self.args[1:]
        if self.op == "aten.clamp_min.default":
            return values[0], None
        if self.op == "aten.clamp_max.default":
            return None, values[0]
        if self.op == "aten.relu6.default":
            return 0, 6
        if self.op == "aten.hardtanh.default":
            values = values + [-1.0, 1.0][len(values):]
        values = values + [None, None][len(values):]
        return values[0], values[1]


def _emit_elementwise(ctx: KernelContext):
    return _Elementwise(ctx).emit()


def elementwise_kernel(target: str) -> Kernel:
    """The elementwise kernel for ``target``."""
    return Kernel(target, _emit_elementwise, name="elementwise_optimized")


_ARITHMETIC_UNARY = {
    "aten.neg.default": lambda x: mul(-1, x),
    "aten.sqrt.default": lambda x: mathop("sqrt", x),
    "aten.exp.default": lambda x: mathop("e ^", x),
    "aten.log.default": lambda x: mathop("ln", x),
    "aten.log10.default": lambda x: mathop("log", x),
    "aten.abs.default": lambda x: mathop("abs", x),
    "aten.floor.default": lambda x: mathop("floor", x),
    "aten.ceil.default": lambda x: mathop("ceiling", x),
    "aten.reciprocal.default": lambda x: div(1, x),
    "aten.sigmoid.default": sigmoid_of,
    "aten.tanh.default": tanh_of,
}


def _arithmetic_value(ctx: KernelContext, values, operand, index, input_expr):
    kind, value = operand
    if kind == "input":
        return input_expr(value, index)
    if kind == "step":
        return values[value]
    return value


def _emit_arithmetic_expression(ctx: KernelContext):
    """Evaluate a fused elementwise expression chain in one list traversal.

    ``ctx.options["steps"]`` lists ``(target, operands)`` in order; each
    operand is ``("input", position)``, ``("step", index)`` of an earlier
    step, or ``("constant", value)``. Supports broadcastable inputs and
    single-read unary math ops (plus an optional trailing ReLU).
    """
    index = ctx.temp_var("index")
    out = ctx.output.list
    first = ctx.inputs[ctx.argument_names[0]]
    output_shape = tuple(ctx.options.get("output_shape") or first.shape)
    dynamic_input = next(
        (tensor for tensor in ctx.inputs.values() if tensor.dynamic_axis is not None),
        None,
    )
    count = length(dynamic_input.list) if dynamic_input is not None else ctx.options["size"]
    steps = ctx.options["steps"]
    trailing_relu = bool(steps) and steps[-1][0] == "aten.relu.default"
    trailing_rsqrt = bool(steps) and steps[-1][0] == "aten.rsqrt.default"
    if trailing_relu or trailing_rsqrt:
        ctx.temp_var("value")
    declared_maps: set[str] = set()

    def input_expr(slot: int, idx):
        inp = ctx.inputs[ctx.argument_names[slot]]
        if inp.dynamic_axis is not None and tuple(inp.shape) == output_shape:
            return item(inp.list, idx)
        map_name = f"_arith_broadcast_map_{slot}"
        mapped, map_values = _broadcast_index(inp.shape, output_shape, map_name, index=idx)
        if map_values is not None and map_name not in declared_maps:
            ctx.static_list(map_name, map_values)
            declared_maps.add(map_name)
        return item(inp.list, mapped)

    expr_steps = steps[:-1] if trailing_relu or trailing_rsqrt else steps

    def expr_at(offset: int):
        idx = add(var(index), offset) if offset else var(index)
        values = []
        for target, operands in expr_steps:
            resolved = [
                _arithmetic_value(ctx, values, operand, idx, input_expr)
                for operand in operands
            ]
            unary = _ARITHMETIC_UNARY.get(target)
            values.append(unary(resolved[0]) if unary is not None else _BINARY[target](*resolved))
        if trailing_rsqrt:
            arg = _arithmetic_value(ctx, values, steps[-1][1][0], idx, input_expr)
            return (
                set_var("value", arg),
                if_else(lt(var("value"), 0), (append(out, numerics.nan()),),
                        (append(out, div(1, mathop("sqrt", var("value")))),)),
            )
        if trailing_relu:
            arg = _arithmetic_value(ctx, values, steps[-1][1][0], idx, input_expr)
            return (
                set_var("value", arg),
                if_else(gt(var("value"), 0), (append(out, var("value")),), (append(out, 0),)),
            )
        return (append(out, values[-1]),)

    factor = (
        4
        if trailing_relu or trailing_rsqrt or any(
            target != "aten.neg.default" and target in _ARITHMETIC_UNARY
            for target, _ in steps
        )
        else 8
    )
    traversal = _chunked_index_statements(
        count,
        expr_at,
        advances=lambda step: (change_var(index, step),),
        factor=factor,
    )
    return (clear(out), set_var(index, 1), *traversal)


ARITHMETIC_EXPRESSION_KERNEL = Kernel(
    "cattorch.arithmetic_expression", _emit_arithmetic_expression,
    name="arithmetic_expression_fused",
)


def _emit_swiglu(ctx: KernelContext):
    """Fuse ``silu(gate) * value`` into one exact elementwise traversal."""
    gate_input, value = ctx.inputs["gate"], ctx.inputs["value"]
    index, gate = ctx.temp_var("index"), ctx.temp_var("gate")
    out = ctx.output.list

    def step_at(offset: int):
        idx = add(var(index), offset) if offset else var(index)
        return (
            set_var(gate, item(gate_input.list, idx)),
            append(out, mul(mul(var(gate), sigmoid_of(var(gate))), item(value.list, idx))),
        )

    count = length(gate_input.list) if gate_input.dynamic_axis is not None else gate_input.numel
    traversal = _chunked_index_statements(
        count,
        step_at,
        advances=lambda step: (change_var(index, step),),
        factor=4,
    )
    return (clear(out), set_var(index, 1), *traversal)


SWIGLU_KERNEL = Kernel(
    "cattorch.swiglu", _emit_swiglu, name="swiglu_optimized", arguments=("gate", "value"),
)


def _emit_paired_linear_swiglu(ctx: KernelContext):
    """Fuse two same-input Linear projections and their SwiGLU epilogue.

    The arguments are the input, then each shard's gate and value weights,
    then the gate and value biases. ``ctx.options["shard_rows"]`` gives each
    shard's rows; without it there is one shard.
    """
    names = ctx.argument_names
    source = ctx.inputs[names[0]]
    pairs = [
        (ctx.inputs[names[position]], ctx.inputs[names[position + 1]])
        for position in range(1, len(names) - 2, 2)
    ]
    gate_bias, value_bias = ctx.inputs.get(names[-2]), ctx.inputs.get(names[-1])
    for gate_weight, value_weight in pairs:
        if gate_weight.shape != value_weight.shape or len(gate_weight.shape) != 2:
            raise ValueError("paired SwiGLU weights must have the same matrix shape")
    shard_rows = tuple(ctx.options.get("shard_rows") or (pairs[0][0].shape[0],))
    if len(shard_rows) != len(pairs):
        raise ValueError("paired SwiGLU shards must cover every hidden row")
    input_shape = source.shape
    inner = input_shape[-1]
    rows = (
        div(length(source.list), inner) if source.dynamic_axis is not None
        else (math.prod(input_shape[:-1]) if len(input_shape) > 1 else 1)
    )
    (row_start, input_index, gate_offset, value_offset, output_index,
     input_value, gate_sum, value_sum) = (
        ctx.temp_var(name) for name in (
            "row start", "input index", "gate offset", "value offset",
            "output index", "input value", "gate sum", "value sum",
        )
    )
    out = ctx.output.list
    gate_initial = item(gate_bias.list, var(output_index)) if gate_bias else 0
    value_initial = item(value_bias.list, var(output_index)) if value_bias else 0
    gate = var(gate_sum)
    swiglu = mul(mul(gate, sigmoid_of(gate)), var(value_sum))
    projections = []
    batch = min(current_unroll_limit(), inner, 8)
    g_names = ("gate sum", "gate sum 1", "gate sum 2", "gate sum 3")
    u_names = ("value sum", "value sum 1", "value sum 2", "value sum 3")

    if batch >= 2:
        v_names = tuple("input value" if t == 0 else f"v{t}" for t in range(batch))
        for name in ("gate start", "value start", "gate index", "value index", *v_names[1:]):
            ctx.temp_var(name)
        loads = tuple(
            set_var(v_names[t], item(source.list, add(var(input_index), t) if t else var(input_index)))
            for t in range(batch)
        )

        def paired_body(glist: str, vlist: str, width: int, rows_group: int):
            exprs_g = [var(g_names[r]) for r in range(rows_group)]
            exprs_u = [var(u_names[r]) for r in range(rows_group)]
            for r in range(rows_group):
                row_off = r * inner
                for t in range(width):
                    vt = var(v_names[t])
                    off = row_off + t
                    gi = add(var("gate index"), off) if off else var("gate index")
                    vi = add(var("value index"), off) if off else var("value index")
                    exprs_g[r] = add(exprs_g[r], mul(vt, item(glist, gi)))
                    exprs_u[r] = add(exprs_u[r], mul(vt, item(vlist, vi)))
            return (
                *loads[:width],
                *(set_var(g_names[r], exprs_g[r]) for r in range(rows_group)),
                *(set_var(u_names[r], exprs_u[r]) for r in range(rows_group)),
            )

        for (gate_weight, value_weight), count in zip(pairs, shard_rows):
            use_group4 = count % 4 == 0 and inner * count >= 512
            if use_group4:
                for name in (*g_names[1:], *u_names[1:]):
                    ctx.temp_var(name)
                rows_group = 4
            else:
                rows_group = 1
            step_batch = batch
            chunks, remainder = divmod(inner, step_batch)
            inner_stmts = []
            if chunks:
                c_body = (
                    *paired_body(gate_weight.list, value_weight.list, step_batch, rows_group),
                    change_var(input_index, step_batch),
                    change_var("gate index", step_batch),
                    change_var("value index", step_batch),
                )
                if chunks == 1:
                    inner_stmts.extend(c_body)
                else:
                    inner_stmts.append(repeat(chunks, c_body))
            if remainder:
                inner_stmts.extend(
                    paired_body(gate_weight.list, value_weight.list, remainder, rows_group)
                )
            inits = []
            appends = []
            for r in range(rows_group):
                out_idx = add(var(output_index), r) if r else var(output_index)
                g_init = item(gate_bias.list, out_idx) if gate_bias else 0
                u_init = item(value_bias.list, out_idx) if value_bias else 0
                inits.extend((set_var(g_names[r], g_init), set_var(u_names[r], u_init)))
                g_val = var(g_names[r])
                appends.append(append(out, mul(mul(g_val, sigmoid_of(g_val)), var(u_names[r]))))
            outer_step = (
                *inits,
                set_var(input_index, var(row_start)),
                set_var("gate index", var("gate start")),
                set_var("value index", var("value start")),
                *inner_stmts,
                *appends,
                change_var("gate start", rows_group * inner),
                change_var("value start", rows_group * inner),
                change_var(output_index, rows_group),
            )
            iters = count // rows_group
            projections.extend((
                set_var("gate start", 1),
                set_var("value start", 1),
                outer_step if iters == 1 else repeat(iters, outer_step),
            ))
    else:
        for (gate_weight, value_weight), count in zip(pairs, shard_rows):
            step = (
                set_var(input_value, item(source.list, var(input_index))),
                change_var(gate_sum, mul(
                    var(input_value), item(gate_weight.list, add(var(gate_offset), var(input_index))),
                )),
                change_var(value_sum, mul(
                    var(input_value), item(value_weight.list, add(var(value_offset), var(input_index))),
                )),
                change_var(input_index, 1),
            )
            projections.extend((
                set_var(gate_offset, sub(1, var(row_start))),
                set_var(value_offset, sub(1, var(row_start))),
                repeat(count, (
                    set_var(gate_sum, gate_initial),
                    set_var(value_sum, value_initial),
                    set_var(input_index, var(row_start)),
                    *_static_unrolled_repeat(inner, step, factor=4),
                    append(out, swiglu),
                    change_var(gate_offset, inner),
                    change_var(value_offset, inner),
                    change_var(output_index, 1),
                )),
            ))
    return (
        clear(out),
        set_var(row_start, 1),
        repeat(rows, (
            set_var(output_index, 1),
            *projections,
            change_var(row_start, inner),
        )),
    )


PAIRED_LINEAR_SWIGLU_KERNEL = Kernel(
    "cattorch.paired_linear_swiglu", _emit_paired_linear_swiglu, name="swiglu_paired_linear",
)


__all__ = [
    "ARITHMETIC_EXPRESSION_KERNEL", "PAIRED_LINEAR_SWIGLU_KERNEL",
    "SWIGLU_KERNEL", "elementwise_kernel",
]
