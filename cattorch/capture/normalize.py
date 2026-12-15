"""Graph normalization: rewrites that give later analysis and the kernels one form of a pattern."""

from __future__ import annotations

import math
import operator

import torch

from cattorch.capture.op_sets import _get_dtype, _get_shape
from cattorch.kernels.registry import default_registry


def _row_separable_axis(node, dynamic_axes, dynamic_units) -> tuple[int, int] | None:
    """``(output axis, items per unit)`` of a unit-by-unit operation, or ``None``.

    Each runtime-length input holds its units contiguously: only size-1
    dimensions come before its axis. The operation runs on random inputs with
    two units and with each unit alone. It treats units independently if the
    two-unit output is the one-unit outputs joined along an axis that leads
    the flat layout.
    """
    if not callable(node.target):
        return None
    for arg in node.all_input_nodes:
        if arg.name in dynamic_axes:
            if math.prod(_get_shape(arg)[:dynamic_axes[arg.name]]) != 1:
                return None
    found = _separable_with(node, dynamic_axes, dynamic_units, varied=False)
    if found is None or not any(
        arg.name in dynamic_axes and (dtype := _get_dtype(arg)) is not None
        and not dtype.is_floating_point and dtype != torch.bool
        for arg in node.all_input_nodes
    ):
        return found
    # Zeros are safe for any index, but every unit of them looks alike, so a
    # running sum over integer units would pass. Small varied integers show
    # it, when the operation accepts them.
    varied = _separable_with(node, dynamic_axes, dynamic_units, varied=True, strict=True)
    return found if varied in {found, "failed"} else None


def _separable_with(node, dynamic_axes, dynamic_units, *, varied, strict=False):
    """The separable axis for one choice of integer samples.

    ``varied`` fills runtime-length integer inputs with zeros and ones
    instead of zeros. With ``strict``, an operation that fails on every axis
    returns ``"failed"`` rather than ``None``.
    """
    import torch.utils._pytree as pytree

    generator = torch.Generator().manual_seed(0)

    def unit_of(name):
        return dynamic_units.get(name, 1)

    def sample(arg):
        value = arg.meta.get("val") if hasattr(arg, "meta") else None
        if not isinstance(value, torch.Tensor):
            return None
        shape = list(value.shape)
        if arg.name in dynamic_axes:
            shape[dynamic_axes[arg.name]] = 2 * unit_of(arg.name)
        if value.dtype == torch.bool:
            return torch.rand(shape, generator=generator) > 0.5
        if not value.dtype.is_floating_point:
            if varied and arg.name in dynamic_axes:
                return torch.randint(0, 2, shape, generator=generator, dtype=value.dtype)
            return torch.zeros(shape, dtype=value.dtype)
        return torch.randn(shape, generator=generator, dtype=value.dtype)

    output_shape = list(_get_shape(node))
    samples = {}
    for arg in node.all_input_nodes:
        value = sample(arg)
        if value is None:
            return None
        samples[arg.name] = value

    def call(pick=None, sizes=None):
        def convert(value):
            if not isinstance(value, torch.fx.Node):
                return value
            tensor = samples[value.name]
            if pick is not None and value.name in dynamic_axes:
                unit = unit_of(value.name)
                tensor = tensor.narrow(dynamic_axes[value.name], pick * unit, unit)
            return tensor

        def size_argument(value):
            # A size for the whole output, such as expand's, grows with it.
            if sizes is not None and isinstance(value, (list, tuple)) and list(value) == output_shape:
                return type(value)(sizes)
            return pytree.tree_map(convert, value)

        args = tuple(size_argument(arg) for arg in node.args)
        kwargs = pytree.tree_map(convert, node.kwargs)
        return node.target(*args, **kwargs)

    ran = False
    for axis in range(len(output_shape)):
        if math.prod(output_shape[:axis]) != 1:
            break
        sizes = list(output_shape)
        sizes[axis] *= 2
        try:
            with torch.no_grad():
                both, again = call(sizes=sizes), call(sizes=sizes)
                first, second = call(0), call(1)
        except Exception:  # noqa: BLE001 - an operation that can't run per unit isn't separable
            continue
        ran = True
        if not all(isinstance(value, torch.Tensor) for value in (both, first, second, again)):
            continue
        if not torch.equal(both.nan_to_num(), again.nan_to_num()) or first.shape != second.shape:
            continue
        if (
            both.ndim > axis and list(first.shape) == output_shape
            and both.shape[axis] == 2 * first.shape[axis]
            and torch.allclose(both, torch.cat([first, second], axis), equal_nan=True)
        ):
            return axis, first.shape[axis]
    return "failed" if strict and not ran else None


def _broadcasts_along(value, axis, output_shape) -> bool:
    """Whether a fixed operand repeats along a runtime axis of the output.

    Elementwise kernels index such an operand from the flat output position,
    which is only right when it is one value or matches dimensions after the
    axis.
    """
    shape = tuple(_get_shape(value))
    if math.prod(shape) == 1:
        return False
    trimmed = shape
    while trimmed and trimmed[0] == 1:
        trimmed = trimmed[1:]
    suffix = len(output_shape) - axis - 1
    return not (
        shape != tuple(output_shape) and len(trimmed) <= suffix
        and trimmed == tuple(output_shape[len(output_shape) - len(trimmed):])
    )


def _drop_empty_cat_inputs(graph) -> None:
    """Remove zero-element tensors from ``cat`` and the nodes only they fed.

    Caches start as empty tensors that are concatenated with the first keys
    and values. Scratch has nothing to copy for them, so they never reach
    lowering.
    """
    def empty(value) -> bool:
        meta = getattr(value, "meta", {}).get("val")
        return isinstance(meta, torch.Tensor) and meta.numel() == 0

    for node in list(graph.nodes):
        if node.op != "call_function" or str(node.target) != "aten.cat.default":
            continue
        pieces = list(node.args[0])
        kept = [value for value in pieces if not empty(value)]
        if kept and len(kept) != len(pieces):
            node.args = (kept,) + tuple(node.args[1:])
    for node in reversed(list(graph.nodes)):
        if node.op in {"call_function", "get_attr"} and not node.users and empty(node):
            graph.erase_node(node)


def _normalize_linear_shapes(graph) -> None:
    """Give every ``linear`` a [out, in] weight and an [out] bias.

    ``F.linear`` also takes a vector weight, which gives one value per row,
    and a bias that broadcasts, such as one value. Those become a one-row
    weight and a reshape, and a separate add.
    """
    linear = torch.ops.aten.linear.default
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target is not linear:
            continue
        source, weight = node.args[0], node.args[1]
        bias = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
        weight_shape = tuple(_get_shape(weight))
        if len(weight_shape) == 2 and (
            bias is None or tuple(_get_shape(bias)) == (weight_shape[0],)
        ):
            continue
        dtype = node.meta["val"].dtype
        rows = tuple(_get_shape(source))[:-1]
        if len(weight_shape) == 1:
            weight = _insert(
                graph, node, torch.ops.aten.reshape.default, (weight, [1, weight_shape[0]]),
                (1, weight_shape[0]), _get_dtype(weight),
            )
        product = _insert(
            graph, node, linear, (source, weight), (*rows, _get_shape(weight)[0]), dtype,
        )
        # The last step reuses ``node``: outputs are recorded by node name.
        if len(weight_shape) == 1 and bias is not None:
            product = _insert(
                graph, node, torch.ops.aten.reshape.default, (product, list(rows)), rows, dtype,
            )
        if bias is not None:
            node.target, node.args = torch.ops.aten.add.Tensor, (product, bias)
        else:
            node.target, node.args = torch.ops.aten.reshape.default, (product, list(rows))
        node.kwargs = {}


def _varying_nodes(graph, varying) -> set[str]:
    """Names of the nodes computed from the placeholders named in ``varying``."""
    found: set[str] = set()
    for node in graph.nodes:
        if node.name in varying or any(value.name in found for value in node.all_input_nodes):
            found.add(node.name)
    return found


def _varying_rows_over_batches(left_shape, right_shape) -> bool:
    """Whether a variable-length left side can only vary along its rows.

    It is traced with one item, so a size-1 dimension of it could hold the
    items. Batch dimensions of size 1 against right batch dimensions larger
    than 1 can't, or the product would fail for two items.
    """
    batch, right_batch = left_shape[:-2], right_shape[:-2]
    return (
        len(left_shape) >= 2 and len(right_shape) > 2 and math.prod(batch) == 1
        and len(batch) <= len(right_batch)
        and all(extent != 1 for extent in right_batch[len(right_batch) - len(batch):])
    )


def _fold_right_batches(graph, node, left, right, left_shape, right_shape) -> None:
    """``rows @ [*batch, K, N]`` as ``rows @ [K, batch * N]``, moved back.

    A variable-length left side broadcast over the batches would move its
    items away from the front. Folding the right side's batches into its
    columns keeps one matmul with the items as rows, whose kernel follows the
    length; a permute then puts the batches first, as ``matmul`` returns them.
    """
    dtype = node.meta["val"].dtype
    reshape, permute = torch.ops.aten.reshape.default, torch.ops.aten.permute.default
    rows, inner, columns = left_shape[-2], right_shape[-2], right_shape[-1]
    batch = right_shape[:-2]
    count = math.prod(batch)
    right_dtype = _get_dtype(right)
    order = [len(batch), *range(len(batch)), len(batch) + 1]
    folded = _insert(
        graph, node, permute, (right, order), (inner, *batch, columns), right_dtype,
    )
    folded = _insert(
        graph, node, reshape, (folded, [inner, count * columns]), (inner, count * columns),
        right_dtype,
    )
    product = _insert(
        graph, node, torch.ops.aten.matmul.default, (left, folded),
        (*left_shape[:-1], count * columns), dtype,
    )
    output_shape = tuple(_get_shape(node))
    if count == 1:
        node.target = reshape
        node.args, node.kwargs = (product, list(output_shape)), {}
        return
    # Trailing size-1 batch dimensions are added one at a time, so the rows
    # can't be taken for one of them.
    outer = output_shape[:-2]
    trailing = 0
    while trailing < len(outer) and outer[len(outer) - trailing - 1] == 1:
        trailing += 1
    kept = outer[:len(outer) - trailing]
    steps = [
        (reshape, [rows, count, columns], (rows, count, columns)),
        (permute, [1, 0, 2], (count, rows, columns)),
    ]
    if kept != (count,):
        steps.append((reshape, [*kept, rows, columns], (*kept, rows, columns)))
    steps += [
        (torch.ops.aten.unsqueeze.default, len(kept), (*kept, *[1] * (number + 1), rows, columns))
        for number in range(trailing)
    ]
    # The last step reuses ``node``: outputs are recorded by node name.
    for target, argument, shape in steps[:-1]:
        product = _insert(graph, node, target, (product, argument), shape, dtype)
    node.target = steps[-1][0]
    node.args, node.kwargs = (product, steps[-1][1]), {}


def _broadcast_matmul_batches(graph, varying=frozenset()) -> None:
    """Give both operands of a broadcasting ``matmul`` the same batch dimensions.

    The matmul kernel needs identical batches. A vector becomes a one-row or
    one-column matrix, both operands are expanded to the broadcast batch
    shape, and the result is reshaped back to what ``matmul`` returns.
    A left side computed from a variable-length input (``varying`` names
    those inputs) multiplied by a fixed batched right side keeps its items
    as rows instead.
    """
    varies = _varying_nodes(graph, varying) if varying else set()
    for node in list(graph.nodes):
        if node.op != "call_function" or str(node.target) != "aten.matmul.default":
            continue
        left, right = node.args[0], node.args[1]
        if not (isinstance(left, torch.fx.Node) and isinstance(right, torch.fx.Node)):
            continue
        left_shape, right_shape = tuple(_get_shape(left)), tuple(_get_shape(right))
        if (
            left.name in varies and right.name not in varies
            and _varying_rows_over_batches(left_shape, right_shape)
        ):
            _fold_right_batches(graph, node, left, right, left_shape, right_shape)
            continue
        if len(right_shape) <= 2 and len(left_shape) >= 1:
            continue  # The kernel handles any left batch over a matrix.
        if len(left_shape) >= 2 and left_shape[:-2] == right_shape[:-2]:
            continue
        dtype = node.meta["val"].dtype
        operands = []
        matrices = (
            left_shape if len(left_shape) >= 2 else (1, *left_shape),
            right_shape if len(right_shape) >= 2 else (*right_shape, 1),
        )
        batch = tuple(torch.broadcast_shapes(matrices[0][:-2], matrices[1][:-2]))
        for operand, shape, matrix in zip((left, right), (left_shape, right_shape), matrices):
            if shape != matrix:
                operand = _insert(
                    graph, node, torch.ops.aten.reshape.default, (operand, list(matrix)),
                    matrix, _get_dtype(operand),
                )
            full = (*batch, *matrix[-2:])
            if matrix != full:
                operand = _insert(
                    graph, node, torch.ops.aten.expand.default, (operand, list(full)),
                    full, _get_dtype(operand),
                )
            operands.append(operand)
        product_shape = (*batch, matrices[0][-2], matrices[1][-1])
        product = _insert(
            graph, node, torch.ops.aten.matmul.default, tuple(operands), product_shape, dtype,
        )
        node.target = torch.ops.aten.reshape.default
        node.args, node.kwargs = (product, list(_get_shape(node))), {}


def _fuse_rotate_half(graph) -> None:
    """Rewrite Hugging Face RoPE, ``x * cos + rotate_half(x) * sin``, to one kernel.

    ``rotate_half(x)`` traces as ``cat([-x[..., h:], x[..., :h]], -1)``. The
    match needs ``cos`` and ``sin`` to broadcast to ``x`` without enlarging it.
    Anything else is left to the general kernels, which give the same values.
    """
    import cattorch.kernels.ops  # noqa: F401 - registers cattorch.rotary_half

    def call(value, *targets):
        return (
            isinstance(value, torch.fx.Node) and value.op == "call_function"
            and str(value.target) in targets and not value.kwargs
        )

    def last_dim(value, dim) -> bool:
        rank = len(_get_shape(value))
        return isinstance(dim, int) and dim % rank == rank - 1

    def half_slice(value, source, start, end) -> bool:
        if not call(value, "aten.slice.Tensor") or value.args[0] is not source:
            return False
        defaults = [0, None, None, 1]
        dim, low, high, step = [*value.args[1:], *defaults[len(value.args) - 1:]]
        width = _get_shape(source)[-1]
        low = low or 0
        high = width if high is None or high >= width else high
        return last_dim(source, dim) and low == start and high == end and step == 1

    def rotated(value):
        """``x`` if ``value`` is ``rotate_half(x)``, else ``None``."""
        if not call(value, "aten.cat.default") or len(value.args[0]) != 2:
            return None
        if len(value.args) > 1 and not last_dim(value, value.args[1]):
            return None
        if len(value.args) == 1 and len(_get_shape(value)) != 1:
            return None
        negated, first = value.args[0]
        if not call(negated, "aten.neg.default"):
            return None
        second = negated.args[0]
        if call(second, "aten.slice.Tensor"):
            source = second.args[0]
            width = _get_shape(source)[-1]
            half = width // 2
            if width % 2 or not (
                half_slice(second, source, half, width) and half_slice(first, source, 0, half)
            ):
                return None
            return source
        if (
            second.op == "call_function" and second.target is operator.getitem
            and first.op == "call_function" and first.target is operator.getitem
            and second.args[0] is first.args[0]
            and second.args[1] == 1 and first.args[1] == 0
        ):
            chunks = second.args[0]
            if not isinstance(chunks, torch.fx.Node) or chunks.op != "call_function":
                return None
            source = chunks.args[0]
            if not isinstance(source, torch.fx.Node):
                return None
            shape = _get_shape(source)
            if not shape or shape[-1] % 2:
                return None
            half = shape[-1] // 2
            dim = chunks.args[2] if len(chunks.args) > 2 else 0
            target = str(chunks.target)
            if not last_dim(source, dim):
                return None
            if target == "aten.chunk.default" and chunks.args[1] == 2:
                return source
            if target == "aten.split.Tensor" and chunks.args[1] == half:
                return source
        return None

    def product(value):
        """``(tensor, factor)`` pairs of a ``mul`` node, both ways round."""
        if not call(value, "aten.mul.Tensor"):
            return []
        left, right = value.args
        return [(left, right), (right, left)]

    for node in list(graph.nodes):
        if not call(node, "aten.add.Tensor") or len(node.args) != 2:
            continue
        match = None
        for plain, turned in (node.args, node.args[::-1]):
            for value, cosine in product(plain):
                for rotation, sine in product(turned):
                    source = rotated(rotation)
                    if source is not None and source is value:
                        match = value, cosine, sine
        if match is None:
            continue
        value, cosine, sine = match
        if not all(isinstance(table, torch.fx.Node) for table in (cosine, sine)):
            continue
        shape = tuple(_get_shape(value))
        try:
            broadcast = torch.broadcast_shapes(shape, _get_shape(cosine), _get_shape(sine))
        except RuntimeError:
            continue
        dtypes = {_get_dtype(item) for item in (value, cosine, sine, node)}
        if tuple(broadcast) != shape or tuple(_get_shape(node)) != shape or len(dtypes) != 1:
            continue
        replaced = list(node.all_input_nodes)
        node.target = torch.ops.cattorch.rotary_half.default
        node.args = (value, cosine, sine)
        while replaced:
            unused = replaced.pop()
            if unused.graph is graph and unused.op == "call_function" and not unused.users:
                replaced.extend(unused.all_input_nodes)
                graph.erase_node(unused)


def _user_kernel(registry, target: str) -> bool:
    """Whether ``target`` lowers through a kernel passed to this export."""

    kernel = registry.kernel(target)
    if getattr(kernel, "kernel", None) is None:
        return False
    return kernel is not default_registry().kernel(target)


def _drop_identity_permutes(graph) -> None:
    """Remove ``permute`` calls that keep every dimension in place.

    Decompositions such as ``x[index]`` emit them. Lowered, each would copy
    its whole input into a new list.
    """
    for node in list(graph.nodes):
        if node.op != "call_function" or str(node.target) != "aten.permute.default":
            continue
        if any(user.op == "output" for user in node.users):
            continue  # outputs are recorded by node name
        dims = [int(dim) % max(len(_get_shape(node)), 1) for dim in node.args[1]]
        if dims == list(range(len(dims))):
            node.replace_all_uses_with(node.args[0])
            graph.erase_node(node)


# Operations ``_fuse_rotate_half`` and ``_fuse_rmsnorm`` replace with one kernel.
_ROTARY_PARTS = frozenset({
    "aten.add.Tensor", "aten.mul.Tensor", "aten.neg.default", "aten.cat.default",
    "aten.slice.Tensor", "aten.chunk.default", "aten.split.Tensor",
})
_RMSNORM_PARTS = frozenset({
    "aten.pow.Tensor_Scalar", "aten.mul.Tensor", "aten.mean.dim",
    "aten.add.Tensor", "aten.rsqrt.default",
})


def _fuse_rmsnorm(graph) -> None:
    """Rewrite manual RMSNorm subgraphs into ``aten.rms_norm.default``."""

    def _unwrap_float_cast(node, target_node):
        if (
            isinstance(node, torch.fx.Node)
            and node.op == "call_function"
            and str(node.target) == "aten.to.dtype"
            and node.args
            and node.args[0] is target_node
        ):
            return node
        return None

    for rsqrt_node in list(graph.nodes):
        if (
            rsqrt_node.op != "call_function"
            or str(rsqrt_node.target) != "aten.rsqrt.default"
            or rsqrt_node.kwargs
            or len(rsqrt_node.args) != 1
            or len(rsqrt_node.users) != 1
        ):
            continue
        eps_add = rsqrt_node.args[0]
        if (
            not isinstance(eps_add, torch.fx.Node)
            or eps_add.op != "call_function"
            or str(eps_add.target) != "aten.add.Tensor"
            or eps_add.kwargs
            or len(eps_add.args) != 2
            or len(eps_add.users) != 1
        ):
            continue
        a0, a1 = eps_add.args
        if isinstance(a0, torch.fx.Node) and isinstance(a1, (int, float)) and not isinstance(a1, bool):
            mean_node, eps = a0, float(a1)
        elif isinstance(a1, torch.fx.Node) and isinstance(a0, (int, float)) and not isinstance(a0, bool):
            mean_node, eps = a1, float(a0)
        else:
            continue
        if not math.isfinite(eps) or eps <= 0:
            continue
        if (
            mean_node.op != "call_function"
            or str(mean_node.target) != "aten.mean.dim"
            or mean_node.kwargs
            or len(mean_node.args) < 3
            or len(mean_node.users) != 1
            or mean_node.args[2] is not True
        ):
            continue
        dims = mean_node.args[1]
        sq_node = mean_node.args[0]
        if not isinstance(sq_node, torch.fx.Node) or sq_node.op != "call_function" or len(sq_node.users) != 1:
            continue
        source_compute = None
        sq_target = str(sq_node.target)
        if sq_target == "aten.pow.Tensor_Scalar" and len(sq_node.args) == 2 and sq_node.args[1] == 2:
            source_compute = sq_node.args[0]
        elif sq_target == "aten.mul.Tensor" and len(sq_node.args) == 2 and sq_node.args[0] is sq_node.args[1]:
            source_compute = sq_node.args[0]
        if not isinstance(source_compute, torch.fx.Node):
            continue
        shape = _get_shape(source_compute)
        if not shape or not isinstance(dims, (list, tuple)) or len(dims) != 1:
            continue
        dim = dims[0]
        if not isinstance(dim, int) or dim % len(shape) != len(shape) - 1:
            continue
        dtype = _get_dtype(source_compute)
        if dtype is None or not dtype.is_floating_point:
            continue

        scaled_node = next(iter(rsqrt_node.users))
        if (
            scaled_node.op != "call_function"
            or str(scaled_node.target) != "aten.mul.Tensor"
            or scaled_node.kwargs
            or len(scaled_node.args) != 2
        ):
            continue
        other_mul = (
            scaled_node.args[1] if scaled_node.args[0] is rsqrt_node
            else (scaled_node.args[0] if scaled_node.args[1] is rsqrt_node else None)
        )
        if other_mul is not source_compute:
            continue

        real_source = source_compute
        cast_in = None
        if (
            source_compute.op == "call_function"
            and str(source_compute.target) == "aten.to.dtype"
            and source_compute.args
            and isinstance(source_compute.args[0], torch.fx.Node)
            and (_get_dtype(source_compute.args[0]) or torch.float32).is_floating_point
            and len(source_compute.users) == 2
        ):
            cast_in = source_compute
            real_source = source_compute.args[0]

        final_node = scaled_node
        if (
            cast_in is not None
            and len(final_node.users) == 1
        ):
            maybe_cast_out = next(iter(final_node.users))
            if (
                _unwrap_float_cast(maybe_cast_out, final_node) is not None
                and _get_dtype(maybe_cast_out) == _get_dtype(real_source)
            ):
                final_node = maybe_cast_out

        weight_node = None
        width = _get_shape(real_source)[-1]
        if len(final_node.users) == 1:
            trailing = next(iter(final_node.users))
            if (
                trailing.op == "call_function"
                and str(trailing.target) == "aten.mul.Tensor"
                and not trailing.kwargs
                and len(trailing.args) == 2
            ):
                candidate = (
                    trailing.args[1] if trailing.args[0] is final_node
                    else (trailing.args[0] if trailing.args[1] is final_node else None)
                )
                if (
                    isinstance(candidate, torch.fx.Node)
                    and tuple(_get_shape(candidate)) == (width,)
                    and _get_dtype(candidate) == _get_dtype(real_source)
                ):
                    final_node = trailing
                    weight_node = candidate

        if any(user.op == "output" for user in final_node.users):
            # Keep graph output node name intact by mutating ``final_node`` itself.
            pass
        if tuple(_get_shape(final_node)) != tuple(_get_shape(real_source)):
            continue
        replaced = list(final_node.all_input_nodes)
        final_node.target = torch.ops.aten.rms_norm.default
        final_node.args = (real_source, [width], weight_node, eps)
        final_node.kwargs = {}
        erased: set[torch.fx.Node] = set()
        while replaced:
            unused = replaced.pop()
            if (
                unused not in erased
                and unused is not real_source
                and unused is not weight_node
                and unused.op == "call_function"
                and not unused.users
            ):
                erased.add(unused)
                replaced.extend(unused.all_input_nodes)
                graph.erase_node(unused)


def _dynamic_placeholders(captured, dynamic_inputs) -> frozenset[str]:
    """Names of the placeholders of the ``dynamic=`` inputs."""
    if not dynamic_inputs:
        return frozenset()
    placeholders = [
        node.name for node in captured.graph.nodes
        if node.op == "placeholder" and node.name in captured.user_input_names
    ]
    return frozenset(placeholders[index] for index in dynamic_inputs if index < len(placeholders))


def _normalize_graph(graph, protected=frozenset(), varying=frozenset()) -> None:
    """Rewrites every captured graph gets before analysis.

    The traces at other lengths get them too, so their nodes line up.
    ``protected`` operations run a kernel passed to the export, so no rewrite
    may consume them. ``varying`` names the variable-length inputs.
    """
    _drop_empty_cat_inputs(graph)
    _normalize_linear_shapes(graph)
    _drop_identity_permutes(graph)
    _broadcast_matmul_batches(graph, varying)
    if not protected & _RMSNORM_PARTS:
        _fuse_rmsnorm(graph)
    if not protected & _ROTARY_PARTS:
        _fuse_rotate_half(graph)


def _insert(graph, before, target, args, shape, dtype):
    with graph.inserting_before(before):
        node = graph.call_function(target, args)
    node.meta["val"] = torch.empty(tuple(shape), dtype=dtype)
    return node
