"""Indices a model computes from an input: the range each must be in, and who checks it."""

from __future__ import annotations

import torch


def traced_from_input(value) -> bool | None:
    """Whether a tensor being traced depends on a model input.

    ``None`` when the tracer doesn't know the tensor at all.
    """
    import torch.fx.experimental.proxy_tensor as proxy_tensor

    mode = proxy_tensor.get_proxy_mode()
    if mode is None:
        return None
    slot = proxy_tensor.get_proxy_slot(value, mode.tracer, None)
    proxy = getattr(slot, "proxy", slot)
    if not isinstance(proxy, torch.fx.Proxy):
        return None
    seen, stack = set(), [proxy.node]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.op == "placeholder":
            return True
        stack.extend(node.all_input_nodes)
    return False


def _traced_node(value):
    """The graph node a tensor being traced comes from, if the tracer knows it."""
    import torch.fx.experimental.proxy_tensor as proxy_tensor

    mode = proxy_tensor.get_proxy_mode()
    if mode is None:
        return None
    slot = proxy_tensor.get_proxy_slot(value, mode.tracer, None)
    proxy = getattr(slot, "proxy", slot)
    return proxy.node if isinstance(proxy, torch.fx.Proxy) else None


# ``node.meta`` key of an integer input's placeholder: ``(low, high)``, the
# range every one of its items must be in, because the model uses the input's
# values, whole, as an index (``fold_input_index_checks``). The input checks
# read it.
INDEX_BOUND_META = "cattorch_index_bound"

# Operations whose result holds exactly the values of their first argument,
# each of them at least once, so an index range carries through them.
_SAME_VALUES = frozenset({
    "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default",
    "aten.unsqueeze.default", "aten.squeeze.dim", "aten.squeeze.dims",
    "aten.squeeze.default", "aten.expand.default", "aten.permute.default",
    "aten.transpose.int", "aten.t.default", "aten.numpy_T.default", "aten.movedim.int",
    "aten.flip.default", "aten.roll.default", "aten.clone.default",
    "aten.contiguous.default", "aten.alias.default", "aten.detach.default",
    "aten.flatten.using_ints", "aten.unflatten.int", "aten.lift_fresh_copy.default",
    "aten.repeat.default", "aten.to.dtype", "aten._to_copy.default",
    "aten.to.dtype_layout",
})
# Operations whose integer result is in ``range(extent)`` by construction, by
# the extent they compute it over.
_INDEX_RESULTS = frozenset({
    "aten.argmax.default", "aten.argmin.default", "cattorch.topk_indices.default",
})


def _is_integer(node) -> bool:
    value = node.meta.get("val")
    return (
        isinstance(value, torch.Tensor) and not value.is_floating_point()
        and not value.is_complex() and value.dtype != torch.bool
    )


def _is_number(node) -> bool:
    value = node.meta.get("val")
    return isinstance(value, torch.Tensor) and not value.is_complex() and value.dtype != torch.bool


def _same_values_source(node):
    """The node whose values ``node`` holds, through ``_SAME_VALUES`` operations.

    Casts between integer and floating dtypes count: Scratch keeps a whole
    number as it is through both.
    """
    while (
        node.op == "call_function"
        and (str(node.target) in _SAME_VALUES or (
            # A selection that keeps every value.
            str(node.target) in _SELECTIONS
            and node.args and isinstance(node.args[0], torch.fx.Node)
            and node.args[0].meta.get("val") is not None
            and node.meta["val"].numel() == node.args[0].meta["val"].numel()
        ))
        and node.args and isinstance(node.args[0], torch.fx.Node)
        and _is_number(node.args[0]) and _is_number(node)
    ):
        node = node.args[0]
    return node


_SELECTIONS = frozenset({"aten.slice.Tensor", "aten.select.int", "aten.narrow.default"})


# Operations whose values don't depend on their tensor arguments' values.
_FILLS = {
    "aten.zeros_like.default": 0, "aten.ones_like.default": 1, "aten.full_like.default": None,
    "aten.new_zeros.default": 0, "aten.new_ones.default": 1, "aten.new_full.default": None,
}


def _fill_value(node):
    """The one value a ``_FILLS`` node holds, if known."""
    fill = _FILLS[str(node.target)]
    if fill is None and len(node.args) > 1 and isinstance(node.args[-1], (int, float)):
        fill = node.args[-1]
    return fill


def _index_extent(node) -> int | None:
    """The extent an ``_INDEX_RESULTS`` node's indices are below."""
    source = node.args[0].meta.get("val") if node.args else None
    if not isinstance(source, torch.Tensor):
        return None
    if str(node.target) == "cattorch.topk_indices.default":
        dim = node.args[2] if len(node.args) > 2 else node.kwargs.get("dim", -1)
    else:
        dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    if dim is None or source.ndim == 0:
        return source.numel()
    return source.shape[dim]


def _value_range(node) -> tuple[int, int] | None:
    """Bounds, ``(lowest, highest)``, every value of an integer node is within by
    construction, where they are known: an ``argmax`` or top-k index, a
    ``clamp`` or a remainder by a constant, and those shifted by a constant."""
    node = _same_values_source(node)
    if node.op != "call_function" or not _is_integer(node):
        return None
    target, args = str(node.target), node.args
    if target in _FILLS:
        fill = _fill_value(node)
        return None if fill is None else (int(fill), int(fill))
    if target in _INDEX_RESULTS:
        extent = _index_extent(node)
        return None if extent is None else (0, extent - 1)
    if target == "aten.clamp.default":
        inner = _value_range(args[0]) if isinstance(args[0], torch.fx.Node) else None
        lowest = args[1] if len(args) > 1 else node.kwargs.get("min")
        highest = args[2] if len(args) > 2 else node.kwargs.get("max")
        if inner is not None:
            lowest = inner[0] if lowest is None else max(lowest, inner[0])
            highest = inner[1] if highest is None else min(highest, inner[1])
        if isinstance(lowest, int) and isinstance(highest, int):
            return lowest, highest
        return None
    if target in {"aten.add.Tensor", "aten.sub.Tensor"} and len(args) == 2:
        left, right = args
        # ``a - floor(a / n) * n``: PyTorch's remainder of ``a`` by ``n``.
        if (
            target == "aten.sub.Tensor" and isinstance(right, torch.fx.Node)
            and str(right.target) == "aten.mul.Tensor" and isinstance(right.args[1], int)
            and right.args[1] > 0
        ):
            divisor = right.args[1]
            floored = right.args[0]
            while str(floored.target) in _SAME_VALUES and floored.args:
                floored = floored.args[0]
            if (
                str(floored.target) == "aten.floor.default"
                and str(floored.args[0].target) == "aten.div.Tensor"
                and floored.args[0].args == (left, divisor)
            ):
                return 0, divisor - 1
        if isinstance(left, torch.fx.Node) and isinstance(right, int):
            inner = _value_range(left)
            if inner is not None:
                shift = right if target == "aten.add.Tensor" else -right
                return inner[0] + shift, inner[1] + shift
    return None


class _IndicesMarked:
    """While active, ``_mark_index`` marks nothing: a decomposition that marked
    the indices it was given computes others from them."""

    depth = 0

    def __enter__(self):
        _IndicesMarked.depth += 1

    def __exit__(self, *exc):
        _IndicesMarked.depth -= 1


def _mark_index(index, low: int, high: int):
    """Make the sprite refuse an ``index`` outside ``low`` to ``high - 1``.

    ``index`` is an index tensor an operation is about to use, along an
    extent where PyTorch takes ``low`` to ``high - 1`` (``-size`` to
    ``size - 1`` where it counts negative indices from the end, else 0 to
    ``size - 1``).

    Indices computed from the inputs go through ``cattorch::check_index``,
    which checks them as the sprite runs and fails the call with ``invalid
    item`` naming the first input they come from; the function returns its
    result, to use in place of ``index``. Once the capture has turned
    in-place updates into dataflow, ``fold_input_index_checks`` replaces a
    check of an integer input's own values (through views, copies and casts)
    by a range on the input's placeholder, which the input check applies
    before the call. Only then is it known whether the operation reads the
    input's values or ones the model wrote over them first.

    Constant indices, and those in range by construction, such as an
    ``argmax`` index over an extent within the range, or ``idx % size``
    (``_value_range``), aren't checked. Returns ``index`` when it adds no
    check to the graph.
    """
    if _IndicesMarked.depth:
        return index
    node = _traced_node(index)
    if node is None:
        return index
    known = _value_range(node)
    if known is not None and low <= known[0] and known[1] < high:
        return index
    position = _index_source(node)
    if position is None:
        return index
    return torch.ops.cattorch.check_index(index, low, high, position)


def _index_source(node) -> int | None:
    """The position of the first input an index ``node`` is computed from, if any.

    Values a fill makes, such as ``full_like(x, 3)``, don't depend on its
    input's values, so the search doesn't go through one.
    """
    placeholders = [n for n in node.graph.nodes if n.op == "placeholder"]
    seen, stack, reached = set(), [node], set()
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        if current.op == "placeholder":
            reached.add(current)
        if current.op == "call_function" and str(current.target) in _FILLS:
            continue
        stack.extend(current.all_input_nodes)
    return next(
        (i for i, placeholder in enumerate(placeholders) if placeholder in reached), None,
    )


def fold_input_index_checks(graph: torch.fx.Graph) -> None:
    """Check an integer input's own values as an index before the call.

    A ``cattorch::check_index`` whose index holds the values of an integer
    input, through views, copies and casts, becomes a range on the input's
    placeholder (``INDEX_BOUND_META``, the intersection of every such use's
    range), which the input check applies to every item before the call;
    the check itself is removed. Run it once in-place updates are dataflow:
    an index the model wrote into first then holds a computed value, which
    stays checked as the sprite runs. A check of a ``cat`` checks each of
    its pieces, so each one that is an input's values is checked before the
    call, and each other one names the input it comes from. The remaining
    checks name the first input their index now comes from.
    """
    for node in list(graph.nodes):
        if node.op == "call_function" and str(node.target) == "cattorch.check_index.default":
            _settle_index_check(graph, node)


def _settle_index_check(graph: torch.fx.Graph, node) -> None:
    index, low, high = node.args[:3]
    source = _same_values_source(index)
    if source.op == "placeholder" and _is_integer(source):
        known = source.meta.get(INDEX_BOUND_META)
        if known is not None:
            low, high = max(low, known[0]), min(high, known[1])
        source.meta[INDEX_BOUND_META] = (low, high)
        node.replace_all_uses_with(index)
        graph.erase_node(node)
        return
    # Views of the integer values of a cat, as an index is reshaped to one
    # dimension: the check moves to the cat's pieces.
    chain = []
    current = index
    while (
        current.op == "call_function" and str(current.target) in _SAME_VALUES
        and current.args and isinstance(current.args[0], torch.fx.Node)
        and _is_integer(current) and _is_integer(current.args[0])
    ):
        chain.append(current)
        current = current.args[0]
    if (
        current.op == "call_function" and str(current.target) == "aten.cat.default"
        and _is_integer(current)
    ):
        pieces, rest = current.args[0], current.args[1:]
        checks = []
        with graph.inserting_before(node):
            for piece in pieces:
                check = graph.call_function(node.target, (piece, low, high, node.args[3]))
                check.meta.update(node.meta)
                check.meta["val"] = piece.meta.get("val")
                checks.append(check)
            value = graph.call_function(current.target, (checks, *rest), dict(current.kwargs))
            value.meta.update(current.meta)
            for link in reversed(chain):
                previous = value
                value = graph.call_function(
                    link.target, (previous, *link.args[1:]), dict(link.kwargs),
                )
                value.meta.update(link.meta)
        node.replace_all_uses_with(value)
        graph.erase_node(node)
        for check in checks:
            _settle_index_check(graph, check)
        return
    position = _index_source(index)
    if position is None:
        # The model wrote constants over every item it reads.
        node.replace_all_uses_with(index)
        graph.erase_node(node)
    else:
        node.args = (index, low, high, position)
