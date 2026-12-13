"""Copy elimination on a captured FX graph: copies of regions rebuilt as views, and sliced cats."""

from __future__ import annotations

import math

import torch
from torch.fx import Graph, Node


def _returns_alias(node: Node) -> bool:
    """Whether ``node``'s result may share storage with one of its inputs.

    ``x.to(dtype)`` returns ``x`` itself when the dtype doesn't change, and a
    copy otherwise, as PyTorch's type promotion around a decomposition
    inserts it.
    """
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        return True
    if getattr(getattr(node.target, "overloadpacket", None), "__name__", "") == "to":
        return _same_dtype_cast(node)
    return any(value.alias_info is not None for value in schema.returns)


def _same_dtype_cast(node: Node) -> bool:
    """Whether ``node`` is an ``x.to(...)`` that returns ``x`` itself."""
    if getattr(getattr(node.target, "overloadpacket", None), "__name__", "") != "to":
        return False
    parent = node.args[0] if node.args else None
    before = parent.meta.get("val") if isinstance(parent, Node) else None
    after = node.meta.get("val")
    return (
        isinstance(before, torch.Tensor) and isinstance(after, torch.Tensor)
        and before.dtype == after.dtype and before.device == after.device
        and not node.kwargs.get("copy", False)
        and node.kwargs.get("memory_format") in {None, torch.preserve_format}
    )


_VIEW_SLICE = torch.ops.aten.slice.Tensor
_VIEW_SELECT = torch.ops.aten.select.int
# Views that keep every element and only change the shape. Assigning through
# one assigns the whole parent, viewed back to the parent's shape.
_SHAPE_VIEWS = {
    torch.ops.aten.view.default, torch.ops.aten._unsafe_view.default,
    torch.ops.aten.unsqueeze.default, torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims, torch.ops.aten.squeeze.default,
}
# Views that are a function of their input's values alone, so a view taken
# before an in-place update can be taken again from the updated tensor.
_REBUILDABLE_VIEWS = _SHAPE_VIEWS | {
    _VIEW_SLICE, _VIEW_SELECT, torch.ops.aten.transpose.int, torch.ops.aten.permute.default,
    torch.ops.aten.t.default, torch.ops.aten.expand.default, torch.ops.aten.alias.default,
    torch.ops.aten.unfold.default, torch.ops.aten.diagonal.default,
    # Only one that keeps the dtype is a view (``_returns_alias``).
    torch.ops.aten.to.dtype, torch.ops.aten.to.dtype_layout,
}
# Uninitialized buffers that a model fills by slice assignment. They become
# zeros, so no unspecified values are stored in the sprite.
_EMPTY_AS_ZEROS = {
    torch.ops.aten.empty.memory_format: torch.ops.aten.zeros.default,
    torch.ops.aten.new_empty.default: torch.ops.aten.new_zeros.default,
    torch.ops.aten.empty_like.default: torch.ops.aten.zeros_like.default,
}


def _region_view(node: Node) -> tuple[int, int, int] | None:
    """``(dim, start, end)`` written through a step-one slice or a select.

    A shape-only view writes all of its parent and gives ``(-1, 0, 0)``.
    """
    parent = node.args[0]
    shape = parent.meta.get("val").shape if isinstance(parent, Node) else None
    if shape is None:
        return None
    if _same_dtype_cast(node):
        return -1, 0, 0
    if node.target in _SHAPE_VIEWS:
        value = node.meta.get("val")
        if isinstance(value, torch.Tensor) and value.numel() == math.prod(shape):
            return -1, 0, 0
        return None
    if node.target is _VIEW_SLICE:
        given = tuple(node.args[1:])
        dim, start, end, step = given + (0, None, None, 1)[len(given):]
        dim = node.kwargs.get("dim", dim)
        start = node.kwargs.get("start", start)
        end = node.kwargs.get("end", end)
        if node.kwargs.get("step", step) != 1:
            return None
        dim %= len(shape)
        size = shape[dim]
        start = 0 if start is None else start
        end = size if end is None else end
        start = max(0, min(size, start + size if start < 0 else start))
        end = max(start, min(size, end + size if end < 0 else end))
        return dim, start, end
    if node.target is _VIEW_SELECT:
        dim, index = node.args[1:3]
        dim %= len(shape)
        index = index + shape[dim] if index < 0 else index
        return dim, index, index + 1
    return None


def _replace_intermediate_copies(graph: Graph) -> None:
    """Rewrite in-place updates of intermediate tensors as ordinary dataflow.

    The capture records ``x /= y`` on a computed tensor as ``div`` followed by
    ``copy_(x, quotient)``, and ``x[..., :4] = y`` as ``copy_`` into a slice
    view of ``x``. When ``x`` is a fresh tensor rather than a view, the copy
    becomes a new tensor: the source itself, or ``x`` with the sliced region
    replaced (a ``cat`` of the untouched parts and the source). Later reads of
    ``x`` take that tensor, and later reads of a view of ``x`` (the one written
    through, or any other taken before the copy) take that view of the new
    tensor. A copy seen through a view that can't be taken again, such as
    ``as_strided``, is left for graph analysis to reject. An input updated in place, as ``x += 1`` or
    ``x.clamp_(-1, 1)`` in ``forward`` do, is rewritten the same way: the
    sprite computes the updated value without writing to the input's list.
    Copies into parameters and buffers, strided slices, or other views are
    left for graph analysis to reject.
    """
    def views_of(base: Node, position: int) -> list[Node] | None:
        """The views of ``base`` taken before the copy, parents first.

        ``None`` if one of them that is read after the copy (itself or
        through a view of it) can't be rebuilt from the updated value.
        """
        found: list[Node] = []
        stack = [base]
        while stack:
            parent = stack.pop()
            for user in parent.users:
                if (
                    user.op == "call_function" and order.get(user, position) < position
                    and _returns_alias(user) and user not in found
                ):
                    found.append(user)
                    stack.append(user)
        found.sort(key=order.__getitem__)
        for view in found:
            if view.target not in _REBUILDABLE_VIEWS and read_after(view, position):
                return None
        return found

    def read_after(node: Node, position: int) -> bool:
        return any(
            order.get(user, -1) > position
            or (_returns_alias(user) and read_after(user, position))
            for user in node.users
        )

    for copy in [node for node in graph.nodes if node.target is torch.ops.aten.copy_.default]:
        order = {node: index for index, node in enumerate(graph.nodes)}
        target, source = copy.args[:2]
        if (
            not isinstance(target, Node) or not isinstance(source, Node)
            or target.op not in {"call_function", "placeholder"}
            or copy.kwargs.get("non_blocking", False)
        ):
            continue
        # Walk slice and select views up to the tensor that owns the storage.
        chain: list[tuple[Node, tuple[int, int, int], bool]] = []
        base = target
        while base.op == "call_function" and _returns_alias(base):
            region = _region_view(base)
            if region is None:
                break
            chain.append((base, region, base.target is _VIEW_SELECT))
            base = base.args[0]
        if base.op == "placeholder":
            pass  # an input: the caller's tensor, which nothing else aliases
        elif base.op != "call_function" or _returns_alias(base):
            continue
        position = order[copy]
        # Every view of the storage read after the copy (the one written
        # through, its parents, or another view of the same tensor) must see
        # the new values: each is rebuilt from the updated tensor.
        views = views_of(base, position)
        if views is None:
            continue
        expected, actual = target.meta.get("val"), source.meta.get("val")
        if not isinstance(expected, torch.Tensor) or not isinstance(actual, torch.Tensor):
            continue

        def call(operation, args, meta_value):
            node = graph.call_function(operation, args)
            node.meta.update(copy.meta)
            node.meta["val"] = meta_value
            return node

        with graph.inserting_before(copy):
            # ``copy_`` casts and broadcasts its source to the target.
            value = source
            if actual.dtype != expected.dtype:
                value = call(torch.ops.aten.to.dtype, (value, expected.dtype),
                             actual.to(expected.dtype))
            if tuple(actual.shape) != tuple(expected.shape):
                value = call(torch.ops.aten.expand.default, (value, list(expected.shape)),
                             expected)
            for view, (dim, start, end), selected in chain:
                parent = view.args[0]
                whole = parent.meta["val"]
                if dim < 0:
                    value = call(torch.ops.aten.view.default, (value, list(whole.shape)),
                                 whole)
                    continue
                if selected:
                    value = call(torch.ops.aten.unsqueeze.default, (value, dim),
                                 whole.narrow(dim, start, 1))
                pieces = []
                if start > 0:
                    pieces.append(call(_VIEW_SLICE, (parent, dim, 0, start),
                                       whole.narrow(dim, 0, start)))
                pieces.append(value)
                if end < whole.shape[dim]:
                    pieces.append(call(_VIEW_SLICE, (parent, dim, end, whole.shape[dim]),
                                       whole.narrow(dim, end, whole.shape[dim] - end)))
                if len(pieces) > 1:
                    value = call(torch.ops.aten.cat.default, (pieces, dim), whole)
            rebuilt = {base: value}
            for view in views:
                if not read_after(view, position):
                    continue
                # Its parent is read after the copy through it, so it was
                # rebuilt first.
                node = graph.call_function(
                    view.target, (rebuilt[view.args[0]], *view.args[1:]), dict(view.kwargs),
                )
                node.meta.update(view.meta)
                rebuilt[view] = node
        if chain and base.target in _EMPTY_AS_ZEROS:
            base.target = _EMPTY_AS_ZEROS[base.target]
            base.kwargs = {
                key: item for key, item in base.kwargs.items() if key != "memory_format"
            }
        for old, new in rebuilt.items():
            for user in list(old.users):
                if user is not copy and order.get(user, -1) > position:
                    user.replace_input_with(old, new)
        # ``copy_`` returns the tensor written to, as ``row.mul_(2)`` does.
        copy.replace_all_uses_with(rebuilt.get(target, value))
        graph.erase_node(copy)
        for view, _, _ in chain:
            if not view.users:
                graph.erase_node(view)


def _slice_cat_pieces(graph: Graph) -> None:
    """Replace a slice of a ``cat`` that starts at a piece boundary by the pieces.

    ``torch.cat([history, row])[len(history):]`` is ``row`` whatever
    ``history``'s length, which is how append state commits its new rows.
    """
    for node in list(graph.nodes):
        if node.op != "call_function" or str(node.target) != "aten.slice.Tensor":
            continue
        source = node.args[0]
        if not isinstance(source, Node) or str(source.target) != "aten.cat.default":
            continue
        pieces = list(source.args[0])
        rank = len(source.meta["val"].shape)
        cat_dim = (source.args[1] if len(source.args) > 1 else 0) % rank
        dim = (node.args[1] if len(node.args) > 1 else 0) % rank
        start = node.args[2] if len(node.args) > 2 else 0
        end = node.args[3] if len(node.args) > 3 else None
        step = node.args[4] if len(node.args) > 4 else 1
        total = source.meta["val"].shape[cat_dim]
        if dim != cat_dim or step != 1 or not isinstance(start, int) or (
            end is not None and end < total
        ):
            continue
        offset = 0
        for index, piece in enumerate(pieces):
            if offset == start and 0 < index:
                kept = pieces[index:]
                with graph.inserting_before(node):
                    replacement = kept[0] if len(kept) == 1 else graph.call_function(
                        source.target, (kept, cat_dim),
                    )
                if replacement is not kept[0]:
                    replacement.meta = dict(node.meta)
                node.replace_all_uses_with(replacement)
                graph.erase_node(node)
                break
            offset += piece.meta["val"].shape[cat_dim]
