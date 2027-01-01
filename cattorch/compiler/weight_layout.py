"""How the compiler lays out stored weights: row shards, grouped rows and tied tables.

``_StaticStore`` holds every list of stored values a compilation makes and what
storage has to know about each. ``_WeightLayout`` decides how the weights of the
library Linear kernel, of a paired SwiGLU and of a static right-hand matmul are
cut into lists, and writes the lists it makes into the store. It emits nothing.
"""

import weakref
from dataclasses import dataclass, field
from typing import Callable, NamedTuple

import torch

from cattorch.capture.graph import _GraphInfo
from cattorch.config.storage import StorageConfig
from cattorch.kernels.linear import LINEAR_KERNEL, grouped_linear
from cattorch.kernels.registry import default_registry
from cattorch.scratch.sharding import SCRATCH_LIST_LIMIT
from cattorch.storage.static import _static_storage_shard_limits


def _tensor_identity(tensor: torch.Tensor) -> tuple:
    """What makes two tensors the same stored values: one view of one storage.

    Quantization keys its parameter views the same way (without the dtype),
    in ``quantization._storage_key``.
    """
    return (
        tensor.untyped_storage().data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
    )


@dataclass
class _StaticStore:
    """The lists of stored values a compilation makes, keyed without ``W_``
    unless noted, and what storage and sharding need to know about them.

    The pipeline, layer sharing and the storage report read these and replace
    some of them (``lists`` is swapped for a recording dict while a storage
    report is being made), so whoever writes here looks the attribute up on
    the store each time and never keeps one of the dicts.
    """

    lists: dict[str, torch.Tensor | None] = field(default_factory=dict)
    # The rank storage should treat a list's values as having, when it isn't
    # the tensor's own.
    effective_ndims: dict[str, int] = field(default_factory=dict)
    # A row shard's source weight size, for storage to decide the shard's
    # precision as the whole weight's.
    source_numels: dict[str, int] = field(default_factory=dict)
    # Where a list holds four-row interleaved groups: (start, rows, inner) of
    # each run, for integer storage to undo and find the quantized grid.
    interleaved_layouts: dict[str, tuple[tuple[int, int, int], ...]] = field(
        default_factory=dict
    )
    # ``W_`` name -> the item count its shards must be cut at multiples of.
    shard_alignments: dict[str, int] = field(default_factory=dict)
    # ``W_`` name of a tied table -> the ``W_`` lists that hold its values.
    tied_aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # ``W_`` name of a tied table that ends up stored a second time -> why.
    tied_copies: dict[str, str] = field(default_factory=dict)


class _RowShards(NamedTuple):
    """How the library Linear kernel's weight is cut into row shards."""

    # Whether the kernel runs four outputs at a time; its shards then hold
    # whole four-row groups, stored interleaved.
    grouped: bool
    rows: int


class _WeightLayout:
    """Lays out the weights the row-reading kernels take.

    Built once per compilation, before anything is compiled: construction
    reads every weight in ``graph`` to find the tied ones. Afterwards the
    lowerings ask it, per node, where that node's weight goes:

    - ``linear_weight`` for the library Linear kernel,
    - ``paired_linear_weights`` for a paired SwiGLU's two Linears,
    - ``matmul_weight`` for a static right-hand matmul operand,
    - ``uses_grouped_tied_weight`` for an embedding (or Linear) that may read
      a tied table stored in the Linear's four-row layout.

    Each of the first three stores the lists it makes in ``statics`` and
    returns their names. ``graph.resolve_weight`` and the store's dicts are
    looked up at each call, because a storage report replaces both between
    construction and compilation.
    """

    def __init__(self, graph: _GraphInfo, storage: StorageConfig, statics: _StaticStore):
        self.graph = graph
        self.storage = storage
        self.statics = statics
        # Quantization groups each matrix along its rows, over its inputs.
        self.row_aligned = storage.precision in {"int8", "int6", "int4"}
        # id(weight) -> (weak reference to it, its storage list cap).
        self._shard_limits: dict[int, tuple[weakref.ref, int]] = {}
        self._tied_weights, self._grouped_tied_weights = self._find_tied_weights()
        # (tensor_identity, interleaved) -> (shard list names, row counts)
        self._shared_row_shards: dict[tuple[tuple, bool], tuple[list[str], tuple[int, ...]]] = {}
        # Tied table list names already split into row shards by embedding_weight.
        self._sharded_tied_tables: set[str] = set()

    def _row_shard_limit(self, weight: torch.Tensor) -> int:
        """The most values in each row shard of an output-major ``weight``.

        Quantized storage caps each physical list by its scale stream size.
        Every weight is cut to that cap, at whole rows: a list the generic
        sharder split instead would end mid-row, and the kernel would read
        each weight as a sum over every shard, in its innermost loop. A
        grouped weight under integer storage cut at the cap also never ends
        a physical list inside a four-row group the codec must undo, and a
        tied weight larger than a list is sharded at the same row boundaries
        as the table, so the table can share the head's lists.
        """
        if weight.numel() <= SCRATCH_LIST_LIMIT // 4:
            # No storage caps a list below a quarter of the limit.
            return SCRATCH_LIST_LIMIT
        # Cached by the tensor object, not its address: a transposed copy is
        # a temporary, and the next one can reuse the address.
        cached = self._shard_limits.get(id(weight))
        if cached is not None and cached[0]() is weight:
            limit = cached[1]
        else:
            limit = _static_storage_shard_limits({"weight": weight}, self.storage).get(
                "W_weight", SCRATCH_LIST_LIMIT
            )
            self._shard_limits[id(weight)] = (weakref.ref(weight), limit)
        return limit if weight.numel() > limit else SCRATCH_LIST_LIMIT

    def _row_shards(self, weight: torch.Tensor) -> _RowShards | None:
        """How to cut the library Linear kernel's output-major ``weight`` into
        row shards, or ``None`` when no list holds a complete one.

        The kernel runs four outputs at a time exactly when ``grouped_linear``
        says so for the whole weight, however it is cut, so each shard of a
        grouped weight holds whole four-row groups. When not even one row (or
        one four-row group) fits, the caller keeps the weight whole and lets
        the generic sharder split it.
        """
        columns, inner = weight.shape
        grouped = grouped_linear(columns, inner)
        rows = self._row_shard_limit(weight) // inner
        if grouped:
            rows -= rows % 4
        if rows < (4 if grouped else 1):
            return None
        return _RowShards(grouped, rows)

    def _store_row_shards(
        self,
        weight: torch.Tensor,
        rows: int,
        *,
        interleaved: bool,
        key: Callable[[int], str],
    ) -> list[tuple[str, torch.Tensor]]:
        """Store output-major ``weight`` as static lists of ``rows`` rows each.

        Shard ``index`` (from 1) is stored as ``key(index)``. An
        ``interleaved`` shard is stored in the grouped kernel's four-row
        layout, and under integer storage that layout is recorded so storage
        can undo it to find the quantized grid. Returns each shard's list name
        and values.
        """
        inner = weight.shape[1]
        shards = []
        for index, start in enumerate(range(0, weight.shape[0], rows), 1):
            shard = weight[start : start + rows].detach().clone()
            if interleaved:
                shard = (
                    shard.reshape(-1, 4, inner).permute(0, 2, 1).contiguous().reshape(shard.shape)
                )
            name = key(index)
            self.statics.lists[name] = shard
            self.statics.source_numels[name] = weight.numel()
            if interleaved and self.row_aligned:
                self.statics.interleaved_layouts[name] = ((0, shard.shape[0], inner),)
            shards.append((f"W_{name}", shard))
        return shards

    def _find_tied_weights(self) -> tuple[set[tuple], set[tuple]]:
        """Weights a library Linear reads that something else reads too, and
        those of them read only by embeddings and grouped Linears, all built in.

        The second kind is stored once, in the Linear's four-row interleaved
        layout (see ``linear_weight``), and the embedding kernel reads
        it that way. Any other reader, or a user's kernel for either
        operation, needs the plain layout.
        """

        graph = self.graph
        registry, compression = graph.registry, graph.compression
        linear = registry.kernel("aten.linear.default")
        embedding = registry.kernel("aten.embedding.default")
        interleaving = (
            # Weight pruning owns the Linear's layout.
            not compression.layers.enabled
            and getattr(linear, "kernel", None) is LINEAR_KERNEL
            and embedding is default_registry().kernel("aten.embedding.default")
        )

        def interleavable(tensor):
            shards = self._row_shards(tensor)
            return shards is not None and shards.grouped

        plain = {
            member.name for record in graph.fusion_records if not record.grouped_linear
            for member in record.covered if str(member.target) == "aten.linear.default"
        }
        readers: dict[tuple, set[str]] = {}
        tensors: dict[tuple, torch.Tensor] = {}
        for node in graph.nodes:
            if node.op not in {"call_function", "output"}:
                continue
            target = str(node.target)
            operands = [(position, value) for position, value in enumerate(node.args)] + [
                (None, value) for value in node.kwargs.values()
            ]
            for position, value in operands:
                for argument in value if isinstance(value, (list, tuple)) else (value,):
                    if not hasattr(argument, "name"):
                        continue
                    tensor = graph.resolve_weight(argument.name)
                    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
                        continue
                    if target == "aten.embedding.default" and position == 0:
                        kind = "embedding"
                    elif target == "aten.linear.default" and position == 1:
                        kind = "other" if node.name in plain else "linear"
                    else:
                        kind = "other"
                    identity = _tensor_identity(tensor)
                    readers.setdefault(identity, set()).add(kind)
                    tensors[identity] = tensor
        tied = {
            identity for identity, kinds in readers.items() if "linear" in kinds and len(kinds) > 1
        }
        grouped = {
            identity
            for identity in tied
            if interleaving
            and readers[identity] == {"embedding", "linear"}
            and interleavable(tensors[identity])
        }
        return tied, grouped

    def uses_grouped_tied_weight(self, node) -> bool:
        """Whether an embedding or Linear ``node`` reads a tied weight that is
        stored once, in the Linear's four-row interleaved layout."""
        weight_index = 0 if str(node.target) == "aten.embedding.default" else 1
        if len(node.args) <= weight_index or not hasattr(node.args[weight_index], "name"):
            return False
        tensor = self.graph.resolve_weight(node.args[weight_index].name)
        return (
            isinstance(tensor, torch.Tensor)
            and _tensor_identity(tensor) in self._grouped_tied_weights
        )

    def linear_weight(self, node, input_lists):
        """Lay out dense Linear rows for grouped execution and safe sharding.

        Four-row groups are interleaved at export time so the hot kernel needs
        one running weight index. Oversized matrices are split only between
        complete output rows (and complete four-row groups), keeping shard
        selection outside every dot-product loop.

        ``input_lists`` is the Linear's input, weight, then the rest. Returns
        it with the weight replaced by its shards, the rows in each shard
        (none when the weight stays as it is) and whether they are interleaved.
        """
        weight = self.graph.resolve_weight(node.args[1].name)
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            return input_lists, (), False
        if self.graph.compression.layers.enabled:
            # Structured pruning owns this weight's layout and sparse metadata;
            # low-rank replacement may also rewrite the surrounding graph.
            return input_lists, (), False
        columns, inner = weight.shape
        identity = _tensor_identity(weight)
        table = input_lists[1] if input_lists[1].startswith("W_") else None
        tied = table is not None and identity in self._tied_weights
        plan = self._row_shards(weight)
        if plan is None:
            # Not one complete row (four-row group) fits in a list. The kernel
            # reads the whole weight through the generic sharder instead.
            return input_lists, (), False
        grouped, rows_per_shard = plan
        oversized = rows_per_shard < columns
        if not grouped and not oversized:
            return input_lists, (), False

        if table is not None and tied and (identity, grouped) in self._shared_row_shards:
            names, row_counts = self._shared_row_shards[(identity, grouped)]
            return [input_lists[0], *names, *input_lists[2:]], row_counts, grouped

        interleaved_table = tied and grouped and identity in self._grouped_tied_weights
        if interleaved_table and not oversized:
            # Keep one physical copy of a tied token embedding/output head.
            # The embedding kernel reads this four-row interleaved layout with
            # a stride-four inner loop.
            original_key = table.removeprefix("W_")
            self._store_row_shards(weight, columns, interleaved=True, key=lambda _: original_key)
            return input_lists, (columns,), True

        shards = self._store_row_shards(
            weight,
            rows_per_shard,
            interleaved=grouped,
            key=lambda index: f"linear_{node.name}_weight_{index}",
        )
        names = [name for name, _ in shards]
        tensors = [tensor for _, tensor in shards]
        row_counts = [tensor.shape[0] for tensor in tensors]
        if interleaved_table:
            # The table becomes the shards end to end, sharded at the same
            # row boundaries, so each table shard can be the head's list.
            original_key = table.removeprefix("W_")
            self.statics.lists[original_key] = torch.cat(tensors, dim=0)
            self.statics.shard_alignments[table] = 4 * inner
            self.statics.tied_aliases[table] = tuple(names)
            if self.row_aligned:
                # Storage must see the four-row interleave to recognize the
                # quantized grid and choose the head's precision and shard
                # sizes.
                self.statics.interleaved_layouts[original_key] = tuple(
                    (start * inner, count, inner)
                    for start, count in zip(range(0, columns, rows_per_shard), row_counts)
                )
        elif tied and not grouped:
            # Plain row shards: the table itself, sharded at their boundaries.
            self.statics.shard_alignments[table] = inner
            self.statics.tied_aliases[table] = tuple(names)
            self._shared_row_shards[(identity, grouped)] = (names, tuple(row_counts))
        elif tied:
            self.statics.tied_copies[table] = (
                "a Linear reads it in four-row groups, and another operation "
                "or a custom kernel reads it in rows"
            )
        return [input_lists[0], *names, *input_lists[2:]], tuple(row_counts), grouped

    def embedding_weight(self, node, input_lists):
        """Cut an oversized embedding table into whole-row shards so lookup
        selects one physical shard per token instead of summing every shard.

        When the table is tied to a Linear output head with the same row
        layout, the shards are cached in ``_shared_row_shards`` so
        ``linear_weight`` reuses the exact same lists.
        """
        weight = self.graph.resolve_weight(node.args[0].name)
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            return input_lists, (), False
        table = input_lists[0] if input_lists[0].startswith("W_") else None
        if table is None:
            return input_lists, (), False
        columns, inner = weight.shape
        identity = _tensor_identity(weight)
        interleaved = identity in self._grouped_tied_weights
        if interleaved:
            plan = self._row_shards(weight)
            if plan is None or plan[1] >= columns:
                return input_lists, (), True
            rows_per_shard = plan[1]
        else:
            rows_per_shard = self._row_shard_limit(weight) // inner
            if rows_per_shard < 1 or rows_per_shard >= columns:
                return input_lists, (), False

        cached = self._shared_row_shards.get((identity, interleaved))
        if cached is not None:
            names, row_counts = cached
            return [*names, *input_lists[1:2]], row_counts, interleaved

        shards = self._store_row_shards(
            weight,
            rows_per_shard,
            interleaved=interleaved,
            key=lambda index: f"emb_{node.name}_weight_{index}",
        )
        names = [name for name, _ in shards]
        row_counts = tuple(tensor.shape[0] for _, tensor in shards)
        self._shared_row_shards[(identity, interleaved)] = (names, row_counts)
        if identity in self._tied_weights:
            self._sharded_tied_tables.add(table)
        return [*names, *input_lists[1:2]], row_counts, interleaved

    def _store_paired_swiglu_weights(
        self,
        node,
        source: str,
        gate_weight: torch.Tensor,
        value_weight: torch.Tensor,
        gate_bias: str,
        value_bias: str,
        *,
        gate_source_numel: int | None = None,
        value_source_numel: int | None = None,
        whole_lists: tuple[str, str] | None = None,
    ):
        hidden, inner = gate_weight.shape
        limit = self._row_shard_limit(gate_weight)
        rows_per_shard = limit // inner
        if rows_per_shard >= 4:
            rows_per_shard -= rows_per_shard % 4

        def store_pair(gate_slice: torch.Tensor, value_slice: torch.Tensor, suffix: str = ""):
            gate_key = f"swiglu_{node.name}_gate_weight{suffix}"
            value_key = f"swiglu_{node.name}_value_weight{suffix}"
            self.statics.lists[gate_key] = gate_slice
            self.statics.lists[value_key] = value_slice
            if gate_source_numel is not None:
                self.statics.source_numels[gate_key] = gate_source_numel
            if value_source_numel is not None:
                self.statics.source_numels[value_key] = value_source_numel
            return f"W_{gate_key}", f"W_{value_key}"

        if rows_per_shard < 1:
            if whole_lists is not None:
                return [source, whole_lists[0], whole_lists[1], gate_bias, value_bias], ()
            gate_name, value_name = store_pair(gate_weight, value_weight)
            return [source, gate_name, value_name, gate_bias, value_bias], ()
        if gate_weight.numel() <= limit:
            if whole_lists is not None:
                return [source, whole_lists[0], whole_lists[1], gate_bias, value_bias], (hidden,)
            gate_name, value_name = store_pair(gate_weight, value_weight)
            return [source, gate_name, value_name, gate_bias, value_bias], (hidden,)

        names: list[str] = []
        row_counts: list[int] = []
        for index, start in enumerate(range(0, hidden, rows_per_shard), 1):
            end = min(hidden, start + rows_per_shard)
            gate_name, value_name = store_pair(
                gate_weight[start:end].detach().clone(),
                value_weight[start:end].detach().clone(),
                f"_{index}",
            )
            names.extend((gate_name, value_name))
            row_counts.append(end - start)
        return [source, *names, gate_bias, value_bias], tuple(row_counts)

    def paired_linear_weights(self, node, gate, value, input_lists):
        """Lay out the two weights of a paired SwiGLU's ``gate`` and ``value`` Linears."""
        source, gate_list, gate_bias, value_list, value_bias = input_lists
        whole = [source, gate_list, value_list, gate_bias, value_bias]
        gate_weight = self.graph.resolve_weight(gate.args[1].name)
        value_weight = self.graph.resolve_weight(value.args[1].name)
        if (
            not isinstance(gate_weight, torch.Tensor)
            or not isinstance(value_weight, torch.Tensor)
            or gate_weight.ndim != 2
            or gate_weight.shape != value_weight.shape
        ):
            return whole, ()
        return self._store_paired_swiglu_weights(
            node,
            source,
            gate_weight,
            value_weight,
            gate_bias,
            value_bias,
            gate_source_numel=gate_weight.numel(),
            value_source_numel=value_weight.numel(),
            whole_lists=(gate_list, value_list),
        )

    def packed_linear_swiglu_weights(
        self,
        node,
        packed_weight: torch.Tensor,
        packed_bias: torch.Tensor | None,
        source: str,
        *,
        gate_first: bool,
    ):
        """Split a packed ``[2 * hidden, inner]`` gate+up Linear for ``PAIRED_LINEAR_SWIGLU_KERNEL``."""
        hidden = packed_weight.shape[0] // 2
        first_w = packed_weight[:hidden].detach().clone()
        second_w = packed_weight[hidden:].detach().clone()
        gate_weight, value_weight = (first_w, second_w) if gate_first else (second_w, first_w)
        if packed_bias is not None:
            first_b = packed_bias[:hidden].detach().clone()
            second_b = packed_bias[hidden:].detach().clone()
            gate_bias_t, value_bias_t = (first_b, second_b) if gate_first else (second_b, first_b)
            gate_bias_key = f"swiglu_{node.name}_gate_bias"
            value_bias_key = f"swiglu_{node.name}_value_bias"
            self.statics.lists[gate_bias_key] = gate_bias_t
            self.statics.lists[value_bias_key] = value_bias_t
            gate_bias = f"W_{gate_bias_key}"
            value_bias = f"W_{value_bias_key}"
        else:
            gate_bias, value_bias = "_none", "_none"
        return self._store_paired_swiglu_weights(
            node,
            source,
            gate_weight,
            value_weight,
            gate_bias,
            value_bias,
            gate_source_numel=packed_weight.numel(),
            value_source_numel=packed_weight.numel(),
        )

    def matmul_weight(self, node, rhs: torch.Tensor):
        """Store a matmul's static right-hand matrix ``rhs`` as output-major
        row shards for the library Linear kernel, when sharding dominates.

        That is under integer storage, which quantizes every matrix over its
        input width, and for a weight more than a stored list holds, which is
        then cut into whole rows and not split mid-row by the generic sharder.
        Returns the shards' names, the rows in each, the row width and whether
        they are interleaved, or ``None`` to leave the weight to the plain
        matmul kernel.
        """
        if not (
            self.row_aligned
            or rhs.numel() > SCRATCH_LIST_LIMIT
            or self._row_shard_limit(rhs.T) < rhs.numel()
        ):
            return None
        weight = rhs.T.contiguous()
        columns, inner = weight.shape
        plan = self._row_shards(weight)
        if plan is not None:
            interleaved, rows_per_shard = plan
        elif self.row_aligned:
            # Not one complete row (four-row group) fits in a list. Integer
            # storage needs the weight output-major, as it was quantized, so
            # keep it whole and plain, as a Linear's weight of this shape is
            # kept, for the generic sharder to split.
            interleaved, rows_per_shard = False, columns
        else:
            # The plain matmul reads the stored weight through the generic
            # sharder instead.
            return None

        shards = self._store_row_shards(
            weight,
            rows_per_shard,
            interleaved=interleaved,
            key=lambda index: f"matmul_{node.name}_weight_{index}",
        )
        names = [name for name, _ in shards]
        row_counts = [tensor.shape[0] for _, tensor in shards]
        return names, row_counts, inner, interleaved
