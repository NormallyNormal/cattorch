"""The node compiler: walks a prepared graph and emits each node's kernel into the sprite."""

import logging
import math
import operator
import weakref
from collections import Counter
from typing import Callable, NamedTuple

import torch

from cattorch.capture.graph import _GraphInfo, _unsupported_operation
from cattorch.capture.op_sets import _get_dtype, _get_shape
from cattorch.errors import UnsupportedModelError
from cattorch.interface import PROJECT_OUTPUT
from cattorch.kernels.elementwise import (
    ARITHMETIC_EXPRESSION_KERNEL, PAIRED_LINEAR_SWIGLU_KERNEL, SWIGLU_KERNEL,
)
from cattorch.kernels.generic import INDEX_MAP_KERNEL, index_map
from cattorch.kernels.linear import (
    CAUSAL_SCORE_KERNEL, CAUSAL_SOFTMAX_KERNEL, CAUSAL_VALUE_MATMUL_KERNEL,
    FAST_CAUSAL_SOFTMAX_KERNEL, LINEAR_KERNEL, LOW_RANK_MATMUL_KERNEL, QKV_LINEAR_KERNEL,
    grouped_linear, matmul_kernel, pruned_matmul_blocks, pruned_matmul_kernel,
)
from cattorch.kernels.moe import EXPERT_FAMILY_MOE_KERNEL, ROUTED_EXPERTS_KERNEL
from cattorch.kernels.registry import INDEX_MAP_OPS, MATMUL_OPS
from cattorch.kernels.tensor import (
    CAT_KERNEL, EMBEDDING_ADD_KERNEL, GETITEM_KERNEL, STRIDED_SLICE_KERNEL,
)
from cattorch.scratch.block_combiner import combine
from cattorch.scratch.block_manager import BlockManager
from cattorch.scratch.sharding import SCRATCH_LIST_LIMIT
from cattorch.scratch.tensor_adder import TensorAdder
from cattorch.scratch.tensor_replacer import TensorReplacer
from cattorch.sprite.hidden_prefill import _LAYER_TAIL
from cattorch.sprite.layer_sharing import _LAYER_CACHE_BASE
from cattorch.sprite.procedures import root_blocks
from cattorch.config.storage import StorageConfig
from cattorch.storage.static import _static_storage_shard_limits
from cattorch.util.argument import Argument
from cattorch.util.scope import ScopeManager

log = logging.getLogger(__name__)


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


class _RowShards(NamedTuple):
    """How the library Linear kernel's weight is cut into row shards."""

    # Whether the kernel runs four outputs at a time; its shards then hold
    # whole four-row groups, stored interleaved.
    grouped: bool
    rows: int


class _Compiler:
    """Walk the graph, dispatch each node to the right handler, and produce
    a single Scratch sprite dict with all blocks chained together."""

    def __init__(self, graph: _GraphInfo, *, storage: StorageConfig):
        self.graph = graph
        # Operations lowered by an approximate kernel, for the result.
        self.approximate: Counter[str] = Counter(graph.approximate_fusions)
        self.scope = ScopeManager()
        self.block_manager = BlockManager()
        self.dynamic_lists: set[str] = set()
        self.static_lists: dict[str, torch.Tensor | None] = {}
        self.static_effective_ndims: dict[str, int] = {}
        self.sprite: dict | None = None
        self.last_target_list: str | None = None
        self._static_tensor_names: dict[tuple, str] = {}
        self.logical_sizes: dict[str, int] = {}
        self.active_node: str | None = None
        self.emitted_roots: list[tuple[str, str]] = []
        # How many of ``emitted_roots`` compute graph nodes; output copies follow.
        self.node_roots = 0
        self.static_shard_alignments: dict[str, int] = {}
        self.tied_storage_aliases: dict[str, tuple[str, ...]] = {}
        # A tied table that ends up stored a second time, with the reason.
        self.tied_storage_copies: dict[str, str] = {}
        self.storage = storage
        # Quantization groups each matrix along its rows, over its inputs.
        self.row_aligned_weights = storage.precision in {"int8", "int6", "int4"}
        # id(weight) -> (weak reference to it, its storage list cap).
        self._storage_shard_limits: dict[int, tuple[weakref.ref, int]] = {}
        self.interleaved_static_layouts: dict[str, tuple[tuple[int, int, int], ...]] = {}
        # A row shard's source weight size, for storage to decide the shard's
        # precision as the whole weight's.
        self.static_source_numels: dict[str, int] = {}
        self._tied_weights, self._grouped_tied_weights = self._find_tied_weights()
        self._compiled_output_lists: tuple[str, ...] = ()

    def _row_shard_limit(self, weight: torch.Tensor) -> int:
        """The most values in each row shard of an output-major ``weight``.

        Storage caps each physical list by its encoded size, which is below
        Scratch's list limit for a weight it keeps in float16 or float32.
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
        cached = self._storage_shard_limits.get(id(weight))
        if cached is not None and cached[0]() is weight:
            limit = cached[1]
        else:
            limit = _static_storage_shard_limits({"weight": weight}, self.storage).get(
                "W_weight", SCRATCH_LIST_LIMIT
            )
            self._storage_shard_limits[id(weight)] = (weakref.ref(weight), limit)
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
            self.static_lists[name] = shard
            self.static_source_numels[name] = weight.numel()
            if interleaved and self.row_aligned_weights:
                self.interleaved_static_layouts[name] = ((0, shard.shape[0], inner),)
            shards.append((f"W_{name}", shard))
        return shards

    def _find_tied_weights(self) -> tuple[set[tuple], set[tuple]]:
        """Weights a library Linear reads that something else reads too, and
        those of them read only by embeddings and grouped Linears, all built in.

        The second kind is stored once, in the Linear's four-row interleaved
        layout (see ``_prepare_linear_weight``), and the embedding kernel reads
        it that way. Any other reader, or a user's kernel for either
        operation, needs the plain layout.
        """
        from cattorch.kernels.registry import default_registry

        graph = self.graph
        registry, fast, config = graph.registry, graph.fast, graph.fast_config
        linear = registry.kernel("aten.linear.default", fast=fast, config=config)
        embedding = registry.kernel("aten.embedding.default", fast=fast, config=config)
        interleaving = (
            # Weight pruning owns the Linear's layout.
            not (fast and config.layers.enabled)
            and getattr(linear, "kernel", None) is LINEAR_KERNEL
            and embedding
            is default_registry().kernel(
                "aten.embedding.default",
                fast=fast,
                config=config,
            )
        )

        def interleavable(tensor):
            shards = self._row_shards(tensor)
            return shards is not None and shards.grouped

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
                        kind = "linear"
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

    def _uses_grouped_tied_weight(self, node) -> bool:
        weight_index = 0 if str(node.target) == "aten.embedding.default" else 1
        if len(node.args) <= weight_index or not hasattr(node.args[weight_index], "name"):
            return False
        tensor = self.graph.resolve_weight(node.args[weight_index].name)
        return (
            isinstance(tensor, torch.Tensor)
            and _tensor_identity(tensor) in self._grouped_tied_weights
        )

    def _argument(self, name: str, node) -> Argument:
        return Argument(
            name,
            _get_shape(node),
            dynamic_axis=self.graph.dynamic_axes.get(node.name),
            dtype=_get_dtype(node),
            # Parameters, buffers and folded constants live in W_ lists.
            static=name.startswith("W_"),
        )

    @staticmethod
    def _kernel_instruction(kernel, output, *args, options=None):
        """An instruction running ``kernel``, a ``Kernel`` the compiler calls itself."""
        instruction = kernel.instruction_class()(kernel.target_name, output, *args)
        if options:
            instruction.options = options
        return instruction

    def _linear_instruction(self, output, args, *, interleaved=False, epilogue=(), fast=False):
        """The library Linear kernel on ``args``: the input, each weight
        shard, the bias, and a residual for the epilogue."""
        return self._kernel_instruction(
            LINEAR_KERNEL,
            output,
            *args,
            options={"interleaved": interleaved, "epilogue": tuple(epilogue), "fast": fast},
        )

    @staticmethod
    def _weight_shards(names, shard_rows, inner):
        """Arguments for weight lists of ``shard_rows`` whole rows each."""
        return [
            Argument(name, torch.Size((rows, inner)), static=name.startswith("W_"))
            for name, rows in zip(names, shard_rows)
        ]

    def _linear_arguments(self, args, input_lists, shard_rows):
        """Linear's arguments after ``_prepare_linear_weight`` laid out its weight.

        ``args`` are the input, weight, bias and residual; ``input_lists``
        holds one list per weight shard in place of the weight.
        """
        source, weight, *rest = args
        shard_count = len(input_lists) - len(rest) - 1
        names = input_lists[1 : 1 + shard_count]
        if len(names) == 1:
            shards = [Argument(names[0], weight.shape, static=names[0].startswith("W_"))]
        else:
            shards = self._weight_shards(names, shard_rows, weight.shape[-1])
        return [source, *shards, *rest]

    def _instantiate(self, kernel, lowering_target, node, target_list, args):
        """Create a kernel instruction; context kernels also get output info."""
        output = target_list
        if getattr(kernel, "wants_output_info", False):
            output = Argument(target_list, _get_shape(node), dtype=_get_dtype(node))
        instruction = kernel(lowering_target, output, *args)
        options = self._lowering_options(node)
        if options:
            instruction.options = options
        return instruction

    def _automatic_bindings(self, node) -> dict[int, str]:
        """Argument positions of an automatic-generation op bound to named lists."""
        generation = self.graph.generation
        target = str(node.target)
        if target == "cattorch.cached_attention.default":
            return {
                3: generation.score_caches[node.name],
                4: generation.value_caches[node.name],
                5: "_none",
            }
        if target == "cattorch.sequence_row.default":
            return {1: "_none"}
        return {}

    def _lowering_options(self, node) -> dict[str, object]:
        """Compile-time facts for a context kernel (``KernelContext.options``)."""
        generation = self.graph.generation
        if str(node.target) != "cattorch.cached_attention.default":
            return {}
        if generation.banked_caches:
            options: dict[str, object] = {
                "cache_stride": generation.cache_widths[generation.score_caches[node.name]],
                "cache_base_variable": _LAYER_CACHE_BASE,
            }
            if generation.hidden_prefill_attention is not None:
                # Every shared layer reads the gate; only the final one sets it
                # to skip work for hidden prefill tokens.
                options["hidden_prefill_gate"] = _LAYER_TAIL
            return options
        if node.name == generation.hidden_prefill_attention:
            return {"hidden_prefill_gate": PROJECT_OUTPUT}
        return {}

    # ── public ───────────────────────────────────────────────────────────

    def compile(self) -> dict:
        self.scope.analyze_lifetimes(
            self.graph.nodes,
            skip=set(self.graph.aliases) | set(self.graph.generated_weights),
            aliases=self.graph.aliases,
        )
        for node in self.graph.nodes:
            if node.op != "call_function":
                continue
            if node.name in self.graph.aliases:
                continue
            if node.name in self.graph.generated_weights:
                continue
            if node.name in self.graph.fused_nodes:
                continue
            self._compile_node(node)
        self.node_roots = len(self.emitted_roots)
        self._materialize_output_if_needed()
        # The output is always materialized into the sprite.
        assert self.sprite is not None
        return self.sprite

    @property
    def output_list(self) -> str | None:
        """Name of the list that holds the declared model output tensor."""
        return self._compiled_output_lists[0] if self._compiled_output_lists else None

    @property
    def output_lists(self) -> tuple[str, ...]:
        """Scratch lists holding tensor return leaves in pytree order."""
        return self._compiled_output_lists

    def _materialize_output_if_needed(self) -> None:
        """Copy input/static alias outputs into a distinct writable output list."""
        result = []
        seen: set[str] = set()
        for graph_output, output_shape, _output_dtype in self.graph.outputs:
            source = graph_output
            while source in self.graph.aliases:
                source = self.graph.aliases[source]
            if source in self.scope.assignments:
                source_list = f"T{self.scope.assignments[source]}"
                needs_copy = source_list in seen
            elif source in self.graph.input_names:
                source_list = self.graph.input_names[source]
                needs_copy = True
            elif isinstance(self.graph.resolve_weight(source), torch.Tensor):
                source_list = self._resolve_name(source)
                needs_copy = True
            else:
                raise UnsupportedModelError(
                    f"unable to materialize exported output node {graph_output!r}"
                )

            if needs_copy:
                self.scope.peak_lists += 1
                target_list = f"T{self.scope.peak_lists}"
                self.dynamic_lists.add(target_list)
                size = math.prod(output_shape)
                args = (
                    Argument(
                        source_list,
                        output_shape,
                        dynamic_axis=self.graph.dynamic_axes.get(graph_output),
                    ),
                    Argument("C_chunk_size", torch.Size([]), value=size),
                    Argument("C_num_rows", torch.Size([]), value=1),
                    Argument("C_skip", torch.Size([]), value=0),
                    Argument("C_offset", torch.Size([]), value=0),
                )
                instruction = self._kernel_instruction(GETITEM_KERNEL, target_list, *args)
                self._emit(instruction, [source_list], target_list)
            else:
                target_list = source_list
            result.append(target_list)
            seen.add(target_list)
            self.last_target_list = target_list
        self._compiled_output_lists = tuple(result)

    # ── node dispatch ────────────────────────────────────────────────────

    def _compile_node(self, node):
        self.active_node = node.name
        aten_op = str(node.target)

        if node.name in self.graph.causal_score_fusions:
            self._compile_causal_score(node)
            return
        if node.name in self.graph.qkv_linear_fusions:
            self._compile_qkv_linear(node)
            return
        if node.name in self.graph.embedding_add_fusions:
            self._compile_embedding_add(node)
            return
        if node.name in self.graph.elementwise_fusions:
            self._compile_fused_arithmetic(node)
            return
        if node.name in self.graph.linear_fusions:
            self._compile_fused_linear(node)
            return
        if node.name in self.graph.paired_swiglu_fusions:
            self._compile_paired_swiglu(node)
            return
        if node.name in self.graph.silu_mul_fusions:
            self._compile_silu_mul(node)
            return

        # Full-range slices become aliases — detect before allocating a list
        if aten_op == "aten.slice.Tensor" and self._is_full_slice(node):
            source = node.args[0]
            src_name = source.name
            while src_name in self.graph.aliases:
                src_name = self.graph.aliases[src_name]
            self.graph.aliases[node.name] = src_name
            log.info("Alias: %s -> %s (full slice)", node.name, src_name)
            return

        target_list = self.scope.get_list_for_node(node)
        self.last_target_list = target_list

        if aten_op == "aten.cat.default":
            self._compile_cat(node, target_list)
        elif aten_op == "aten.slice.Tensor":
            self._compile_slice(node, target_list)
        elif (
            node.target is operator.getitem
            and hasattr(node.args[0], "name")
            and node.args[0].name in self.graph.split_meta
        ):
            self._compile_getitem(node, target_list)
        elif aten_op in INDEX_MAP_OPS and not self._runtime_gather(node):
            self._compile_index_map(node, target_list)
        else:
            self._compile_instruction(node, target_list, aten_op)
        self.scope.release_dependencies(node)

    def _runtime_gather(self, node) -> bool:
        """A ``gather`` whose indices are computed at run time."""
        if str(node.target) != "aten.gather.default":
            return False
        index = node.args[2] if len(node.args) > 2 else node.kwargs.get("index")
        name = getattr(index, "name", None)
        while name in self.graph.aliases:
            name = self.graph.aliases[name]
        return name is not None and not isinstance(
            self.graph.resolve_weight(name),
            torch.Tensor,
        )

    def _compile_index_map(self, node, target_list):
        """Lower a data-movement operation through a static index table."""
        source = node.args[0]

        def static(value):
            if hasattr(value, "name"):
                name = value.name
                while name in self.graph.aliases:
                    name = self.graph.aliases[name]
                tensor = self.graph.resolve_weight(name)
                if not isinstance(tensor, torch.Tensor):
                    raise _unsupported_operation(
                        node,
                        "only the first argument can vary at runtime",
                    )
                # Aliases are views such as reshapes; keep this value's shape.
                return tensor.reshape(_get_shape(value))
            if isinstance(value, (list, tuple)):
                return type(value)(static(entry) for entry in value)
            return value

        if not hasattr(source, "name"):
            raise _unsupported_operation(node, "the first argument must be a tensor")
        if node.name not in self.graph.row_loops and (
            node.name in self.graph.dynamic_axes or source.name in self.graph.dynamic_axes
        ):
            raise _unsupported_operation(
                node,
                "data movement on a runtime extent is not supported",
            )
        try:
            indices, fill = index_map(
                node.target,
                tuple(_get_shape(source)),
                static(tuple(node.args[1:])),
                static(dict(node.kwargs)),
            )
        except ValueError as error:
            raise _unsupported_operation(node, str(error)) from error
        if len(indices) != math.prod(_get_shape(node)):
            raise _unsupported_operation(node, "unexpected output size")
        input_list = self._resolve_name(source.name)
        instruction = INDEX_MAP_KERNEL.instruction_class()(
            INDEX_MAP_KERNEL.target_name,
            target_list,
            self._argument(input_list, source),
        )
        instruction.options = {"indices": indices, "fill": fill}
        self._emit(instruction, [input_list], target_list)

    def _compile_causal_score(self, node):
        fusion = self.graph.causal_score_fusions[node.name]
        final_node, q, k = fusion.mask, fusion.query, fusion.key
        scale, transposed_k, scale_node = fusion.scale, fusion.transposed_key, fusion.scale_node
        target_list = self.scope.get_list_for_node(final_node)
        self.last_target_list = target_list
        input_lists = [self._resolve_name(q.name), self._resolve_name(k.name)]
        args = [
            Argument(input_lists[0], _get_shape(q)),
            Argument(input_lists[1], _get_shape(k)),
            Argument("C_scale", torch.Size([]), value=scale),
            Argument(
                "C_query_offset",
                torch.Size([]),
                value=self.graph.qkv_offsets.get(q.name, 0),
            ),
            Argument(
                "C_key_offset",
                torch.Size([]),
                value=self.graph.qkv_offsets.get(k.name, 0),
            ),
        ]
        instruction = self._kernel_instruction(CAUSAL_SCORE_KERNEL, target_list, *args)
        self._emit(instruction, input_lists, target_list)

        # Mirror the dependency releases of the materialized chain that this
        # single instruction replaces.
        self.scope.release_dependencies(transposed_k)
        self.scope.release_dependencies(node)
        if scale_node is not None:
            self.scope.release_dependencies(scale_node)
        self.scope.release_dependencies(final_node)

    def _compile_qkv_linear(self, node):
        projection = self.graph.qkv_linear_fusions[node.name]
        query_heads, kv_heads = projection.query_heads, projection.kv_heads
        target_list = self.scope.get_list_for_node(node)
        self.last_target_list = target_list
        node_args = list(node.args)
        input_lists = self._resolve_args(node)
        if len(node_args) == 2:
            node_args.append(None)
            input_lists.append("_none")
        args = []
        for value, name in zip(node_args, input_lists):
            if value is None:
                args.append(Argument(name, torch.Size([]), value=None))
            else:
                args.append(self._argument(name, value))
        args.extend(
            (
                Argument("C_query_heads", torch.Size([]), value=query_heads),
                Argument("C_kv_heads", torch.Size([]), value=kv_heads),
            )
        )
        instruction = self._kernel_instruction(QKV_LINEAR_KERNEL, target_list, *args)
        self._emit(instruction, input_lists, target_list)
        self.scope.release_dependencies(node)

    def _compile_embedding_add(self, node):
        first, second = self.graph.embedding_add_fusions[node.name]
        target_list = self.scope.get_list_for_node(node)
        self.last_target_list = target_list
        tensor_nodes = (first.args[0], first.args[1], second.args[0], second.args[1])
        input_lists = [self._resolve_name(value.name) for value in tensor_nodes]
        args = [self._argument(name, value) for name, value in zip(input_lists, tensor_nodes)]
        instruction = self._kernel_instruction(EMBEDDING_ADD_KERNEL, target_list, *args)
        instruction.options = {
            "interleaved_sides": (
                self._uses_grouped_tied_weight(first),
                self._uses_grouped_tied_weight(second),
            )
        }
        self._emit(instruction, input_lists, target_list)
        self.scope.release_dependencies(first)
        self.scope.release_dependencies(second)
        self.scope.release_dependencies(node)

    def _compile_silu_mul(self, node):
        silu, gate, value = self.graph.silu_mul_fusions[node.name]
        target_list = self.scope.get_list_for_node(node)
        self.last_target_list = target_list
        input_lists = [self._resolve_name(gate.name), self._resolve_name(value.name)]
        args = [self._argument(input_lists[0], gate), self._argument(input_lists[1], value)]
        instruction = self._kernel_instruction(SWIGLU_KERNEL, target_list, *args)
        self._emit(instruction, input_lists, target_list)
        self.scope.release_dependencies(silu)
        self.scope.release_dependencies(node)

    def _compile_paired_swiglu(self, node):
        silu, gate, value = self.graph.paired_swiglu_fusions[node.name]
        target_list = self.scope.get_list_for_node(node)
        self.last_target_list = target_list

        source = gate.args[0]
        gate_bias = gate.args[2] if len(gate.args) > 2 else None
        value_bias = value.args[2] if len(value.args) > 2 else None
        node_args = (source, gate.args[1], gate_bias, value.args[1], value_bias)
        input_lists = [
            self._resolve_name(argument.name) if hasattr(argument, "name") else "_none"
            for argument in node_args
        ]
        args = [
            self._argument(name, argument)
            if hasattr(argument, "name")
            else Argument(name, torch.Size([]), value=None)
            for argument, name in zip(node_args, input_lists)
        ]
        input_lists, shard_rows = self._prepare_paired_linear_weights(
            node,
            gate,
            value,
            input_lists,
        )
        # The kernel takes the input, each shard's gate and value weights,
        # then both biases, in the order of ``input_lists``.
        if len(shard_rows) > 1:
            inner = args[1].shape[-1]
            shapes = [torch.Size([rows, inner]) for rows in shard_rows for _ in "gv"]
        else:
            shapes = [args[1].shape, args[3].shape]
        weights = [Argument(name, shape) for name, shape in zip(input_lists[1:-2], shapes)]
        instruction = self._kernel_instruction(
            PAIRED_LINEAR_SWIGLU_KERNEL,
            target_list,
            args[0],
            *weights,
            args[2],
            args[4],
            options={"shard_rows": shard_rows},
        )
        self._emit(instruction, input_lists, target_list)
        self.scope.release_dependencies(gate)
        self.scope.release_dependencies(value)
        self.scope.release_dependencies(silu)
        self.scope.release_dependencies(node)

    def _compile_fused_arithmetic(self, node):
        chain = self.graph.elementwise_fusions[node.name]
        target_list = self.scope.get_list_for_node(node)
        self.last_target_list = target_list

        external_nodes = []
        external_slots = {}
        steps = {}

        def operand(value):
            if not hasattr(value, "name"):
                return ("constant", value)
            if value.name in steps:
                return ("step", steps[value.name])
            if value.name not in external_slots:
                external_slots[value.name] = len(external_nodes)
                external_nodes.append(value)
            return ("input", external_slots[value.name])

        chain_steps = []
        for fused_node in chain:
            arguments = (
                fused_node.args[:1]
                if str(fused_node.target) == "aten.neg.default"
                else fused_node.args[:2]
            )
            chain_steps.append(
                (str(fused_node.target), tuple(operand(value) for value in arguments))
            )
            steps[fused_node.name] = len(chain_steps) - 1

        input_lists = [self._resolve_name(value.name) for value in external_nodes]
        args = [self._argument(name, value) for name, value in zip(input_lists, external_nodes)]
        instruction = self._kernel_instruction(
            ARITHMETIC_EXPRESSION_KERNEL,
            target_list,
            *args,
            options={"steps": tuple(chain_steps), "size": math.prod(_get_shape(node))},
        )
        self._emit(instruction, input_lists, target_list)
        for fused_node in chain:
            self.scope.release_dependencies(fused_node)

    def _compile_fused_linear(self, node):
        fusion = self.graph.linear_fusions[node.name]
        final_node, epilogue, chain = fusion.final, fusion.epilogue, fusion.chain
        target_list = self.scope.get_list_for_node(final_node)
        self.last_target_list = target_list

        input_lists = self._resolve_args(node)
        node_args = list(node.args)
        if len(node_args) == 2:
            node_args.append(None)
            input_lists.append("_none")

        residual_arg = next(
            (operand for operation, operand in epilogue if operation == "tensor_add"),
            None,
        )
        if residual_arg is None:
            node_args.append(None)
            input_lists.append("_none")
        else:
            node_args.append(residual_arg)
            input_lists.append(self._resolve_name(residual_arg.name))
        epilogue = tuple(
            (operation, None if operation == "tensor_add" else operand)
            for operation, operand in epilogue
        )

        args = []
        for node_arg, name in zip(node_args, input_lists):
            if node_arg is None:
                args.append(Argument(name, torch.Size([]), value=None))
            elif hasattr(node_arg, "name"):
                args.append(self._argument(name, node_arg))
            else:
                args.append(Argument(name, torch.Size([]), value=node_arg))

        input_lists, weight_shard_rows, interleaved = self._prepare_linear_weight(
            node,
            input_lists,
        )
        instruction = self._linear_instruction(
            target_list,
            self._linear_arguments(args, input_lists, weight_shard_rows),
            interleaved=interleaved,
            epilogue=epilogue,
            fast=self.graph.fast and self.graph.fast_config.activations,
        )
        self._emit(instruction, input_lists, target_list)
        self.scope.release_dependencies(node)
        for fused_node in chain:
            self.scope.release_dependencies(fused_node)

    # ── standard instruction ─────────────────────────────────────────────

    def _compile_instruction(self, node, target_list, aten_op):
        rule = self.graph.registry.operation(aten_op)
        detail = (
            None
            if node.name in self.graph.causal_value_matmuls
            else self.graph.registry.validate(
                node,
                fast=self.graph.fast,
                config=self.graph.fast_config,
                dynamic_axes=self.graph.dynamic_axes,
                resolve_weight=self.graph.resolve_weight,
            )
        )
        if detail is not None:
            raise _unsupported_operation(node, detail)
        if aten_op in {
            "cattorch.expert_family_moe.default",
            "cattorch.routed_experts.default",
        }:
            value_nodes = list(node.args[:3])
            bank_nodes = list(node.args[3])
            tensor_nodes = [*value_nodes, *bank_nodes]
            input_lists = [self._resolve_name(value.name) for value in tensor_nodes]
            args = [self._argument(name, value) for name, value in zip(input_lists, tensor_nodes)]
            handle = int(node.args[4])
            options = {
                "family": self.graph.registry.expert_family(handle),
                "fast_activations": self.graph.fast and self.graph.fast_config.activations,
                "fast_layer_norm": self.graph.fast and self.graph.fast_config.layer_norm,
            }
            if aten_op == "cattorch.routed_experts.default":
                kernel = ROUTED_EXPERTS_KERNEL
            else:
                kernel = EXPERT_FAMILY_MOE_KERNEL
                options.update(top_k=int(node.args[5]), normalize_selected=bool(node.args[6]))
            instruction = self._kernel_instruction(kernel, target_list, *args, options=options)
            family = self.graph.registry.expert_family(handle)
            template_state = {}
            template_state.update(
                dict(
                    family.template.named_parameters(remove_duplicate=False),
                )
            )
            template_state.update(
                dict(
                    family.template.named_buffers(remove_duplicate=False),
                )
            )
            locations = tuple(dict.fromkeys(family._bank_names.values()))
            first_names = {
                location: next(
                    name for name in family._state_order if family._bank_names[name] == location
                )
                for location in locations
            }
            for position, location in enumerate(locations):
                key = input_lists[3 + position].removeprefix("W_")
                self.static_effective_ndims[key] = template_state[first_names[location]].ndim
            self._emit(instruction, input_lists, target_list)
            for approximated in instruction.context.approximated:
                self.approximate[approximated] += 1
            return
        lowering_target = (
            node.target if rule is None or rule.lowering_target is None else rule.lowering_target
        )
        input_lists = self._resolve_args(node)
        # Automatic generation binds a step module's cache buffers to the
        # persistent K/V lists and drops its position input (the kernels read
        # `cattorch cache length`), so none of them becomes a static weight.
        for position, bound in self._automatic_bindings(node).items():
            input_lists[position] = bound
        node_args = list(node.args)
        # The library Linear kernel takes a bias and then a residual slot
        # for a fused add, both empty here. A user's kernel gets the call as
        # traced.
        if aten_op == "aten.linear.default" and aten_op not in self.graph.protected:
            if len(node_args) == 2:
                node_args.append(None)
                input_lists.append("_none")
            node_args.append(None)
            input_lists.append("_none")
        # GELU's form is keyword-only in the captured graph.
        if aten_op == "aten.gelu.default" and len(node_args) == 1:
            approximate = node.kwargs.get("approximate", "none")
            node_args.append(approximate)
            input_lists.append(f"C_{approximate}")
        if aten_op in {"aten.conv1d.default", "aten.conv2d.default"}:
            dimensions = 1 if aten_op == "aten.conv1d.default" else 2
            defaults = (None, [1] * dimensions, [0] * dimensions)
            while len(node_args) < 5:
                value = defaults[len(node_args) - 2]
                node_args.append(value)
                input_lists.append("_none" if value is None else f"C_{value}")
        # Other keyword arguments, such as ``include_self``, take their schema
        # positions; skipped ones before them get their defaults.
        schema = getattr(node.target, "_schema", None)
        if (
            schema is not None
            and node.kwargs
            and not any(hasattr(value, "name") for value in node.kwargs.values())
        ):
            names = [argument.name for argument in schema.arguments]
            last = max(
                (names.index(key) for key in node.kwargs if key in names),
                default=-1,
            )
            for argument in schema.arguments[len(node_args) : last + 1]:
                value = node.kwargs.get(
                    argument.name,
                    argument.default_value if argument.has_default_value() else None,
                )
                node_args.append(value)
                input_lists.append("_none" if value is None else f"C_{value}")
        log.info("%s -> %s (%s) (Inputs: %s)", aten_op, target_list, node.name, input_lists)

        args = []
        for i, name in enumerate(input_lists):
            node_arg = node_args[i]
            if node_arg is None:
                args.append(Argument(name, torch.Size([]), value=None))
            elif hasattr(node_arg, "name"):
                args.append(self._argument(name, node_arg))
            else:
                args.append(Argument(name, torch.Size([]), value=node_arg))

        if (
            aten_op in MATMUL_OPS
            and aten_op not in self.graph.protected
            and len(node.args) > 1
            and hasattr(node.args[1], "name")
            and not (self.graph.fast and self.graph.fast_config.layers.enabled)
        ):
            rhs = self.graph.resolve_weight(node.args[1].name)
            if (
                isinstance(rhs, torch.Tensor)
                and rhs.ndim > 2
                and math.prod(rhs.shape[:-2]) == 1
                and self.row_aligned_weights
            ):
                # A batch of one matrix, as ``torch.einsum`` lowers a product
                # with a weight on the right: one matrix, stored like one.
                rhs = rhs.reshape(rhs.shape[-2:])
            if (
                isinstance(rhs, torch.Tensor)
                and rhs.ndim == 2
                and rhs.is_floating_point()
                # Quantization groups every matrix over its input width, so
                # store quantized weights output-major like linear weights. A
                # weight more than a stored list holds is cut into whole rows
                # too, not split mid-row by the generic sharder.
                and (
                    self.row_aligned_weights
                    or rhs.numel() > SCRATCH_LIST_LIMIT
                    or self._row_shard_limit(rhs.T) < rhs.numel()
                )
            ):
                large = self._large_static_matmul(node, target_list, args[0], rhs)
                if large is not None:
                    instruction, matrix_inputs = large
                    self._emit(instruction, matrix_inputs, target_list)
                    return
            if (
                isinstance(rhs, torch.Tensor)
                and rhs.ndim > 2
                and rhs.is_floating_point()
                and self.row_aligned_weights
                and len(args[0].shape) == rhs.ndim
                and tuple(args[0].shape[:-2]) == tuple(rhs.shape[:-2])
            ):
                # A stored batch of matrices on the right, such as per-head
                # einsum weights: keep each one transposed, output-major,
                # so integer storage groups it over its inputs like any
                # other quantized matrix.
                key = f"matmul_{node.name}_weight_t"
                weight = rhs.transpose(-1, -2).contiguous()
                self.static_lists[key] = weight
                instruction = self._kernel_instruction(
                    matmul_kernel(aten_op),
                    target_list,
                    args[0],
                    Argument(f"W_{key}", weight.shape, static=True),
                    options={"transposed_right": True},
                )
                self._emit(instruction, [input_lists[0], f"W_{key}"], target_list)
                return
        kernel = self.graph.registry.kernel(
            aten_op,
            fast=self.graph.fast,
            config=self.graph.fast_config,
        )
        library_linear = getattr(kernel, "kernel", None) is LINEAR_KERNEL
        if library_linear:
            input_lists, weight_shard_rows, interleaved = self._prepare_linear_weight(
                node,
                input_lists,
            )
            args = self._linear_arguments(args, input_lists, weight_shard_rows)
        static_rhs = None
        if (
            self.graph.fast
            and aten_op in MATMUL_OPS
            and aten_op not in self.graph.protected
            and len(node.args) > 1
            and hasattr(node.args[1], "name")
            and self.graph.fast_config.layers.enabled
        ):
            candidate = self.graph.resolve_weight(node.args[1].name)
            if isinstance(candidate, torch.Tensor) and candidate.ndim == 2:
                static_rhs = candidate

        if static_rhs is not None:
            from cattorch.models.fast import prepare_fast_matmul_weights

            factors = prepare_fast_matmul_weights(
                static_rhs,
                self.graph.fast_config.layers,
            )
            if len(factors) == 2:
                factor_lists = []
                factor_args = []
                for index, factor in enumerate(factors):
                    key = f"fast_{node.name}_factor_{index}"
                    self.static_lists[key] = factor
                    factor_lists.append(f"W_{key}")
                    factor_args.append(Argument(f"W_{key}", factor.shape, static=True))
                options = {}
                if args[0].dynamic_axis is not None:
                    left = node.args[0]
                    options["most_rows"] = (
                        self.graph.runtime_capacity(
                            left.name,
                            _get_shape(left),
                        )
                        // _get_shape(left)[-1]
                    )
                instruction = self._kernel_instruction(
                    LOW_RANK_MATMUL_KERNEL,
                    target_list,
                    args[0],
                    *factor_args,
                    options=options,
                )
                self._emit(
                    instruction,
                    [input_lists[0], *factor_lists],
                    target_list,
                )
                return

            # A pruned copy: other operations may read the original.
            key = f"fast_{node.name}_pruned"
            self.static_lists[key] = factors[0]
            input_lists[1] = f"W_{key}"
            args[1] = Argument(f"W_{key}", factors[0].shape, static=True)
            pruned = pruned_matmul_blocks(factors[0]) is not None
            instruction = self._kernel_instruction(
                (pruned_matmul_kernel if pruned else matmul_kernel)(aten_op),
                target_list,
                *args,
            )
        elif node.name in self.graph.causal_softmaxes:
            if self.graph.fast and self.graph.fast_config.softmax:
                instruction = self._kernel_instruction(
                    FAST_CAUSAL_SOFTMAX_KERNEL,
                    target_list,
                    *args,
                )
                self.approximate[aten_op] += 1
            else:
                instruction = self._kernel_instruction(CAUSAL_SOFTMAX_KERNEL, target_list, *args)
        elif aten_op == "aten.embedding.default":
            kernel = self.graph.registry.kernel(
                aten_op,
                fast=self.graph.fast,
                config=self.graph.fast_config,
            )
            instruction = self._instantiate(
                kernel,
                lowering_target,
                node,
                target_list,
                args,
            )
            instruction.options = {
                **instruction.options,
                "interleaved_weight": self._uses_grouped_tied_weight(node),
            }
        elif node.name in self.graph.causal_value_matmuls:
            value_offset = self.graph.qkv_offsets.get(node.args[1].name, 0)
            instruction = self._kernel_instruction(
                CAUSAL_VALUE_MATMUL_KERNEL,
                target_list,
                *args,
                Argument("C_value_offset", torch.Size([]), value=value_offset),
            )
        else:
            if kernel is None:
                raise _unsupported_operation(node)
            if self.graph.fast and rule is not None and kernel is rule.fast_kernel:
                self.approximate[aten_op] += 1
            if library_linear:
                instruction = self._linear_instruction(target_list, args, interleaved=interleaved)
            else:
                instruction = self._instantiate(
                    kernel,
                    lowering_target,
                    node,
                    target_list,
                    args,
                )
        instruction.transform_weights(self.static_lists)
        self._emit(instruction, input_lists, target_list)
        # Context kernels report the scratch lists they allocated, so the
        # sharding pass can size them like any other tensor list.
        for list_name, size in getattr(instruction, "temporary_sizes", {}).items():
            self.logical_sizes[list_name] = max(
                self.logical_sizes.get(list_name, 0),
                size,
            )

    # ── cat (pairwise chaining) ──────────────────────────────────────────

    def _compile_cat(self, node, target_list):
        tensor_list = node.args[0]
        dim = node.args[1] if len(node.args) > 1 else 0

        resolved = [(self._resolve_name(t.name), _get_shape(t)) for t in tensor_list]
        if dim < 0:
            dim = len(resolved[0][1]) + dim

        if len(resolved) == 1:
            source_list, source_shape = resolved[0]
            size = math.prod(source_shape)
            args = (
                Argument(source_list, source_shape),
                Argument("C_chunk_size", torch.Size([]), value=size),
                Argument("C_num_rows", torch.Size([]), value=1),
                Argument("C_skip", torch.Size([]), value=0),
                Argument("C_offset", torch.Size([]), value=0),
            )
            instruction = self._kernel_instruction(GETITEM_KERNEL, target_list, *args)
            self._emit(instruction, [source_list], target_list)
            return

        cur_list, cur_shape = resolved[0]
        accumulator_temp_id = None
        for pair_idx in range(1, len(resolved)):
            next_list, next_shape = resolved[pair_idx]
            is_last = pair_idx == len(resolved) - 1

            if is_last:
                cat_target = target_list
            else:
                temp_id = self.scope.acquire_list()
                cat_target = f"T{temp_id}"
                self.dynamic_lists.add(cat_target)

            num_outer = math.prod(cur_shape[:dim]) if dim > 0 else 1
            chunk_1 = math.prod(cur_shape[dim:])
            chunk_2 = math.prod(next_shape[dim:])
            output_size = math.prod(cur_shape) + math.prod(next_shape)
            self.logical_sizes[cat_target] = max(
                self.logical_sizes.get(cat_target, 0),
                output_size,
            )
            cat_inputs = [cur_list, next_list]

            log.info(
                "cat(dim=%d) [%d/%d] -> %s (%s) (Inputs: %s)",
                dim,
                pair_idx,
                len(resolved) - 1,
                cat_target,
                node.name,
                cat_inputs,
            )

            # Under a row loop each pair runs once per row: a running result
            # holds that many items per row of the variable-length axis.
            row_axis = self.graph.dynamic_axes.get(node.name) if pair_idx > 1 else None
            cat_args = [
                Argument(cur_list, cur_shape, dynamic_axis=row_axis),
                Argument(next_list, next_shape),
                Argument("C_num_outer", torch.Size([]), value=num_outer),
                Argument("C_chunk_1", torch.Size([]), value=chunk_1),
                Argument("C_chunk_2", torch.Size([]), value=chunk_2),
            ]
            instruction = self._kernel_instruction(CAT_KERNEL, cat_target, *cat_args)
            self._emit(instruction, cat_inputs, cat_target, output_row=output_size)

            out_shape = list(cur_shape)
            out_shape[dim] = cur_shape[dim] + next_shape[dim]
            out_shape = torch.Size(out_shape)

            previous_temp_id = accumulator_temp_id
            if not is_last:
                accumulator_temp_id = temp_id
            cur_list, cur_shape = cat_target, out_shape

            if previous_temp_id is not None:
                self.scope.release_list(previous_temp_id)

    # ── slice ────────────────────────────────────────────────────────────

    def _compile_slice(self, node, target_list):
        source = node.args[0]
        dim = node.args[1] if len(node.args) > 1 else 0
        start = node.args[2] if len(node.args) > 2 else 0
        end = node.args[3] if len(node.args) > 3 else None
        step = node.args[4] if len(node.args) > 4 else 1
        input_shape = _get_shape(source)

        if dim < 0:
            dim = len(input_shape) + dim
        dim_size = input_shape[dim]
        start, end, step = slice(start, end, step).indices(dim_size)
        src_list = self._resolve_name(source.name)
        trailing = math.prod(input_shape[dim + 1 :]) if dim + 1 < len(input_shape) else 1
        if step != 1:
            selected = len(range(start, end, step))
            num_rows = math.prod(input_shape[:dim]) if dim > 0 else 1
            row_stride = math.prod(input_shape[dim:])
            input_lists = [src_list]
            args = [
                Argument(src_list, input_shape),
                Argument("C_num_rows", torch.Size([]), value=num_rows),
                Argument("C_selected", torch.Size([]), value=selected),
                Argument("C_trailing", torch.Size([]), value=trailing),
                Argument("C_row_stride", torch.Size([]), value=row_stride),
                Argument("C_offset", torch.Size([]), value=start * trailing),
                Argument("C_step_skip", torch.Size([]), value=(step - 1) * trailing),
            ]
            instruction = self._kernel_instruction(STRIDED_SLICE_KERNEL, target_list, *args)
            self._emit(instruction, input_lists, target_list)
            return

        chunk_size = max(0, end - start) * trailing
        num_rows = math.prod(input_shape[:dim]) if dim > 0 else 1
        row_stride = math.prod(input_shape[dim:])
        skip = row_stride - chunk_size
        offset = start * trailing

        input_lists = [src_list]
        log.info(
            "slice(dim=%d, %d:%d) -> %s (%s) (Inputs: %s)",
            dim,
            start,
            end,
            target_list,
            node.name,
            input_lists,
        )

        args = [
            Argument(src_list, input_shape),
            Argument("C_chunk_size", torch.Size([]), value=chunk_size),
            Argument("C_num_rows", torch.Size([]), value=num_rows),
            Argument("C_skip", torch.Size([]), value=skip),
            Argument("C_offset", torch.Size([]), value=offset),
        ]
        instruction = self._kernel_instruction(GETITEM_KERNEL, target_list, *args)
        self._emit(instruction, input_lists, target_list)

    # ── getitem on split/chunk ───────────────────────────────────────────

    def _compile_getitem(self, node, target_list):
        split_node = node.args[0]
        chunk_index = node.args[1]
        input_shape, split_size, dim = self.graph.split_meta[split_node.name]

        source_name = self.graph.aliases[split_node.name]
        src_list = self._resolve_name(source_name)

        trailing = math.prod(input_shape[dim + 1 :]) if dim + 1 < len(input_shape) else 1
        row_stride = math.prod(input_shape[dim:])
        if isinstance(split_size, (list, tuple)):
            output_count = len(split_size)
            if chunk_index < 0:
                chunk_index += output_count
            chunk_size = split_size[chunk_index]
            offset = sum(split_size[:chunk_index])
        else:
            dimension_size = input_shape[dim]
            output_count = math.ceil(dimension_size / split_size)
            if chunk_index < 0:
                chunk_index += output_count
            chunk_size = min(
                split_size,
                dimension_size - chunk_index * split_size,
            )
            offset = chunk_index * split_size
        num_rows = math.prod(input_shape[:dim]) if dim > 0 else 1
        chunk_size *= trailing
        offset *= trailing
        skip = row_stride - chunk_size

        input_lists = [src_list]
        log.info(
            "getitem[%d] -> %s (%s) (Inputs: %s)", chunk_index, target_list, node.name, input_lists
        )

        args = [
            Argument(src_list, input_shape),
            Argument("C_chunk_size", torch.Size([]), value=chunk_size),
            Argument("C_num_rows", torch.Size([]), value=num_rows),
            Argument("C_skip", torch.Size([]), value=skip),
            Argument("C_offset", torch.Size([]), value=offset),
        ]
        instruction = self._kernel_instruction(GETITEM_KERNEL, target_list, *args)
        self._emit(instruction, input_lists, target_list)

    # ── helpers ──────────────────────────────────────────────────────────

    def _resolve_args(self, node) -> list[str]:
        """Map a node's args to Scratch list names."""
        input_lists = []
        for arg in node.args:
            if arg is None:
                input_lists.append("_none")
            elif hasattr(arg, "name"):
                input_lists.append(self._resolve_name(arg.name))
            else:
                input_lists.append(f"C_{arg}")
        return input_lists

    def _prepare_linear_weight(self, node, input_lists):
        """Lay out dense Linear rows for grouped execution and safe sharding.

        Four-row groups are interleaved at export time so the hot kernel needs
        one running weight index. Oversized matrices are split only between
        complete output rows (and complete four-row groups), keeping shard
        selection outside every dot-product loop.
        """
        weight = self.graph.resolve_weight(node.args[1].name)
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            return input_lists, (), False
        if self.graph.fast and self.graph.fast_config.layers.enabled:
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
            self.static_lists[original_key] = torch.cat(tensors, dim=0)
            self.static_shard_alignments[table] = 4 * inner
            self.tied_storage_aliases[table] = tuple(names)
            if self.row_aligned_weights:
                # Storage must see the four-row interleave to recognize the
                # quantized grid and choose the head's precision and shard
                # sizes.
                self.interleaved_static_layouts[original_key] = tuple(
                    (start * inner, count, inner)
                    for start, count in zip(range(0, columns, rows_per_shard), row_counts)
                )
        elif tied and not grouped:
            # Plain row shards: the table itself, sharded at their boundaries.
            self.static_shard_alignments[table] = inner
            self.tied_storage_aliases[table] = tuple(names)
        elif tied:
            self.tied_storage_copies[table] = (
                "a Linear reads it in four-row groups, and another operation "
                "or a custom kernel reads it in rows"
            )
        return [input_lists[0], *names, *input_lists[2:]], tuple(row_counts), grouped

    def _prepare_paired_linear_weights(self, node, gate, value, input_lists):
        gate_weight = self.graph.resolve_weight(gate.args[1].name)
        value_weight = self.graph.resolve_weight(value.args[1].name)
        if (
            not isinstance(gate_weight, torch.Tensor)
            or not isinstance(value_weight, torch.Tensor)
            or gate_weight.ndim != 2
            or gate_weight.shape != value_weight.shape
        ):
            return [
                input_lists[0],
                input_lists[1],
                input_lists[3],
                input_lists[2],
                input_lists[4],
            ], ()
        hidden, inner = gate_weight.shape
        # Cut at whole rows within what one stored list holds, as Linear
        # weights are, so no list the generic sharder splits ends mid-row.
        limit = self._row_shard_limit(gate_weight)
        rows_per_shard = limit // inner
        if rows_per_shard >= 4:
            rows_per_shard -= rows_per_shard % 4
        if rows_per_shard < 1:
            return [
                input_lists[0],
                input_lists[1],
                input_lists[3],
                input_lists[2],
                input_lists[4],
            ], ()
        if gate_weight.numel() <= limit:
            return [
                input_lists[0],
                input_lists[1],
                input_lists[3],
                input_lists[2],
                input_lists[4],
            ], (hidden,)

        names = []
        row_counts = []
        for index, start in enumerate(range(0, hidden, rows_per_shard), 1):
            end = min(hidden, start + rows_per_shard)
            gate_key = f"swiglu_{node.name}_gate_weight_{index}"
            value_key = f"swiglu_{node.name}_value_weight_{index}"
            self.static_lists[gate_key] = gate_weight[start:end].detach().clone()
            self.static_lists[value_key] = value_weight[start:end].detach().clone()
            self.static_source_numels[gate_key] = gate_weight.numel()
            self.static_source_numels[value_key] = value_weight.numel()
            names.extend((f"W_{gate_key}", f"W_{value_key}"))
            row_counts.append(end - start)
        return [input_lists[0], *names, input_lists[2], input_lists[4]], tuple(row_counts)

    def _large_static_matmul(self, node, target_list, left_arg, rhs):
        """Use row-aligned output-major weights only when sharding dominates."""
        weight = rhs.T.contiguous()
        columns, inner = weight.shape
        plan = self._row_shards(weight)
        if plan is not None:
            interleaved, rows_per_shard = plan
        elif self.row_aligned_weights:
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

        matrix_inputs = [left_arg.name, *names, "_none", "_none"]
        empty = Argument("_none", torch.Size([]), value=None)
        instruction = self._linear_instruction(
            target_list,
            (left_arg, *self._weight_shards(names, row_counts, inner), empty, empty),
            interleaved=interleaved,
        )
        return instruction, matrix_inputs

    def _resolve_name(self, arg_name: str) -> str:
        """Resolve a single node name to its Scratch list name."""
        visited = set()
        while arg_name in self.graph.aliases:
            if arg_name in visited:
                raise UnsupportedModelError(
                    f"alias cycle while resolving exported node {arg_name!r}"
                )
            visited.add(arg_name)
            arg_name = self.graph.aliases[arg_name]
        if arg_name in self.scope.assignments:
            name = f"T{self.scope.assignments[arg_name]}"
            self.dynamic_lists.add(name)
            return name
        if arg_name in self.graph.input_names:
            return self.graph.input_names[arg_name]
        tensor = self.graph.resolve_weight(arg_name)
        if isinstance(tensor, torch.Tensor):
            identity = _tensor_identity(tensor)
            if identity in self._static_tensor_names:
                return self._static_tensor_names[identity]
        name = f"W_{arg_name}"
        self.static_lists[arg_name] = tensor
        if isinstance(tensor, torch.Tensor):
            self._static_tensor_names[identity] = name
        return name

    def _emit(self, instruction, input_lists, target_list, *, output_row=None):
        """Generate Scratch blocks for an instruction and merge into sprite.

        ``output_row`` is the items per row the instruction writes under a row
        loop, when that isn't its node's (one step of a multiway ``cat``).
        """
        if self.active_node in self.graph.row_loops:
            data = self._row_looped(instruction, input_lists, target_list, output_row)
        else:
            data = instruction.finalize()

        self.block_manager.new_context()
        data["blocks"] = self.block_manager.apply_to_blocks(data["blocks"])
        roots = root_blocks(data["blocks"])
        if len(roots) != 1:
            raise ValueError(f"expected one instruction root, got {roots}")
        if self.active_node is not None:
            self.emitted_roots.append((self.active_node, roots[0]))

        tensor_lists = [n for n in input_lists if not n.startswith("C_")]
        all_lists = tensor_lists + [target_list]

        data = TensorAdder().apply(data, all_lists)
        data["blocks"] = TensorReplacer(data, all_lists).apply(data["blocks"])

        if self.sprite is None:
            self.sprite = data
        else:
            self.sprite = combine(self.sprite, data, in_place=True)

    def _row_looped(self, instruction, input_lists, target_list, output_row=None) -> dict:
        """Run a one-row kernel once per row of its runtime-length inputs."""
        from cattorch.kernels.row_loop import captured_programs, row_loop

        node = next(node for node in self.graph.nodes if node.name == self.active_node)
        with captured_programs() as programs:
            instruction.finalize()
        if len(programs) != 1:
            raise _unsupported_operation(
                node,
                "its kernel can't run once per row of a variable-length input",
            )
        # Variable-length inputs, found by list name, or by argument for a
        # fusion, whose inputs (such as the SiLU of a SiLU-times product)
        # aren't the node's own.
        dynamic = {
            self._resolve_name(arg.name): math.prod(_get_shape(arg))
            for arg in node.all_input_nodes
            if arg.name in self.graph.dynamic_axes
        }
        tensor_lists = [name for name in input_lists if not name.startswith("C_")]
        tensor_args = [
            argument for argument in instruction.args if not str(argument.name).startswith("C_")
        ]
        rows = {}
        for position, name in enumerate(tensor_lists, 1):
            argument = tensor_args[position - 1] if position <= len(tensor_args) else None
            if name in dynamic:
                rows[f"T{position}"] = dynamic[name]
            elif argument is not None and getattr(argument, "dynamic_axis", None) is not None:
                rows[f"T{position}"] = math.prod(argument.shape)
        if not rows:
            raise _unsupported_operation(
                node,
                "its kernel can't run once per row of a variable-length input",
            )
        output = f"T{len(tensor_lists) + 1}"
        if output_row is None:
            output_row = math.prod(_get_shape(node))
        return row_loop(programs[0], rows, output, output_row).compile()

    @staticmethod
    def _is_full_slice(node) -> bool:
        """True if the slice covers the full dimension (i.e. is a no-op)."""
        dim = node.args[1] if len(node.args) > 1 else 0
        start = node.args[2] if len(node.args) > 2 else 0
        end = node.args[3] if len(node.args) > 3 else None
        step = node.args[4] if len(node.args) > 4 else 1
        input_shape = _get_shape(node.args[0])
        if dim < 0:
            dim = len(input_shape) + dim
        dim_size = input_shape[dim]
        start, end, step = slice(start, end, step).indices(dim_size)
        return start == 0 and end == dim_size and step == 1
