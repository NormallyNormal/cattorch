"""The node compiler: walks a prepared graph and emits each node's kernel into the sprite."""

import logging
import math

import torch

from cattorch.capture.graph import _GraphInfo, _unsupported_operation
from cattorch.capture.op_sets import _get_dtype, _get_shape
from cattorch.compiler.lower_fused import lower_fusion
from cattorch.compiler.lower_general import lower_instruction
from cattorch.compiler.lower_tensor import is_full_slice, tensor_lowering
from cattorch.compiler.scope import ScopeManager
from cattorch.compiler.weight_layout import _StaticStore, _tensor_identity, _WeightLayout
from cattorch.config.storage import StorageConfig
from cattorch.errors import UnsupportedModelError
from cattorch.kernels.api import Argument
from cattorch.kernels.row_loop import captured_programs, row_loop
from cattorch.kernels.tensor import copy_instruction
from cattorch.scratch.block_combiner import BlockManager, combine
from cattorch.scratch.tensor_adder import TensorAdder, TensorReplacer
from cattorch.sprite.procedures import root_blocks

log = logging.getLogger(__name__)


class _Compiler:
    """Walk the graph, pick each node's lowering, and chain what the
    lowerings emit into a single Scratch sprite dict.

    A node is lowered as the fused group it stands for (``lower_fused``), as
    data movement (``lower_tensor``) or by its operation's kernel
    (``lower_general``). The lowerings are functions of this object, used
    through the names in ``lowering._Lowering``: the graph, the temporary-list
    scope, the stored lists and weight layout, and ``resolve_name``,
    ``resolve_args``, ``argument`` and ``emit``.
    """

    def __init__(self, graph: _GraphInfo, *, storage: StorageConfig):
        self.graph = graph
        self.scope = ScopeManager()
        self.block_manager = BlockManager()
        self.dynamic_lists: set[str] = set()
        self.sprite: dict | None = None
        self._static_tensor_names: dict[tuple, str] = {}
        self.logical_sizes: dict[str, int] = {}
        self.active_node: str | None = None
        self.emitted_roots: list[tuple[str, str]] = []
        # How many of ``emitted_roots`` compute graph nodes; output copies follow.
        self.node_roots = 0
        # Every list of stored values, and how the row-reading kernels'
        # weights are laid out in them.
        self.statics = _StaticStore()
        self.weights = _WeightLayout(graph, storage, self.statics)
        self._compiled_output_lists: tuple[str, ...] = ()

    def _mark_full_slice_aliases(self) -> None:
        """Promote no-op full slices to aliases before lifetime analysis."""
        for node in self.graph.nodes:
            if (
                node.op != "call_function"
                or node.name in self.graph.aliases
                or node.name in self.graph.generated_weights
                or node.name in self.graph.fused_nodes
                or str(node.target) != "aten.slice.Tensor"
                or not is_full_slice(node)
            ):
                continue
            src_name = node.args[0].name
            while src_name in self.graph.aliases:
                src_name = self.graph.aliases[src_name]
            self.graph.aliases[node.name] = src_name
            log.info("Alias: %s -> %s (full slice)", node.name, src_name)

    def compile(self) -> dict:
        self._mark_full_slice_aliases()
        records = {record.key.name: record for record in self.graph.fusion_records}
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
            self.active_node = node.name
            try:
                self._compile_node(node)
            finally:
                self.active_node = None
            record = records.get(node.name)
            for consumed in record.covered if record else (node,):
                self.scope.release_dependencies(consumed)
        self.node_roots = len(self.emitted_roots)
        self._materialize_output_if_needed()
        # The output is always materialized into the sprite.
        assert self.sprite is not None
        return self.sprite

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
                source_list = self.resolve_name(source)
                needs_copy = True
            else:
                raise UnsupportedModelError(
                    f"unable to materialize exported output node {graph_output!r}"
                )

            if needs_copy:
                self.scope.peak_lists += 1
                target_list = f"T{self.scope.peak_lists}"
                self.dynamic_lists.add(target_list)
                source_argument = Argument(
                    source_list,
                    output_shape,
                    dynamic_axis=self.graph.dynamic_axes.get(graph_output),
                )
                instruction = copy_instruction(
                    target_list, source_argument, chunk=math.prod(output_shape)
                )
                self.emit(instruction, [source_list], target_list)
            else:
                target_list = source_list
            result.append(target_list)
            seen.add(target_list)
        self._compiled_output_lists = tuple(result)

    # ── node dispatch ────────────────────────────────────────────────────

    def _compile_node(self, node) -> None:
        if lower_fusion(self, node):
            return

        target_list = self.scope.get_list_for_node(node)
        lower = tensor_lowering(self.graph, node) or lower_instruction
        lower(self, node, target_list)

    # ── what the lowerings use (``lowering._Lowering``) ──────────────────

    def resolve_args(self, node) -> list[str]:
        """Map a node's args to Scratch list names."""
        input_lists = []
        for arg in node.args:
            if arg is None:
                input_lists.append("_none")
            elif hasattr(arg, "name"):
                input_lists.append(self.resolve_name(arg.name))
            else:
                input_lists.append(f"C_{arg}")
        return input_lists

    def resolve_name(self, arg_name: str) -> str:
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
            if self.scope.ref_counts[arg_name] <= 0:
                raise RuntimeError(f"cattorch internal error: read after release of {arg_name}")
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
        self.statics.lists[arg_name] = tensor
        if isinstance(tensor, torch.Tensor):
            self._static_tensor_names[identity] = name
        return name

    def argument(self, name: str, node) -> Argument:
        """The kernel argument for graph value ``node`` held in list ``name``."""
        return Argument(
            name,
            _get_shape(node),
            dynamic_axis=self.graph.dynamic_axes.get(node.name),
            dtype=_get_dtype(node),
            # Parameters, buffers and folded constants live in W_ lists.
            static=name.startswith("W_"),
        )

    def emit(self, instruction, input_lists, target_list, *, output_row=None) -> None:
        """Generate Scratch blocks for an instruction and merge into sprite.

        ``output_row`` is the items per row the instruction writes under a row
        loop, when that isn't its node's (one step of a multiway ``cat``).
        """
        if self.active_node in self.graph.row_loops:
            data = self._row_looped(instruction, input_lists, output_row)
        else:
            data = instruction.finalize()

        self.block_manager.new_context()
        data["blocks"] = self.block_manager.apply_to_blocks(data["blocks"])
        roots = root_blocks(data["blocks"])
        if len(roots) != 1:
            raise ValueError(f"expected one instruction root, got {roots}")
        # Output copies have no graph node, but layer sharing still needs
        # their roots to splice the wrapper before the copies.
        self.emitted_roots.append((self.active_node or "", roots[0]))

        tensor_lists = [n for n in input_lists if not n.startswith("C_")]
        all_lists = tensor_lists + [target_list]

        data = TensorAdder().apply(data, all_lists)
        data["blocks"] = TensorReplacer(data, all_lists).apply(data["blocks"])

        if self.sprite is None:
            self.sprite = data
        else:
            self.sprite = combine(self.sprite, data, in_place=True)

    def _row_looped(self, instruction, input_lists, output_row=None) -> dict:
        """Run a one-row kernel once per row of its runtime-length inputs."""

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
            self.resolve_name(arg.name): math.prod(_get_shape(arg))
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
