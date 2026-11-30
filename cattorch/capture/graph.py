"""Captured PyTorch graph preparation and fusion analysis."""

from __future__ import annotations

import logging
import math
import operator
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Literal

import torch

from cattorch.errors import UnsupportedModelError, UnsupportedOperationError
from cattorch.config.fast import FastConfig
from cattorch.capture.frontend import (
    FALLBACK_META, CapturedGraph, capture_model,
)
from cattorch.results import _tensor_spec
from cattorch.kernels.registry import (
    MATMUL_OPS, OperatorRegistry, default_registry,
)
from cattorch.interface import input_name, output_name
from cattorch.capture.op_sets import (
    _ADVANCE_POSITION, _CACHED_ATTENTION, _NOOP_OPS, _SEQUENCE_ROW, _SPLIT_OPS, _TENSOR_GENERATORS,
    _get_shape, _is_value_preserving_cast,
)
from cattorch.capture.fusions import (
    _CausalScore, _Fusions, _LinearEpilogue, _QKVProjection, _check_fusions, _fusion_records,
    _match_causal_attention, _match_elementwise_chains, _match_embedding_adds,
    _match_linear_epilogues, _match_qkv, _match_swiglu,
)
from cattorch.capture.normalize import _dynamic_placeholders, _normalize_graph
from cattorch.capture.runtime_axes import (  # noqa: F401  (JointLengthError: a 1.0.0 name)
    _SHAPE_IN_PLACE, JointLengthError, _propagate_runtime_axes,
)


log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _GenerationSpec:
    """Internal lowering policy for a validated generation program.

    ``max_context`` fixes the positive token capacity. ``hidden_prefill`` uses
    a recognized hidden-only prompt path to avoid projecting logits at every
    prompt position. ``top_k`` optionally materializes the best 1--16 logits
    and zero-based token IDs after prefill and decode.
    """

    max_context: int
    hidden_prefill: bool = True
    top_k: int | None = None


# Folding a static subgraph never stores a result larger than this. A larger
# tensor would usually come from an expand that is cheaper to compute in Scratch.
_FOLD_ELEMENT_LIMIT = 1 << 20


def _generation_state_names(nodes, state: dict[str, torch.Tensor]) -> set[str]:
    """Names of the state tensors a step module changes while it runs.

    These are the caches and position scalar passed to the step module's
    custom ops. make_fx gives every use its own ``get_attr`` name, so the
    tensors are matched by identity.
    """
    runtime: set[int] = set()
    for node in nodes:
        if node.op != "call_function":
            continue
        target = str(node.target)
        if target == _CACHED_ATTENTION:
            roles = node.args[3:6]
        elif target == _SEQUENCE_ROW:
            roles = node.args[1:2]
        else:
            continue
        for argument in roles:
            value = state.get(getattr(argument, "name", None))
            if value is not None:
                runtime.add(id(value))
    return {name for name, value in state.items() if id(value) in runtime}


def _is_foldable(node) -> bool:
    """Whether ``node`` may be evaluated at export time on static inputs."""
    if node.target is operator.getitem:
        return True
    schema = getattr(node.target, "_schema", None)
    if schema is None or schema.is_mutable:
        return False
    tags = getattr(node.target, "tags", ())
    return torch.Tag.nondeterministic_seeded not in tags


# Operations that only rearrange a tensor's values.
_LAYOUT_OPS = frozenset({
    "aten.t.default", "aten.transpose.int", "aten.numpy_T.default",
    "aten.permute.default", "aten.reshape.default", "aten.view.default",
    "aten._unsafe_view.default", "aten.unsqueeze.default",
    "aten.squeeze.dim", "aten.squeeze.dims", "aten.squeeze.default",
})


def _reads_as_matrix(user, node) -> bool:
    """Whether ``user`` reads ``node`` only as a matrix product operand."""
    target = str(user.target)
    if node in user.kwargs.values():
        return False
    if target == "aten.linear.default":
        return len(user.args) > 1 and user.args[1] is node and node not in (
            user.args[:1] + user.args[2:]
        )
    return target in MATMUL_OPS and node not in user.args[2:]


def _matrix_operand_layouts(nodes, state: dict[str, torch.Tensor]) -> set[str]:
    """Rearrangements of a stored tensor read only as a matrix operand.

    ``torch.addmm(bias, x, weight)``, as in GPT-2's ``Conv1D``, becomes a
    linear layer reading ``weight.t()``; ``torch.einsum``, ``tensordot`` and
    ``F.bilinear`` permute and reshape their weight into a matrix product.
    Folding the whole chain, at any size, stores the matrix the product
    reads, the layout quantization groups it in, and spares Scratch a
    rearranged copy at run time. The stored tensor, and then each step,
    must have no other reader, so the folded matrix replaces the tensor and
    adds no stored values.
    """
    # Each use may have its own ``get_attr`` name; count readers per tensor.
    readers: dict[int, int] = {}
    for node in nodes:
        for argument in node.all_input_nodes:
            tensor = state.get(argument.name)
            if isinstance(tensor, torch.Tensor):
                pointer = tensor.untyped_storage().data_ptr()
                readers[pointer] = readers.get(pointer, 0) + 1
    names = set()
    for node in nodes:
        if (
            node.op != "call_function"
            or str(node.target) not in _LAYOUT_OPS
            or not node.args
            or not hasattr(node.args[0], "name")
        ):
            continue
        source = state.get(node.args[0].name)
        if (
            not isinstance(source, torch.Tensor)
            or readers.get(source.untyped_storage().data_ptr()) != 1
        ):
            continue
        chain = [node]
        while len(chain[-1].users) == 1:
            (user,) = chain[-1].users
            if str(user.target) not in _LAYOUT_OPS or user.args[0] is not chain[-1]:
                break
            chain.append(user)
        last = chain[-1]
        users = list(last.users)
        if users and all(_reads_as_matrix(user, last) for user in users):
            names.update(step.name for step in chain)
    return names


def fold_static_values(
    nodes,
    state: dict[str, torch.Tensor],
    *,
    seed: dict[str, torch.Tensor] | None = None,
    element_limit: int | None = _FOLD_ELEMENT_LIMIT,
    passthrough: frozenset[str] = frozenset(),
) -> dict[str, torch.Tensor]:
    """Evaluate every foldable node whose tensor inputs are all static.

    ``state`` maps get_attr names to tensors and ``seed`` holds values already
    generated for other nodes. Returns the newly folded tensors by node name,
    without ``seed``. Results above ``element_limit`` elements are skipped
    (``None`` folds them all), except a stored tensor rearranged only to be
    read as a matrix product operand (see ``_matrix_operand_layouts``). A
    node whose target is in ``passthrough``
    takes its first argument's value without being called, for aliasing
    operations such as ``detach_`` that are not otherwise foldable.
    """
    folded: dict[str, torch.Tensor] = {}
    known = dict(seed or {})
    missing = object()
    unlimited = (
        _matrix_operand_layouts(nodes, state) if element_limit is not None else set()
    )
    static_results: dict[str, object] = {}

    def static_value(arg):
        if hasattr(arg, "name"):
            if arg.name in known:
                return known[arg.name]
            if arg.name in static_results:
                return static_results[arg.name]
            found = state.get(arg.name)
            return found if found is not None else missing
        if isinstance(arg, (list, tuple)):
            values = [static_value(item) for item in arg]
            if any(item is missing for item in values):
                return missing
            return type(arg)(values)
        return arg

    with torch.no_grad():
        for node in nodes:
            if node.op != "call_function":
                continue
            if str(node.target) in passthrough:
                value = static_value(node.args[0])
                if isinstance(value, torch.Tensor):
                    folded[node.name] = known[node.name] = value
                continue
            if not _is_foldable(node):
                continue
            args = static_value(node.args)
            kwargs = static_value(node.kwargs)
            if args is missing or kwargs is missing:
                continue
            try:
                result = node.target(*args, **kwargs)
            except (RuntimeError, TypeError, ValueError, IndexError):
                continue
            if isinstance(result, torch.Tensor):
                if (
                    element_limit is not None
                    and result.numel() > element_limit
                    and node.name not in unlimited
                ):
                    continue
                folded[node.name] = known[node.name] = result.detach().contiguous()
                log.info("Constant-folded %s as static weight %s", node.target, node.name)
            elif isinstance(result, (tuple, list)) and all(
                isinstance(value, torch.Tensor) for value in result
            ):
                # Keep multi-output results (split, max.dim) only as
                # intermediates; their getitem users become the weights.
                static_results[node.name] = result
    return folded


# ── Graph preparation ────────────────────────────────────────────────────────

def _unsupported_operation(node, detail: str | None = None) -> UnsupportedOperationError:
    module_stack = node.meta.get("nn_module_stack", {})
    module_path = next(
        (entry[0] for entry in reversed(tuple(module_stack.values())) if entry[0]),
        None,
    )
    return UnsupportedOperationError(
        str(node.target),
        node_name=node.name,
        module_path=module_path,
        detail=detail,
    )


@dataclass
class _GenerationInfo:
    """Generation-only graph analysis kept out of the common graph contract."""

    score_caches: dict[str, str] = field(default_factory=dict)
    value_caches: dict[str, str] = field(default_factory=dict)
    cache_widths: dict[str, int] = field(default_factory=dict)
    first_cache: tuple[str, int] | None = None
    hidden_prefill_attention: str | None = None
    banked_caches: bool = False
    cache_layers: int = 1
    cache_layer_width: int = 0


@dataclass
class _GraphInfo:
    """Pre-processed captured PyTorch graph, ready for compilation."""
    nodes: list
    resolve_weight: Callable[[str], torch.Tensor | None]
    input_names: dict
    outputs: tuple[tuple[str, torch.Size, torch.dtype], ...]
    aliases: dict            # node_name → source_name for no-op ops
    split_meta: dict         # split_node_name → (input_shape, split_size, dim)
    generated_weights: dict  # node_name → tensor
    fast: bool
    fast_config: FastConfig
    generation: _GenerationInfo
    linear_fusions: dict[str, "_LinearEpilogue"]
    paired_swiglu_fusions: dict
    silu_mul_fusions: dict
    embedding_add_fusions: dict
    elementwise_fusions: dict
    qkv_linear_fusions: dict[str, "_QKVProjection"]
    qkv_offsets: dict[str, int]
    causal_score_fusions: dict[str, "_CausalScore"]
    causal_softmaxes: dict
    causal_value_matmuls: set[str]
    fused_nodes: set[str]
    registry: OperatorRegistry
    dynamic_axes: dict[str, int]
    dynamic_bounds: dict[str, tuple[str, int, int]]
    # Operations a fusion approximates in fast mode, such as exact GELU in a
    # linear epilogue.
    approximate_fusions: tuple[str, ...] = ()
    # Nodes whose one-row kernel runs once per row of a runtime extent.
    row_loops: frozenset[str] = frozenset()
    # Operations running a kernel passed to the export; the compiler's own
    # special lowerings leave them alone.
    protected: frozenset[str] = frozenset()
    # Fixed items along a node's runtime axis beyond the runtime length.
    dynamic_offsets: dict[str, int] = field(default_factory=dict)
    # Every fusion, as what it reads, writes and absorbs.
    fusion_records: tuple = ()

    def runtime_capacity(self, name: str, shape) -> int:
        """The most items ``name``'s list can hold."""
        axis = self.dynamic_axes[name]
        offset = self.dynamic_offsets.get(name, 0)
        width = math.prod(extent for index, extent in enumerate(shape) if index != axis)
        return width * ((shape[axis] - offset) * self.dynamic_bounds[name][2] + offset)

    @property
    def output_name(self) -> str:
        return self.outputs[0][0]

    def fallbacks(self) -> tuple[tuple[str, int], ...]:
        """Operations lowered through PyTorch's generic decomposition.

        Each entry is an operation and how many of its calls still run in
        Scratch. Calls folded into constants at export, and decompositions
        that only rename the operation (``expand_as`` to ``expand``), aren't
        counted.
        """
        sizes = Counter(
            node.meta[FALLBACK_META] for node in self.nodes
            if node.op == "call_function" and FALLBACK_META in node.meta
            and node.name not in self.generated_weights
        )
        return tuple(sorted(Counter(
            name for (name, _), size in sizes.items() if size > 1
        ).items()))

    @property
    def output_shape(self) -> torch.Size:
        return self.outputs[0][1]

    @property
    def output_dtype(self) -> torch.dtype:
        return self.outputs[0][2]

    def _public_bounds(self, name: str) -> tuple[str, int, int]:
        origin, minimum, maximum = self.dynamic_bounds[name]
        offset = self.dynamic_offsets.get(name, 0)
        return origin, max(minimum + offset, 0), maximum + offset

    def output_specs(self):
        return tuple(
            _tensor_spec(
                output_name(index), shape, dtype,
                (self.dynamic_axes[name], self._public_bounds(name))
                if name in self.dynamic_axes else None,
            )
            for index, (name, shape, dtype) in enumerate(self.outputs)
        )


def _tensor_outputs(captured, nodes) -> list:
    """``(node name, shape, dtype)`` of each model output, which must be tensors."""

    if not captured.user_output_names:
        raise UnsupportedModelError(
            "cattorch requires at least one tensor output"
        )
    by_name = {node.name: node for node in nodes}
    outputs = []
    for index, traced_name in enumerate(captured.user_output_names):
        output_node = by_name.get(traced_name) if traced_name is not None else None
        value = None if output_node is None else output_node.meta.get("val")
        if output_node is None or not hasattr(value, "shape") or not hasattr(value, "dtype"):
            raise UnsupportedModelError(
                f"model output leaf {index} is not a tensor"
            )
        outputs.append((traced_name, _get_shape(output_node), value.dtype))
    return outputs


def _static_values(nodes, state_inputs, generation) -> dict:
    """Values known at export: generated tensors, and everything folded from them."""

    # Materialise compile-time generated tensors as static weights.
    generated_weights = {}
    for node in nodes:
        if node.op != 'call_function':
            continue
        target = str(node.target)
        if target in _TENSOR_GENERATORS:
            generated_weights[node.name] = _TENSOR_GENERATORS[target](node.args)
            log.info("Generated %s as static weight %s", target, node.name)
        elif target in ("aten.ones_like.default", "aten.zeros_like.default"):
            # Only the shape of the reference matters, so this folds even
            # when the reference is computed at run time. ``val`` is on
            # every node, including a buffer's ``get_attr``.
            ref = node.args[0]
            shape = (generated_weights[ref.name].shape if ref.name in generated_weights
                     else tuple(ref.meta["val"].shape))
            fill = torch.ones if target == "aten.ones_like.default" else torch.zeros
            generated_weights[node.name] = fill(shape, dtype=node.meta["val"].dtype)

    # Evaluate every deterministic, non-mutating operation whose tensor inputs
    # are all static during export. Registered-buffer masks (`bias == 0`),
    # RoPE tables (`torch.outer(arange, inv_freq)`), and similar setup code
    # then never reach Scratch, whatever operations they happen to use.
    # Position and cache buffers change at run time: nothing derived from
    # them is a constant.
    runtime_state = (
        _generation_state_names(nodes, state_inputs) if generation is not None else set()
    )
    # A zero-element tensor's value is known from its shape alone, so
    # it and everything computed only from such tensors (an empty sum,
    # ``mm`` over an empty dimension) fold too.
    for node in nodes:
        value = node.meta.get("val")
        if (
            node.op in {"placeholder", "call_function", "get_attr"}
            and isinstance(value, torch.Tensor) and value.numel() == 0
            and node.name not in generated_weights
        ):
            generated_weights[node.name] = torch.zeros(value.shape, dtype=value.dtype)
    generated_weights.update(fold_static_values(
        nodes,
        {
            name: value for name, value in state_inputs.items()
            if name not in runtime_state
        },
        seed=generated_weights,
    ))
    return generated_weights


def _model_input_names(nodes, user_input_placeholders, resolve_weight) -> dict[str, str]:
    """The Scratch list of each model input; every other placeholder is a weight."""

    # Identify model inputs (placeholders not in state_dict)
    input_names = {}
    input_count = 0
    for node in nodes:
        if node.op != 'placeholder':
            continue
        if node.name in user_input_placeholders:
            name = input_name(input_count)
            input_names[node.name] = name
            input_count += 1
        elif resolve_weight(node.name) is None:
            raise UnsupportedModelError(
                f"unable to resolve exported parameter or buffer {node.name!r} "
                "from the PyTorch export signature"
            )
    return input_names


def _aliases_and_splits(nodes, generated_weights, dynamic_axes) -> tuple[dict, dict]:
    """Nodes that read another node's list unchanged, and how splits divide it."""

    # Build alias map for no-op shape ops and splits
    aliases = {}
    split_meta = {}
    by_name = {node.name: node for node in nodes}
    for node in nodes:
        if node.op != 'call_function':
            continue
        aten_op = str(node.target)

        if node.name in generated_weights:
            continue

        if aten_op == "aten.dropout.default":
            training = bool(node.args[2]) if len(node.args) > 2 else True
            if training:
                raise _unsupported_operation(
                    node,
                    "training-mode dropout is nondeterministic and can't be removed; "
                    "call model.eval() before exporting",
                )
            source = node.args[0].name
            while source in aliases:
                source = aliases[source]
            aliases[node.name] = source
            log.info("Alias: %s -> %s (evaluation dropout)", node.name, source)

        elif aten_op == "aten.to.dtype":
            source_dtype = node.args[0].meta.get("val").dtype
            target_dtype = node.args[1]
            if source_dtype.is_complex or target_dtype.is_complex:
                raise _unsupported_operation(
                    node, "complex tensors are not supported",
                )
            source = node.args[0].name
            while source in aliases:
                source = aliases[source]
            if not _is_value_preserving_cast(source_dtype, target_dtype) or (
                # A bool input list holds Scratch's true and false or 1 and 0,
                # as its user put them; as numbers they must read 1 and 0.
                source_dtype == torch.bool and target_dtype != torch.bool
                and getattr(by_name.get(source), "op", None) == "placeholder"
            ):
                # Truncation to an integer or conversion to bool runs as an
                # elementwise kernel.
                continue
            aliases[node.name] = source
            log.info("Alias: %s -> %s (dtype conversion)", node.name, source)

        elif aten_op in _NOOP_OPS and hasattr(node.args[0], 'name'):
            source = node.args[0].name
            while source in aliases:
                source = aliases[source]
            aliases[node.name] = source
            log.info("Alias: %s -> %s (no-op %s)", node.name, source, aten_op)

        elif aten_op == "aten.transpose.int" and hasattr(node.args[0], "name"):
            input_shape = _get_shape(node.args[0])
            # A 0-d tensor accepts dimension 0 or -1, like a 1-d one.
            dim0 = node.args[1] % max(len(input_shape), 1)
            dim1 = node.args[2] % max(len(input_shape), 1)
            low, high = sorted((dim0, dim1))
            singleton_move_is_flat = not input_shape or (
                (input_shape[dim0] == 1 or input_shape[dim1] == 1)
                and all(size == 1 for size in input_shape[low + 1:high])
            )
            runtime_axis = dynamic_axes.get(node.args[0].name)
            if runtime_axis is not None and low <= runtime_axis <= high and dim0 != dim1:
                # The representative extent is one only for capture. It may
                # not be erased by the ordinary singleton-transpose alias.
                singleton_move_is_flat = False
            if dim0 == dim1 or singleton_move_is_flat:
                source = node.args[0].name
                while source in aliases:
                    source = aliases[source]
                aliases[node.name] = source
                log.info(
                    "Alias: %s -> %s (singleton transpose %s)",
                    node.name, source, aten_op,
                )

        elif aten_op in _SPLIT_OPS:
            source = node.args[0].name
            while source in aliases:
                source = aliases[source]
            aliases[node.name] = source
            input_shape = _get_shape(node.args[0])
            if aten_op == "aten.chunk.default":
                num_chunks = node.args[1]
                dim = node.args[2] if len(node.args) > 2 else 0
                if dim < 0:
                    dim = len(input_shape) + dim
                split_size = math.ceil(input_shape[dim] / num_chunks)
            else:
                split_size = node.args[1]
                dim = node.args[2] if len(node.args) > 2 else 0
                if dim < 0:
                    dim = len(input_shape) + dim
            split_meta[node.name] = (input_shape, split_size, dim)
            log.info("Split: %s -> %s (split_size=%s, dim=%s)",
                     node.name, source, split_size, dim)
    return aliases, split_meta


def _reject_in_place_updates(nodes, entry_point=None, state_inputs=None) -> None:
    """Explain an in-place update the capture couldn't turn into dataflow.

    Updates of computed tensors and of inputs become ordinary operations
    during capture; a ``copy_`` left over writes to a parameter or buffer, or
    through a view the rewrite can't follow. In a program's ``entry_point``
    (its ``MethodModule``), states are arguments, so the tensor written isn't
    one.
    """
    names = {}
    if entry_point is not None:
        for kind, named in (
            ("parameter", entry_point.model.named_parameters()),
            ("buffer", entry_point.model.named_buffers()),
        ):
            for name, value in named:
                names.setdefault(id(value), f"the {kind} self.{name}")
                names.setdefault(value.data_ptr(), f"the {kind} self.{name}")
    for node in nodes:
        if node.op != "call_function" or str(node.target) != "aten.copy_.default":
            continue
        base = node.args[0]
        while isinstance(base, torch.fx.Node) and base.op == "call_function" and (
            _returns_alias_node(base)
        ):
            base = base.args[0]
        if isinstance(base, torch.fx.Node) and base.op == "get_attr" and entry_point is not None:
            value = (state_inputs or {}).get(base.name)
            written = None
            if isinstance(value, torch.Tensor):
                # By identity only: the update has already changed the
                # tensor's values, which may then equal another's by chance.
                written = names.get(id(value)) or names.get(value.data_ptr())
            detail = (
                f"the entry point updates {written or 'a tensor of the model'} in "
                "place, but it isn't one of its states, so the sprite would keep its "
                "first value. With @cattorch.entrypoint, only buffers become state: "
                "register the tensor with self.register_buffer(...) rather than as a "
                "parameter or a plain attribute. In an ExportProgram, declare it as a "
                "State, pass it in with StateInput and return it with StateUpdate"
            )
        elif isinstance(base, torch.fx.Node) and base.op == "get_attr":
            detail = (
                "the model updates one of its parameters or buffers in place, as "
                "self.count += 1 in forward does. A sprite's forward keeps nothing "
                "between calls; export the method with @cattorch.entrypoint, which "
                "makes each buffer it updates a state list, or with an ExportProgram "
                "and State (see https://github.com/NormallyNormal/cattorch/blob/main/"
                "docs/markers.md)"
            )
        else:
            detail = (
                "an in-place update through a view cattorch can't follow, such as a "
                "strided slice (x[:, ::2] = y) or a view read again after the update; "
                "write it out of place, for example with torch.cat or torch.where"
            )
        raise _unsupported_operation(node, detail)


def _returns_alias_node(node) -> bool:
    schema = getattr(node.target, "_schema", None)
    return schema is not None and any(value.alias_info is not None for value in schema.returns)


def _reject_unsupported_variants(
    nodes, generated_weights, registry, fast, fast_config, dynamic_axes, resolve_weight,
) -> None:

    # Reject valid ATen variants whose extra arguments the Scratch kernels do
    # not implement.  Silently discarding these options is much worse than an
    # explicit unsupported-operation error in exact mode.
    for node in nodes:
        if node.op != "call_function" or node.name in generated_weights:
            continue
        aten_op = str(node.target)

        # Matmul legality can depend on a later whole-graph fusion. It is
        # checked by the ordinary compiler path after those fusions are known.
        detail = (
            None if aten_op in {"aten.matmul.default", "aten.mm.default", "aten.bmm.default"}
            else registry.validate(
                node, fast=fast, config=fast_config, dynamic_axes=dynamic_axes,
                resolve_weight=resolve_weight,
            )
        )
        if detail is not None:
            raise _unsupported_operation(node, detail)


def _generation_caches(nodes, generation, example_inputs) -> _GenerationInfo:
    """Name one K and one V cache per cached attention block, in graph order."""

    generation_score_caches = {}
    generation_value_caches = {}
    generation_cache_widths = {}
    generation_first_cache = None
    generation_hidden_prefill_attention = None
    if generation is not None:
        if len(example_inputs) != 1 or tuple(example_inputs[0].shape) != (1, 1):
            raise ValueError("generation export example input must have shape [1, 1]")
        for node in nodes:
            if node.op != "call_function" or str(node.target) != _CACHED_ATTENTION:
                continue
            layer = len(generation_score_caches) + 1
            k_cache = f"cattorch K cache {layer}"
            v_cache = f"cattorch V cache {layer}"
            q_shape, k_shape, v_shape = (_get_shape(node.args[i]) for i in range(3))
            kv_heads = 1 if len(q_shape) == 3 else k_shape[-3]
            generation_score_caches[node.name] = k_cache
            generation_value_caches[node.name] = v_cache
            generation_cache_widths[k_cache] = kv_heads * k_shape[-1]
            generation_cache_widths[v_cache] = kv_heads * v_shape[-1]
            if generation_first_cache is None:
                generation_first_cache = (k_cache, generation_cache_widths[k_cache])
        if not generation_score_caches:
            raise UnsupportedModelError(
                "automatic generation found no causal attention block to cache"
            )
        if generation.hidden_prefill:
            generation_hidden_prefill_attention = next(reversed(generation_score_caches))
    return _GenerationInfo(
        score_caches=generation_score_caches,
        value_caches=generation_value_caches,
        cache_widths=generation_cache_widths,
        first_cache=generation_first_cache,
        hidden_prefill_attention=generation_hidden_prefill_attention,
    )


def _prepare_graph(
    model,
    example_inputs,
    *,
    optimization: Literal["exact", "fast"] = "exact",
    fast_config: FastConfig | None = None,
    generation: _GenerationSpec | None = None,
    _registry: OperatorRegistry | None = None,
    dynamic_inputs: dict[int, tuple[str, int, int]] | None = None,
    example_kwargs: dict | None = None,
    _captured: CapturedGraph | None = None,
) -> _GraphInfo:
    """Capture the model, decompose ops, and analyze the graph structure.

    The passes run in order: capture and normalize the graph, follow
    variable-length axes (which can rewrite nodes), collect outputs, fold
    static values, name inputs, record aliases, validate, match fusions,
    then name generation caches.
    """
    fast = optimization == "fast"
    fast_config = fast_config or FastConfig()
    registry = _registry or default_registry()
    from cattorch.models.experts import _expert_family_context
    with _expert_family_context(registry.expert_families):
        captured = _captured or capture_model(
            model, example_inputs, example_kwargs=example_kwargs,
        )
    protected = registry.replaced_targets(fast=fast, config=fast_config)
    _normalize_graph(captured.graph, protected, _dynamic_placeholders(captured, dynamic_inputs))
    if generation is not None:
        # The wrapper tracks the length, so the step module's position
        # increment has nothing to lower.
        for node in list(captured.graph.nodes):
            if (
                node.op == "call_function"
                and str(node.target) == _ADVANCE_POSITION
            ):
                captured.graph.erase_node(node)
    runtime_axes = _propagate_runtime_axes(
        captured, list(captured.graph.nodes), dynamic_inputs or {},
        model=model, example_inputs=example_inputs, example_kwargs=example_kwargs,
        registry=registry, fast=fast, fast_config=fast_config,
    )
    nodes = list(captured.graph.nodes)
    node_order = {node.name: index for index, node in enumerate(nodes)}
    state_inputs = captured.state_inputs
    outputs = _tensor_outputs(captured, nodes)
    generated_weights = _static_values(nodes, state_inputs, generation)

    def resolve_weight(arg_name):
        if arg_name in generated_weights:
            return generated_weights[arg_name]
        return state_inputs.get(arg_name)

    input_names = _model_input_names(nodes, captured.user_input_names, resolve_weight)
    from cattorch.programs.runtime import MethodModule

    _reject_in_place_updates(
        nodes, entry_point=model if isinstance(model, MethodModule) else None,
        state_inputs=state_inputs,
    )
    aliases, split_meta = _aliases_and_splits(nodes, generated_weights, runtime_axes.axes)
    _reject_unsupported_variants(
        nodes, generated_weights, registry, fast, fast_config, runtime_axes.axes, resolve_weight,
    )
    fusions = _Fusions(protected=protected)
    _match_linear_epilogues(fusions, nodes, node_order, generated_weights, fast, fast_config)
    _match_swiglu(fusions, nodes, node_order)
    _match_embedding_adds(fusions, nodes)
    _match_elementwise_chains(fusions, nodes, runtime_axes.row_loops)
    _match_causal_attention(fusions, nodes, aliases, resolve_weight)
    # Rewrites aliases so Q, K and V read the shared projection.
    _match_qkv(fusions, nodes, aliases)
    by_name = {node.name: node for node in nodes}
    fusion_records = _fusion_records(fusions, by_name)
    _check_fusions(fusion_records, fusions.fused_nodes, aliases)
    graph = _GraphInfo(
        nodes=nodes,
        resolve_weight=resolve_weight,
        input_names=input_names,
        outputs=tuple(outputs),
        aliases=aliases,
        split_meta=split_meta,
        generated_weights=generated_weights,
        fast=fast,
        fast_config=fast_config,
        generation=_generation_caches(nodes, generation, example_inputs),
        linear_fusions=fusions.linear,
        approximate_fusions=tuple(fusions.approximate),
        protected=protected,
        row_loops=frozenset(runtime_axes.row_loops),
        paired_swiglu_fusions=fusions.paired_swiglu,
        silu_mul_fusions=fusions.silu_mul,
        embedding_add_fusions=fusions.embedding_add,
        elementwise_fusions=fusions.elementwise,
        qkv_linear_fusions=fusions.qkv_linear,
        qkv_offsets=fusions.qkv_offsets,
        causal_score_fusions=fusions.causal_scores,
        causal_softmaxes=fusions.causal_softmaxes,
        causal_value_matmuls=fusions.causal_value_matmuls,
        fused_nodes=fusions.fused_nodes,
        fusion_records=fusion_records,
        registry=registry,
        dynamic_axes=runtime_axes.axes,
        dynamic_bounds=runtime_axes.bounds,
        dynamic_offsets=runtime_axes.offsets,
    )
    _validate_lowering_operations(graph)
    return graph


def _validate_lowering_operations(graph: _GraphInfo) -> None:
    """Check unfused operation contracts before either analysis or emission."""
    skipped = set(graph.aliases) | set(graph.generated_weights) | graph.fused_nodes
    for roots in (
        graph.causal_score_fusions, graph.qkv_linear_fusions,
        graph.embedding_add_fusions,
        graph.elementwise_fusions, graph.linear_fusions,
        graph.paired_swiglu_fusions, graph.silu_mul_fusions,
    ):
        skipped.update(roots)
    for node in graph.nodes:
        if node.op != "call_function" or node.name in skipped:
            continue
        target = str(node.target)
        if target in {"aten.cat.default", "aten.slice.Tensor"}:
            continue
        if node.target is operator.getitem and getattr(node.args[0], "name", None) in graph.split_meta:
            continue
        if graph.registry.operation(target) is None:
            packet = getattr(node.target, "overloadpacket", None)
            name = getattr(packet, "__name__", "")
            if name in _SHAPE_IN_PLACE:
                raise _unsupported_operation(node, (
                    f"x.{name}() changes the tensor's shape in place, which cattorch "
                    f"can't follow; write x = x.{name[:-1]}(...) instead"
                ))
            if name.endswith("_") and not name.startswith("_"):
                # Capture writes an in-place update as its out-of-place
                # form and a copy where the two take the same arguments.
                raise _unsupported_operation(node, (
                    f"x.{name}() changes a tensor in place, and cattorch has no "
                    "out-of-place operation taking the same arguments to run instead"
                ))
            raise _unsupported_operation(node)
        if node.name not in graph.causal_value_matmuls:
            detail = graph.registry.validate(
                node, fast=graph.fast, config=graph.fast_config,
                dynamic_axes=graph.dynamic_axes, resolve_weight=graph.resolve_weight,
            )
            if detail is not None:
                raise _unsupported_operation(node, detail)
