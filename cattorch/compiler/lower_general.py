"""The general lowering: one operation, run by the kernel registered for it.

``lower_instruction`` is the path of every node that is neither a fused group
nor data movement. Most of it is the registry's kernel on the call as traced;
around that sit the cases the compiler decides itself, tried in a fixed order:

1. expert families and routed experts, which take a bank of weights;
2. a matmul by a static matrix that is better read in whole rows, or by a
   stored batch of matrices under integer storage;
3. the library Linear kernel's weight layout;
4. compressed low-rank or pruned copy of a static matmul weight;
5. the causal attention kernels, the embedding's tied-weight layout, and
   otherwise the registered kernel.
"""

import logging
import math

import torch

from cattorch.capture.graph import _GraphInfo, _unsupported_operation
from cattorch.capture.op_sets import _get_dtype, _get_shape
from cattorch.compiler.lowering import _Lowering, call_arguments
from cattorch.interface import PROJECT_OUTPUT
from cattorch.kernels.api import Argument, _kernel_instruction
from cattorch.kernels.linear import (
    CAUSAL_SOFTMAX_KERNEL, CAUSAL_VALUE_MATMUL_KERNEL, LINEAR_KERNEL, LOW_RANK_MATMUL_KERNEL,
    linear_arguments, linear_instruction, matmul_kernel, pruned_matmul_blocks,
    pruned_matmul_kernel, weight_shards,
)
from cattorch.kernels.moe import EXPERT_FAMILY_MOE_KERNEL, ROUTED_EXPERTS_KERNEL
from cattorch.kernels.tensor import EMBEDDING_KERNEL, SHARDED_EMBEDDING_KERNEL
from cattorch.kernels.registry import MATMUL_OPS
from cattorch.models.compression import prepare_compressed_matmul_weights
from cattorch.sprite.hidden_prefill import _LAYER_TAIL
from cattorch.sprite.layer_sharing import _LAYER_CACHE_BASE

log = logging.getLogger(__name__)

_EXPERT_OPS = {"cattorch.expert_family_moe.default", "cattorch.routed_experts.default"}


def lower_instruction(c: _Lowering, node, target_list: str) -> None:
    """Lower ``node`` into ``target_list`` with its operation's kernel."""
    graph = c.graph
    aten_op = str(node.target)
    _validate(graph, node)
    if aten_op in _EXPERT_OPS:
        _lower_experts(c, node, target_list)
        return
    node_args, input_lists = _traced_call(c, node)
    log.info("%s -> %s (%s) (Inputs: %s)", aten_op, target_list, node.name, input_lists)
    args = call_arguments(c, node_args, input_lists)
    if _lower_static_matmul(c, node, target_list, args, input_lists):
        return

    kernel = graph.registry.kernel(aten_op)
    library_linear = getattr(kernel, "kernel", None) is LINEAR_KERNEL
    interleaved = False
    if library_linear:
        input_lists, weight_shard_rows, interleaved = c.weights.linear_weight(node, input_lists)
        args = linear_arguments(args, input_lists, weight_shard_rows)
    elif getattr(kernel, "kernel", None) is EMBEDDING_KERNEL:
        input_lists, emb_shard_rows, interleaved = c.weights.embedding_weight(node, input_lists)
        if emb_shard_rows:
            shard_args = weight_shards(input_lists[:-1], emb_shard_rows, args[0].shape[-1])
            instruction = _kernel_instruction(
                SHARDED_EMBEDDING_KERNEL,
                Argument(target_list, _get_shape(node), dtype=_get_dtype(node)),
                *shard_args,
                args[1],
                options={"interleaved_weight": interleaved},
            )
            instruction.transform_weights(c.statics.lists)
            c.emit(instruction, input_lists, target_list)
            return

    compressed_weight = _compressed_matmul_weight(graph, node)
    if compressed_weight is not None:
        factors = prepare_compressed_matmul_weights(compressed_weight, graph.compression.layers)
        if len(factors) == 2:
            _lower_low_rank_matmul(c, node, target_list, args[0], factors)
            return
        instruction = _pruned_matmul(c, node, target_list, args, input_lists, factors[0])
    else:
        instruction = _kernel_choice(c, node, target_list, kernel, args, interleaved)
    instruction.transform_weights(c.statics.lists)
    c.emit(instruction, input_lists, target_list)
    # Context kernels report the scratch lists they allocated, so the
    # sharding pass can size them like any other tensor list.
    for list_name, size in getattr(instruction, "temporary_sizes", {}).items():
        c.logical_sizes[list_name] = max(c.logical_sizes.get(list_name, 0), size)


def _validate(graph: _GraphInfo, node) -> None:
    """Refuse ``node`` when its operation's rule or kernel can't lower it."""
    if node.name in graph.causal_value_matmuls:
        return
    detail = graph.registry.validate(
        node,
        dynamic_axes=graph.dynamic_axes,
        resolve_weight=graph.resolve_weight,
    )
    if detail is not None:
        raise _unsupported_operation(node, detail)


def _lower_experts(c: _Lowering, node, target_list: str) -> None:
    """An expert family or routed experts: three values and the family's weight banks."""
    graph = c.graph
    value_nodes = list(node.args[:3])
    bank_nodes = list(node.args[3])
    tensor_nodes = [*value_nodes, *bank_nodes]
    input_lists = [c.resolve_name(value.name) for value in tensor_nodes]
    args = [c.argument(name, value) for name, value in zip(input_lists, tensor_nodes)]
    family = graph.registry.expert_family(int(node.args[4]))
    options = {"family": family}
    if str(node.target) == "cattorch.routed_experts.default":
        kernel = ROUTED_EXPERTS_KERNEL
    else:
        kernel = EXPERT_FAMILY_MOE_KERNEL
        options.update(top_k=int(node.args[5]), normalize_selected=bool(node.args[6]))
    instruction = _kernel_instruction(kernel, target_list, *args, options=options)
    # A bank stacks one tensor per expert: storage treats it as the rank of
    # the template's tensor, not of the stack.
    template_state = {
        **dict(family.template.named_parameters(remove_duplicate=False)),
        **dict(family.template.named_buffers(remove_duplicate=False)),
    }
    locations = tuple(dict.fromkeys(family._bank_names.values()))
    first_names = {
        location: next(
            name for name in family._state_order if family._bank_names[name] == location
        )
        for location in locations
    }
    for position, location in enumerate(locations):
        key = input_lists[3 + position].removeprefix("W_")
        c.statics.effective_ndims[key] = template_state[first_names[location]].ndim
    c.emit(instruction, input_lists, target_list)


def _traced_call(c: _Lowering, node) -> tuple[list, list[str]]:
    """``node``'s arguments as its kernel takes them, and the list of each.

    That is the positional arguments as traced, then the slots the library
    kernels define beyond them, then keyword arguments at their schema
    positions.
    """
    graph = c.graph
    aten_op = str(node.target)
    input_lists = c.resolve_args(node)
    # Automatic generation binds a step module's cache buffers to the
    # persistent K/V lists and drops its position input (the kernels read
    # `cattorch cache length`), so none of them becomes a static weight.
    for position, bound in _automatic_bindings(graph, node).items():
        input_lists[position] = bound
    node_args = list(node.args)
    # The library Linear kernel takes a bias and then a residual slot
    # for a fused add, both empty here. A user's kernel gets the call as
    # traced.
    if aten_op == "aten.linear.default" and aten_op not in graph.protected:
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
    return node_args, input_lists


def _automatic_bindings(graph: _GraphInfo, node) -> dict[int, str]:
    """Argument positions of an automatic-generation op bound to named lists."""
    generation = graph.generation
    target = str(node.target)
    if target == "cattorch.cached_attention.default":
        return {
            3: generation.score_caches[node.name],
            4: generation.value_caches[node.name],
            5: "_none",
        }
    if target == "cattorch.sequence_row.default":
        return {1: "_none"}
    if target == "cattorch.anchored_rope_pair.default":
        return {2: "_none"}
    return {}


def _lower_static_matmul(c: _Lowering, node, target_list: str, args, input_lists) -> bool:
    """Lower a matmul whose right side is stored and better kept output-major.

    A single matrix goes through the library Linear kernel's row shards when
    the weight layout says sharding dominates; a batch of matrices under
    integer storage is stored transposed. ``False`` leaves the node to its
    registered kernel.
    """
    graph = c.graph
    aten_op = str(node.target)
    if not (
        aten_op in MATMUL_OPS
        and aten_op not in graph.protected
        and len(node.args) > 1
        and hasattr(node.args[1], "name")
        and not graph.compression.layers.enabled
    ):
        return False
    rhs = graph.resolve_weight(node.args[1].name)
    if not isinstance(rhs, torch.Tensor):
        return False
    row_aligned = c.weights.row_aligned
    if rhs.ndim > 2 and math.prod(rhs.shape[:-2]) == 1 and row_aligned:
        # A batch of one matrix, as ``torch.einsum`` lowers a product
        # with a weight on the right: one matrix, stored like one.
        rhs = rhs.reshape(rhs.shape[-2:])
    left = args[0]
    if rhs.ndim == 2 and rhs.is_floating_point():
        plan = c.weights.matmul_weight(node, rhs)
        if plan is not None:
            names, row_counts, inner, interleaved = plan
            empty = Argument("_none", torch.Size([]), value=None)
            instruction = linear_instruction(
                target_list,
                (left, *weight_shards(names, row_counts, inner), empty, empty),
                interleaved=interleaved,
            )
            c.emit(instruction, [left.name, *names, "_none", "_none"], target_list)
            return True
    if (
        rhs.ndim > 2
        and rhs.is_floating_point()
        and row_aligned
        and len(left.shape) == rhs.ndim
        and tuple(left.shape[:-2]) == tuple(rhs.shape[:-2])
    ):
        # A stored batch of matrices on the right, such as per-head
        # einsum weights: keep each one transposed, output-major,
        # so integer storage groups it over its inputs like any
        # other quantized matrix.
        key = f"matmul_{node.name}_weight_t"
        weight = rhs.transpose(-1, -2).contiguous()
        c.statics.lists[key] = weight
        instruction = _kernel_instruction(
            matmul_kernel(aten_op),
            target_list,
            left,
            Argument(f"W_{key}", weight.shape, static=True),
            options={"transposed_right": True},
        )
        c.emit(instruction, [input_lists[0], f"W_{key}"], target_list)
        return True
    return False


def _compressed_matmul_weight(graph: _GraphInfo, node) -> torch.Tensor | None:
    """The static right-hand matrix compression replaces or prunes, if any."""
    aten_op = str(node.target)
    if not (
        aten_op in MATMUL_OPS
        and aten_op not in graph.protected
        and len(node.args) > 1
        and hasattr(node.args[1], "name")
        and graph.compression.layers.enabled
    ):
        return None
    candidate = graph.resolve_weight(node.args[1].name)
    if isinstance(candidate, torch.Tensor) and candidate.ndim == 2:
        return candidate
    return None


def _lower_low_rank_matmul(c: _Lowering, node, target_list: str, left: Argument, factors) -> None:
    """A matmul by the two low-rank ``factors`` of its static weight."""
    factor_lists = []
    factor_args = []
    for index, factor in enumerate(factors):
        key = f"compressed_{node.name}_factor_{index}"
        c.statics.lists[key] = factor
        factor_lists.append(f"W_{key}")
        factor_args.append(Argument(f"W_{key}", factor.shape, static=True))
    options = {}
    if left.dynamic_axis is not None:
        left_node = node.args[0]
        options["most_rows"] = (
            c.graph.runtime_capacity(left_node.name, _get_shape(left_node))
            // _get_shape(left_node)[-1]
        )
    instruction = _kernel_instruction(
        LOW_RANK_MATMUL_KERNEL,
        target_list,
        left,
        *factor_args,
        options=options,
    )
    c.emit(instruction, [left.name, *factor_lists], target_list)


def _pruned_matmul(c: _Lowering, node, target_list: str, args, input_lists, weight):
    """The instruction for a matmul by ``weight``, the pruned copy of its
    static right side, which replaces it in ``args`` and ``input_lists``."""
    # A copy: other operations may read the original.
    key = f"compressed_{node.name}_pruned"
    c.statics.lists[key] = weight
    input_lists[1] = f"W_{key}"
    args[1] = Argument(f"W_{key}", weight.shape, static=True)
    pruned = pruned_matmul_blocks(weight) is not None
    return _kernel_instruction(
        (pruned_matmul_kernel if pruned else matmul_kernel)(str(node.target)),
        target_list,
        *args,
    )


def _kernel_choice(c: _Lowering, node, target_list: str, kernel, args, interleaved: bool):
    """The instruction for ``node``: a causal attention kernel when graph
    preparation chose one, else ``kernel``, the one registered for the
    operation (``interleaved`` is the library Linear's weight layout)."""
    graph = c.graph
    aten_op = str(node.target)
    if node.name in graph.causal_softmaxes:
        return _kernel_instruction(CAUSAL_SOFTMAX_KERNEL, target_list, *args)
    if aten_op == "aten.embedding.default":
        instruction = _instantiate(graph, kernel, node, target_list, args)
        instruction.options = {
            **instruction.options,
            "interleaved_weight": c.weights.uses_grouped_tied_weight(node),
        }
        return instruction
    if node.name in graph.causal_value_matmuls:
        value_offset = graph.qkv_offsets.get(node.args[1].name, 0)
        return _kernel_instruction(
            CAUSAL_VALUE_MATMUL_KERNEL,
            target_list,
            *args,
            Argument("C_value_offset", torch.Size([]), value=value_offset),
        )
    if kernel is None:
        raise _unsupported_operation(node)
    if getattr(kernel, "kernel", None) is LINEAR_KERNEL:
        return linear_instruction(target_list, args, interleaved=interleaved)
    return _instantiate(graph, kernel, node, target_list, args)


def _instantiate(graph: _GraphInfo, kernel, node, target_list: str, args):
    """Create a registered kernel's instruction; context kernels also get output info."""
    rule = graph.registry.operation(str(node.target))
    lowering_target = (
        node.target if rule is None or rule.lowering_target is None else rule.lowering_target
    )
    output: str | Argument = target_list
    if getattr(kernel, "wants_output_info", False):
        output = Argument(target_list, _get_shape(node), dtype=_get_dtype(node))
    instruction = kernel(lowering_target, output, *args)
    options = _lowering_options(graph, node)
    if options:
        instruction.options = options
    return instruction


def _lowering_options(graph: _GraphInfo, node) -> dict[str, object]:
    """Compile-time facts for a context kernel (``KernelContext.options``)."""
    generation = graph.generation
    if str(node.target) != "cattorch.cached_attention.default":
        return {}
    if generation.banked_caches:
        k_name = generation.score_caches[node.name]
        v_name = generation.value_caches[node.name]
        options: dict[str, object] = {
            "cache_stride": generation.cache_widths[k_name],
            "cache_base_variable": _LAYER_CACHE_BASE,
        }
        if generation.cache_tokens_per_shard > 0:
            options["k_cache_shards"] = generation.cache_shard_names[k_name]
            options["v_cache_shards"] = generation.cache_shard_names[v_name]
            options["cache_tokens_per_shard"] = generation.cache_tokens_per_shard
        if generation.hidden_prefill_attention is not None:
            # Every shared layer reads the gate; only the final one sets it
            # to skip work for hidden prefill tokens.
            options["hidden_prefill_gate"] = _LAYER_TAIL
        return options
    if node.name == generation.hidden_prefill_attention:
        return {"hidden_prefill_gate": PROJECT_OUTPUT}
    return {}
