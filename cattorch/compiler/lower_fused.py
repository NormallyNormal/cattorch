"""Lowerings of fused groups: several graph nodes run by one kernel.

Graph preparation finds the groups (``capture.fusion``) and records each
under the node that stands for it; the other nodes of a group are skipped by
the compiler's walk. A lowering here takes the output list of the group's
last node and, after emitting, releases the inputs of every node the single
instruction replaces, so temporary lists are reused exactly as if the chain
had been materialized.
"""

import math

import torch

from cattorch.capture.fusions import _PackedSwiGLU
from cattorch.capture.op_sets import _get_shape
from cattorch.compiler.lowering import _Lowering, call_arguments
from cattorch.kernels.api import Argument, _kernel_instruction
from cattorch.kernels.elementwise import (
    ARITHMETIC_EXPRESSION_KERNEL, PAIRED_LINEAR_SWIGLU_KERNEL, SWIGLU_KERNEL,
)
from cattorch.kernels.linear import (
    CAUSAL_SCORE_KERNEL, CAUSAL_VALUE_MATMUL_KERNEL, QKV_LINEAR_KERNEL, linear_arguments,
    linear_instruction,
)
from cattorch.kernels.tensor import EMBEDDING_ADD_KERNEL


def lower_fusion(c: _Lowering, node) -> bool:
    """Lower the fused group ``node`` stands for; ``False`` when it stands for none."""
    graph, name = c.graph, node.name
    if name in graph.causal_score_fusions:
        lower_causal_score(c, node)
    elif name in graph.causal_value_transposes:
        lower_causal_value_transpose(c, node)
    elif name in graph.qkv_linear_fusions:
        lower_qkv_linear(c, node)
    elif name in graph.embedding_add_fusions:
        lower_embedding_add(c, node)
    elif name in graph.elementwise_fusions:
        lower_fused_arithmetic(c, node)
    elif name in graph.linear_fusions:
        lower_fused_linear(c, node)
    elif name in graph.paired_swiglu_fusions:
        lower_paired_swiglu(c, node)
    elif name in graph.silu_mul_fusions:
        lower_silu_mul(c, node)
    else:
        return False
    return True


def lower_causal_score(c: _Lowering, node) -> None:
    """Scaled, causally masked attention scores from the query and key."""
    fusion = c.graph.causal_score_fusions[node.name]
    final_node, q, k = fusion.mask, fusion.query, fusion.key
    scale, transposed_k, scale_node = fusion.scale, fusion.transposed_key, fusion.scale_node
    target_list = c.scope.get_list_for_node(final_node)
    input_lists = [c.resolve_name(q.name), c.resolve_name(k.name)]
    args = [
        Argument(input_lists[0], _get_shape(q)),
        Argument(input_lists[1], _get_shape(k)),
        Argument("C_scale", torch.Size([]), value=scale),
        Argument(
            "C_query_offset",
            torch.Size([]),
            value=c.graph.qkv_offsets.get(q.name, 0),
        ),
        Argument(
            "C_key_offset",
            torch.Size([]),
            value=c.graph.qkv_offsets.get(k.name, 0),
        ),
    ]
    instruction = _kernel_instruction(CAUSAL_SCORE_KERNEL, target_list, *args)
    c.emit(instruction, input_lists, target_list)

    # Mirror the dependency releases of the materialized chain that this
    # single instruction replaces.
    c.scope.release_dependencies(transposed_k)
    c.scope.release_dependencies(node)
    if scale_node is not None:
        c.scope.release_dependencies(scale_node)
    c.scope.release_dependencies(final_node)


def lower_causal_value_transpose(c: _Lowering, node) -> None:
    """Causal attention ``probs @ values`` written directly in ``[token, head, dim]`` order."""
    transposed = c.graph.causal_value_transposes[node.name]
    target_list = c.scope.get_list_for_node(transposed)
    input_lists = c.resolve_args(node)
    args = call_arguments(c, node.args, input_lists)
    value_offset = c.graph.qkv_offsets.get(node.args[1].name, 0)
    instruction = _kernel_instruction(
        CAUSAL_VALUE_MATMUL_KERNEL,
        target_list,
        *args,
        Argument("C_value_offset", torch.Size([]), value=value_offset),
    )
    instruction.options = {"transposed": True}
    c.emit(instruction, input_lists, target_list)
    c.scope.release_dependencies(node)
    c.scope.release_dependencies(transposed)


def lower_qkv_linear(c: _Lowering, node) -> None:
    """One Linear projecting the query, key and value heads together."""
    projection = c.graph.qkv_linear_fusions[node.name]
    query_heads, kv_heads = projection.query_heads, projection.kv_heads
    target_list = c.scope.get_list_for_node(node)
    node_args = list(node.args)
    input_lists = c.resolve_args(node)
    if len(node_args) == 2:
        node_args.append(None)
        input_lists.append("_none")
    args = []
    for value, name in zip(node_args, input_lists):
        if value is None:
            args.append(Argument(name, torch.Size([]), value=None))
        else:
            args.append(c.argument(name, value))
    args.extend(
        (
            Argument("C_query_heads", torch.Size([]), value=query_heads),
            Argument("C_kv_heads", torch.Size([]), value=kv_heads),
        )
    )
    instruction = _kernel_instruction(QKV_LINEAR_KERNEL, target_list, *args)
    c.emit(instruction, input_lists, target_list)
    c.scope.release_dependencies(node)


def lower_embedding_add(c: _Lowering, node) -> None:
    """The sum of two embedding lookups, such as token plus position."""
    first, second = c.graph.embedding_add_fusions[node.name]
    target_list = c.scope.get_list_for_node(node)
    tensor_nodes = (first.args[0], first.args[1], second.args[0], second.args[1])
    input_lists = [c.resolve_name(value.name) for value in tensor_nodes]
    args = [c.argument(name, value) for name, value in zip(input_lists, tensor_nodes)]
    instruction = _kernel_instruction(EMBEDDING_ADD_KERNEL, target_list, *args)
    instruction.options = {
        "interleaved_sides": (
            c.weights.uses_grouped_tied_weight(first),
            c.weights.uses_grouped_tied_weight(second),
        )
    }
    c.emit(instruction, input_lists, target_list)
    c.scope.release_dependencies(first)
    c.scope.release_dependencies(second)
    c.scope.release_dependencies(node)


def lower_silu_mul(c: _Lowering, node) -> None:
    """SwiGLU's ``silu(gate) * value``."""
    silu, gate, value = c.graph.silu_mul_fusions[node.name]
    target_list = c.scope.get_list_for_node(node)
    input_lists = [c.resolve_name(gate.name), c.resolve_name(value.name)]
    args = [c.argument(input_lists[0], gate), c.argument(input_lists[1], value)]
    instruction = _kernel_instruction(SWIGLU_KERNEL, target_list, *args)
    c.emit(instruction, input_lists, target_list)
    c.scope.release_dependencies(silu)
    c.scope.release_dependencies(node)


def lower_paired_swiglu(c: _Lowering, node) -> None:
    """SwiGLU with its gate and value Linears (or a packed gate+up Linear)."""
    entry = c.graph.paired_swiglu_fusions[node.name]
    target_list = c.scope.get_list_for_node(node)
    if isinstance(entry, _PackedSwiGLU):
        linear = entry.linear
        source = linear.args[0]
        source_list = c.resolve_name(source.name)
        source_arg = c.argument(source_list, source)
        packed_weight = c.graph.resolve_weight(linear.args[1].name)
        assert isinstance(packed_weight, torch.Tensor)
        bias_node = linear.args[2] if len(linear.args) > 2 else None
        packed_bias = (
            c.graph.resolve_weight(bias_node.name)
            if bias_node is not None and hasattr(bias_node, "name")
            else None
        )
        if not isinstance(packed_bias, torch.Tensor):
            packed_bias = None
        input_lists, shard_rows = c.weights.packed_linear_swiglu_weights(
            node,
            packed_weight,
            packed_bias,
            source_list,
            gate_first=entry.gate_first,
        )
        hidden, inner = packed_weight.shape[0] // 2, packed_weight.shape[1]
        if len(shard_rows) > 1:
            shapes = [torch.Size([rows, inner]) for rows in shard_rows for _ in "gv"]
        else:
            shapes = [torch.Size([hidden, inner]), torch.Size([hidden, inner])]
        weights = [
            Argument(name, shape, dtype=packed_weight.dtype, static=True)
            for name, shape in zip(input_lists[1:-2], shapes)
        ]
        bias_shape = torch.Size([hidden]) if packed_bias is not None else torch.Size([])
        gate_bias_arg = Argument(
            input_lists[-2],
            bias_shape,
            dtype=packed_bias.dtype if packed_bias is not None else None,
            static=packed_bias is not None,
        )
        value_bias_arg = Argument(
            input_lists[-1],
            bias_shape,
            dtype=packed_bias.dtype if packed_bias is not None else None,
            static=packed_bias is not None,
        )
        instruction = _kernel_instruction(
            PAIRED_LINEAR_SWIGLU_KERNEL,
            target_list,
            source_arg,
            *weights,
            gate_bias_arg,
            value_bias_arg,
            options={"shard_rows": shard_rows},
        )
        c.emit(instruction, input_lists, target_list)
        c.scope.release_dependencies(linear)
        if entry.split is not None:
            c.scope.release_dependencies(entry.split)
        c.scope.release_dependencies(entry.gate_view)
        c.scope.release_dependencies(entry.value_view)
        c.scope.release_dependencies(entry.silu)
        c.scope.release_dependencies(node)
        return

    silu, gate, value = entry
    source = gate.args[0]
    gate_bias = gate.args[2] if len(gate.args) > 2 else None
    value_bias = value.args[2] if len(value.args) > 2 else None
    node_args: tuple = (source, gate.args[1], gate_bias, value.args[1], value_bias)
    input_lists = [
        c.resolve_name(argument.name) if hasattr(argument, "name") else "_none"
        for argument in node_args
    ]
    args = [
        c.argument(name, argument)
        if hasattr(argument, "name")
        else Argument(name, torch.Size([]), value=None)
        for argument, name in zip(node_args, input_lists)
    ]
    input_lists, shard_rows = c.weights.paired_linear_weights(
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
    instruction = _kernel_instruction(
        PAIRED_LINEAR_SWIGLU_KERNEL,
        target_list,
        args[0],
        *weights,
        args[2],
        args[4],
        options={"shard_rows": shard_rows},
    )
    c.emit(instruction, input_lists, target_list)
    c.scope.release_dependencies(gate)
    c.scope.release_dependencies(value)
    c.scope.release_dependencies(silu)
    c.scope.release_dependencies(node)


def lower_fused_arithmetic(c: _Lowering, node) -> None:
    """A chain of elementwise arithmetic as one expression per element."""
    chain = c.graph.elementwise_fusions[node.name]
    target_list = c.scope.get_list_for_node(node)

    external_nodes: list = []
    external_slots: dict[str, int] = {}
    steps: dict[str, int] = {}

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
        target_name = str(fused_node.target)
        arguments = (
            fused_node.args[:2]
            if target_name in {"aten.add.Tensor", "aten.sub.Tensor", "aten.mul.Tensor", "aten.div.Tensor"}
            else fused_node.args[:1]
        )
        chain_steps.append(
            (target_name, tuple(operand(value) for value in arguments))
        )
        steps[fused_node.name] = len(chain_steps) - 1

    input_lists = [c.resolve_name(value.name) for value in external_nodes]
    args = [c.argument(name, value) for name, value in zip(input_lists, external_nodes)]
    output_shape = tuple(_get_shape(node))
    instruction = _kernel_instruction(
        ARITHMETIC_EXPRESSION_KERNEL,
        target_list,
        *args,
        options={
            "steps": tuple(chain_steps),
            "output_shape": output_shape,
            "size": math.prod(output_shape),
        },
    )
    c.emit(instruction, input_lists, target_list)
    for fused_node in chain:
        c.scope.release_dependencies(fused_node)


def lower_fused_linear(c: _Lowering, node) -> None:
    """A Linear with the residual add and activation that follow it."""
    fusion = c.graph.linear_fusions[node.name]
    final_node, epilogue, chain = fusion.final, fusion.epilogue, fusion.chain
    target_list = c.scope.get_list_for_node(final_node)

    input_lists = c.resolve_args(node)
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
        input_lists.append(c.resolve_name(residual_arg.name))
    epilogue = tuple(
        (operation, None if operation == "tensor_add" else operand)
        for operation, operand in epilogue
    )

    args = call_arguments(c, node_args, input_lists)

    input_lists, weight_shard_rows, interleaved = c.weights.linear_weight(
        node,
        input_lists,
    )
    instruction = linear_instruction(
        target_list,
        linear_arguments(args, input_lists, weight_shard_rows),
        interleaved=interleaved,
        epilogue=epilogue,
    )
    c.emit(instruction, input_lists, target_list)
    c.scope.release_dependencies(node)
    for fused_node in chain:
        c.scope.release_dependencies(fused_node)
