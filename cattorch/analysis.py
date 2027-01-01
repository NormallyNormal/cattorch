"""Read-only FX compatibility and Scratch cost analysis."""

from __future__ import annotations

import copy
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable

import torch
from torch import nn

from cattorch import interface
from cattorch.capture.autoregressive import GenerationStepModule, build_generation_step
from cattorch.capture.frontend import capture_model, keep_operations, tensor_output_leaves
from cattorch.capture.generation_vocabulary import method_leaves, probe_vocabulary
from cattorch.capture.graph import _GenerationSpec, _prepare_graph
from cattorch.config.export_options import (
    check_head_bits, validate_export_options, validate_model_and_inputs,
)
from cattorch.config.quantization import (
    HEAD_BITS, STORED_AS_VECTOR, QuantizationConfig, effective_group_size,
)
from cattorch.config.storage import StorageConfig
from cattorch.errors import UnsupportedModelError, UnsupportedOperationError
from cattorch.interface import input_name, output_name
from cattorch.kernels.api import active_kernel_targets, validate_kernels
from cattorch.kernels.expert_program import expert_program
from cattorch.kernels.registry import default_registry
from cattorch.models.adapters import ModuleAdapter
from cattorch.models.experts import (
    ExpertFamily, SparseMoE, StackedSwiGLUMoE, _BankedSparseMoE, _expert_family_context,
)
from cattorch.models.huggingface_recurrent import contains_recurrent_model
from cattorch.models.markers import interface_from_markers, resolved_generation_method
from cattorch.models.model_transforms import fold_eval_batch_norms
from cattorch.programs.program import (
    EntryPoint, ExportProgram, GenerationProgram, Input, Output, RecurrentGenerationProgram,
)
from cattorch.programs.recurrent_generation import (
    _check_step, adapted_recurrent_model, float32_states, step_program,
)
from cattorch.programs.runtime import (
    MethodModule, ModuleState, entry_examples, validate_entry_outputs,
)
from cattorch.results import TensorSpec, fallback_warning
from cattorch.scratch.sharding import SCRATCH_LIST_LIMIT
from cattorch.storage.computed_weights import _parameter_aliases, _plain_tensors
from cattorch.storage.quantization import (
    _GPTQCaptureMode, _check_override_keys, _is_weight_matrix, _resolve_override_keys,
    expert_bank_effective_ndims,
)
from cattorch.util.validation import require_method

# Empirical Base92 payload characters per stored value (matching pipeline.py).
_PAYLOAD_CHARS_PER_VALUE = {
    "float32": 64 / 13,
    "float16": 32 / 13,
    "int8": 16 / 13,
    "int6": 12 / 13,
    # Conservative fixed q4; Huffman coding can only shrink further.
    "int4": 8 / 13,
}
# Uncompressed JSON floats average ~8 bytes including delimiter.
_UNCOMPRESSED_BYTES_PER_VALUE = 8.0
_RUNTIME_JSON_OVERHEAD_BYTES = 650_000


@dataclass(frozen=True)
class EntryPointAnalysis:
    """Capture and lowering summary for one callable entrypoint.

    ``outputs`` names each output list as a project sees it, with ``NAME``
    standing for the export's name, which ``analyze`` doesn't know:
    ``NAME ENTRY OUTPUT``.
    """

    name: str
    method: str
    operations: tuple[tuple[str, int], ...]
    module_paths: tuple[str, ...]
    unsupported_operations: tuple[str, ...]
    outputs: tuple[TensorSpec, ...]
    # Operations that ran as PyTorch decompositions, with their call counts.
    fallback_operations: tuple[tuple[str, int], ...] = ()
    peak_activation_values: int = 0
    estimated_block_evals: int = 0


@dataclass(frozen=True)
class MoEAnalysis:
    """Stored and active parameter summary for one semantic sparse MoE."""

    module_path: str
    experts: int
    top_k: int
    stored_expert_parameters: int
    active_expert_parameters: int
    router_parameters: int
    executor: str = "generic"


@dataclass(frozen=True)
class QuantizationPlanEntry:
    """Planned storage precision and sharding for one unique stored tensor."""

    name: str
    precision: str
    values: int
    group_size: int | None = None
    reason: str | None = None
    shards: int = 1


@dataclass(frozen=True)
class ShardEstimate:
    """Predicted Scratch list sharding for a tensor, cache, or state above 200k items."""

    name: str
    values: int
    limit: int
    shards: int
    kind: str


@dataclass(frozen=True)
class GenerationAnalysis:
    """Generation-specific summary for ``GenerationProgram`` and ``RecurrentGenerationProgram``."""

    kind: str
    max_context: int | None
    vocabulary_size: int | None
    cache_values: int
    state_values: int
    top_k: int | None
    hidden_prefill: bool


@dataclass(frozen=True)
class AnalysisReport:
    """Read-only report produced without generating a sprite."""

    entrypoints: tuple[EntryPointAnalysis, ...]
    moe: tuple[MoEAnalysis, ...]
    unique_parameters: int
    unique_buffers: int
    estimated_payload_bytes: int
    estimated_json_bytes: int
    warnings: tuple[str, ...]
    quantization_plan: tuple[QuantizationPlanEntry, ...] = ()
    predicted_shards: tuple[ShardEstimate, ...] = ()
    peak_activation_values: int = 0
    estimated_block_evals: int = 0
    generation: GenerationAnalysis | None = None


def _tensor_identity(value: torch.Tensor) -> tuple:
    return (
        value.untyped_storage().data_ptr(), value.storage_offset(),
        tuple(value.shape), tuple(value.stride()), value.dtype,
    )


def _unique_tensors(values: Iterable[torch.Tensor]) -> list[torch.Tensor]:
    seen = set()
    unique = []
    for value in values:
        identity = _tensor_identity(value)
        if identity not in seen:
            seen.add(identity)
            unique.append(value)
    return unique


def _unique_values(values) -> int:
    """Count unique elements across tensors, deduplicating overlapping contiguous views."""
    contiguous: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    non_contiguous_seen: set[tuple] = set()
    non_contiguous_total = 0
    for value in values:
        if value.numel() == 0:
            continue
        pointer = value.untyped_storage().data_ptr()
        elem_size = value.element_size()
        if value.is_contiguous():
            start = int(value.storage_offset()) * elem_size
            end = start + value.numel() * elem_size
            contiguous[(pointer, elem_size)].append((start, end))
        else:
            identity = _tensor_identity(value)
            if identity not in non_contiguous_seen:
                non_contiguous_seen.add(identity)
                non_contiguous_total += value.numel()
    total = non_contiguous_total
    for (_pointer, elem_size), ranges in contiguous.items():
        merged: list[list[int]] = []
        for s, e in sorted(ranges):
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        total += sum(e - s for s, e in merged) // max(1, elem_size)
    return total


def _storage_density(storage: StorageConfig) -> float:
    return {
        "float32": 5.0,
        "float16": 2.5,
        "int8": 1.25,
        "int6": 0.9375,
        "int4": 0.625,
    }[storage.precision]


def _shard_limit(
    precision: str,
    group_size: int | None,
    storage: StorageConfig,
    scale_precision: str = "float32",
) -> int:
    if not storage.compression or precision not in {"int8", "int6", "int4"} or not group_size:
        return SCRATCH_LIST_LIMIT
    scale_bytes = 4 if scale_precision == "float32" else 2
    scale_groups = SCRATCH_LIST_LIMIT // scale_bytes
    limit = min(SCRATCH_LIST_LIMIT, scale_groups * group_size)
    limit -= limit % group_size
    if limit < group_size:
        raise ValueError("quantized static shard cannot fit one group")
    return limit


def _payload_chars(
    values: int,
    precision: str,
    group_size: int | None,
    storage: StorageConfig,
    scale_precision: str = "float32",
) -> float:
    if values <= 0:
        return 0.0
    if not storage.compression:
        return values * _UNCOMPRESSED_BYTES_PER_VALUE
    total = values * _PAYLOAD_CHARS_PER_VALUE.get(precision, _PAYLOAD_CHARS_PER_VALUE["float32"])
    if precision in {"int8", "int6", "int4"} and group_size:
        scale_chars = (
            _PAYLOAD_CHARS_PER_VALUE["float16"]
            if scale_precision == "float16"
            else _PAYLOAD_CHARS_PER_VALUE["float32"]
        )
        total += math.ceil(values / group_size) * scale_chars
    return total


def _float_precision_for(tensor: torch.Tensor, target: str) -> tuple[str, str | None]:
    if not tensor.is_floating_point():
        return "float32", "non-floating"
    if target == "float32":
        return "float32", None
    finite = tensor.detach()[torch.isfinite(tensor.detach())]
    if finite.numel() and float(finite.abs().max()) > 65504:
        return "float32", "exceeds float16 range"
    return "float16", None


def _detect_head_storages(
    owner: nn.Module,
    callable_module: nn.Module,
    observed_calls: Iterable[tuple[tuple, dict]],
    registry,
    logits_of: Callable[[Any], torch.Tensor] | None,
) -> set[int]:
    """Run read-only observation to find output-head weight storages."""
    if logits_of is None:
        return set()
    parameters_by_storage: dict[int, str] = {}
    for name, parameter in owner.named_parameters():
        parameters_by_storage.setdefault(parameter.untyped_storage().data_ptr(), name)
    capture = _GPTQCaptureMode(
        parameters_by_storage,
        registry,
        collect_hessian=False,
        static_storages=[
            tensor.untyped_storage().data_ptr()
            for tensor in (*owner.buffers(), *(value for _, value in _plain_tensors(owner)))
        ],
        follow_products=True,
    )
    head: set[int] = set()
    with torch.inference_mode(), _expert_family_context(registry.expert_families), capture:
        for args, kwargs in observed_calls:
            try:
                output = callable_module(*args, **(kwargs or {}))
                logits = logits_of(output)
                if isinstance(logits, torch.Tensor):
                    head |= capture.last_products(logits)
            except Exception:  # noqa: BLE001 - analysis reports compatibility separately
                break
    return head


def _plan_storage(
    model: nn.Module,
    storage: StorageConfig,
    quantization: QuantizationConfig | None,
    *,
    registry=None,
    call_module: nn.Module | None = None,
    observed_calls: Iterable[tuple[tuple, dict]] = (),
    _logits_of: Callable[[Any], torch.Tensor] | None = None,
) -> tuple[tuple[QuantizationPlanEntry, ...], tuple[ShardEstimate, ...], int]:
    """Plan per-tensor precision, shard counts, and estimated payload bytes without mutating weights."""
    # Unwrap MethodLeaves/MethodModule so override keys match caller parameter paths.
    names_owner = model
    while hasattr(names_owner, "model") and isinstance(names_owner.model, nn.Module) and type(names_owner).__name__ in {"MethodLeaves", "MethodModule"}:
        names_owner = names_owner.model
    effective_ndims = expert_bank_effective_ndims(model)
    all_names: dict[int, list[str]] = {}
    for name, parameter in names_owner.named_parameters(remove_duplicate=False):
        all_names.setdefault(parameter.untyped_storage().data_ptr(), []).append(name)

    resolved_config = quantization
    if resolved_config is not None:
        resolved_config, _user_keys = _resolve_override_keys(
            resolved_config, all_names, getattr(names_owner, "_cattorch_replaced_modules", {}),
        )
        _check_override_keys(resolved_config, all_names, _parameter_aliases(names_owner))

    head_storages: set[int] = set()
    if resolved_config is not None and registry is not None and _logits_of is not None:
        head_storages = _detect_head_storages(
            model,
            call_module if call_module is not None else model,
            observed_calls,
            registry,
            _logits_of,
        )

    scale_precision = resolved_config.scale_precision if resolved_config is not None else "float32"
    entries: list[QuantizationPlanEntry] = []
    shards_out: list[ShardEstimate] = []
    payload_total = 0.0
    seen_storage_identities: set[tuple] = set()

    for name, param in names_owner.named_parameters():
        identity = _tensor_identity(param)
        if identity in seen_storage_identities:
            continue
        seen_storage_identities.add(identity)
        pointer = param.untyped_storage().data_ptr()
        names = all_names.get(pointer, [name])
        tied = len(names) > 1
        values = param.numel()
        eff_ndim = effective_ndims.get(pointer, param.ndim)
        group_size: int | None = None
        reason: str | None = None

        if resolved_config is not None:
            settings = (
                resolved_config._head_settings(names)
                if pointer in head_storages
                else resolved_config._settings(names)
            )
            if not param.is_floating_point():
                precision, reason = "float32", "non-floating"
            elif settings.bits is None:
                precision, reason = _float_precision_for(param, "float16")
                reason = reason or settings.float16_reason()
            elif not _is_weight_matrix(param, eff_ndim):
                precision, reason = _float_precision_for(param, "float16")
                reason = reason or STORED_AS_VECTOR
            elif values < resolved_config.min_quantized_values:
                precision, reason = _float_precision_for(param, "float16")
                reason = reason or f"below min_quantized_values={resolved_config.min_quantized_values}"
            else:
                width = _param_group_width(names_owner, name, param)
                group_size = effective_group_size(width, settings.group_size)
                scale_bits = 32 if resolved_config.scale_precision == "float32" else 16
                bits_per_value = settings.bits + scale_bits / group_size
                if bits_per_value >= 16:
                    precision, reason = _float_precision_for(param, "float16")
                    reason = reason or (
                        f"int{settings.bits} storage would take {bits_per_value:g} bits per value "
                        f"(groups of {group_size}, each with a {scale_bits}-bit scale), "
                        "no fewer than float16's 16"
                    )
                    group_size = None
                else:
                    precision = f"int{settings.bits}"
                    if settings.key == HEAD_BITS:
                        reason = HEAD_BITS
                    elif settings.key is not None:
                        reason = settings.key
        else:
            precision, reason = _float_precision_for(param, storage.precision)

        if tied:
            reason = f"{reason}; tied" if reason else "tied"

        limit = _shard_limit(precision, group_size, storage, scale_precision)
        shard_count = math.ceil(values / limit) if values > 0 else 1
        payload_total += _payload_chars(values, precision, group_size, storage, scale_precision)
        entries.append(QuantizationPlanEntry(
            name=name,
            precision=precision,
            values=values,
            group_size=group_size,
            reason=reason,
            shards=shard_count,
        ))
        if shard_count > 1:
            shards_out.append(ShardEstimate(
                name=name, values=values, limit=limit, shards=shard_count, kind="weight",
            ))

    for name, buf in model.named_buffers():
        identity = _tensor_identity(buf)
        if identity in seen_storage_identities:
            continue
        seen_storage_identities.add(identity)
        values = buf.numel()
        precision, reason = _float_precision_for(buf, storage.precision)
        limit = _shard_limit(precision, None, storage, scale_precision)
        shard_count = math.ceil(values / limit) if values > 0 else 1
        payload_total += _payload_chars(values, precision, None, storage, scale_precision)
        entries.append(QuantizationPlanEntry(
            name=name,
            precision=precision,
            values=values,
            group_size=None,
            reason=reason,
            shards=shard_count,
        ))
        if shard_count > 1:
            shards_out.append(ShardEstimate(
                name=name, values=values, limit=limit, shards=shard_count, kind="buffer",
            ))

    return tuple(entries), tuple(shards_out), math.ceil(payload_total)


def _node_shape(node) -> tuple[int, ...] | None:
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        return tuple(int(dim) for dim in val.shape)
    tensor_meta = node.meta.get("tensor_meta")
    if tensor_meta is not None and hasattr(tensor_meta, "shape"):
        return tuple(int(dim) for dim in tensor_meta.shape)
    return None


def _node_numel(node, graph) -> int:
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        if node.name in graph.dynamic_axes:
            return graph.runtime_capacity(node.name, val.shape)
        return val.numel()
    if isinstance(val, (tuple, list)):
        return sum(item.numel() for item in val if isinstance(item, torch.Tensor))
    tensor_meta = node.meta.get("tensor_meta")
    if tensor_meta is not None and hasattr(tensor_meta, "shape"):
        return math.prod(int(dim) for dim in tensor_meta.shape)
    return 0


def _param_group_width(owner: nn.Module, param_name: str, param: torch.Tensor) -> int:
    """Match ``storage/quantization.py`` input-group width for Linear, Conv, ConvTranspose, and MoE."""
    if param.ndim < 2:
        return 1
    if param.ndim == 2:
        return max(1, int(param.shape[-1]))
    parent_path = param_name.rsplit(".", 1)[0] if "." in param_name else ""
    try:
        mod = owner.get_submodule(parent_path) if parent_path else owner
    except AttributeError:
        mod = None
    if isinstance(mod, StackedSwiGLUMoE):
        return max(1, int(param.shape[-1]))
    if isinstance(mod, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d, nn.Conv3d)):
        return max(1, math.prod(int(dim) for dim in param.shape[-min(2, param.ndim - 2):]))
    if isinstance(mod, (nn.Conv1d, nn.Conv2d)):
        return max(1, math.prod(int(dim) for dim in param.shape[1:]))
    return max(1, int(param.shape[-1]))


def _estimate_peak_activations(graph) -> int:
    """Estimate peak live activation values using ``ScopeManager``-style ref counting.

    Respects ``graph.fusion_records`` so fused producers/consumers still count
    their live output tensor and release consumed inputs at the fusion site.
    """
    aliases = dict(graph.aliases)
    fused_skip = set(graph.fused_nodes)
    fusion_by_write: dict[str, object] = {}
    for record in getattr(graph, "fusion_records", ()):
        write_name = record.writes.name
        fusion_by_write[write_name] = record
        fused_skip.discard(write_name)
    skip = set(graph.aliases) | fused_skip | set(graph.generated_weights)

    def resolve_root(name: str) -> str:
        visited: set[str] = set()
        while name in aliases and name not in visited:
            visited.add(name)
            name = aliases[name]
        return name

    ref_counts: dict[str, int] = defaultdict(int)
    deps: dict[str, list[str]] = {}
    for node in graph.nodes:
        if node.name in skip:
            continue
        record = fusion_by_write.get(node.name)
        if record is not None:
            input_nodes = [
                inp for inp in record.operands
                if inp.name not in skip or inp.name in aliases
            ]
        else:
            input_nodes = list(node.all_input_nodes)
        roots = [resolve_root(inp.name) for inp in input_nodes]
        deps[node.name] = roots
        for root in roots:
            ref_counts[root] += 1
            if node.op == "output":
                ref_counts[root] += 1

    live_sizes: dict[str, int] = {}
    current_live = 0
    peak_live = 0
    for node in graph.nodes:
        if node.name in skip:
            continue
        if node.op == "call_function" and ref_counts[node.name] > 0:
            numel = _node_numel(node, graph)
            if numel > 0:
                live_sizes[node.name] = numel
                current_live += numel
                if current_live > peak_live:
                    peak_live = current_live
        for root in deps.get(node.name, ()):
            if root in live_sizes:
                ref_counts[root] -= 1
                if ref_counts[root] == 0:
                    current_live -= live_sizes.pop(root)
    return peak_live


def _estimate_node_block_evals(node, graph) -> int:
    """Rough per-call Scratch block-evaluation estimate for one FX node."""
    if node.op != "call_function" or node.name in graph.aliases or node.name in graph.generated_weights:
        return 0
    target = str(node.target)
    out_numel = _node_numel(node, graph)
    out_shape = _node_shape(node)
    in_shapes = [
        _node_shape(arg) for arg in node.args if hasattr(arg, "meta")
    ]
    if (
        target == "aten.addmm.default"
        and len(in_shapes) >= 3
        and in_shapes[1] and in_shapes[2]
        and len(in_shapes[1]) >= 2 and len(in_shapes[2]) >= 2
    ):
        lhs, rhs = in_shapes[1], in_shapes[2]
        return max(out_numel, lhs[-2] * lhs[-1] * rhs[-1] * 6)
    if target == "aten.bilinear.default" and len(in_shapes) >= 3 and in_shapes[2]:
        weight = in_shapes[2]
        batch = math.prod(in_shapes[0][:-1]) if in_shapes[0] and len(in_shapes[0]) > 1 else 1
        return max(out_numel, batch * math.prod(weight) * 6)
    if target == "cattorch.cached_attention.default" and len(in_shapes) >= 4:
        q_shape, k_cache_shape = in_shapes[0], in_shapes[3]
        if q_shape and k_cache_shape and len(q_shape) >= 3 and len(k_cache_shape) >= 3:
            heads = q_shape[-3] if len(q_shape) >= 4 else 1
            kv_len = k_cache_shape[-2]
            head_dim = q_shape[-1]
            return max(out_numel, heads * kv_len * head_dim * 8)
    if target == "cattorch.anchored_rope_pair.default" and len(in_shapes) >= 1 and in_shapes[0]:
        freqs = in_shapes[0][-1]
        stride = int(node.args[3]) if len(node.args) > 3 and isinstance(node.args[3], int) else 16
        return max(out_numel, freqs * stride * 4)
    if "linear" in target and len(in_shapes) >= 2 and in_shapes[0] and in_shapes[1]:
        batch = math.prod(in_shapes[0][:-1]) if len(in_shapes[0]) > 1 else 1
        k_dim = in_shapes[0][-1]
        n_dim = in_shapes[1][0]
        return max(out_numel, batch * k_dim * n_dim * 6)
    if ("matmul" in target or "mm." in target or "bmm" in target) and len(in_shapes) >= 2:
        lhs, rhs = in_shapes[0], in_shapes[1]
        if lhs and rhs and len(lhs) >= 2 and len(rhs) >= 2:
            batch = math.prod(out_shape[:-2]) if out_shape and len(out_shape) > 2 else 1
            return max(out_numel, batch * lhs[-2] * lhs[-1] * rhs[-1] * 6)
    if "embedding" in target:
        return max(1, out_numel * 4)
    if "scaled_dot_product_attention" in target and len(in_shapes) >= 3:
        q_shape, k_shape = in_shapes[0], in_shapes[1]
        if q_shape and k_shape and len(q_shape) >= 3 and len(k_shape) >= 3:
            heads = q_shape[-3] if len(q_shape) >= 4 else 1
            q_len = q_shape[-2]
            kv_len = k_shape[-2]
            head_dim = q_shape[-1]
            return max(out_numel, heads * q_len * kv_len * head_dim * 8)
    if ("conv1d" in target or "conv2d" in target or "conv3d" in target) and len(in_shapes) >= 2:
        weight = in_shapes[1]
        if weight and len(weight) >= 3:
            fan_in = math.prod(weight[1:])
            return max(out_numel, out_numel * fan_in * 6)
    if any(name in target for name in ("layer_norm", "rms_norm", "group_norm", "batch_norm")):
        return max(1, out_numel * 12)
    if "softmax" in target:
        return max(1, out_numel * 10)
    if any(
        name in target
        for name in (
            "view", "reshape", "transpose", "permute", "slice",
            "select", "squeeze", "unsqueeze", "expand", "cat",
        )
    ):
        return max(1, out_numel * 2)
    return max(1, out_numel * 4)


def _estimate_graph_block_evals(graph) -> int:
    return sum(_estimate_node_block_evals(node, graph) for node in graph.nodes)


def _forward_program(model: nn.Module, example_inputs) -> ExportProgram:
    """``forward`` on tensor inputs, as a one-entry-point program."""
    inputs = (example_inputs,) if isinstance(example_inputs, torch.Tensor) else tuple(example_inputs)
    if not inputs or any(not isinstance(value, torch.Tensor) for value in inputs):
        raise TypeError(
            "example_inputs must be a tensor, a tuple of tensors, an ExportProgram, or None"
        )
    with torch.no_grad():
        leaves = tensor_output_leaves(copy.deepcopy(model).eval()(*inputs), warn=False)
    return ExportProgram((EntryPoint(
        "forward",
        arguments=tuple(Input(input_name(index), value) for index, value in enumerate(inputs)),
        returns=tuple(Output(output_name(index)) for index in range(len(leaves))),
    ),))


def _collect_moe_reports(owned: nn.Module) -> tuple[MoEAnalysis, ...]:
    moe_reports = []
    for path, module in owned.named_modules():
        if isinstance(module, StackedSwiGLUMoE):
            stored = sum(value.numel() for value in (
                module.gate_weight, module.up_weight, module.down_weight,
            ))
            one = stored // module.gate_weight.shape[0]
            moe_reports.append(MoEAnalysis(
                module_path=path,
                experts=module.gate_weight.shape[0],
                top_k=module.top_k,
                stored_expert_parameters=stored,
                active_expert_parameters=one * module.top_k,
                router_parameters=module.router_weight.numel(),
                executor="stacked_swiglu",
            ))
            continue
        if not isinstance(module, (SparseMoE, _BankedSparseMoE)):
            continue
        banks = module.expert_family.unique_banks()
        expert_values = sum(value.numel() for value in banks)
        one_expert = sum(value[0].numel() for value in banks)
        moe_reports.append(MoEAnalysis(
            module_path=path,
            experts=module.expert_family.expert_count,
            top_k=module.top_k,
            stored_expert_parameters=expert_values,
            active_expert_parameters=one_expert * module.top_k,
            router_parameters=sum(value.numel() for value in module.router.parameters()),
            executor="generic",
        ))
    return tuple(moe_reports)


def _expert_family_errors(owned: nn.Module) -> list[str]:
    errors = []
    probed = set()
    for path, module in owned.named_modules():
        # The expert program doesn't depend on how experts are routed.
        if isinstance(module, _BankedSparseMoE):
            family = module.expert_family
        elif isinstance(module, ExpertFamily):
            family = module
        else:
            continue
        if id(family) in probed:
            continue
        probed.add(id(family))
        try:
            expert_program(
                family, [f"bank {index}" for index in range(len(family.unique_banks()))],
            )
        except ValueError as error:
            errors.append(
                f"ExpertFamily at {path!r}: {error}" if path else f"the top-level ExpertFamily: {error}"
            )
    return errors


def _finalize_warnings(
    entries: list[EntryPointAnalysis],
    predicted_shards: tuple[ShardEstimate, ...],
    extra_warnings: list[str] | None = None,
) -> tuple[str, ...]:
    warnings = list(extra_warnings or ())
    # Expert template errors are repeated in every entrypoint; count them once.
    unsupported_count = len({
        operation for entry in entries for operation in entry.unsupported_operations
    })
    if unsupported_count:
        warnings.append(f"{unsupported_count} captured operation contracts are unsupported")
    fallbacks = Counter()
    for entry in entries:
        fallbacks.update(dict(entry.fallback_operations))
    if (message := fallback_warning(tuple(sorted(fallbacks.items())))) is not None:
        warnings.append(message)
    if predicted_shards:
        names = ", ".join(item.name for item in predicted_shards[:4])
        more = f" (+{len(predicted_shards) - 4} more)" if len(predicted_shards) > 4 else ""
        warnings.append(
            f"{len(predicted_shards)} list(s) predicted to exceed {SCRATCH_LIST_LIMIT:,} items "
            f"and require sharding: {names}{more}"
        )
    return tuple(warnings)


def analyze(
    model: nn.Module,
    example_inputs=None,
    *,
    adapters: tuple[ModuleAdapter, ...] = (),
    storage: StorageConfig | None = None,
    kernels=(),
    quantization: QuantizationConfig | None = None,
) -> AnalysisReport:
    """Capture every entry point and report compatibility and approximate size.

    ``example_inputs`` is what ``transpile`` would take: tensors for
    ``forward``, an ``ExportProgram``, a ``GenerationProgram``, a
    ``RecurrentGenerationProgram``, or ``None`` for the model's markers
    (its ``@entrypoint`` methods, or ``forward``'s ``@example_inputs``).
    ``kernels`` are the experimental ``Kernel`` lowerings the export would use.
    ``quantization`` enables read-only quantization planning (including
    output-head protection, vector/minimum fallbacks, tied weights, and
    predicted shard counts) without modifying the model.
    """

    validate_model_and_inputs(model, example_inputs)
    if example_inputs is None:
        model, example_inputs = interface_from_markers(model)
    validate_export_options(storage=storage, adapters=adapters, quantization=quantization)
    check_head_bits(example_inputs, quantization)
    kernels = validate_kernels(kernels)
    with keep_operations(active_kernel_targets(kernels)):
        if isinstance(example_inputs, GenerationProgram):
            return _analyze_generation(
                model, example_inputs, adapters, storage, kernels, quantization,
            )
        if isinstance(example_inputs, RecurrentGenerationProgram):
            return _analyze_recurrent_generation(
                model, example_inputs, adapters, storage, kernels, quantization,
            )
        program = (
            example_inputs if isinstance(example_inputs, ExportProgram)
            else _forward_program(model, example_inputs)
        )
        return _analyze(model, program, adapters, storage, kernels, quantization)


def _analyze_generation(
    model: nn.Module,
    program: GenerationProgram,
    adapters,
    storage: StorageConfig | None,
    kernels,
    quantization: QuantizationConfig | None,
) -> AnalysisReport:
    method = program.method or resolved_generation_method(model, program)
    require_method(model, method, ", which GenerationProgram(method=...) names")
    family = contains_recurrent_model(model)
    if family is not None:
        raise UnsupportedModelError(
            f"GenerationProgram caches attention keys and values, and this {family} "
            "model has no attention; export it with RecurrentGenerationProgram() instead"
        )
    registry = default_registry().for_export(adapters=adapters, kernels=kernels)
    work = copy.deepcopy(model)
    if any(
        value.is_floating_point() and value.dtype != torch.float32
        for value in (*work.parameters(), *work.buffers())
    ):
        work.float()
    module = method_leaves(work, method)
    prepared = registry.adapt_model(module, _copy=False)
    prepared = fold_eval_batch_norms(prepared)
    resolved_storage = storage or StorageConfig()
    max_context = program.max_context
    try:
        vocabulary = probe_vocabulary(prepared)
    except Exception:  # noqa: BLE001 - step analysis reports what the model can't do
        vocabulary = None
    if program.top_k is not None and vocabulary is not None and program.top_k > vocabulary:
        raise ValueError(f"top_k ({program.top_k}) exceeds output size ({vocabulary})")

    observed_calls = [((torch.zeros(1, max_context, dtype=torch.long),), {})]
    logits_of = lambda output: tensor_output_leaves(output, warn=False)[0]  # noqa: E731
    quant_plan, weight_shards, payload = _plan_storage(
        prepared,
        resolved_storage,
        quantization,
        registry=registry,
        observed_calls=observed_calls,
        _logits_of=logits_of,
    )
    moe_reports = _collect_moe_reports(prepared)
    generic_expert_errors = _expert_family_errors(prepared)
    parameters = _unique_values(prepared.parameters())
    buffers = _unique_values(prepared.buffers())

    try:
        step = GenerationStepModule(
            build_generation_step(prepared, max_context, prepared=True, registry=registry)
        )
    except (UnsupportedModelError, UnsupportedOperationError) as error:
        entry = EntryPointAnalysis(
            name="step",
            method="forward",
            operations=(),
            module_paths=(),
            unsupported_operations=tuple(dict.fromkeys([*generic_expert_errors, str(error)])),
            outputs=(),
        )
        return AnalysisReport(
            entrypoints=(entry,),
            moe=moe_reports,
            unique_parameters=parameters,
            unique_buffers=buffers,
            estimated_payload_bytes=payload,
            estimated_json_bytes=payload + _RUNTIME_JSON_OVERHEAD_BYTES,
            warnings=_finalize_warnings([entry], weight_shards),
            quantization_plan=quant_plan,
            predicted_shards=weight_shards,
            peak_activation_values=0,
            estimated_block_evals=0,
            generation=GenerationAnalysis(
                kind="kv_cache",
                max_context=max_context,
                vocabulary_size=vocabulary,
                cache_values=0,
                state_values=0,
                top_k=program.top_k,
                hidden_prefill=program.hidden_prefill,
            ),
        )

    cache_shards: list[ShardEstimate] = []
    cache_values = 0
    k_cache_sizes: list[int] = []
    v_cache_sizes: list[int] = []
    for name, buf in step.named_buffers():
        leaf = name.rsplit(".", 1)[-1]
        if not leaf.startswith(("k_cache_", "v_cache_")):
            continue
        numel = buf.numel()
        cache_values += numel
        if leaf.startswith("k_cache_"):
            k_cache_sizes.append(numel)
        else:
            v_cache_sizes.append(numel)
        if numel > SCRATCH_LIST_LIMIT:
            cache_shards.append(ShardEstimate(
                name=name,
                values=numel,
                limit=SCRATCH_LIST_LIMIT,
                shards=math.ceil(numel / SCRATCH_LIST_LIMIT),
                kind="cache",
            ))
    extra_warnings: list[str] = []
    if quantization is not None and quantization.method == "gptq":
        extra_warnings.append(
            "GPTQ calibration fallbacks to symmetric/float16 are not simulated by analyze()"
        )
    for label, sizes in (("K", k_cache_sizes), ("V", v_cache_sizes)):
        if len(sizes) >= 2 and max(sizes) <= SCRATCH_LIST_LIMIT and sum(sizes) > SCRATCH_LIST_LIMIT:
            extra_warnings.append(
                f"layer sharing would bank {label} caches to {sum(sizes):,} items "
                f"(exceeding {SCRATCH_LIST_LIMIT:,})"
            )

    example_token = torch.zeros(1, 1, dtype=torch.long)
    with _expert_family_context(registry.expert_families):
        captured = capture_model(step, (example_token,))
    step.restore_module_stacks(captured.graph)
    counts = Counter(
        str(node.target) for node in captured.graph.nodes if node.op == "call_function"
    )
    paths = {
        value[0]
        for node in captured.graph.nodes if node.op == "call_function"
        for value in node.meta.get("nn_module_stack", {}).values()
        if value and value[0]
    }
    unsupported = list(generic_expert_errors)
    outputs: tuple[TensorSpec, ...] = ()
    fallbacks: tuple[tuple[str, int], ...] = ()
    peak_activations = 0
    block_evals = 0
    gen_spec = _GenerationSpec(max_context, program.hidden_prefill, program.top_k)
    try:
        graph = _prepare_graph(
            step,
            (example_token,),
            generation=gen_spec,
            _registry=registry,
            _captured=captured,
        )
        fallbacks = graph.fallbacks()
        outputs = tuple(
            replace(spec, list_name=interface.LOGITS if index == 0 else spec.list_name)
            for index, spec in enumerate(graph.output_specs())
        )
        peak_activations = _estimate_peak_activations(graph)
        block_evals = _estimate_graph_block_evals(graph)
    except (UnsupportedModelError, UnsupportedOperationError) as error:
        unsupported.append(str(error))

    entry = EntryPointAnalysis(
        name="step",
        method="forward",
        operations=tuple(sorted(counts.items())),
        module_paths=tuple(sorted(paths)),
        unsupported_operations=tuple(dict.fromkeys(unsupported)),
        outputs=outputs,
        fallback_operations=fallbacks,
        peak_activation_values=peak_activations,
        estimated_block_evals=block_evals,
    )
    all_shards = (*weight_shards, *cache_shards)
    return AnalysisReport(
        entrypoints=(entry,),
        moe=moe_reports,
        unique_parameters=parameters,
        unique_buffers=buffers,
        estimated_payload_bytes=payload,
        estimated_json_bytes=payload + _RUNTIME_JSON_OVERHEAD_BYTES,
        warnings=_finalize_warnings([entry], all_shards, extra_warnings),
        quantization_plan=quant_plan,
        predicted_shards=all_shards,
        peak_activation_values=peak_activations,
        estimated_block_evals=block_evals,
        generation=GenerationAnalysis(
            kind="kv_cache",
            max_context=max_context,
            vocabulary_size=vocabulary,
            cache_values=cache_values,
            state_values=0,
            top_k=program.top_k,
            hidden_prefill=program.hidden_prefill,
        ),
    )


def _analyze_recurrent_generation(
    model: nn.Module,
    program: RecurrentGenerationProgram,
    adapters,
    storage: StorageConfig | None,
    kernels,
    quantization: QuantizationConfig | None,
) -> AnalysisReport:
    if program.states is None:
        adapted = adapted_recurrent_model(model)
        work = adapted.module
        program = replace(
            program, states=adapted.states, step=adapted.step, reference=adapted.reference,
        )
    else:
        work = copy.deepcopy(model)
    assert program.states is not None
    require_method(work, program.step, ", which RecurrentGenerationProgram(step=...) names")
    if program.reference is not None:
        require_method(
            work, program.reference, ", which RecurrentGenerationProgram(reference=...) names",
        )
    work.eval()
    if any(
        value.is_floating_point() and value.dtype != torch.float32
        for value in (*work.parameters(), *work.buffers())
    ):
        work.float()
    program = RecurrentGenerationProgram(
        float32_states(program.states),
        step=program.step,
        max_context=program.max_context,
        hidden_prefill=program.hidden_prefill,
        top_k=program.top_k,
        reference=program.reference,
    )
    vocabulary, logit_count = _check_step(work, program)
    if program.top_k is not None and program.top_k > logit_count:
        raise ValueError(f"top_k ({program.top_k}) exceeds output size ({logit_count})")
    export = step_program(program.states, program.step)
    state_values = sum(state.initial.numel() for state in program.states)
    state_shards = tuple(
        ShardEstimate(
            name=f"state.{state.name}",
            values=state.initial.numel(),
            limit=SCRATCH_LIST_LIMIT,
            shards=math.ceil(state.initial.numel() / SCRATCH_LIST_LIMIT),
            kind="state",
        )
        for state in program.states
        if state.initial.numel() > SCRATCH_LIST_LIMIT
    )
    return _analyze(
        work,
        export,
        adapters,
        storage,
        kernels,
        quantization,
        _logits_of=lambda output: tensor_output_leaves(output, warn=False)[0],
        _extra_shards=state_shards,
        _generation=GenerationAnalysis(
            kind="recurrent",
            max_context=program.max_context,
            vocabulary_size=vocabulary,
            cache_values=0,
            state_values=state_values,
            top_k=program.top_k,
            hidden_prefill=program.hidden_prefill,
        ),
    )


def _analyze(
    model,
    program,
    adapters,
    storage,
    kernels,
    quantization: QuantizationConfig | None = None,
    *,
    _logits_of: Callable[[Any], torch.Tensor] | None = None,
    _extra_shards: tuple[ShardEstimate, ...] = (),
    _generation: GenerationAnalysis | None = None,
) -> AnalysisReport:
    registry = default_registry().for_export(adapters=adapters, kernels=kernels)
    owned = registry.adapt_model(
        model, state_names=frozenset(state.name for state in program.states),
    )
    owned = fold_eval_batch_norms(
        owned, methods=tuple(entry.method for entry in program.entrypoints),
    )
    generic_expert_errors = _expert_family_errors(owned)
    entries = []
    observed_calls: list[tuple[tuple, dict]] = []
    # Each entry point from the model as given, as the export traces it.
    module_state = ModuleState(owned)
    for entrypoint in program.entrypoints:
        module_state.restore()
        args, dynamic_inputs = entry_examples(program, entrypoint)
        wrapper = MethodModule(owned, entrypoint.method)
        observed_calls.append((args, {}))
        with _expert_family_context(registry.expert_families):
            captured = capture_model(wrapper, args)
        counts = Counter(
            str(node.target) for node in captured.graph.nodes if node.op == "call_function"
        )
        paths = {
            value[0]
            for node in captured.graph.nodes if node.op == "call_function"
            for value in node.meta.get("nn_module_stack", {}).values()
            if value and value[0]
        }
        unsupported = list(generic_expert_errors)
        outputs = ()
        fallbacks: tuple[tuple[str, int], ...] = ()
        peak_activations = 0
        block_evals = 0
        try:
            graph = _prepare_graph(
                wrapper, args,
                _registry=registry, dynamic_inputs=dynamic_inputs, _captured=captured,
            )
            fallbacks = graph.fallbacks()
            specs = graph.output_specs()
            validate_entry_outputs(program, entrypoint, specs)
            outputs = tuple(
                replace(spec, list_name=interface.global_name(
                    "NAME", interface.entry_list(entrypoint.name, binding.name),
                ))
                for binding, spec in zip(entrypoint.returns, specs)
                if isinstance(binding, Output)
            )
            peak_activations = _estimate_peak_activations(graph)
            block_evals = _estimate_graph_block_evals(graph)
        except (UnsupportedModelError, UnsupportedOperationError) as error:
            unsupported.append(str(error))
        entries.append(EntryPointAnalysis(
            name=entrypoint.name,
            method=entrypoint.method,
            operations=tuple(sorted(counts.items())),
            module_paths=tuple(sorted(paths)),
            unsupported_operations=tuple(dict.fromkeys(unsupported)),
            outputs=outputs,
            fallback_operations=fallbacks,
            peak_activation_values=peak_activations,
            estimated_block_evals=block_evals,
        ))

    state_shards = list(_extra_shards)
    if _generation is None:
        for state in program.states:
            capacity = (
                state.capacity * math.prod(state.initial.shape[1:])
                if state.mode == "append" and state.capacity is not None
                else state.initial.numel()
            )
            if capacity > SCRATCH_LIST_LIMIT:
                state_shards.append(ShardEstimate(
                    name=f"state.{state.name}",
                    values=capacity,
                    limit=SCRATCH_LIST_LIMIT,
                    shards=math.ceil(capacity / SCRATCH_LIST_LIMIT),
                    kind="state",
                ))

    moe_reports = _collect_moe_reports(owned)
    resolved_storage = storage or StorageConfig()
    parameters = _unique_values(owned.parameters())
    buffers = _unique_values(owned.buffers())
    module_state.restore()
    call_module = (
        MethodModule(owned, program.entrypoints[0].method)
        if _logits_of is not None and program.entrypoints
        else None
    )
    quant_plan, weight_shards, payload = _plan_storage(
        owned,
        resolved_storage,
        quantization,
        registry=registry,
        call_module=call_module,
        observed_calls=observed_calls[:1] if call_module is not None else observed_calls,
        _logits_of=_logits_of,
    )
    all_shards = (*weight_shards, *state_shards)
    peak_total = max((entry.peak_activation_values for entry in entries), default=0)
    evals_total = sum(entry.estimated_block_evals for entry in entries)
    extra_warnings = (
        ["GPTQ calibration fallbacks to symmetric/float16 are not simulated by analyze()"]
        if quantization is not None and quantization.method == "gptq"
        else None
    )
    return AnalysisReport(
        entrypoints=tuple(entries),
        moe=moe_reports,
        unique_parameters=parameters,
        unique_buffers=buffers,
        estimated_payload_bytes=payload,
        estimated_json_bytes=payload + _RUNTIME_JSON_OVERHEAD_BYTES,
        warnings=_finalize_warnings(entries, all_shards, extra_warnings),
        quantization_plan=quant_plan,
        predicted_shards=all_shards,
        peak_activation_values=peak_total,
        estimated_block_evals=evals_total,
        generation=_generation,
    )


__all__ = [
    "AnalysisReport",
    "EntryPointAnalysis",
    "GenerationAnalysis",
    "MoEAnalysis",
    "QuantizationPlanEntry",
    "ShardEstimate",
    "analyze",
]
