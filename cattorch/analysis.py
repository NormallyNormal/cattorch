"""Read-only FX compatibility and Scratch cost analysis."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace

from cattorch import interface

from torch import nn

from cattorch.models.adapters import ModuleAdapter
from cattorch.config.export_options import validate_export_options, validate_model_and_inputs
from cattorch.errors import UnsupportedModelError, UnsupportedOperationError
from cattorch.config.fast import FastConfig
from cattorch.capture.frontend import capture_model, keep_operations
from cattorch.kernels.api import active_kernel_targets, validate_kernels
from cattorch.models.markers import interface_from_markers
from cattorch.capture.graph import _prepare_graph
from cattorch.models.experts import (
    ExpertFamily, SparseMoE, StackedSwiGLUMoE, _BankedSparseMoE, _expert_family_context,
)
from cattorch.kernels.registry import default_registry
from cattorch.programs.program import ExportProgram, Output
from cattorch.programs.runtime import (
    MethodModule, ModuleState, entry_examples, validate_entry_outputs,
)
from cattorch.results import TensorSpec, fallback_warning
from cattorch.config.storage import StorageConfig
from cattorch.kernels.expert_program import expert_program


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
class AnalysisReport:
    """Read-only report produced without generating a sprite."""

    entrypoints: tuple[EntryPointAnalysis, ...]
    moe: tuple[MoEAnalysis, ...]
    unique_parameters: int
    unique_buffers: int
    estimated_payload_bytes: int
    estimated_json_bytes: int
    warnings: tuple[str, ...]


def _unique_values(values) -> int:
    seen = set()
    count = 0
    for value in values:
        identity = (
            value.untyped_storage().data_ptr(), value.storage_offset(),
            tuple(value.shape), tuple(value.stride()), value.dtype,
        )
        if identity not in seen:
            seen.add(identity)
            count += value.numel()
    return count


def _storage_density(storage: StorageConfig) -> float:
    return {
        "float32": 5.0,
        "float16": 2.5,
        "int8": 1.25,
        "int6": 0.9375,
        "int4": 0.625,
    }[storage.precision]


def _forward_program(model: nn.Module, example_inputs) -> ExportProgram:
    """``forward`` on tensor inputs, as a one-entry-point program."""
    import torch

    from cattorch.capture.frontend import tensor_output_leaves
    from cattorch.interface import input_name, output_name
    from cattorch.programs.program import EntryPoint, Input

    inputs = (example_inputs,) if isinstance(example_inputs, torch.Tensor) else tuple(example_inputs)
    if not inputs or any(not isinstance(value, torch.Tensor) for value in inputs):
        raise TypeError(
            "example_inputs must be a tensor, a tuple of tensors, an ExportProgram, or None"
        )
    import copy

    with torch.no_grad():
        leaves = tensor_output_leaves(copy.deepcopy(model).eval()(*inputs), warn=False)
    return ExportProgram((EntryPoint(
        "forward",
        arguments=tuple(Input(input_name(index), value) for index, value in enumerate(inputs)),
        returns=tuple(Output(output_name(index)) for index in range(len(leaves))),
    ),))


def analyze(
    model: nn.Module,
    example_inputs=None,
    *,
    adapters: tuple[ModuleAdapter, ...] = (),
    storage: StorageConfig | None = None,
    optimization: str = "exact",
    kernels=(),
) -> AnalysisReport:
    """Capture every entry point and report compatibility and approximate size.

    ``example_inputs`` is what ``transpile`` would take: tensors for
    ``forward``, an ``ExportProgram``, or ``None`` for the model's markers
    (its ``@entrypoint`` methods, or ``forward``'s ``@example_inputs``).
    ``kernels`` are the experimental ``Kernel`` lowerings the export would use.
    """
    from cattorch.programs.program import GenerationProgram, RecurrentGenerationProgram

    validate_model_and_inputs(model, example_inputs)
    if example_inputs is None:
        model, example_inputs = interface_from_markers(model)
    if isinstance(example_inputs, (GenerationProgram, RecurrentGenerationProgram)):
        raise TypeError(
            f"analyze doesn't take a {type(example_inputs).__name__}; analyze the model's "
            "forward with example token IDs instead"
        )
    program = (
        example_inputs if isinstance(example_inputs, ExportProgram)
        else _forward_program(model, example_inputs)
    )
    validate_export_options(optimization=optimization, storage=storage, adapters=adapters)
    kernels = validate_kernels(kernels)
    with keep_operations(active_kernel_targets(
        kernels, fast=optimization == "fast", config=FastConfig(),
    )):
        return _analyze(model, program, adapters, storage, optimization, kernels)


def _analyze(model, program, adapters, storage, optimization, kernels) -> AnalysisReport:
    registry = default_registry().for_export(adapters=adapters, kernels=kernels)
    owned = registry.adapt_model(
        model, state_names=frozenset(state.name for state in program.states),
    )
    generic_expert_errors = []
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
            generic_expert_errors.append(
                f"ExpertFamily at {path!r}: {error}" if path else f"the top-level ExpertFamily: {error}"
            )
    entries = []
    # Each entry point from the model as given, as the export traces it.
    module_state = ModuleState(owned)
    for entrypoint in program.entrypoints:
        module_state.restore()
        args, dynamic_inputs = entry_examples(program, entrypoint)
        wrapper = MethodModule(owned, entrypoint.method)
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
        try:
            graph = _prepare_graph(
                wrapper, args, optimization=optimization,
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
        ))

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
    storage = storage or StorageConfig()
    parameters = _unique_values(owned.parameters())
    buffers = _unique_values(owned.buffers())
    payload = math.ceil((parameters + buffers) * _storage_density(storage))
    warnings = []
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
    return AnalysisReport(
        entrypoints=tuple(entries),
        moe=tuple(moe_reports),
        unique_parameters=parameters,
        unique_buffers=buffers,
        estimated_payload_bytes=payload,
        estimated_json_bytes=payload + 650_000,
        warnings=tuple(warnings),
    )


__all__ = ["AnalysisReport", "EntryPointAnalysis", "MoEAnalysis", "analyze"]
