"""``transpile``: the public entry point, and the dispatch to each kind of export."""

import copy
import dataclasses
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Sequence

import torch

from cattorch import interface
from cattorch.capture.autoregressive import GenerationStepModule, build_generation_step
from cattorch.capture.generation_vocabulary import (
    EmbeddingLookup, MethodLeaves, check_calibration_tokens, lookup_vocabulary,
)
from cattorch.capture.dynamic import check_lengths, per_unit_result, run_per_unit, unit_output_axes
from cattorch.capture.lengths import at_length, normalize_dynamic
from cattorch.capture.frontend import flat_example_inputs, keep_operations, tensor_output_leaves
from cattorch.capture.graph import _GenerationSpec
from cattorch.capture.graph_transforms import fold_eval_batch_norms
from cattorch.compiler.input_checks import refuse_runtime_index_checks  # noqa: F401  (a 1.0.0 name)
from cattorch.compiler.pipeline import (
    _DynamicBound, _LayerSharingUnavailable, _compile_sprite, _finalize_sprite,
)
from cattorch.config.codegen import CodegenConfig
from cattorch.config.export_options import (
    _CheckedCalibration, _only_for_tensor_inputs, _program_calls, check_calibration,
    check_head_bits, validate_export_options, validate_model_and_inputs,
)
from cattorch.config.quantization import QuantizationConfig, QuantizationReport
from cattorch.errors import UnsupportedModelError, collect_warnings, warn, with_warnings
from cattorch.kernels.api import (
    Kernel, active_kernel_targets, validate_kernels, warn_unused_kernels,
)
from cattorch.kernels.registry import OperatorRegistry, default_registry
from cattorch.models.adapters import ModuleAdapter
from cattorch.models.fast import prepare_fast_model
from cattorch.config.fast import FastConfig
from cattorch.models.huggingface_recurrent import contains_recurrent_model
from cattorch.models.markers import generation_method, interface_from_markers
from cattorch.programs.export import transpile_program
from cattorch.programs.program import ExportProgram, GenerationProgram, RecurrentGenerationProgram
from cattorch.programs.recurrent_generation import transpile_recurrent_generation
from cattorch.results import GenerationResult, ProgramResult, TranspileResult, generation_result
from cattorch.sprite.layer_sharing import layer_sharing_warning
from cattorch.config.storage import StorageConfig
from cattorch.storage.quantization import quantize_model
from cattorch.util.paths import output_file
from cattorch.verify import verify


def transpile(
    model: torch.nn.Module,
    example_inputs: (
        torch.Tensor | tuple[torch.Tensor, ...] | ExportProgram | GenerationProgram
        | RecurrentGenerationProgram | None
    ),
    output_path: str | Path,
    *,
    name: str | None = None,
    optimization: Literal["exact", "fast"] = "exact",
    fast_config: FastConfig | None = None,
    storage: StorageConfig | None = None,
    quantization: QuantizationConfig | None = None,
    calibration: Iterable[Any] | None = None,
    sig_figs: int | None = None,
    codegen: CodegenConfig | None = None,
    adapters: Sequence[ModuleAdapter] = (),
    kernels: Sequence[Kernel] = (),
    example_kwargs: dict[str, Any] | None = None,
    dynamic: dict | None = None,
) -> TranspileResult | ProgramResult | GenerationResult:
    """Export a PyTorch module as a Scratch ``.sprite3`` file.

    Parameters
    ----------
    model:
        Module to trace. Export-time weight transforms operate on an
        evaluation-mode copy and do not mutate this object; a model with
        modules whose behavior depends on training mode (dropout, batch
        norm) left in training mode is exported in evaluation mode, with a
        warning.
    example_inputs:
        What the sprite is called with. One tensor or a tuple defines a
        fixed interface for ``forward``; an ``ExportProgram`` defines named
        methods and state; a ``GenerationProgram`` or
        ``RecurrentGenerationProgram`` defines a text generator. ``None``
        takes the interface from the model's markers: its ``@entrypoint``
        methods, or the ``@example_inputs`` of ``forward``.
    output_path:
        Destination path. ``.sprite3`` is appended when absent and missing
        parent directories are created.
    name:
        Scratch sprite display name. Defaults to the output filename stem.
    optimization:
        ``"exact"`` (default) or ``"fast"``. Exact describes kernel semantics;
        separately selected storage and weight transforms may still be lossy.
    fast_config:
        Approximation and weight-transform policy. Valid only in fast mode.
    storage:
        Serialized static-tensor compression policy.
    quantization:
        Symmetric or GPTQ integer matrix-weight policy.
    calibration:
        GPTQ calibration data, in the form the export is called with: an
        iterable of input tensors or tuples for tensor inputs, of
        ``ProgramCall`` values for an ``ExportProgram``, and of ``[1, length]``
        token tensors for a ``GenerationProgram`` or
        ``RecurrentGenerationProgram``. Read once. Required by GPTQ and
        invalid without it.
    sig_figs:
        Optional positive significant-figure limit for stored values. This
        is an independent lossy control.
    codegen:
        Expanded-JSON budget, loop-unrolling, compact-ID, and optional
        structural-compaction policy.
    adapters:
        Scoped ``ModuleAdapter`` values that replace module types in the
        export's own copy of the model.
    kernels:
        Experimental ``cattorch.experimental.Kernel`` lowerings for this
        export. A kernel for an operation cattorch already lowers replaces the
        built-in one; an approximate kernel applies only in fast mode.
    example_kwargs:
        Keyword arguments for the traced call of ``forward``, as a dict.
        Tensor values become inputs after the
        positional ones (``input_k`` in order); other values, such as
        ``use_cache=False``, are constants of the trace. Only for tensor
        ``example_inputs``, and tensor values can't be combined with GPTQ.
    dynamic:
        A variable-length input, as ``{input: {dimension: (minimum,
        maximum)}}``, or ``{input: (minimum, maximum)}`` for its first
        dimension; an input is its position or tensor keyword name. The
        sprite then accepts any length in the bounds. The export is checked
        against the model at several lengths and fails if the model uses the
        length in a way the sprite can't follow. Only for tensor
        ``example_inputs``: a program's entry points take
        ``Input(dynamic=...)``, and generation prompts vary by themselves.

    Returns
    -------
    TranspileResult, ProgramResult or GenerationResult
        For tensor inputs, an ``ExportProgram`` (or ``@entrypoint``
        markers), and a generation program respectively: the artifact's
        path, size and count metadata, warnings, interface, procedures, and
        any quantization report.

    Notes
    -----
    Operations without a fast implementation use the exact kernel. Unsupported
    operations raise an error instead of silently changing the model's
    behavior. Every warning is also emitted as a ``CattorchWarning``. See
    ``docs/api-reference.md`` and ``docs/supported-models.md``.
    """
    validate_model_and_inputs(model, example_inputs)
    validate_export_options(
        name=name,
        optimization=optimization,
        fast_config=fast_config,
        storage=storage,
        quantization=quantization,
        codegen=codegen,
        sig_figs=sig_figs,
        adapters=adapters,
        example_kwargs=example_kwargs,
        calibration=calibration,
    )
    adapters = tuple(adapters)
    kernels = validate_kernels(tuple(kernels))
    kept = active_kernel_targets(
        kernels,
        fast=optimization == "fast",
        config=fast_config or FastConfig(),
    )
    with (
        collect_warnings() as collected,
        keep_operations(kept),
        warn_unused_kernels(kernels, fast=optimization == "fast"),
    ):
        result = _transpile_any(
            model,
            example_inputs,
            output_path,
            sig_figs,
            name=name,
            optimization=optimization,
            fast_config=fast_config,
            storage=storage,
            quantization=quantization,
            calibration=calibration,
            codegen=codegen,
            adapters=adapters,
            example_kwargs=example_kwargs,
            kernels=kernels,
            dynamic=dynamic,
        )
    return with_warnings(result, collected)


def _transpile_dynamic(
    model,
    example_inputs,
    output_path,
    sig_figs,
    dynamic,
    *,
    example_kwargs,
    kernels,
    adapters=(),
    **options,
):
    """Trace one row of the dynamic input, export, and check other lengths."""
    if isinstance(example_inputs, torch.Tensor):
        example_inputs = (example_inputs,)
    example_inputs = tuple(example_inputs)
    kwarg_names = [
        key for key, value in (example_kwargs or {}).items() if isinstance(value, torch.Tensor)
    ]
    flat = flat_example_inputs(example_inputs, example_kwargs)
    spec = normalize_dynamic(dynamic, flat, kwarg_names)
    ((index, (_, minimum, maximum, axis)),) = spec.items()
    representative = list(flat)
    representative[index] = at_length(flat[index], axis, 1)
    positional = len(example_inputs)
    traced_kwargs = dict(example_kwargs or {})
    traced_kwargs.update(zip(kwarg_names, representative[positional:]))
    arguments = dict(
        generation=None,
        example_kwargs=traced_kwargs or None,
        _registry=_registry_with(kernels, adapters) if kernels or adapters else None,
        **options,
    )
    try:
        result = _transpile(
            model,
            tuple(representative[:positional]),
            output_path,
            sig_figs,
            _dynamic_inputs=spec,
            **arguments,
        )
    except UnsupportedModelError as error:
        # Operations that can't follow the length directly: run the whole
        # model once per item instead, if items are independent.
        try:
            axes = unit_output_axes(model, flat, kwarg_names, spec, example_kwargs)
        except Exception:  # noqa: BLE001 - the model may not run on one item at all
            # The graph is traced with one item along the dimension, whatever
            # the declared minimum.
            try:
                with torch.no_grad():
                    copy.deepcopy(model)(*representative[:positional], **traced_kwargs)
            except Exception as reason:  # noqa: BLE001 - reported to the user
                raise UnsupportedModelError(
                    "a variable-length export traces the model with one item along "
                    f"the dimension, and this model can't run on one "
                    f"({type(reason).__name__}: {reason})"
                ) from None
            raise error from None
        input_shapes = [tuple(value.shape) for value in representative]
        result = _transpile(
            model,
            tuple(representative[:positional]),
            output_path,
            sig_figs,
            **arguments,
            _edit_sprite=lambda sprite: run_per_unit(sprite, spec, input_shapes, len(axes)),
            _unit_inputs=spec,
        )
        result = per_unit_result(
            result,
            spec,
            axes,
            input_shapes,
            [tuple(item for item in spec_value.shape) for spec_value in result.outputs],
        )
    check_lengths(
        model, flat, kwarg_names, spec, result, verify, example_kwargs,
        optimization=options.get("optimization", "exact"), storage=options.get("storage"),
        quantization=options.get("quantization"), sig_figs=sig_figs, adapters=adapters,
        kernels=kernels, fast_config=options.get("fast_config"),
    )
    return result


def _registry_with(kernels, adapters=()) -> OperatorRegistry:
    return default_registry().for_export(adapters=adapters, kernels=kernels)


def _transpile_any(
    model,
    example_inputs,
    output_path,
    sig_figs,
    *,
    name,
    optimization,
    fast_config,
    storage,
    quantization,
    calibration,
    codegen,
    adapters,
    example_kwargs,
    kernels,
    dynamic=None,
):
    if example_inputs is None:
        # The model describes its own interface with markers.
        model, example_inputs = interface_from_markers(model)
    if isinstance(example_inputs, GenerationProgram) and example_inputs.method is None:
        example_inputs = dataclasses.replace(
            example_inputs, method=generation_method(model) or "forward",
        )
    _only_for_tensor_inputs(example_inputs, dynamic=dynamic, example_kwargs=example_kwargs)
    check_calibration(example_inputs, quantization, calibration)
    check_head_bits(example_inputs, quantization)
    if isinstance(example_inputs, ExportProgram):
        return transpile_program(
            model,
            example_inputs,
            output_path,
            sig_figs,
            name=name,
            optimization=optimization,
            fast_config=fast_config,
            storage=storage,
            quantization=quantization,
            calibration_calls=None if calibration is None else _program_calls(calibration),
            codegen=codegen,
            adapters=adapters,
            kernels=kernels,
            _calibration_name="calibration",
        )
    if isinstance(example_inputs, GenerationProgram):
        if not callable(getattr(model, example_inputs.method, None)):
            raise ValueError(
                f"model has no callable method {example_inputs.method!r}, which "
                "GenerationProgram(method=...) names"
            )
        family = contains_recurrent_model(model)
        if family is not None:
            raise UnsupportedModelError(
                f"GenerationProgram caches attention keys and values, and this {family} "
                "model has no attention; export it with RecurrentGenerationProgram() instead"
            )
        registry = _registry_with(kernels, adapters)
        return _transpile_automatic_generation(
            model,
            example_inputs,
            output_path,
            sig_figs,
            name=name,
            optimization=optimization,
            fast_config=fast_config,
            storage=storage,
            quantization=quantization,
            calibration_sequences=calibration,
            codegen=codegen,
            registry=registry,
        )
    if isinstance(example_inputs, RecurrentGenerationProgram):
        return transpile_recurrent_generation(
            model,
            example_inputs,
            output_path,
            sig_figs,
            name=name,
            optimization=optimization,
            fast_config=fast_config,
            storage=storage,
            quantization=quantization,
            calibration_sequences=calibration,
            codegen=codegen,
            adapters=adapters,
            kernels=kernels,
        )
    calibration_inputs = None if calibration is None else _CheckedCalibration(calibration)
    if dynamic is not None:
        return _transpile_dynamic(
            model,
            example_inputs,
            output_path,
            sig_figs,
            dynamic,
            name=name,
            optimization=optimization,
            fast_config=fast_config,
            storage=storage,
            quantization=quantization,
            calibration_inputs=calibration_inputs,
            codegen=codegen,
            example_kwargs=example_kwargs,
            kernels=kernels,
            adapters=adapters,
        )
    return _transpile(
        model,
        example_inputs,
        output_path,
        sig_figs,
        name=name,
        optimization=optimization,
        fast_config=fast_config,
        generation=None,
        storage=storage,
        quantization=quantization,
        calibration_inputs=calibration_inputs,
        codegen=codegen,
        example_kwargs=example_kwargs,
        _registry=_registry_with(kernels, adapters) if kernels or adapters else None,
    )


def _transpile_automatic_generation(
    model: torch.nn.Module,
    program: GenerationProgram,
    output_path: str | Path,
    sig_figs: int | None,
    *,
    name: str | None,
    optimization: Literal["exact", "fast"],
    fast_config: FastConfig | None,
    storage: StorageConfig | None,
    quantization: QuantizationConfig | None,
    calibration_sequences: Iterable[torch.Tensor | tuple[torch.Tensor, ...]] | None,
    codegen: CodegenConfig | None,
    registry: OperatorRegistry,
) -> GenerationResult:
    """Export a stateless ``forward(tokens)`` model as a cached decoder.

    The model is prepared exactly like an ordinary export (adapters, fast
    transforms, batch-norm folding, quantization), so quantization still sees
    the parameters. ``build_generation_step`` then derives the one-token step
    module whose attention reads and writes per-layer K/V caches, and the
    step is lowered through the generation machinery.
    """
    config = fast_config or FastConfig()
    storage = storage or StorageConfig()
    codegen = codegen or CodegenConfig()
    max_context = program.max_context
    owned = False
    if any(
        value.is_floating_point() and value.dtype != torch.float32
        for value in (*model.parameters(), *model.buffers())
    ):
        # Scratch computes in doubles either way. In float32 the cached step
        # can be checked against the model without bfloat16 rounding noise.
        model = copy.deepcopy(model).float()
        owned = True
    module = model if program.method == "forward" else MethodLeaves(model, program.method)
    # A copy made above is this export's own; adapt it in place.
    prepared = registry.adapt_model(module, _copy=not owned)
    if optimization == "fast":
        prepared = prepare_fast_model(prepared, config)
    prepared = fold_eval_batch_norms(prepared)
    report = None
    token = torch.zeros(1, 1, dtype=torch.long)
    lookup = EmbeddingLookup(token)
    try:
        with torch.no_grad(), lookup:
            prepared(token)
        vocabulary = lookup_vocabulary(prepared, lookup)
    except Exception:  # noqa: BLE001 - the step export reports what the model can't do
        vocabulary = None
    if quantization is not None:
        if calibration_sequences is not None:
            calibration_sequences = check_calibration_tokens(
                calibration_sequences, vocabulary, max_context,
            )
        report = quantize_model(
            prepared,
            quantization,
            calibration_sequences,
            orientation_inputs=[(torch.zeros(1, max_context, dtype=torch.long),)],
            _registry=registry,
            _calibration_name="calibration",
            # The logits are the output's first tensor, as the step's.
            _logits_of=lambda output: tensor_output_leaves(output, warn=False)[0],
        )
    step = GenerationStepModule(
        build_generation_step(
            prepared,
            max_context,
            prepared=True,
            registry=registry,
        )
    )
    spec = _GenerationSpec(
        max_context,
        program.hidden_prefill,
        program.top_k,
    )
    options = dict(
        name=name,
        optimization=optimization,
        fast_config=fast_config,
        generation=spec,
        storage=storage,
        quantization=quantization,
        _registry=registry,
        _prepared_model=True,
        _prepared_quantization_report=report,
    )
    example = torch.zeros(1, 1, dtype=torch.long)

    def attempt_copy():
        # Tracing runs the step, which updates its caches and position, so
        # every attempt gets its own copy. The tensors it stores are shared:
        # the quantization report finds the weights the sprite stores by them.
        return copy.deepcopy(step, {id(value): value for value in step.static_tensors()})

    try:
        # Without layer sharing there is no second attempt.
        result = _transpile(
            attempt_copy() if codegen.layer_sharing else step,
            (example,),
            output_path,
            sig_figs,
            codegen=codegen,
            **options,
        )
    except _LayerSharingUnavailable as unavailable:
        warn(layer_sharing_warning(str(unavailable)))
        result = _transpile(
            attempt_copy(),
            (example,),
            output_path,
            sig_figs,
            codegen=replace(codegen, layer_sharing=False),
            **options,
        )
    return generation_result(
        result,
        max_context=max_context,
        top_k=program.top_k,
        vocabulary_size=vocabulary or math.prod(result.outputs[0].shape),
    )


def _transpile(
    model: torch.nn.Module,
    example_inputs: torch.Tensor | tuple[torch.Tensor, ...],
    output_path: str | Path,
    sig_figs: int | None = None,
    *,
    name: str | None = None,
    optimization: Literal["exact", "fast"] = "exact",
    fast_config: FastConfig | None = None,
    generation: _GenerationSpec | None = None,
    storage: StorageConfig | None = None,
    quantization: QuantizationConfig | None = None,
    calibration_inputs: Iterable[torch.Tensor | tuple[torch.Tensor, ...]] | None = None,
    codegen: CodegenConfig | None = None,
    example_kwargs: dict[str, Any] | None = None,
    _registry: OperatorRegistry | None = None,
    _prepared_model: bool = False,
    _prepared_quantization_report: QuantizationReport | None = None,
    _dynamic_inputs: dict[int, _DynamicBound] | None = None,
    _edit_sprite: Callable[[dict], dict] | None = None,
    _unit_inputs: dict[int, _DynamicBound] | None = None,
) -> TranspileResult:
    """Export one graph as a standalone sprite: ``_compile_sprite``, then
    ``_finalize_sprite``.

    The private hooks, for the other export paths, are ``_compile_sprite``'s
    (``_registry`` is its ``registry``, ``_prepared_model`` its
    ``prepared_model``, and so on) and ``_unit_inputs``, which
    ``_finalize_sprite`` takes.
    """
    output_path = output_file(output_path, ".sprite3")
    sprite_name = interface.check_export(
        output_path.stem if name is None else name,
        (
            (interface.INIT, interface.RESET, interface.PREFILL, interface.DECODE,
             interface.PREPARE_FOR_SAVE)
            if generation is not None
            else (interface.INIT, interface.FORWARD, interface.PREPARE_FOR_SAVE)
        ),
    )
    codegen = codegen or CodegenConfig()
    compiled = _compile_sprite(
        model,
        example_inputs,
        sig_figs,
        optimization=optimization,
        fast_config=fast_config,
        generation=generation,
        storage=storage,
        quantization=quantization,
        calibration_inputs=calibration_inputs,
        codegen=codegen,
        example_kwargs=example_kwargs,
        registry=_registry,
        prepared_model=_prepared_model,
        quantization_report=_prepared_quantization_report,
        dynamic_inputs=_dynamic_inputs,
        edit_sprite=_edit_sprite,
    )
    return _finalize_sprite(
        compiled, output_path, sprite_name=sprite_name, codegen=codegen, unit_inputs=_unit_inputs,
    )
