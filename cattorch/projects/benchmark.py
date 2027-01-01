"""Build and analyze paired performance projects for the real Scratch editor.

Timing deliberately happens inside Scratch.  This module only constructs the
project and reads the timing lists after the user saves the completed project.
"""

from __future__ import annotations

from pathlib import Path

import torch

from cattorch import interface
from cattorch.config.codegen import CodegenConfig
from cattorch.errors import warn
from cattorch.config.export_options import validate_export_options, validate_model_and_inputs
from cattorch.config.compression import CompressionConfig
from cattorch.config.storage import StorageConfig
from cattorch.config.quantization import QuantizationConfig
from cattorch.programs.program import GenerationProgram, RecurrentGenerationProgram
from cattorch.projects.document import (
    cat_costume, monitor, project_document, stage_target, write_project,
)
from cattorch.transpiler import transpile
from cattorch.util.paths import output_file
from cattorch.scratch.dsl import (
    Program, append, broadcast_and_wait, change_var, clear, copy_list, days_since_2000,
    join, mul, repeat, set_var, sub, var,
)
from cattorch.scratch.remap import remap_ids
from cattorch.scratch.semantics import SECONDS_PER_DAY as _SECONDS_PER_DAY
from cattorch.scratch.finalize import capture_sprite_in_memory
from cattorch.scratch.globals import install
from cattorch.scratch.sharding import SCRATCH_LIST_LIMIT
from cattorch.interface import input_name
from cattorch.interface import TOKEN_IDS
from cattorch.util.validation import is_int
from cattorch.capture.generation_vocabulary import MethodLeaves, method_leaves
from cattorch.projects.benchmark_analysis import (  # noqa: F401  (1.0.0 names of this module)
    LEGACY_TIMINGS, BenchmarkAnalysis, BenchmarkCase, StorageBenchmarkCase,
    StorageBenchmarkVariant, analyze_benchmark,
)
from cattorch.projects.benchmark_analysis import (
    BASELINE_TIMINGS, COMPARISON, COMPRESSED_TIMINGS, REPEATS,
    STORAGE_SIZES, STORAGE_VARIANTS, SUITE_RESULTS, WARMUPS,
)
from cattorch.models.markers import resolved_generation_method
from cattorch.models.huggingface_recurrent import adapt_recurrent_model

# The internal stage lists a storage benchmark restores each case's inputs
# from, and a generation benchmark its prompts.
_SAVED_INPUT = "_cattorch benchmark saved {}"
_PROMPT = "_cattorch benchmark prompt {}"
_COPY_INDEX = "_cattorch benchmark copy index"
_CLOCK_START = "_cattorch benchmark clock start"
# The sprites of a paired benchmark.
_PAIRED_NAMES = {"baseline": "cattorch baseline", "compressed": "cattorch compressed"}


def _input_values(sprite_name: str, example_inputs: tuple[torch.Tensor, ...]) -> dict:
    """The values the sprite's input globals start with, shard by shard, by name."""
    values = {}
    for index, tensor in enumerate(example_inputs):
        flat = tensor.detach().cpu().flatten().tolist()
        name = interface.global_name(sprite_name, input_name(index))
        values.update(interface.shard_chunks(name, flat, SCRATCH_LIST_LIMIT))
    return values


def _calls(sprite_name: str, actions) -> dict:
    """The stage statements each ``(label, block)`` runs: a ``broadcast and wait`` of its message."""
    return {
        label: (broadcast_and_wait(interface.message(sprite_name, block)),)
        for label, block in actions
    }


class _Project:
    """A benchmark project's stage, sprites and assets as they are added."""

    def __init__(self) -> None:
        # The stage wears the sprites' costume as its backdrop; the asset is
        # the last one the project file holds.
        self._backdrop_asset: dict[str, bytes] = {}
        self.stage = stage_target(cat_costume("backdrop", self._backdrop_asset))
        self.sprites: list[dict] = []
        self.assets: dict[str, bytes] = {}

    def add(self, sprite: dict, assets: dict[str, bytes], values=None) -> None:
        """Add an exported sprite, declaring its globals on the stage, hidden."""
        install(self.stage, sprite, values)
        sprite["visible"] = False
        sprite["layerOrder"] = len(self.sprites) + 1
        self.sprites.append(sprite)
        self.assets.update(assets)

    def stage_list(self, name: str, values=()) -> str:
        identifier = f"cattorch_benchmark_list_{len(self.stage['lists'])}"
        self.stage["lists"][identifier] = [name, list(values)]
        return identifier

    def finish(self, statements, variables=None) -> None:
        """Give the stage its green-flag script and its own variables."""
        self.stage["variables"].update(variables or {})
        self.stage["variables"]["cattorch_benchmark_copy_index"] = [_COPY_INDEX, 0]
        self.stage["variables"]["cattorch_benchmark_clock_start"] = [_CLOCK_START, 0]
        self.stage["blocks"] = _stage_blocks(
            statements,
            {name: identifier for identifier, name in self.stage["broadcasts"].items()},
            {entry[0]: identifier for identifier, entry in self.stage["lists"].items()},
            {entry[0]: identifier for identifier, entry in self.stage["variables"].items()},
        )

    def write(self, output_path: Path, description: str, monitors=None) -> Path:
        self.assets.update(self._backdrop_asset)
        warning = write_project(
            output_path, project_document([self.stage, *self.sprites], monitors or []),
            self.assets, subject=f"{description} project JSON",
        )
        if warning is not None:
            warn(warning)
        return output_path


def _stage_blocks(
    statements,
    broadcasts: dict[str, str],
    lists: dict[str, str],
    variables: dict[str, str] | None = None,
) -> dict:
    """Blocks for a green-flag stage script, with the stage's data IDs.

    ``broadcasts`` maps each message to its ID, and ``lists`` and
    ``variables`` map each name to the ID the stage declares it with.
    """
    variables = variables or {}
    data = Program(
        "benchmark stage", variables=tuple(variables), lists=tuple(lists),
        body=tuple(statements), optimize_loops=False, when_flag_clicked=True,
    ).compile()
    mapping = {
        **{f"cattorch_dsl_list_{name}": identifier for name, identifier in lists.items()},
        **{f"cattorch_dsl_var_{name}": identifier for name, identifier in variables.items()},
        **{
            identifier: broadcasts[message]
            for identifier, message in data["broadcasts"].items()
        },
    }
    return remap_ids(data["blocks"], mapping)


def _start_clock() -> list:
    # `days since 2000` reads Date directly (~1 ms resolution in scratch-vm),
    # whereas `timer` reads the runtime's per-frame timestamp (~33 ms steps).
    return [set_var(_CLOCK_START, days_since_2000())]


def _elapsed_seconds():
    return mul(sub(days_since_2000(), var(_CLOCK_START)), _SECONDS_PER_DAY)


def _timed(label: str) -> object:
    """``label: <elapsed seconds>``, for a results list."""
    return join(f"{label}: ", _elapsed_seconds())


def _paired_statements(warmups: int, repeats: int) -> list:
    """Alternate the baseline and compressed sprites, recording each forward's time."""
    baseline = broadcast_and_wait(interface.message(_PAIRED_NAMES["baseline"], interface.FORWARD))
    compressed = broadcast_and_wait(interface.message(_PAIRED_NAMES["compressed"], interface.FORWARD))
    statements = [
        clear(BASELINE_TIMINGS), clear(COMPRESSED_TIMINGS),
        repeat(warmups, (baseline, compressed)),
    ]
    for index in range(repeats):
        order = (
            ((baseline, BASELINE_TIMINGS), (compressed, COMPRESSED_TIMINGS)) if index % 2 == 0
            else ((compressed, COMPRESSED_TIMINGS), (baseline, BASELINE_TIMINGS))
        )
        for call, timings in order:
            statements += [*_start_clock(), call, append(timings, _elapsed_seconds())]
    return statements


def _suite_statements(cases: list[dict], repeats: int, warmups: int, variants) -> list:
    """Initialize each case's variants, then time ``repeats`` forwards of each.

    Runs all ``repeats`` forwards inside a single measured span to amortize
    per-broadcast scheduling overhead, and warms up each variant first.
    """
    statements = [clear(SUITE_RESULTS)]
    variant_list = tuple(variants)
    for case in cases:
        for variant in variant_list:
            calls = case[variant]
            statements += calls["init"]
            if warmups:
                statements.append(repeat(warmups, calls["forward"]))
            statements += [
                *_start_clock(),
                repeat(repeats, calls["forward"]),
                append(SUITE_RESULTS, _timed(f"{case['name']} {variant}")),
            ]
    return statements


def _storage_total(case: dict, variant: str) -> str:
    return f"_cattorch storage total {case['index']} {variant}"


def _storage_statements(cases: list[dict], repeats: int, warmups: int) -> list:
    """Time decoding the weights, from saved storage, and then forwards.

    Init repeats are interleaved across variants in alternating forward and
    reverse order (AB..F, F..BA) to cancel linear timing drift, while each
    variant's forwards are timed inside a single span.
    """
    statements = [clear(SUITE_RESULTS)]
    for case in cases:
        for variant in STORAGE_VARIANTS:
            statements.append(set_var(_storage_total(case, variant), 0))
        for index in range(repeats):
            order = STORAGE_VARIANTS if index % 2 == 0 else tuple(reversed(STORAGE_VARIANTS))
            for variant in order:
                calls = case[variant]
                total = _storage_total(case, variant)
                statements += [
                    *calls["prepare"],
                    *_start_clock(),
                    *calls["init"],
                    change_var(total, _elapsed_seconds()),
                ]
        for variant in STORAGE_VARIANTS:
            total = _storage_total(case, variant)
            statements.append(
                append(SUITE_RESULTS, join(f"{case['name']} {variant} init: ", var(total))),
            )
        for variant in STORAGE_VARIANTS:
            calls = case[variant]
            statements += [
                *calls["restore"],
                *((repeat(warmups, calls["forward"]),) if warmups else ()),
                *_start_clock(),
                repeat(repeats, calls["forward"]),
                append(SUITE_RESULTS, _timed(f"{case['name']} {variant} forward")),
            ]
    return statements


def _normalise_inputs(
    model, example_inputs: torch.Tensor | tuple[torch.Tensor, ...], where: str = "",
) -> tuple[torch.Tensor, ...]:
    """A case's ``example_inputs`` as a tuple of tensors, checked before any export.

    A benchmark fills the sprite's input lists with them, so they must be
    tensors: not ``None`` (a model's markers) or a program.
    """
    try:
        if example_inputs is None:
            raise TypeError(
                "example_inputs must be a tensor or a tuple of tensors, which a benchmark "
                "fills the sprite's inputs with, not None"
            )
        validate_model_and_inputs(model, example_inputs, programs=False)
        inputs = (
            (example_inputs,) if isinstance(example_inputs, torch.Tensor)
            else tuple(example_inputs)
        )
        if not inputs or any(not isinstance(value, torch.Tensor) for value in inputs):
            raise TypeError("example_inputs must be a tensor or a non-empty tuple of tensors")
    except TypeError as error:
        raise TypeError(f"{where}{error}") from None
    return inputs


def _export_options(
    *, compression=None, storage=None, quantization=None, calibration=None, sig_figs=None,
    codegen=None, adapters=(), kernels=(),
) -> dict:
    """The ``transpile`` options every benchmark builder takes, checked once.

    Every variant of every case is exported with them, so ``calibration``
    must be a sequence that can be read again, such as a list.
    """
    validate_export_options(
        compression=compression, storage=storage, quantization=quantization, sig_figs=sig_figs,
        codegen=codegen, adapters=adapters, calibration=calibration,
    )
    if calibration is not None and iter(calibration) is calibration:
        raise TypeError(
            "a benchmark exports each case more than once, so calibration= must be a "
            "list or another sequence that can be read again, not an iterator"
        )
    return dict(
        compression=compression, storage=storage, quantization=quantization,
        calibration=calibration, sig_figs=sig_figs, codegen=codegen,
        adapters=tuple(adapters), kernels=tuple(kernels),
    )


def _check_counts(repeats: int, warmups: int) -> None:
    for label, value, least in (("repeats", repeats, 1), ("warmups", warmups, 0)):
        if not is_int(value) or value < least:
            raise ValueError(
                f"{label} must be {'a positive' if least else 'a non-negative'} integer"
            )


def _export_variant(
    model, example_inputs, *, name: str, options: dict,
    use_compression: bool = True, extra_kernels=(), measure_archive: bool = False,
) -> tuple[dict, dict[str, bytes], int]:
    """Export one variant of a case in memory as the sprite ``name``.

    The sprite's messages and globals are named after it, so the project
    keeps the name.
    """
    options = dict(options)
    if not use_compression:
        options.pop("compression", None)
    options["kernels"] = (*options["kernels"], *extra_kernels)
    with capture_sprite_in_memory(measure_archive=measure_archive) as captured:
        transpile(model, example_inputs, Path(name), name=name, **options)
    finalized = captured[-1]
    assert finalized.sprite is not None and finalized.assets is not None
    return finalized.sprite, finalized.assets, finalized.archive_bytes


def _stage_settings(repeats: int, warmups: int, comparison: str | None = None) -> dict:
    """The stage's public variables saying how the benchmark ran."""
    settings = {
        "cattorch_benchmark_repeats": [REPEATS, repeats],
        "cattorch_benchmark_warmups": [WARMUPS, warmups],
    }
    if comparison is not None:
        settings["cattorch_benchmark_comparison"] = [COMPARISON, comparison]
    return settings


def _results_monitor(identifier: str, name: str, values: list, *, height=330, x=10) -> dict:
    return monitor(identifier, name, values, kind="list", x=x, y=10, width=460, height=height)


def build_benchmark_suite(
    cases,
    output_path: str | Path,
    *,
    repeats: int = 100,
    warmups: int = 0,
    compression: CompressionConfig | None = None,
    storage: StorageConfig | None = None,
    quantization: QuantizationConfig | None = None,
    calibration=None,
    sig_figs: int | None = None,
    codegen: CodegenConfig | None = None,
    adapters=(),
    kernels=(),
) -> Path:
    """Bundle benchmarks of several models into one Scratch project.

    ``cases`` contains ``(name, model, example_inputs)`` tuples; an optional
    fourth item is that case's ``CompressionConfig``, replacing ``compression``.
    When ``compression`` or any per-case ``CompressionConfig`` is given, each
    case is exported as ``baseline`` (uncompressed) and ``compressed``;
    otherwise each case is exported once as ``forward``. On the green flag
    each variant is initialized, run ``warmups`` times, then timed over
    ``repeats`` forwards, and recorded as ``"<name> <variant>: <seconds>"``
    in the ``cattorch benchmark results`` stage list. Timing happens entirely
    in stock Scratch; read the results with ``analyze_benchmark``.
    """
    options = _export_options(
        compression=compression, storage=storage, quantization=quantization,
        calibration=calibration, sig_figs=sig_figs, codegen=codegen, adapters=adapters,
        kernels=kernels,
    )
    return _build_suite(
        cases, output_path, None,
        repeats=repeats, warmups=warmups, options=options, per_case_compression=True,
    )


def build_kernel_benchmark(
    kernel,
    cases,
    output_path: str | Path,
    *,
    repeats: int = 100,
    warmups: int = 0,
    compression: CompressionConfig | None = None,
    storage: StorageConfig | None = None,
    quantization: QuantizationConfig | None = None,
    calibration=None,
    sig_figs: int | None = None,
    codegen: CodegenConfig | None = None,
    adapters=(),
    kernels=(),
) -> Path:
    """Time a kernel against cattorch's own lowering of the same operation.

    ``cases`` contains ``(name, model, example_inputs)`` tuples whose models
    call the kernel's operation. Each runs once as cattorch would export it
    and once with ``kernel`` added to ``kernels``, and the project reports
    both as ``"<name> builtin"`` and ``"<name> kernel"``, timed as
    ``build_benchmark_suite`` times them. Read the timings with
    ``analyze_benchmark``.
    """
    options = _export_options(
        compression=compression, storage=storage, quantization=quantization,
        calibration=calibration, sig_figs=sig_figs, codegen=codegen, adapters=adapters,
        kernels=kernels,
    )
    return _build_suite(
        cases, output_path,
        (("builtin", True, ()), ("kernel", True, (kernel,))),
        repeats=repeats, warmups=warmups, options=options, per_case_compression=False,
    )


def _build_suite(
    cases, output_path, variants, *, repeats, warmups, options, per_case_compression,
) -> Path:
    _check_counts(repeats, warmups)
    cases = list(cases)
    if not cases:
        raise ValueError("at least one benchmark case is required")
    sizes = {3, 4} if per_case_compression else {3}
    normalized_cases = []
    any_compression = options.get("compression") is not None
    for case in cases:
        if not isinstance(case, tuple) or len(case) not in sizes:
            raise ValueError(
                "benchmark cases are (name, model, example_inputs)"
                + (
                    " or (name, model, example_inputs, compression)"
                    if per_case_compression else ""
                )
                + " tuples"
            )
        name, model, raw_inputs = case[:3]
        case_options = dict(options)
        if len(case) == 4:
            if case[3] is not None and not isinstance(case[3], CompressionConfig):
                raise TypeError("a case's fourth item must be a CompressionConfig")
            case_options["compression"] = case[3]
            if case[3] is not None:
                any_compression = True
        normalized_cases.append((
            name, model, _normalise_inputs(model, raw_inputs, f"case {name!r}: "), case_options,
        ))
    _check_names([case[0] for case in normalized_cases])
    if variants is None:
        variants = (
            (("baseline", False, ()), ("compressed", True, ()))
            if any_compression
            else (("forward", False, ()),)
        )
    output_path = output_file(output_path, ".sb3")

    project = _Project()
    controller_cases: list[dict] = []

    for index, (name, model, example_inputs, case_options) in enumerate(normalized_cases):
        controller_case = {"name": name}
        for variant, use_compression, extra_kernels in variants:
            sprite_name = f"{name} {variant}"
            sprite, sprite_assets, _ = _export_variant(
                model, example_inputs, name=sprite_name,
                use_compression=use_compression, options=case_options,
                extra_kernels=extra_kernels,
            )
            project.add(sprite, sprite_assets, _input_values(sprite_name, example_inputs))
            controller_case[variant] = _calls(
                sprite_name, (("init", interface.INIT), ("forward", interface.FORWARD)),
            )
        controller_cases.append(controller_case)

    results_id = project.stage_list(SUITE_RESULTS)
    comparison = variants[-1][0] if len(variants) > 1 else None
    project.finish(
        _suite_statements(
            controller_cases, repeats, warmups, tuple(variant for variant, _, _ in variants),
        ),
        _stage_settings(repeats, warmups, comparison),
    )
    return project.write(
        output_path, "Benchmark suite", monitors=[_results_monitor(results_id, SUITE_RESULTS, [])],
    )


def _check_names(names: list) -> None:
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("benchmark case names must be non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError("benchmark case names must be unique")
    for name in names:
        # Each case's sprites are named "NAME VARIANT", after which their
        # globals and messages are named.
        interface.check_export_name(name)


def _generation_baseline(model, program, tokens: torch.Tensor):
    """The stateless model a generation case's cached decode is compared with.

    It computes the logits of every token from all of them, as an export of
    the model without a cache does for each new token.
    """

    if isinstance(program, GenerationProgram):
        return method_leaves(model, resolved_generation_method(model, program))
    if program.reference is not None:
        return MethodLeaves(model, program.reference)
    if program.states is None:
        adapted = adapt_recurrent_model(model)
        if adapted is not None:
            return MethodLeaves(adapted.module, adapted.reference)
    raise ValueError(
        "a RecurrentGenerationProgram case needs reference=, the stateless "
        "method(tokens) -> logits its cached decode is compared with"
    )


def build_generation_benchmark_suite(
    cases,
    output_path: str | Path,
    *,
    repeats: int = 16,
    warmups: int = 0,
    compression: CompressionConfig | None = None,
    storage: StorageConfig | None = None,
    quantization: QuantizationConfig | None = None,
    calibration=None,
    sig_figs: int | None = None,
    codegen: CodegenConfig | None = None,
    adapters=(),
    kernels=(),
) -> Path:
    """Time text generators' cached decode against a stateless forward.

    Each case is ``(name, model, program, prompt)``: ``program`` is the
    ``GenerationProgram`` or ``RecurrentGenerationProgram`` to export the
    model with, as ``transpile`` takes it, and ``prompt`` a ``[1, length]``
    token tensor. The ``cached`` variant prefills the prompt outside the
    timer, then decodes ``warmups`` and ``repeats`` tokens; the program's
    ``max_context`` must hold them all. The ``stateless`` variant exports the
    model's method (for a recurrent program, its ``reference``) on the prompt
    plus one token and times ``repeats`` forwards, the work each new token
    costs without a cache. The other options are ``transpile``'s. Read the
    results with ``analyze_benchmark``.
    """
    _check_counts(repeats, warmups)
    options = _export_options(
        compression=compression, storage=storage, quantization=quantization,
        calibration=calibration, sig_figs=sig_figs, codegen=codegen, adapters=adapters,
        kernels=kernels,
    )
    cases = list(cases)
    if not cases:
        raise ValueError("at least one generation benchmark case is required")
    for case in cases:
        if not isinstance(case, tuple) or len(case) != 4:
            raise ValueError("generation benchmark cases are (name, model, program, prompt) tuples")
        name, _, program, prompt = case
        if not isinstance(program, (GenerationProgram, RecurrentGenerationProgram)):
            raise TypeError(
                f"case {name!r}: the program must be a GenerationProgram or "
                f"RecurrentGenerationProgram, not a {type(program).__name__}"
            )
        if (
            not isinstance(prompt, torch.Tensor)
            or prompt.ndim != 2
            or prompt.shape[0] != 1
            or prompt.shape[1] < 1
        ):
            raise ValueError(f"case {name!r}: the prompt must be a non-empty [1, length] token tensor")
        needed = prompt.shape[1] + warmups + repeats
        if program.max_context is not None and program.max_context < needed:
            raise ValueError(
                f"case {name!r}: max_context={program.max_context} can't hold the "
                f"{prompt.shape[1]}-token prompt and {warmups + repeats} timed decodes; "
                f"use max_context={needed} or more"
            )
    _check_names([case[0] for case in cases])
    output_path = output_file(output_path, ".sb3")
    project = _Project()
    controller_cases = []

    for index, (name, model, program, prompt) in enumerate(cases):
        prompt = prompt.long()
        token = int(prompt[0, -1])
        tokens = torch.cat((prompt, prompt[:, -1:]), dim=1)
        controller = {"name": name}
        cached_name, stateless_name = f"{name} cached", f"{name} stateless"
        # The program first: a model it can't export fails with the
        # export's own message.
        cached, cached_assets, _ = _export_variant(
            model, program, name=cached_name, options=options,
        )
        # The stateless baseline isn't a generation export, so clear head_bits.
        baseline_options = dict(options)
        if (
            baseline_options.get("quantization") is not None
            and baseline_options["quantization"].head_bits != "auto"
        ):
            from dataclasses import replace as _replace
            baseline_options["quantization"] = _replace(
                baseline_options["quantization"], head_bits="auto",
            )
        stateless, stateless_assets, _ = _export_variant(
            _generation_baseline(model, program, tokens), (tokens,),
            name=stateless_name, options=baseline_options,
        )
        project.add(stateless, stateless_assets, _input_values(stateless_name, (tokens,)))
        controller["stateless"] = _calls(
            stateless_name, (("init", interface.INIT), ("forward", interface.FORWARD)),
        )
        project.add(cached, cached_assets)
        ids = interface.global_name(cached_name, TOKEN_IDS)
        saved = _PROMPT.format(index)
        project.stage_list(saved, prompt.flatten().tolist())
        # The prefill, which decodes the weights, is outside the timer.
        controller["cached"] = {
            "init": (
                *copy_list(saved, ids, _COPY_INDEX),
                broadcast_and_wait(interface.message(cached_name, interface.PREFILL)),
            ),
            "forward": (
                clear(ids), append(ids, token),
                broadcast_and_wait(interface.message(cached_name, interface.DECODE)),
            ),
        }
        controller_cases.append(controller)

    results_id = project.stage_list(SUITE_RESULTS)
    project.finish(
        _suite_statements(controller_cases, repeats, warmups, ("stateless", "cached")),
        _stage_settings(repeats, warmups, "cached"),
    )
    return project.write(
        output_path, "Generation benchmark suite",
        monitors=[_results_monitor(results_id, SUITE_RESULTS, [])],
    )


def build_storage_benchmark_suite(
    cases,
    output_path: str | Path,
    *,
    repeats: int = 10,
    warmups: int = 0,
    compression: CompressionConfig | None = None,
    sig_figs: int | None = None,
    codegen: CodegenConfig | None = None,
    adapters=(),
    kernels=(),
) -> Path:
    """Time decoding the weights and running the model in every storage mode.

    Each case is ``(name, model, example_inputs)``, exported once per mode in
    ``STORAGE_VARIANTS``; storage and quantization are what the suite
    compares, so it doesn't take them. The project times ``repeats`` weight
    decodes from saved storage, then ``warmups`` untimed and ``repeats``
    timed forwards, and lists each sprite's size in the
    ``cattorch storage sizes`` stage list. The other options are
    ``transpile``'s. Read the results with ``analyze_benchmark``.
    """
    _check_counts(repeats, warmups)
    options = _export_options(
        compression=compression, sig_figs=sig_figs, codegen=codegen, adapters=adapters,
        kernels=kernels,
    )
    cases = list(cases)
    if not cases:
        raise ValueError("at least one storage benchmark case is required")
    if any(not isinstance(case, tuple) or len(case) != 3 for case in cases):
        raise ValueError("storage benchmark cases are (name, model, example_inputs) tuples")
    _check_names([case[0] for case in cases])
    cases = [
        (name, model, _normalise_inputs(model, raw_inputs, f"case {name!r}: "))
        for name, model, raw_inputs in cases
    ]

    output_path = output_file(output_path, ".sb3")
    variants = {
        "plain-f32": (StorageConfig(compression=False, precision="float32"), None),
        "base92-f32": (StorageConfig(compression=True, precision="float32"), None),
        "base92-f16": (StorageConfig(compression=True, precision="float16"), None),
        "base92-int8": (StorageConfig(compression=True), QuantizationConfig(bits=8)),
        "base92-int6": (StorageConfig(compression=True), QuantizationConfig(bits=6)),
        "base92-int4-huffman": (
            StorageConfig(compression=True), QuantizationConfig(bits=4),
        ),
    }
    project = _Project()
    controller_cases = []
    sizes = []

    for index, (name, model, example_inputs) in enumerate(cases):
        controller = {"name": name, "index": index}
        for variant, (variant_storage, variant_quantization) in variants.items():
            sprite_name = f"{name} {variant}"
            sprite, sprite_assets, archive_bytes = _export_variant(
                model, example_inputs, name=sprite_name,
                options={
                    **options, "storage": variant_storage,
                    "quantization": variant_quantization,
                },
                measure_archive=True,
            )
            sizes.append(f"{name} {variant}: {archive_bytes} bytes")
            values = _input_values(sprite_name, example_inputs)
            project.add(sprite, sprite_assets, values)
            # The inputs are copied back from saved lists before the
            # forwards, as they were when the sprite was exported.
            restore: list = []
            for physical, chunk in values.items():
                saved = _SAVED_INPUT.format(physical)
                project.stage_list(saved, chunk)
                restore += copy_list(saved, physical, _COPY_INDEX)
            controller[variant] = {
                **_calls(sprite_name, (
                    ("prepare", interface.PREPARE_FOR_SAVE),
                    ("init", interface.INIT),
                    ("forward", interface.FORWARD),
                )),
                "restore": tuple(restore),
            }
        controller_cases.append(controller)

    results_id = project.stage_list(SUITE_RESULTS)
    sizes_id = project.stage_list(STORAGE_SIZES, sizes)
    totals = {
        _storage_total(case, variant): f"cattorch_storage_total_{case['index']}_{variant}"
        for case in controller_cases
        for variant in variants
    }
    stage_variables = {identifier: [name, 0] for name, identifier in totals.items()}
    stage_variables.update(_stage_settings(repeats, warmups))
    project.finish(_storage_statements(controller_cases, repeats, warmups), stage_variables)
    monitors = [
        _results_monitor(results_id, SUITE_RESULTS, [], height=250, x=10),
        _results_monitor(sizes_id, STORAGE_SIZES, sizes, height=250, x=480),
    ]
    return project.write(output_path, "Storage benchmark suite", monitors=monitors)


def build_paired_benchmark(
    model: torch.nn.Module,
    example_inputs: torch.Tensor | tuple[torch.Tensor, ...],
    output_path: str | Path,
    *,
    repeats: int = 7,
    warmups: int = 2,
    compression: CompressionConfig | None = None,
    storage: StorageConfig | None = None,
    quantization: QuantizationConfig | None = None,
    calibration=None,
    sig_figs: int | None = None,
    codegen: CodegenConfig | None = None,
    adapters=(),
    kernels=(),
) -> Path:
    """Create a baseline-versus-compressed project of one model, to run on scratch.mit.edu.

    The model is exported once without ``compression`` and once with it, and
    the other options are ``transpile``'s. On the green flag both run
    ``warmups`` times, then alternate for ``repeats`` timed forwards each,
    recorded one by one in the ``cattorch baseline timings`` and
    ``cattorch compressed timings`` stage lists. Read them with
    ``analyze_benchmark``, which reports the median and a bootstrap
    interval of the speedup.
    """
    _check_counts(repeats, warmups)
    options = _export_options(
        compression=compression, storage=storage, quantization=quantization,
        calibration=calibration, sig_figs=sig_figs, codegen=codegen, adapters=adapters,
        kernels=kernels,
    )
    example_inputs = _normalise_inputs(model, example_inputs)
    output_path = output_file(output_path, ".sb3")

    project = _Project()
    for variant, use_compression in (("baseline", False), ("compressed", True)):
        name = _PAIRED_NAMES[variant]
        sprite, assets, _ = _export_variant(
            model, example_inputs, name=name,
            use_compression=use_compression, options=options,
        )
        project.add(sprite, assets, _input_values(name, example_inputs))
    for list_name in (BASELINE_TIMINGS, COMPRESSED_TIMINGS):
        project.stage_list(list_name)
    project.finish(
        _paired_statements(warmups, repeats), _stage_settings(repeats, warmups, "compressed"),
    )
    return project.write(output_path, "Paired benchmark")
