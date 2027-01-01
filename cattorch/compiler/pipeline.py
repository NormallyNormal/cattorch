"""One graph's export: ``_compile_sprite`` compiles it into a sprite with its weights stored and its
lists sharded, and ``_finalize_sprite`` finishes and writes a standalone sprite."""

import dataclasses
import logging
import math
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterable

import torch

from cattorch import interface
from cattorch.capture.frontend import flat_example_inputs
from cattorch.capture.graph import _GenerationSpec, _GraphInfo, _prepare_graph
from cattorch.capture.fusions import _check_emission_plan
from cattorch.capture.op_sets import _get_shape
from cattorch.models.model_transforms import fold_eval_batch_norms
from cattorch.compiler.compiler import _Compiler
from cattorch.compiler.weight_layout import _tensor_identity
from cattorch.compiler.input_checks import (
    _input_checks, _input_lists, _kinds_of_items, _vocabulary, refuse_runtime_index_checks,
)
from cattorch.config.codegen import CodegenConfig
from cattorch.config.quantization import (
    QuantizationConfig, QuantizationReport, effective_group_size,
)
from cattorch.interface import PROJECT_OUTPUT, input_name, is_public_data, output_name
from cattorch.kernels.registry import OperatorRegistry, default_registry
from cattorch.models.compression import prepare_compressed_model
from cattorch.config.compression import CompressionConfig
from cattorch.results import (
    TensorSpec, TranspileResult, _tensor_spec as boundary_spec, fallback_warning,
)
from cattorch.scratch.dsl import unroll_factor_limit
from cattorch.scratch.finalize import finalize_sprite
from cattorch.scratch.ids import uniquify_data_ids
from cattorch.scratch import sharding as _sharding
from cattorch.scratch.sharding import ListLayout, shard_sprite_lists
from cattorch.scratch.symbols import (
    rename_lists as _rename_lists, rename_procedure as _rename_procedure,
)
from cattorch.scratch.tensor_adder import TensorAdder
from cattorch.sprite.assemble import (
    _add_input_checks, _add_prepare_for_save, _gate_chain, _logical_list_sizes,
    _merge_duplicate_lists, _remove_unused, _wrap_optimized_lifecycle,
)
from cattorch.sprite.generation_blocks import _finish_generation_prepare, _wrap_generation_lifecycle
from cattorch.sprite.guards import _guard_generation_init, _guard_plain_calls
from cattorch.sprite.hidden_prefill import (
    _LAYER_TAIL, _gate_hidden_outputs, _guard_hidden_layer_tail, _shared_layer_attention,
)
from cattorch.sprite.layer_sharing import (
    _bank_generation_caches, _graph_layer, _layers_can_share_caches,
    _share_repeated_transformer_layers, is_shared_layer_procedure, layer_sharing_warning,
)
from cattorch.sprite.procedures import (
    merge_lists_by_name, merge_variables_by_name, remove_canvas_calls,
)
from cattorch.config.storage import StorageConfig, quantized_storage
from cattorch.storage.quantization import expert_bank_effective_ndims, quantize_model
from cattorch.storage.provenance import (
    _StaticSourceRecorder, _quantized_list_sources, _storage_quantization_report,
)
from cattorch.storage.static import (
    StoredList, _apply_static_storage, _apply_tied_static_aliases, _deduplicate_static_tensors,
    _static_storage_cost, _static_storage_shard_limits,
)

log = logging.getLogger(__name__)


class _LayerSharingUnavailable(Exception):
    """Banked caches were requested but the layers could not be factored.

    Its argument is why, as ``_share_repeated_transformer_layers`` gives it.
    """


# A variable-length input: its name, minimum and maximum length, and the
# axis that varies when it isn't the first.
_DynamicBound = tuple[str, int, int] | tuple[str, int, int, int]


def _public_dynamic_bound(bound: _DynamicBound | None) -> tuple[int, tuple] | None:
    """A variable-length input's axis and ``(name, minimum, maximum)``."""
    if bound is None:
        return None
    return (bound[3] if len(bound) == 4 else 0, tuple(bound[:3]))


def _size_numbered_private_lists(sprite: dict, sizes: dict[str, int]) -> None:
    """Give ``_name_2``-style copies of a private list its recorded capacity.

    The block combiner keeps every instruction's private list separate by
    numbering later duplicates, so a size recorded for ``_name`` applies to
    all of them.
    """
    for name, _ in sprite.get("lists", {}).values():
        base = re.sub(r"_\d+$", "", name)
        if base != name and base.startswith("_") and base in sizes:
            sizes[name] = max(sizes.get(name, 0), sizes[base])


# Empirical JSON bytes per Scratch block (measured ~174-178 bytes/block).
_ESTIMATED_BYTES_PER_BLOCK = 180


def _select_unroll_plan(
    model: torch.nn.Module,
    storage: StorageConfig,
    codegen: CodegenConfig,
) -> tuple[int, int | None]:
    """Return ``(factor_limit, unroll_budget_blocks)``.

    When ``target_json_bytes`` gives a tight-to-medium budget, returns a
    per-model block budget so ``select_unroll_factors`` allocates unrolling
    to the highest-priority ``StaticUnrolledRepeat`` nodes first instead of
    applying one flat global cap to every kernel.
    """
    if codegen.unrolling == "compact":
        return 1, None
    if codegen.unrolling == "speed" or codegen.target_json_bytes is None:
        return 8, None

    seen = set()
    effective_ndims = expert_bank_effective_ndims(model)
    payload_chars = 0.0
    density = {
        "float32": 64 / 13,
        "float16": 32 / 13,
        "int8": 16 / 13,
        "int6": 12 / 13,
        # Conservatively budget fixed q4. Huffman coding can only improve it.
        "int4": 8 / 13,
    }
    # An automatic generation step module also holds caches and a position
    # counter, which are never stored; it names the tensors that are.
    static_tensors = getattr(model, "static_tensors", None)
    for tensor in (
        static_tensors() if static_tensors is not None else (*model.parameters(), *model.buffers())
    ):
        identity = _tensor_identity(tensor)
        if identity in seen:
            continue
        seen.add(identity)
        precision = storage.precision
        if not tensor.is_floating_point():
            precision = "float32"
        elif precision.startswith("int") and (
            effective_ndims.get(tensor.untyped_storage().data_ptr(), tensor.ndim) < 2
            or tensor.numel() < storage.min_quantized_values
        ):
            precision = "float16"
        payload_chars += tensor.numel() * density[precision]
        if precision.startswith("int"):
            group_size = effective_group_size(
                max(1, int(tensor.shape[-1])) if tensor.ndim else 1, storage.group_size,
            )
            scale_chars = 32 / 13 if storage.scale_precision == "float16" else 64 / 13
            payload_chars += math.ceil(tensor.numel() / group_size) * scale_chars

    # Shared decoders and lifecycle/interface code form a relatively stable
    # floor. Spend remaining JSON budget on reducing hot-loop dispatch.
    available = codegen.target_json_bytes - int(payload_chars) - 650_000
    if available >= 1_500_000:
        return 8, None
    if available <= 0:
        return 1, None
    budget_blocks = max(0, available // _ESTIMATED_BYTES_PER_BLOCK)
    # Keep imperative (non-StaticUnrolledRepeat) batching bounded to the budget.
    if available >= 750_000:
        limit = 4
    elif available >= 250_000:
        limit = 2
    else:
        limit = 1
    return limit, budget_blocks


def _select_unroll_factor(
    model: torch.nn.Module,
    storage: StorageConfig,
    codegen: CodegenConfig,
) -> int:
    limit, _budget = _select_unroll_plan(model, storage, codegen)
    return limit


@dataclasses.dataclass(frozen=True)
class _CompiledSprite:
    """One graph compiled into a sprite that isn't finished or written yet.

    ``sprite`` has its weights stored, its lists sharded as ``layouts``
    says, and every block but the checks and guards around a standalone
    sprite's public blocks. Its interface lists are still named ``input``,
    ``input_1``, ... and ``output``, ... (``output_names``), except a
    generation step's, and its internal names aren't marked yet.
    ``_finalize_sprite`` finishes and writes a standalone sprite; a program
    finishes its entry points' sprites itself.

    ``inputs``, ``outputs``, ``procedures``, ``warnings``, ``quantization``
    and the operation counts are those of the ``TranspileResult``, before
    finalization adds its warnings. ``sharded_lists`` are named as built.

    For a program's entry point (``entry_point``), the interface lists are
    left whole: the program shards all its entry points' lists together and
    checks their items itself. ``interface_sizes`` gives each interface
    list's peak size, which can be more than its tensor's when the compiler
    used the list as scratch space first, and ``item_kinds`` what each
    input's items must be (``_kinds_of_items``).

    ``unshared_layers`` is why ``layer_sharing=True`` didn't share the
    graph's layers (``None`` when it did, or wasn't asked to). A standalone
    sprite's ``warnings`` say so; a program decides per entry point.
    """

    sprite: dict
    graph: _GraphInfo
    flat_inputs: tuple[torch.Tensor, ...]
    layouts: dict[str, ListLayout]
    output_names: tuple[str, ...]
    generation: bool
    entry_point: bool
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    procedures: tuple[str, ...]
    sharded_lists: tuple[str, ...]
    warnings: tuple[str, ...]
    quantization: QuantizationReport | None
    fallback_operations: tuple[tuple[str, int], ...]
    interface_sizes: dict[str, int] = dataclasses.field(default_factory=dict)
    item_kinds: dict[int, tuple[str | None, tuple[int, int] | None]] = dataclasses.field(
        default_factory=dict,
    )
    unshared_layers: str | None = None


def _compile_sprite(
    model: torch.nn.Module,
    example_inputs: torch.Tensor | tuple[torch.Tensor, ...],
    sig_figs: int | None = None,
    *,
    compression: CompressionConfig | None = None,
    generation: _GenerationSpec | None = None,
    storage: StorageConfig | None = None,
    quantization: QuantizationConfig | None = None,
    calibration_inputs: Iterable[torch.Tensor | tuple[torch.Tensor, ...]] | None = None,
    codegen: CodegenConfig | None = None,
    example_kwargs: dict[str, Any] | None = None,
    registry: OperatorRegistry | None = None,
    prepared_model: bool = False,
    quantization_report: QuantizationReport | None = None,
    dynamic_inputs: dict[int, _DynamicBound] | None = None,
    edit_sprite: Callable[[dict], dict] | None = None,
    entry_point: bool = False,
    hidden_outputs: frozenset[int] = frozenset(),
) -> _CompiledSprite:
    """Compile one graph of ``model`` into a sprite, up to finalization.

    ``registry`` replaces the default operator registry. With
    ``prepared_model`` the model is already adapted, transformed and
    quantized, and ``quantization_report`` is its report. ``generation``
    lowers it as a generation step. ``dynamic_inputs`` are its
    variable-length inputs. ``edit_sprite`` makes a caller's last changes,
    such as running the forward once per item, on the whole compiled
    sprite. ``entry_point`` compiles a program's entry point (see
    ``_CompiledSprite``), whose ``hidden_outputs`` are computed only while
    ``cattorch project output`` is 1.
    """
    if isinstance(example_inputs, torch.Tensor):
        example_inputs = (example_inputs,)
    for index, value in enumerate(example_inputs):
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"example input {index} is a {type(value).__name__}, not a tensor; "
                "each positional input becomes one Scratch list, so pass nested "
                "values (such as an LSTM's (hidden, cell) state) through a "
                "wrapper that takes them as separate tensors"
            )
    config = compression or CompressionConfig()
    storage = storage or StorageConfig()
    codegen = codegen or CodegenConfig()
    registry = registry or default_registry().clone()
    if calibration_inputs is not None and (quantization is None or quantization.method != "gptq"):
        raise ValueError("calibration= is only used by GPTQ quantization")
    if (
        quantization is not None
        and quantization.method == "gptq"
        and any(isinstance(value, torch.Tensor) for value in (example_kwargs or {}).values())
    ):
        raise ValueError(
            "tensor-valued example_kwargs can't be combined with GPTQ, whose "
            "calibration= items are positional inputs; pass those tensors positionally"
        )
    if not prepared_model:
        model = registry.adapt_model(model)
        if config.enabled:
            model = prepare_compressed_model(model, config)
        model = fold_eval_batch_norms(model)
        if quantization is not None:
            quantization_report = quantize_model(
                model,
                quantization,
                calibration_inputs,
                orientation_inputs=[tuple(example_inputs)],
                call_kwargs=example_kwargs,
                _registry=registry,
                _calibration_name="calibration",
            )
    elif calibration_inputs is not None:
        raise ValueError("prepared model calibration has already been consumed")
    if quantization is not None:
        storage = quantized_storage(storage, quantization, quantization_report)

    # 1. Analyse the PyTorch graph
    graph = _prepare_graph(
        model,
        example_inputs,
        compression=config,
        generation=generation,
        _registry=registry,
        dynamic_inputs=dynamic_inputs,
        example_kwargs=example_kwargs,
    )
    # Why a generation step's K/V caches couldn't be banked for layer sharing.
    cache_reason = None
    if generation is not None and codegen.layer_sharing:
        if not _layers_can_share_caches(graph):
            cache_reason = (
                "its attention blocks aren't each in their own `blocks.N` layer, "
                "numbered from `blocks.0`, so their K/V caches can't be shared"
            )
            log.info("Banked generation caches skipped: %s", cache_reason)
        elif _bank_generation_caches(graph, max_context=generation.max_context):
            log.info(
                "Banked %s generation cache layers for structural sharing",
                graph.generation.cache_layers,
            )
        else:
            cache_reason = "its layers' K/V caches differ in width"
            log.info("Banked generation caches skipped: %s", cache_reason)

    # 2. Compile graph nodes into Scratch blocks
    selected_unroll, unroll_budget_blocks = _select_unroll_plan(model, storage, codegen)
    compiler = _Compiler(
        graph,
        storage=storage,
        unroll_budget_blocks=unroll_budget_blocks,
        unroll_max_factor=selected_unroll,
    )
    static_sources = (
        _StaticSourceRecorder(compiler) if quantization_report is not None else None
    )
    log.info(
        "Code generation unroll cap: %s (budget_blocks=%s, %s mode)",
        selected_unroll,
        unroll_budget_blocks,
        codegen.unrolling,
    )
    with unroll_factor_limit(selected_unroll):
        sprite = compiler.compile()
    if static_sources is not None:
        static_sources.finish()
        if storage.precision in {"int8", "int6", "int4"}:
            assert quantization_report is not None
            # A small list of a large quantized weight is stored as the
            # weight is (see ``_quantized_list_sources``).
            for key, size in _quantized_list_sources(
                quantization_report, compiler.statics.lists, recorder=static_sources,
                model=model, minimum=storage.min_quantized_values,
                effective_ndims=compiler.statics.effective_ndims,
            ).items():
                compiler.statics.source_numels[key] = max(
                    compiler.statics.source_numels.get(key, 0), size,
                )
    before_sharing = dict(compiler.statics.lists)
    # Lists storage shares with an identical one: key -> that one's key.
    shared_lists: dict[str, str] = {}
    compiler.statics.lists = _deduplicate_static_tensors(
        sprite,
        compiler.statics.lists,
        effective_ndims=compiler.statics.effective_ndims,
        shared=shared_lists,
        cost=lambda key, tensor: _static_storage_cost(
            tensor, storage, compiler.statics.effective_ndims.get(key),
            compiler.statics.interleaved_layouts.get(key, ()),
            compiler.statics.source_numels.get(key),
        ),
    )

    # Layout-specialized kernels may replace an original static tensor with
    # one or more derived lists. Keep only weights that survived into blocks;
    # otherwise compressed storage would retain an unreachable payload.
    used_lists = {entry[0] for entry in sprite.get("lists", {}).values()}
    compiler.statics.lists = {
        key: tensor for key, tensor in compiler.statics.lists.items() if f"W_{key}" in used_lists
    }
    compiler.statics.interleaved_layouts = {
        key: value
        for key, value in compiler.statics.interleaved_layouts.items()
        if key in compiler.statics.lists
    }

    # 3. Attach static weights and model inputs
    tensor_adder = TensorAdder()
    sprite = tensor_adder.apply(
        sprite,
        [f"W_{k}" for k in compiler.statics.lists],
        weights={f"W_{k}": v for k, v in compiler.statics.lists.items() if v is not None},
        sig_figs=sig_figs,
    )
    sprite = tensor_adder.apply(sprite, list(graph.input_names.values()))
    unshared_layers = None
    if codegen.layer_sharing:
        hidden_layers = (
            generation is not None
            and graph.generation.banked_caches
            and graph.generation.hidden_prefill_attention is not None
        )
        unshared_layers = _share_repeated_transformer_layers(
            sprite,
            compiler,
            storage,
            layer_tail=(_LAYER_TAIL, PROJECT_OUTPUT) if hidden_layers else None,
            cache_reason=cache_reason,
            recorder=static_sources,
        )
        if unshared_layers is None:
            log.info("Factored repeated transformer layers into one shared procedure")
        elif generation is not None and graph.generation.banked_caches:
            # Banked caches are addressed through the shared procedure's base
            # variable; without it every layer would read layer zero's rows.
            raise _LayerSharingUnavailable(unshared_layers)
    _check_compiled_plan(sprite, compiler, shared=codegen.layer_sharing and unshared_layers is None)

    # 4. Name the output list and clean up
    output_lists = compiler.output_lists
    output_names = tuple(output_name(index) for index in range(len(output_lists)))
    _rename_lists(sprite, dict(zip(output_lists, output_names)))
    output = output_lists[0] if output_lists else None

    logical_sizes = _logical_list_sizes(
        compiler,
        graph,
        generation,
        output,
    )
    _size_numbered_private_lists(sprite, logical_sizes)
    for node in graph.nodes:
        if node.name not in graph.dynamic_axes:
            continue
        maximum = graph.runtime_capacity(node.name, _get_shape(node))
        if node.name in graph.input_names:
            # Program input/state lists are renamed before their one global
            # interface-sharding pass.
            continue
        elif node.name in compiler.scope.assignments:
            list_name = f"T{compiler.scope.assignments[node.name]}"
        else:
            continue
        logical_sizes[list_name] = max(logical_sizes.get(list_name, 0), maximum)
    for old_name, public_name, (node_name, shape, _) in zip(
        output_lists,
        output_names,
        graph.outputs,
    ):
        # Output copies (including returned inputs and repeated leaves) have
        # no scope assignment of their own. Size every public output from its
        # contract so those copies are sharded too, using runtime capacity.
        capacity = (
            graph.runtime_capacity(node_name, shape)
            if node_name in graph.dynamic_axes
            else math.prod(shape)
        )
        logical_sizes[public_name] = max(
            capacity,
            logical_sizes.get(public_name, 0),
            logical_sizes.pop(old_name, 0),
        )
    if generation is not None and generation.top_k is not None:
        # The output list may be a reused, larger scratch list; the logits
        # row is the output's own shape.
        output_size = math.prod(graph.outputs[0][1])
        if generation.top_k > output_size:
            raise ValueError(f"top_k ({generation.top_k}) exceeds output size ({output_size})")

    cache_names = set(graph.generation.score_caches.values()) | set(
        graph.generation.value_caches.values()
    )
    for shards in graph.generation.cache_shard_names.values():
        cache_names.update(shards)
    merge_lists_by_name(sprite, cache_names)
    _merge_duplicate_lists(sprite)
    _wrap_optimized_lifecycle(sprite)
    if hidden_outputs:
        _gate_hidden_outputs(
            sprite, graph, compiler.emitted_roots, compiler.node_roots, hidden_outputs,
        )
    if generation is not None:
        refuse_runtime_index_checks(graph.nodes, "GenerationProgram")
        if generation.hidden_prefill:
            root_entries = compiler.emitted_roots
            root_names = [name for name, _ in root_entries]
            hidden_attention = graph.generation.hidden_prefill_attention
            if graph.generation.banked_caches:
                # Guard the representative of the last layer (whose code stays
                # in sprite["blocks"]), gated by the layer tail variable.
                by_name = {node.name: node for node in graph.nodes}
                last_layer = max(
                    position
                    for position, name in enumerate(root_names)
                    if name in by_name and _graph_layer(by_name[name]) is not None
                )
                if last_layer + 1 >= len(root_entries):
                    raise ValueError("hidden prefill requires a compiled output projection")
                target_attention = hidden_attention or _shared_layer_attention(graph)
                target_position = root_names.index(target_attention)
                target_layer = (
                    _graph_layer(by_name[target_attention])
                    if target_attention in by_name else None
                )
                following = (
                    root_entries[target_position + 1][1]
                    if target_position + 1 < len(root_entries)
                    and (
                        target_layer is None
                        or (
                            root_names[target_position + 1] in by_name
                            and _graph_layer(by_name[root_names[target_position + 1]]) == target_layer
                        )
                    )
                    else None
                )
                end_block = root_entries[last_layer + 1][1]
                stop = None
                if following is not None and following != end_block and following in sprite["blocks"]:
                    cursor = following
                    blocks = sprite["blocks"]
                    while cursor is not None and cursor != end_block:
                        cursor = blocks[cursor].get("next")
                    if cursor == end_block:
                        stop = end_block
                # Only pass a tail root that belongs to target_attention's layer.
                tail_roots = (
                    compiler.emitted_roots
                    if following is not None or target_position + 1 >= len(root_entries)
                    else compiler.emitted_roots[:target_position + 1]
                )
                _guard_hidden_layer_tail(
                    sprite, graph, tail_roots, target_attention, stop=stop,
                )
                # After the layers, only the logits remain.
                _gate_chain(
                    sprite,
                    root_entries[last_layer + 1][1],
                    PROJECT_OUTPUT,
                )
                merge_variables_by_name(sprite, {PROJECT_OUTPUT, _LAYER_TAIL})
            elif hidden_attention in root_names and root_names.index(hidden_attention) + 1 < len(
                root_entries
            ):
                # Keep the final layer's K/V append, skip its attention output
                # and everything after it for hidden prompt tokens.
                for entry in sprite.get("variables", {}).values():
                    if entry[0] == PROJECT_OUTPUT:
                        entry[1] = 1
                _guard_hidden_layer_tail(sprite, graph, compiler.emitted_roots, hidden_attention)
            else:
                if not compiler.emitted_roots:
                    raise ValueError("hidden prefill requires a compiled output projection")
                _gate_chain(sprite, compiler.emitted_roots[-1][1])
        first_cache = graph.generation.first_cache
        assert first_cache is not None
        first_cache_shards = graph.generation.cache_shard_names.get(first_cache[0], ())
        sprite = _wrap_generation_lifecycle(
            sprite,
            cache_names=sorted(cache_names),
            first_cache=first_cache,
            first_cache_shards=first_cache_shards,
            max_context=generation.max_context,
            hidden_prefill=generation.hidden_prefill,
            top_k=generation.top_k,
            compact_top_k=codegen.unrolling != "speed",
            vocabulary=_vocabulary(graph),
        )
        # Kernels declare `cattorch cache length` themselves; unify them with
        # the lifecycle's variable.
        merge_variables_by_name(sprite, {interface.CACHE_LENGTH})
        generation_lists = {
            input_name(0),
            output_name(0),
            interface.PREFILL_BUFFER,
            interface.TOKEN_IDS,
            interface.LOGITS,
        }
        if generation.top_k is not None:
            generation_lists.update({interface.TOP_K_VALUES, interface.TOP_K_IDS})
        merge_lists_by_name(
            sprite,
            cache_names | generation_lists,
        )
        _merge_duplicate_lists(sprite)
        # The step is private; only reset, prefill and decode run it.
        remove_canvas_calls(sprite, interface.FORWARD)
        _rename_procedure(sprite, interface.FORWARD, interface.TOKEN_STEP)
        private_lists = {
            input_name(0): interface.STEP_TOKEN,
            output_name(0): interface.STEP_LOGITS,
            interface.PREFILL_BUFFER: interface.internal_name(interface.PREFILL_BUFFER),
        }
        _rename_lists(sprite, private_lists)
        for old, new in private_lists.items():
            if old in logical_sizes:
                logical_sizes[new] = logical_sizes.pop(old)
        # The public logits are a copy of the step's.
        logical_sizes[interface.LOGITS] = logical_sizes.get(interface.STEP_LOGITS, 0)

    # A program shards its entry points' interface lists together.
    deferred_names = (
        frozenset((*graph.input_names.values(), *output_names))
        if entry_point
        else frozenset()
    )
    layouts = shard_sprite_lists(
        sprite,
        logical_sizes,
        deferred_names=deferred_names,
        alignments=compiler.statics.shard_alignments,
        limits=_static_storage_shard_limits(
            compiler.statics.lists,
            storage,
            effective_ndims=compiler.statics.effective_ndims,
            interleaved_layouts=compiler.statics.interleaved_layouts,
            source_numels=compiler.statics.source_numels,
        ),
    )
    tied_copies = _apply_tied_static_aliases(
        sprite,
        layouts,
        compiler.statics.lists,
        compiler.statics.tied_aliases,
    )
    tied_copies.update(
        (table, reason)
        for table, reason in compiler.statics.tied_copies.items()
        if table in layouts or table in compiler.weights._sharded_tied_tables
    )
    # Storage records what it stores of each list as it stores it.
    stored_lists: dict[str, StoredList] = {}
    static_names = _apply_static_storage(
        sprite,
        layouts,
        compiler.statics.lists,
        storage,
        interleaved_layouts=compiler.statics.interleaved_layouts,
        effective_ndims=compiler.statics.effective_ndims,
        source_numels=compiler.statics.source_numels,
        record=stored_lists,
    )
    misgrouped: tuple[str, ...] = ()
    if quantization_report is not None and static_sources is not None:
        for key, winner in shared_lists.items():
            tensor = before_sharing.get(key)
            if winner in stored_lists and isinstance(tensor, torch.Tensor):
                stored_lists[key] = replace(
                    stored_lists[winner], values=tensor.numel(),
                    shape=tuple(int(size) for size in tensor.shape), shared_with=winner,
                )
        misgrouped, quantization_report = _storage_quantization_report(
            quantization_report,
            stored=stored_lists,
            storage=storage,
            effective_ndims=compiler.statics.effective_ndims,
            recorder=static_sources,
            model=model,
        )
    # Public lists keep their values; a generation sprite's prepare for save
    # also resets it, since its cache is internal data it can't keep.
    _add_prepare_for_save(
        sprite,
        layouts,
        static_names=static_names,
        compressed=storage.compression,
        inputs=(
            {interface.TOKEN_IDS, interface.LOGITS, interface.TOP_K_VALUES, interface.TOP_K_IDS}
            if generation is not None else set(graph.input_names.values())
        ),
    )
    if generation is not None:
        _finish_generation_prepare(sprite, interface.STATE_RESET)
    sprite.setdefault("variables", {}).update(
        {
            "cattorch_storage_compression": [
                "cattorch storage compression",
                (
                    "base92-huffman-int4"
                    if storage.compression and storage.precision == "int4"
                    else "base92"
                    if storage.compression
                    else "none"
                ),
            ],
            "cattorch_storage_precision": [
                "cattorch storage precision",
                storage.precision,
            ],
            "cattorch_storage_scale_precision": [
                "cattorch storage scale precision",
                storage.scale_precision,
            ],
            "cattorch_quantization_method": [
                "cattorch quantization method",
                quantization.method if quantization is not None else "none",
            ],
            "cattorch_quantization_bits": [
                "cattorch quantization bits",
                quantization.bits if quantization is not None else 0,
            ],
        }
    )
    _remove_unused(sprite)
    uniquify_data_ids(sprite)

    log.info("Dynamic lists: %s", list(compiler.dynamic_lists))
    log.info("Static lists: %s", list(compiler.statics.lists.keys()))

    # A caller's last changes, such as running the forward once per item,
    # come before finalization, so it sees the sprite whole.
    if edit_sprite is not None:
        sprite = edit_sprite(sprite)
    flat_inputs = tuple(flat_example_inputs(example_inputs, example_kwargs))
    input_specs = tuple(
        boundary_spec(
            interface.TOKEN_IDS if generation is not None else input_name(index),
            tuple(value.shape),
            value.dtype,
            _public_dynamic_bound((dynamic_inputs or {}).get(index)),
        )
        for index, value in enumerate(flat_inputs)
    )
    procedures = [interface.INIT, interface.FORWARD, interface.PREPARE_FOR_SAVE]
    if generation is not None:
        procedures = [
            interface.INIT, interface.RESET, interface.PREFILL, interface.DECODE,
            interface.PREPARE_FOR_SAVE,
        ]
    return _CompiledSprite(
        sprite=sprite,
        graph=graph,
        flat_inputs=flat_inputs,
        layouts=layouts,
        output_names=output_names,
        generation=generation is not None,
        entry_point=entry_point,
        inputs=input_specs,
        outputs=tuple(
            boundary_spec(
                (interface.LOGITS if generation is not None else output_name(index)),
                tuple(shape),
                dtype,
                (
                    (graph.dynamic_axes[node_name], graph._public_bounds(node_name))
                    if node_name in graph.dynamic_axes
                    else None
                ),
            )
            for index, (node_name, shape, dtype) in enumerate(graph.outputs)
        ),
        procedures=tuple(procedures),
        sharded_lists=tuple(
            layout.name for layout in layouts.values() if len(layout.shards) > 1
        ),
        warnings=tuple(
            f"GPTQ fallback for {item.name}: {item.fallback_reason}"
            for item in (quantization_report.tensors if quantization_report else ())
            if item.method == "symmetric" and item.fallback_reason is not None
        )
        + misgrouped
        + tuple(
            f"tied weight {table.removeprefix('W_')!r} is stored twice: {reason}"
            for table, reason in tied_copies.items()
        )
        + tuple(filter(None, (fallback_warning(graph.fallbacks()),)))
        + (
            (layer_sharing_warning(unshared_layers),)
            if unshared_layers is not None and not entry_point else ()
        )
        + _banked_cache_sharding_warning(graph, generation),
        quantization=quantization_report,
        fallback_operations=graph.fallbacks(),
        interface_sizes=(
            {name: layouts[name].logical_size for name in deferred_names if name in layouts}
            if entry_point else {}
        ),
        item_kinds=_kinds_of_items(graph, flat_inputs) if entry_point else {},
        unshared_layers=unshared_layers,
    )


def _banked_cache_sharding_warning(graph: _GraphInfo, generation: _GenerationSpec | None) -> tuple[str, ...]:
    """Warn when banking K/V caches leaves even a single token row wider than 200k."""
    gen = graph.generation
    if generation is None or gen is None or not gen.banked_caches:
        return ()
    if gen.cache_tokens_per_shard > 0:
        return ()
    limit = _sharding.SCRATCH_LIST_LIMIT
    bank_width = max(gen.cache_widths.values(), default=0)
    layer_width = gen.cache_layer_width
    bank_items = bank_width * generation.max_context
    layer_items = layer_width * generation.max_context
    if bank_items <= limit or layer_items > limit:
        return ()
    shards = (bank_items + limit - 1) // limit
    return (
        f"layer_sharing=True banked K/V caches into {bank_items:,} items per "
        f"cache ({shards} shards), and a single token's banked row exceeds {limit:,} "
        "items so attention reads fall back to multi-shard sums; turn off layer_sharing "
        "if decode speed matters more than size",
    )


def _check_compiled_plan(sprite: dict, compiler, *, shared: bool) -> None:
    """Check that the code left in ``sprite`` computes each value before reading it.

    Runs after every rewrite of the compiled roots (layer sharing deletes the
    roots of layers 1..N, whose values the shared layer's calls compute, and
    moves layer 0's into the shared block, where no other code may be).
    """
    roots = compiler.emitted_roots[:compiler.node_roots]
    blocks = sprite.get("blocks", {})
    layer_nodes = frozenset(
        node.name for node in compiler.graph.nodes if _graph_layer(node) is not None
    )
    if shared:
        for name, root in roots:
            if name in layer_nodes or root not in blocks:
                continue
            top, seen = root, set()
            while blocks[top].get("parent") in blocks and top not in seen:
                seen.add(top)
                top = blocks[top]["parent"]
            prototype = blocks.get(blocks[top].get("inputs", {}).get("custom_block", [None, None])[1])
            if (
                blocks[top].get("opcode") == "procedures_definition"
                and isinstance(prototype, dict)
                and is_shared_layer_procedure(prototype.get("mutation", {}).get("proccode", ""))
            ):
                raise RuntimeError(
                    f"cattorch internal error: the code for {name!r}, which is outside "
                    "the shared layers, ended up in the shared layer block; please "
                    "report this model"
                )
    _check_emission_plan(
        compiler.graph,
        coded=(name for name, _ in roots),
        order=[name for name, root in roots if root in blocks],
        shared=layer_nodes if shared else frozenset(),
    )


def _finalize_sprite(
    compiled: _CompiledSprite,
    output_path: Path,
    *,
    sprite_name: str,
    codegen: CodegenConfig,
    unit_inputs: dict[int, _DynamicBound] | None = None,
) -> TranspileResult:
    """Finish a compiled standalone sprite, write it, and describe it.

    A plain sprite's ``cattorch forward`` gets its input checks (which, with
    ``unit_inputs``, check the bounds of an input the forward runs once per
    item) and its guard against overlapping calls; a generation sprite gets
    its guard on ``cattorch init``. Finalization then marks the internal
    names and writes the file.
    """
    if compiled.entry_point:
        raise ValueError("a program finishes its entry points' sprites itself")
    sprite, layouts, output_names = compiled.sprite, compiled.layouts, compiled.output_names
    if compiled.generation:
        sprite = _guard_generation_init(sprite)
    else:
        _add_input_checks(sprite, _input_checks(
            compiled.graph, layouts, compiled.flat_inputs, unit_spec=unit_inputs,
        ), _input_lists(layouts, compiled.flat_inputs))
        sprite = _guard_plain_calls(sprite, [
            shard
            for name in dict.fromkeys(output_names)
            for shard in (
                [shard.name for shard in layouts[name].shards] if name in layouts else [name]
            )
        ])
    finalized = finalize_sprite(sprite, output_path, sprite_name=sprite_name, codegen=codegen)
    return TranspileResult(
        path=finalized.path,
        sprite_name=sprite_name,
        archive_bytes=finalized.archive_bytes,
        expanded_json_bytes=finalized.expanded_json_bytes,
        block_count=len(sprite.get("blocks", {})),
        list_count=len(sprite.get("lists", {})),
        sharded_lists=tuple(
            interface.global_name(sprite_name, name)
            for name in compiled.sharded_lists if is_public_data(name)
        ),
        inputs=tuple(
            replace(spec, list_name=interface.global_name(sprite_name, spec.list_name))
            for spec in compiled.inputs
        ),
        outputs=tuple(
            replace(spec, list_name=interface.global_name(sprite_name, spec.list_name))
            for spec in compiled.outputs
        ),
        broadcasts=tuple(
            interface.message(sprite_name, procedure) for procedure in compiled.procedures
        ),
        warnings=finalized.warnings + compiled.warnings,
        quantization=compiled.quantization,
        fallback_operations=compiled.fallback_operations,
        size_breakdown=finalized.size_breakdown,
    )
