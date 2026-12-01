"""What storage did with each quantized weight: which stored list holds which parameter's values,
and the report of a quantization as the sprite stores it."""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable, Mapping

import torch

from cattorch.config.quantization import (
    STORED_OFF_GRID, _FLOAT_STORAGE_REASONS, _STORED_MIXED, QuantizationReport,
    TensorQuantizationReport, _StorageFindings, _StoredFloat16,
)
from cattorch.storage.quantization import (
    _REARRANGEMENTS, _is_weight_matrix, _region_masks, _unwrapped,
)
from cattorch.storage.computed_weights import _storage_numel


def _stored_quantization_report(
    report: QuantizationReport,
    findings: _StorageFindings | None = None,
    *,
    storage_precision: str = "",
    min_quantized_values: int = 0,
) -> tuple[tuple[str, ...], QuantizationReport]:
    """Warnings, and ``report`` saying what storage stored.

    ``findings`` are this export's; they add to those of the exports that
    produced ``report``, as the entry points of one program do. Every entry
    quantization made then says how its values are stored, from the
    findings together, and weights computed from parameters at export that
    storage keeps in float16 are added.
    """
    base = report.tensors if report._entries is None else report._entries
    previous = report._stored if isinstance(report._stored, _StorageFindings) else None
    if findings is None:
        accumulated = previous
    else:
        accumulated = findings if previous is None else previous.merged(findings)
    found: dict[int, _StoredFloat16] = {}
    warnings_found: list[str] = []
    if accumulated is not None and accumulated.float16:
        regions = report._regions
        masks = _region_masks(
            region for region in regions if region.pointer in accumulated.float16
        )
        for region in regions:
            if region.entry not in masks or base[region.entry].method == "float16":
                continue
            mask = masks[region.entry]
            float16 = accumulated.float16[region.pointer] & mask
            if not bool(float16.any()):
                continue
            integer = accumulated.integer.get(region.pointer)
            copies = int((float16 & integer).sum()) if integer is not None else 0
            only = int(float16.sum()) - copies
            # A list holds no more values than it has: a float16 shard of a
            # weight stores that many of the weight's values.
            capacity = 0.0
            why: dict[str | None, int] = {}
            for held, count, stored_reason in accumulated.contributions:
                if region.pointer not in held:
                    continue
                overlap = int((held[region.pointer] & mask).sum())
                if overlap:
                    share = sum(int(value.sum()) for value in held.values())
                    capacity += count * overlap / share
                    if stored_reason == STORED_OFF_GRID and (
                        len(held) > 1 or bool((held[region.pointer] & ~mask).any())
                    ):
                        # The list holds other quantized values too, which may
                        # be what puts it off the grid of these.
                        stored_reason = _STORED_MIXED
                    why[stored_reason] = why.get(stored_reason, 0) + overlap
            if only + copies > capacity:
                scale = capacity / (only + copies)
                only, copies = round(only * scale), round(copies * scale)
            if not only + copies:
                continue
            # Storage's own reason for most of the values.
            reason = _FLOAT_STORAGE_REASONS.get(
                max(why, key=lambda key: why[key]) if why else None,
                _FLOAT_STORAGE_REASONS[None],
            ).format(minimum=min_quantized_values)
            found[region.entry] = _StoredFloat16(only=only, copies=copies, reason=reason)
            item = base[region.entry]
            if only >= item.values:
                warnings_found.append(
                    f"quantized weight {item.name!r} is stored as float16, not "
                    f"{storage_precision}: {reason}"
                )
            else:
                warnings_found.append(
                    f"quantized weight {item.name!r}: {only + copies} of its values are "
                    f"stored as float16, not {storage_precision}"
                    + (" (a second copy)" if copies else "") + f": {reason}"
                )
    tensors: list[TensorQuantizationReport] = []
    for entry, item in enumerate(base):
        stored: _StoredFloat16 | None = found.get(entry)
        if stored is None:
            tensors.append(item)
            continue
        stored_as = (
            f"{item.method} int{item.bits} values are stored as float16: {stored.reason}"
        )
        if stored.only >= item.values:
            tensors.append(replace(
                item, method="float16", bits=None, effective_group_size=None,
                fallback_reason=stored_as,
            ))
            continue
        tensors.append(replace(item, values=item.values - stored.only))
        tensors.append(TensorQuantizationReport(
            name=f"{item.name}[float16]",
            method="float16",
            bits=None,
            values=stored.only + stored.copies,
            calibration_rows=0,
            effective_group_size=None,
            fallback_reason=(
                f"{stored.copies} of these values are also stored in integers; {stored_as}"
                if stored.copies else stored_as
            ),
        ))
    if accumulated is not None:
        tensors.extend(
            TensorQuantizationReport(
                name=name, method="float16", bits=None, values=values, calibration_rows=0,
                effective_group_size=None, fallback_reason=_READ_AT_CONSTANT_POSITIONS,
            )
            for name, values in accumulated.unquantized.items()
        )
        tensors.extend(accumulated.derived.values())
        warnings_found.extend(accumulated.derived_warnings.values())
    gptq_values = sum(item.values for item in tensors if item.method == "gptq")
    symmetric_values = sum(item.values for item in tensors if item.method == "symmetric")
    return tuple(warnings_found), replace(
        report,
        quantized_values=gptq_values + symmetric_values,
        gptq_values=gptq_values,
        symmetric_values=symmetric_values,
        tensors=tuple(tensors),
        _stored=accumulated,
        _entries=base,
    )


class _SourceRecordingLists(dict):
    """A compiler's stored lists, remembering the graph values behind each."""

    def __init__(self, initial, recorder: _StaticSourceRecorder):
        super().__init__(initial)
        self.recorder = recorder

    def __setitem__(self, key, value):
        recorder = self.recorder
        if key not in recorder.sources:
            recorder.sources[key] = frozenset(
                recorder.resolved.get(recorder.compiler.active_node, ()),
            )
        super().__setitem__(key, value)


class _StaticSourceRecorder:
    """Record which graph values each list a compiler stores is made from.

    A list named after a graph value holds that value. Any other list, such
    as a weight's row shards or a fused projection, holds values of those
    the compiler read for the node it was compiling when it made the list.
    """

    def __init__(self, compiler):
        self.compiler = compiler
        self.graph = compiler.graph
        self.resolve = compiler.graph.resolve_weight
        self.resolved: dict[str | None, set[str]] = {}
        self.sources: dict[str, frozenset[str]] = {}
        # A shared layers' bank, stored under its first layer's key, holds the
        # lists of every layer: (key, tensor) of each, in order.
        self.banks: dict[str, tuple[tuple[str, torch.Tensor], ...]] = {}

        def resolve_weight(name):
            value = self.resolve(name)
            if isinstance(value, torch.Tensor):
                self.resolved.setdefault(compiler.active_node, set()).add(name)
            return value

        self.graph.resolve_weight = resolve_weight
        compiler.statics.lists = _SourceRecordingLists(compiler.statics.lists, self)

    def finish(self) -> None:
        self.graph.resolve_weight = self.resolve

    def graph_values(self, key: str, tensor: torch.Tensor) -> tuple[str, ...]:
        """The graph values whose elements list ``key`` holds."""
        bank = self.banks.get(key)
        if bank is not None:
            return tuple(dict.fromkeys(
                name for member, held in bank for name in self._list_values(member, held)
            ))
        return self._list_values(key, tensor)

    def _list_values(self, key: str, tensor: torch.Tensor) -> tuple[str, ...]:
        if isinstance(self.resolve(key), torch.Tensor):
            return (key,)
        names = sorted(self.sources.get(key, ()))
        values = {name: self.resolve(name) for name in names}
        # A list holds no more values than the values it is made from, so a
        # weight's shard is not made from the bias read with it. A list made
        # from several values, as a fused projection is, is larger than each.
        large = tuple(name for name in names if values[name].numel() >= tensor.numel())
        return large or tuple(names)


# Graph operations that only rearrange their inputs' values.
_GRAPH_REARRANGEMENTS = _REARRANGEMENTS | frozenset({
    "aten.t.default", "aten.transpose.int", "aten.permute.default", "aten.view.default",
    "aten.reshape.default", "aten.expand.default", "aten.slice.Tensor",
    "aten.select.int", "aten.unsqueeze.default", "aten.squeeze.default",
    "aten.squeeze.dim", "aten.squeeze.dims", "aten.split.Tensor",
    "aten.split_with_sizes.default", "aten.chunk.default", "aten.unbind.int",
    "aten.narrow.default", "aten.alias.default", "aten.detach.default",
    "aten.detach_.default", "aten.flatten.using_ints", "aten.unflatten.int",
    "aten.movedim.int", "aten.swapaxes.default", "aten.numpy_T.default",
    "aten.as_strided.default", "aten.tensor_split.indices",
    "aten.tensor_split.sections", "<built-in function getitem>",
    "aten.embedding.default",
})
# Conversions keep a rearranged value's identity; positions don't convert.
_CONVERSION_KEYWORDS = frozenset({"dtype", "layout", "device", "pin_memory", "memory_format"})
_POSITION_BITS = 40


class _GraphProvenance:
    """Which parameter elements each graph value known at export holds.

    A value rearranged from parameters holds known elements of them; one
    computed from them by arithmetic is a weight derived from them as a
    whole. Each parameter element is numbered, and the graph's operations
    are replayed on the numbers.
    """

    def __init__(self, graph, parameters: dict[int, torch.Tensor], resolve, aliases=None):
        self.nodes = {node.name: node for node in graph.nodes}
        self.resolve = resolve
        self.parameters = parameters
        self.indices = {pointer: index for index, pointer in enumerate(parameters)}
        self.pointers = list(parameters)
        self.traced: dict[str, object] = {}
        # Tensors of their own that hold parameter elements, by storage:
        # (the parameter's storage, its element at each of theirs).
        self.aliases: dict[int, tuple[int, torch.Tensor]] = {
            pointer: found for pointer, found in (aliases or {}).items()
            if found[0] in self.indices
        }

    def parameter_of(self, value: torch.Tensor) -> int | None:
        pointer = value.untyped_storage().data_ptr()
        return pointer if pointer in self.parameters or pointer in self.aliases else None

    def _positions(self, value: torch.Tensor, pointer: int) -> torch.Tensor:
        alias = self.aliases.get(pointer)
        if alias is not None and pointer not in self.parameters:
            pointer, base = alias[0], alias[1].reshape(-1).clone()
        else:
            base = torch.arange(_storage_numel(value), dtype=torch.long)
        base += self.indices[pointer] << _POSITION_BITS
        return base.as_strided(value.shape, value.stride(), value.storage_offset())

    def _trace(self, name: str):
        """``("ids", numbers)``, ``("derived", parameters)`` or ``None``."""
        if name in self.traced:
            return self.traced[name]
        self.traced[name] = None
        node = self.nodes.get(name)
        value = self.resolve(name)
        result: object = None
        if isinstance(value, torch.Tensor) and (
            node is None or node.op != "call_function"
            or str(node.target) in {"aten.detach_.default"}
        ):
            pointer = self.parameter_of(value)
            if pointer is not None:
                result = ("ids", self._positions(value, pointer))
        elif node is not None and node.op == "call_function":
            result = self._trace_call(node)
        self.traced[name] = result
        return result

    def _trace_call(self, node):
        traced: dict[str, object] = {}
        missing = object()

        def argument(item):
            if hasattr(item, "name") and hasattr(item, "op"):
                found = self._trace(item.name)
                traced[item.name] = found
                if found is None:
                    value = self.resolve(item.name)
                    if (
                        isinstance(value, torch.Tensor) and not value.is_floating_point()
                        and not value.is_complex() and value.dtype != torch.bool
                    ):
                        # Positions known at export, such as a position
                        # table's indices, select elements as they are.
                        return value
                    shape = (
                        value.shape if isinstance(value, torch.Tensor)
                        else getattr(item.meta.get("val"), "shape", None)
                    )
                    if shape is None:
                        return missing
                    return torch.full(tuple(shape), -1, dtype=torch.long)
                if found[0] == "ids":
                    return found[1]
                return missing
            if isinstance(item, (list, tuple)):
                values = [argument(element) for element in item]
                if any(element is missing for element in values):
                    return missing
                return type(item)(values)
            return item

        args = argument(node.args)
        kwargs = {
            key: argument(value) for key, value in node.kwargs.items()
            if key not in _CONVERSION_KEYWORDS
        }
        sources: set[int] = set()
        for found in traced.values():
            if found is None:
                continue
            if found[0] == "ids":
                ids = found[1]
                if isinstance(ids, torch.Tensor):
                    known = ids[ids >= 0] >> _POSITION_BITS
                    sources.update(self.pointers[index] for index in known.unique().tolist())
                else:
                    for part in ids:
                        known = part[part >= 0] >> _POSITION_BITS
                        sources.update(
                            self.pointers[index] for index in known.unique().tolist()
                        )
            else:
                sources.update(found[1])
        if not sources:
            return None
        if (
            str(node.target) in _GRAPH_REARRANGEMENTS
            and args is not missing and not any(value is missing for value in kwargs.values())
        ):
            try:
                if str(node.target) in {"aten._to_copy.default", "aten.to.dtype"}:
                    result = args[0]
                else:
                    result = node.target(*args, **kwargs)
            except (RuntimeError, TypeError, ValueError, IndexError):
                result = None
            if isinstance(result, torch.Tensor) and result.dtype == torch.long:
                return ("ids", result)
            if isinstance(result, (list, tuple)) and all(
                isinstance(part, torch.Tensor) and part.dtype == torch.long for part in result
            ):
                return ("ids", tuple(result))
        return ("derived", frozenset(sources))

    def elements(self, names: Iterable[str]):
        """``(masks by parameter, derived from parameters)`` for graph values."""
        masks: dict[int, torch.Tensor] = {}
        derived: set[int] = set()
        for name in names:
            found = self._trace(name)
            if found is None:
                continue
            if found[0] == "derived" or not isinstance(found[1], torch.Tensor):
                derived.update(found[1] if found[0] == "derived" else ())
                continue
            ids = found[1].reshape(-1)
            ids = ids[ids >= 0]
            for index in (ids >> _POSITION_BITS).unique().tolist():
                pointer = self.pointers[index]
                mask = masks.get(pointer)
                if mask is None:
                    mask = masks[pointer] = torch.zeros(
                        _storage_numel(self.parameters[pointer]), dtype=torch.bool,
                    )
                positions = ids[(ids >> _POSITION_BITS) == index] & ((1 << _POSITION_BITS) - 1)
                mask[positions] = True
        return masks, frozenset(derived)


# Why a matrix export reads only at positions fixed before any input arrives
# is stored in float16.
_READ_AT_CONSTANT_POSITIONS = (
    "read only at positions fixed at export, as a position table read with "
    "torch.arange is: export stores the values read as they are, in float16"
)
# Why a weight computed from parameters stays float16 when quantization
# couldn't quantize it as computed.
_UNFOLLOWED_COMPUTATION = (
    "export computes it from parameters where quantization can't compute it from "
    "quantized values instead: outside the forward of any of the model's modules "
    "(as in an entry point method), or within an operation that also reads an input"
)


def _storage_sources(model: torch.nn.Module) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Tensors a module made from parameter elements before export, such as
    a generation step's position tables, by storage: the parameter and the
    element of its storage at each of their storage elements.

    A module lists them in ``_cattorch_storage_sources``, mapping a tensor
    attribute's name to ``(parameter, element positions)``.
    """
    found: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for module in model.modules():
        for name, (parameter, positions) in getattr(
            module, "_cattorch_storage_sources", {},
        ).items():
            tensor = getattr(module, name, None)
            if isinstance(tensor, torch.Tensor) and tensor.numel() == positions.numel():
                found[tensor.untyped_storage().data_ptr()] = (parameter, positions)
    return found


def _parameter_elements(
    graph_nodes, values: dict, name: str,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``(parameter, the element of its storage at each position)`` of the
    graph value ``name``, when it only rearranges one parameter's elements.

    ``values`` holds the values of the graph's static nodes, parameters
    included.
    """
    nodes = list(graph_nodes)
    parameters = {
        value.untyped_storage().data_ptr(): value for value in values.values()
        if isinstance(value, torch.Tensor) and value.is_floating_point()
        and value.untyped_storage().data_ptr() != 0
    }

    class _Graph:
        pass

    graph = _Graph()
    graph.nodes = nodes  # type: ignore[attr-defined]
    found = _GraphProvenance(graph, parameters, values.get)._trace(name)
    if found is None or found[0] != "ids" or not isinstance(found[1], torch.Tensor):
        return None
    ids = found[1]
    if bool((ids < 0).any()) or not ids.numel():
        return None
    indices = (ids >> _POSITION_BITS).unique().tolist()
    if len(indices) != 1:
        return None
    parameter = list(parameters.values())[indices[0]]
    if values.get(name) is parameter:
        return None
    return parameter, (ids & ((1 << _POSITION_BITS) - 1)).contiguous()


def _report_provenance(
    report: QuantizationReport, recorder: _StaticSourceRecorder, model: torch.nn.Module,
) -> tuple[_GraphProvenance, dict[int, str]]:
    """The provenance of the graph's values in the parameters ``report``'s
    quantization saw, and the parameters' names, by storage."""
    names_module = _unwrapped(model)
    parameter_names: dict[int, str] = {}
    parameters: dict[int, torch.Tensor] = {}
    for name, parameter in names_module.named_parameters():
        pointer = parameter.untyped_storage().data_ptr()
        parameter_names.setdefault(pointer, name)
        parameters.setdefault(pointer, parameter)
    # The parameters quantization quantized, which a generation step reads
    # as constants of its own, and computed weights, stored as the tensors
    # quantization made of them.
    for pointer, tensor in (*report._parameters.items(), *report._computed.items()):
        parameters.setdefault(pointer, tensor)
    sources_of = {**report._copies, **_storage_sources(model)}
    for parameter, _ in sources_of.values():
        parameters.setdefault(parameter.untyped_storage().data_ptr(), parameter)
    provenance = _GraphProvenance(
        recorder.graph, parameters, recorder.resolve,
        {
            pointer: (parameter.untyped_storage().data_ptr(), positions)
            for pointer, (parameter, positions) in sources_of.items()
        },
    )
    return provenance, parameter_names


def _quantized_list_sources(
    report: QuantizationReport,
    lists: Mapping[str, torch.Tensor | None],
    *,
    recorder: _StaticSourceRecorder,
    model: torch.nn.Module,
    minimum: int,
    effective_ndims: Mapping[str, int],
) -> dict[str, int]:
    """For each matrix list smaller than ``minimum`` that holds values of a
    weight quantization quantized, the size of that weight, by key.

    ``min_quantized_values`` applies to a weight, as quantization applies
    it: a list storage reads part of a large weight from, such as one of
    the slices a model reads it in, holds quantized values, and storage
    decides it as it decides the whole weight (``StoredList`` size alone
    would keep it in float16 and lose the integer grid it is on).
    """
    sizes: dict[int, int] = {}
    for region in report._regions:
        sizes[region.pointer] = max(sizes.get(region.pointer, 0), region.numel)
    if not any(size >= minimum for size in sizes.values()):
        return {}
    provenance = None
    found: dict[str, int] = {}
    for key, tensor in lists.items():
        if (
            not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point()
            or tensor.numel() >= minimum or effective_ndims.get(key, tensor.ndim) < 2
        ):
            continue
        if provenance is None:
            provenance, _ = _report_provenance(report, recorder, model)
        masks, _ = provenance.elements(recorder.graph_values(key, tensor))
        provenance.traced.clear()
        size = max((sizes.get(pointer, 0) for pointer in masks), default=0)
        if size >= minimum:
            found[key] = size
    return found


def _storage_quantization_report(
    report: QuantizationReport,
    *,
    stored: dict,
    storage,
    effective_ndims: dict[str, int],
    recorder: _StaticSourceRecorder,
    model: torch.nn.Module,
) -> tuple[tuple[str, ...], QuantizationReport]:
    """Warnings and the report for what storage stored of quantized weights.

    ``stored`` is storage's own record of every list it stored
    (``StoredList``, by key), made as it stored them: the report says what
    it holds, not what storage would be expected to choose. Storage keeps a
    list in integers only when it is on the integer grid along its own last
    dimension, so quantized values it reads grouped another way, or a weight
    computed from parameters at export, are kept in float16. Each stored
    list is traced back through the graph to the parameter elements it
    holds, and every report entry then says how its values are stored.
    """
    if storage.precision not in {"int8", "int6", "int4"}:
        return _stored_quantization_report(report)
    provenance, parameter_names = _report_provenance(report, recorder, model)
    region_pointers = {region.pointer for region in report._regions}

    findings = _StorageFindings()
    derived: dict[tuple, list] = {}
    for key, item in stored.items():
        if item.values == 0:
            continue
        shape = torch.empty(item.shape, device="meta")
        sources = recorder.graph_values(key, shape)
        masks, from_parameters = provenance.elements(sources)
        # Traced values are of this list alone.
        provenance.traced.clear()
        integer = item.precision in ("int8", "int6", "int4")
        unquantized = {
            pointer: int(mask.sum()) for pointer, mask in masks.items()
            if pointer in report._unquantized
        }
        if unquantized and not integer and item.shared_with is None:
            total = sum(unquantized.values())
            for pointer, count in unquantized.items():
                name = report._unquantized[pointer]
                findings.unquantized[name] = (
                    findings.unquantized.get(name, 0) + round(item.values * count / total)
                )
        masks = {pointer: mask for pointer, mask in masks.items() if pointer in region_pointers}
        target = findings.integer if integer else findings.float16
        for pointer, mask in masks.items():
            previous = target.get(pointer)
            target[pointer] = mask.clone() if previous is None else previous | mask
        if integer:
            continue
        if masks:
            findings.contributions.append((masks, item.values, item.reason))
        ndim = effective_ndims.get(key, len(item.shape))
        if (
            from_parameters and not masks
            and item.values >= storage.min_quantized_values
            and _is_weight_matrix(shape, min(ndim, len(item.shape)))
        ):
            names = tuple(sorted(parameter_names[pointer] for pointer in from_parameters))
            entry = derived.setdefault((names, sources), [0, item.shape])
            entry[0] += item.values

    for (names, _), (values, shape) in derived.items():
        description = f"weight computed from {', '.join(names)}"
        previous_item = findings.derived.get(description)
        findings.derived[description] = TensorQuantizationReport(
            name=description,
            method="float16",
            bits=None,
            values=values + (previous_item.values if previous_item is not None else 0),
            calibration_rows=0,
            effective_group_size=None,
            fallback_reason=_UNFOLLOWED_COMPUTATION,
            sources=names,
        )
        findings.derived_warnings[description] = (
            f"{description} {shape} is stored as float16, not {storage.precision}: "
            f"{_UNFOLLOWED_COMPUTATION}"
        )
    return _stored_quantization_report(
        report, findings,
        storage_precision=storage.precision,
        min_quantized_values=storage.min_quantized_values,
    )
