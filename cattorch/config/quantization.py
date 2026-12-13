"""Quantization options and the report of what quantization did."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, replace
from typing import Any, Iterable, Literal, Mapping, cast

import torch

from cattorch.util.validation import is_int


@dataclass(frozen=True)
class QuantizationOverride:
    """Quantization settings for the weights one ``QuantizationConfig.overrides``
    key selects.

    ``bits=None`` keeps the selected weights in float16, unquantized.
    ``method`` and ``group_size`` default to the config's own; ``method``
    can be ``"symmetric"`` within a GPTQ config, but ``"gptq"`` needs a
    GPTQ config, whose calibration data it uses.
    """

    bits: Literal[4, 6, 8] | None
    method: Literal["symmetric", "gptq"] | None = None
    group_size: int | None = None

    def __post_init__(self) -> None:
        if self.bits is not None and (isinstance(self.bits, bool) or self.bits not in {4, 6, 8}):
            raise ValueError("override bits must be 4, 6, 8, or None for float16")
        if self.method is not None and self.method not in {"symmetric", "gptq"}:
            raise ValueError("override method must be 'symmetric', 'gptq', or None")
        if self.group_size is not None and (
            isinstance(self.group_size, bool)
            or not isinstance(self.group_size, int)
            or self.group_size < 1
        ):
            raise ValueError("override group_size must be a positive integer or None")
        if self.bits is None and (self.method is not None or self.group_size is not None):
            raise ValueError("an override with bits=None keeps float16; it takes no method or group_size")


@dataclass(frozen=True)
class QuantizationConfig:
    """Configure lossy matrix-weight quantization during export.

    Quantized values are reconstructed during ``cattorch init``. The generated
    forward kernels continue to operate on ordinary Scratch numeric lists.
    ``group_size`` is a maximum: matrix groups are shortened to the largest
    divisor of the input width which does not exceed it.

    ``min_quantized_values`` leaves smaller eligible matrices in float16.
    GPTQ additionally uses ``damp_percent`` for positive Hessian diagonal
    damping, ``block_size`` for sequential compensation blocks, and
    ``min_calibration_rows`` before accepting captured statistics. An
    eligible matrix without compatible statistics falls back to symmetric
    quantization.

    ``overrides`` maps a module path or parameter name, as
    ``model.named_parameters()`` spells it, to other settings for the
    weights under it: bits (4, 6 or 8), ``None`` to keep them float16, or a
    ``QuantizationOverride``. The longest matching key wins. A weight read
    under several names, such as an embedding tied to the output head,
    takes the highest precision any of its names selects, and a weight
    computed from parameters the highest precision of its parameters.

    ``head_bits`` sets the output head of a generation export
    (``GenerationProgram``, ``RecurrentGenerationProgram``): the weights of
    the last matrix products that compute the logits, found by following
    the model's computation. ``"auto"`` stores it in int8 when ``bits`` is
    4 or 6, and in ``bits`` otherwise; 4, 6 or 8 store it in that many
    bits, and ``None`` keeps it float16. An override that selects the head
    under any of its names takes precedence. Other exports have no output
    head: they take the default ``"auto"`` and raise for any other value.
    """

    bits: Literal[4, 6, 8]
    method: Literal["symmetric", "gptq"] = "symmetric"
    group_size: int = 64
    scale_precision: Literal["float32", "float16"] = "float16"
    min_quantized_values: int = 16_384
    damp_percent: float = 0.01
    block_size: int = 128
    min_calibration_rows: int = 128
    overrides: Mapping[str, int | QuantizationOverride | None] = field(default_factory=dict)
    head_bits: Literal["auto", 4, 6, 8] | None = "auto"

    def __post_init__(self) -> None:
        if isinstance(self.bits, bool) or self.bits not in {4, 6, 8}:
            raise ValueError("bits must be 4, 6, or 8")
        if self.method not in {"symmetric", "gptq"}:
            raise ValueError("method must be 'symmetric' or 'gptq'")
        if (
            isinstance(self.group_size, bool)
            or not isinstance(self.group_size, int)
            or self.group_size < 1
        ):
            raise ValueError("group_size must be a positive integer")
        if self.scale_precision not in {"float32", "float16"}:
            raise ValueError("scale_precision must be 'float32' or 'float16'")
        for name in ("min_quantized_values", "block_size", "min_calibration_rows"):
            value = getattr(self, name)
            if not is_int(value) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.damp_percent, bool)
            or not isinstance(self.damp_percent, (int, float))
            or not math.isfinite(float(self.damp_percent))
            or self.damp_percent <= 0
        ):
            raise ValueError("damp_percent must be a positive finite number")
        if self.method != "gptq":
            for name, default in _gptq_defaults().items():
                if getattr(self, name) != default:
                    raise ValueError(
                        f"{name} applies to method='gptq'; a {self.method} config doesn't use it"
                    )
        if self.head_bits is not None and (
            isinstance(self.head_bits, bool) or self.head_bits not in {"auto", 4, 6, 8}
        ):
            raise ValueError("head_bits must be 'auto', 4, 6, 8, or None for float16")
        if not isinstance(self.overrides, Mapping):
            raise TypeError("overrides must be a mapping of names to settings")
        normalized: dict[str, QuantizationOverride] = {}
        for key, value in self.overrides.items():
            if not isinstance(key, str) or not key or key != key.strip(". "):
                raise ValueError(
                    f"quantization override key {key!r} must be a module path or "
                    "parameter name"
                )
            if value is None or is_int(value):
                value = QuantizationOverride(bits=cast(Literal[4, 6, 8] | None, value))
            elif not isinstance(value, QuantizationOverride):
                raise TypeError(
                    f"quantization override {key!r} must be bits (4, 6 or 8), None, "
                    "or a QuantizationOverride"
                )
            if value.method == "gptq" and self.method != "gptq":
                raise ValueError(
                    f"quantization override {key!r} uses method='gptq', which needs "
                    "a QuantizationConfig with method='gptq' and its calibration data"
                )
            normalized[key] = value
        object.__setattr__(self, "overrides", normalized)

    def __hash__(self) -> int:
        # The overrides are a dict; a config stays hashable, as before them.
        return hash(tuple(
            frozenset(cast(dict, value).items()) if name == "overrides" else value
            for name, value in vars(self).items()
        ))

    @property
    def precision(self) -> Literal["int4", "int6", "int8"]:
        return cast(
            Literal["int4", "int6", "int8"],
            {4: "int4", 6: "int6", 8: "int8"}[self.bits],
        )

    def _integer_formats(self) -> tuple[tuple[str, int], ...]:
        """Every (precision, maximum group size) the config may store."""
        formats: list[tuple[str, int]] = [(self.precision, self.group_size)]
        for override in cast(dict, self.overrides).values():
            if override.bits is not None:
                item = (f"int{override.bits}", override.group_size or self.group_size)
                if item not in formats:
                    formats.append(item)
        return tuple(formats)

    def _head_settings(
        self, names: Iterable[str], *, every_name: bool = True,
    ) -> _WeightSettings:
        """The settings for the output head, read under ``names``.

        An override that selects any of its names decides, as for any
        weight; otherwise ``head_bits`` does.
        """
        names = list(names)
        if any(
            name == key or name.startswith(f"{key}.")
            for name in names for key in cast(dict, self.overrides)
        ):
            return self._settings(names, every_name=every_name)
        bits = self.head_bits
        if bits == "auto":
            bits = 8 if self.bits < 8 else self.bits
        if bits == self.bits:
            return _WeightSettings(self.bits, self.method, self.group_size, None)
        return _WeightSettings(bits, self.method, self.group_size, HEAD_BITS)

    def _settings(self, names: Iterable[str], *, every_name: bool = True) -> _WeightSettings:
        """The settings for a weight read under ``names``.

        Each name takes its longest matching override key, or the config's
        own settings; the weight takes the highest precision among them.
        With ``every_name`` false, as for a weight computed from parameters
        and selected by any of their names, only names an override selects
        count, unless none is.
        """
        found: list[_WeightSettings] = []
        for name in names:
            keys = [
                key for key in cast(dict, self.overrides)
                if name == key or name.startswith(f"{key}.")
            ]
            if not keys:
                if every_name:
                    found.append(_WeightSettings(self.bits, self.method, self.group_size, None))
                continue
            key = max(keys, key=len)
            override = cast(dict, self.overrides)[key]
            found.append(_WeightSettings(
                override.bits,
                override.method or self.method,
                override.group_size or self.group_size,
                key,
            ))
        if not found:
            return _WeightSettings(self.bits, self.method, self.group_size, None)
        return max(
            found,
            key=lambda item: (
                16 if item.bits is None else item.bits, -item.group_size,
                item.method == "gptq", item.key is not None,
            ),
        )


def _gptq_defaults() -> dict[str, Any]:
    """The defaults of the settings only GPTQ uses."""
    return {
        item.name: item.default for item in fields(QuantizationConfig)
        if item.name in {"damp_percent", "block_size", "min_calibration_rows"}
    }


# The ``TensorQuantizationReport.override`` of an output head whose settings
# ``QuantizationConfig.head_bits`` chose.
HEAD_BITS = "head_bits"


@dataclass(frozen=True)
class _WeightSettings:
    """How one weight is quantized: ``bits`` None keeps it float16; ``key``
    is the override that chose these settings, if one did."""

    bits: int | None
    method: str
    group_size: int
    key: str | None

    def float16_reason(self) -> str:
        if self.key == HEAD_BITS:
            return "head_bits=None keeps the output head in float16"
        return f"override {self.key!r} keeps it in float16"

    def config(self, base: QuantizationConfig) -> QuantizationConfig:
        """``base`` with these settings, for one weight's quantization."""
        if (self.bits, self.method, self.group_size) == (base.bits, base.method, base.group_size):
            return base
        assert self.bits is not None
        # A weight a GPTQ config quantizes symmetrically doesn't use the
        # config's GPTQ settings, which a symmetric config refuses.
        gptq_settings = _gptq_defaults() if self.method != "gptq" else {}
        return replace(
            base, bits=cast(Literal[4, 6, 8], self.bits),
            method=cast(Literal["symmetric", "gptq"], self.method),
            group_size=self.group_size, overrides={}, **gptq_settings,
        )


@dataclass(frozen=True)
class TensorQuantizationReport:
    """Quantization decision for one parameter or parameter view.

    A weight computed from parameters names them in ``sources``; ``override``
    is the ``QuantizationConfig.overrides`` key whose settings it used, or
    ``"head_bits"`` for an output head whose settings ``head_bits`` chose.
    """

    name: str
    method: Literal["gptq", "symmetric", "float16"]
    bits: int | None
    values: int
    calibration_rows: int
    effective_group_size: int | None
    fallback_reason: str | None = None
    sources: tuple[str, ...] = ()
    override: str | None = None


@dataclass(frozen=True)
class QuantizationReport:
    """Structured summary of quantization performed for an export."""

    method: Literal["gptq", "symmetric"]
    bits: int
    calibration_batches: int
    calibration_rows: int
    quantized_values: int
    gptq_values: int
    symmetric_values: int
    tensors: tuple[TensorQuantizationReport, ...]
    # Where each quantized entry's values sit in its parameter, for export to
    # say how storage stored them. Neither they nor the rest below are part
    # of the public report.
    _regions: tuple[_Region, ...] = field(default=(), repr=False, compare=False)
    # What storage stored of the parameters in the exports that produced
    # this report (``_StorageFindings``), and the entries quantization made,
    # which ``_regions`` number, before storage's findings changed them.
    _stored: Any = field(default=None, repr=False, compare=False)
    _entries: tuple[TensorQuantizationReport, ...] | None = field(
        default=None, repr=False, compare=False,
    )
    # Weights computed from parameters, by storage, which regions may sit in.
    _computed: dict = field(default_factory=dict, repr=False, compare=False)
    # The parameters regions sit in, by storage.
    _parameters: dict = field(default_factory=dict, repr=False, compare=False)
    # Matrices quantization left as they are because export computes with
    # them before any input arrives, by storage, with their names.
    _unquantized: dict = field(default_factory=dict, repr=False, compare=False)
    # Copies of parameters, by storage: (the parameter, the element of its
    # storage at each of theirs). See ``_storage_sources``.
    _copies: dict = field(default_factory=dict, repr=False, compare=False)
    # Every (precision, maximum group size) the quantized weights use.
    _integer_formats: tuple = field(default=(), repr=False, compare=False)
    # What the observed uses read, as export stores a list of each:
    # (storage, offset, shape, strides, whether the list is the transpose).
    # Storage shares identical lists, and verify's reference reads what it
    # stores of them together (see ``verify._StoredUseMode``).
    _reads: tuple = field(default=(), repr=False, compare=False)


@dataclass(frozen=True)
class _StoredFloat16:
    """How many of one entry's values an export stored in float16, and why.

    ``only`` values are stored in float16 alone; ``copies`` are also stored
    in integers elsewhere, as when two uses read one region in different
    layouts.
    """

    only: int
    copies: int
    reason: str


@dataclass
class _StorageFindings:
    """What storage stored of the parameters, over every export so far.

    The entry points of one program are compiled one at a time, and each
    stores its own lists: a region one stores in integers and another as a
    float16 copy is stored both ways. Masks are of parameter storage
    elements, by parameter storage; ``contributions`` are ``(masks, values
    held, why storage kept it in float)`` of each float16 list (see
    ``StoredList.reason``); ``derived`` are float16 weights computed from
    parameters at export, by name.
    """

    float16: dict[int, torch.Tensor] = field(default_factory=dict)
    integer: dict[int, torch.Tensor] = field(default_factory=dict)
    contributions: list[tuple[dict[int, torch.Tensor], int, str | None]] = field(
        default_factory=list,
    )
    derived: dict[str, TensorQuantizationReport] = field(default_factory=dict)
    derived_warnings: dict[str, str] = field(default_factory=dict)
    # Values of unquantized matrices stored as they are, by name.
    unquantized: dict[str, int] = field(default_factory=dict)

    def merged(self, other: _StorageFindings) -> _StorageFindings:
        def union(first, second):
            result = dict(first)
            for pointer, mask in second.items():
                previous = result.get(pointer)
                result[pointer] = mask if previous is None else previous | mask
            return result

        return _StorageFindings(
            float16=union(self.float16, other.float16),
            integer=union(self.integer, other.integer),
            contributions=[*self.contributions, *other.contributions],
            derived={**other.derived, **self.derived},
            derived_warnings={**other.derived_warnings, **self.derived_warnings},
            unquantized={
                name: max(self.unquantized.get(name, 0), other.unquantized.get(name, 0))
                for name in {**self.unquantized, **other.unquantized}
            },
        )


# Why integer storage keeps a floating list in float (``StoredList.reason``,
# decided by ``static_storage._static_storage_decision``).
STORED_AS_VECTOR = "vector"
STORED_BELOW_MINIMUM = "below minimum"
STORED_OFF_GRID = "off grid"
# An off-grid list holding values of several report entries.
_STORED_MIXED = "mixed"
# What that means for quantized values the list holds.
_FLOAT_STORAGE_REASONS: dict[str | None, str] = {
    STORED_OFF_GRID: (
        "storage reads the values in groups along a different axis than they were "
        "quantized in"
    ),
    STORED_BELOW_MINIMUM: (
        "storage reads them from a list of fewer than min_quantized_values={minimum} "
        "values, which it keeps in float16"
    ),
    _STORED_MIXED: (
        "storage reads them from a list that also holds values quantized in other "
        "groups, and no integer encoding of the whole list reproduces both, so it keeps "
        "the list in float16"
    ),
    STORED_AS_VECTOR: "storage reads them as a vector, which it keeps in float16",
    None: "storage keeps the list that holds them in float16",
}


def effective_group_size(width: int, maximum: int) -> int:
    """Return the largest divisor of ``width`` no greater than ``maximum``."""
    if width < 1:
        raise ValueError("matrix width must be positive")
    for candidate in range(min(width, maximum), 0, -1):
        if width % candidate == 0:
            return candidate
    return 1


@dataclass(frozen=True)
class _Region:
    """Where one report entry's values sit in its parameter's storage.

    ``views`` are ``(offset, shape, strides)`` of the elements the entry
    covers; with ``remaining``, it covers the elements of those views that
    no other region of the parameter covers.
    """

    entry: int
    pointer: int
    numel: int
    views: tuple[tuple[int, tuple[int, ...], tuple[int, ...]], ...]
    remaining: bool = False
