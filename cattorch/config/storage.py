"""Storage options: how a sprite stores its numeric tensors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class StorageConfig:
    """Control serialized numeric tensor storage.

    Compressed storage is the default. ``float16`` is explicitly lossy and is
    permitted with either exact or fast kernels. For integer formats, pass
    ``quantization=QuantizationConfig(bits=...)`` to ``transpile``.
    """

    compression: bool = True
    precision: Literal["float32", "float16"] = "float32"
    # Set only by ``quantized_storage`` from a QuantizationConfig.
    group_size: int = field(default=64, init=False, repr=False)
    min_quantized_values: int = field(default=16384, init=False, repr=False)
    scale_precision: Literal["float32", "float16"] = field(
        default="float32", init=False, repr=False,
    )
    # Every (integer precision, maximum group size) quantization may use,
    # with per-weight overrides; empty means ``(precision, group_size)``.
    integer_formats: tuple[tuple[str, int], ...] = field(
        default=(), init=False, repr=False,
    )

    def __post_init__(self):
        if not isinstance(self.compression, bool):
            raise TypeError("compression must be a bool")
        if self.precision in {"int8", "int6", "int4"}:
            raise ValueError(
                f"StorageConfig no longer takes precision={self.precision!r}; pass "
                f"quantization=QuantizationConfig(bits={self.precision[3:]}) instead"
            )
        if self.precision not in {"float32", "float16"}:
            raise ValueError("precision must be 'float32' or 'float16'")


def quantized_storage(storage: StorageConfig, quantization, report=None) -> StorageConfig:
    """The storage a ``QuantizationConfig`` implies: its integer format and groups.

    ``report``, the ``QuantizationReport`` of the export's quantization, adds
    the formats only it knows of, such as an output head's.
    """
    result = StorageConfig(compression=storage.compression)
    # Integer formats aren't a public StorageConfig option, so set them past
    # the frozen dataclass's validation.
    for name, value in (
        ("precision", quantization.precision),
        ("group_size", quantization.group_size),
        ("min_quantized_values", quantization.min_quantized_values),
        ("scale_precision", quantization.scale_precision),
        (
            "integer_formats",
            getattr(report, "_integer_formats", ()) or quantization._integer_formats(),
        ),
    ):
        object.__setattr__(result, name, value)
    return result
