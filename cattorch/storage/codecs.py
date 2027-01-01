"""Scratch-safe byte codecs for stored tensors: quantization grids, Base92 and Huffman coding."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch

from cattorch.util.validation import is_int


# Costume-name lookup in vanilla Scratch is case-sensitive even though its
# ordinary string and list comparisons are not. All 92 printable non-space
# ASCII characters other than JSON's quote and backslash are one-byte and need
# no escaping. Thirteen bytes fit in sixteen Base92 digits when represented as
# two exact 52-bit integers; the costumes continue to share one physical SVG.
BASE92_ALPHABET = "".join(
    chr(code) for code in range(33, 127) if chr(code) not in {'"', "\\"}
)
assert len(BASE92_ALPHABET) == 92 and len(set(BASE92_ALPHABET)) == 92
_BASE92_CODES: npt.NDArray[np.uint8] = np.frombuffer(BASE92_ALPHABET.encode("ascii"), dtype=np.uint8)


def encode_values(values, precision: Literal["float32", "float16"]) -> str:
    """Encode numeric values with the Scratch costume-name Base92 codec."""
    return _encode_bytes(_float_bytes(values, precision))


def _uint_bytes(values, precision: Literal["uint8", "uint16", "uint24"]) -> bytes:
    """Big-endian unsigned integers packed into 1, 2, or 3 bytes."""
    width = {"uint8": 1, "uint16": 2, "uint24": 3}[precision]
    array = np.asarray(values).reshape(-1)
    if array.size and (array.dtype.kind not in "biuf" or array.min() < 0
                       or array.max() >= 1 << (8 * width)
                       or (array.dtype.kind == "f" and not np.equal(array, np.floor(array)).all())):
        raise ValueError(f"values must be unsigned integers fitting {precision}")
    if width == 1:
        return array.astype(np.uint8).tobytes()
    if width == 2:
        return array.astype(">u2").tobytes()
    return array.astype(">u4").view(np.uint8).reshape(-1, 4)[:, 1:4].tobytes()


def _float_bytes(values, precision: Literal["float32", "float16"]) -> bytes:
    """Big-endian IEEE values, rounded to nearest even.

    Values past the format's range become infinities. A NaN keeps its sign;
    in float16 it is always the quiet NaN 0x7e00, as ``struct`` packs it.
    """
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if precision == "float16":
        nan = np.isnan(array)
        if nan.any():
            array = np.where(nan, np.copysign(np.nan, array), array)
    with np.errstate(over="ignore", invalid="ignore"):
        return array.astype(">f4" if precision == "float32" else ">f2").tobytes()


# Groups encoded per step, to bound the 64-bit temporaries for long payloads.
_BASE92_CHUNK_GROUPS = 1 << 16


def _encode_bytes(raw: bytes) -> str:
    """Encode bytes as one pad digit followed by 13-byte Base92 groups.

    Each group is two 52-bit halves of eight digits each.
    """
    padding = (-len(raw)) % 13
    data: npt.NDArray[np.uint8] = np.frombuffer(raw + bytes(padding), dtype=np.uint8).reshape(-1, 13)
    parts = [BASE92_ALPHABET[padding]]
    for start in range(0, len(data), _BASE92_CHUNK_GROUPS):
        chunk: npt.NDArray[np.uint64] = data[start:start + _BASE92_CHUNK_GROUPS].astype(np.uint64)
        high: npt.NDArray[np.uint64] = np.zeros(len(chunk), dtype=np.uint64)
        for column in range(7):
            high = (high << np.uint64(8)) | chunk[:, column]
        low = high & np.uint64(0xF)
        high >>= np.uint64(4)
        for column in range(7, 13):
            low = (low << np.uint64(8)) | chunk[:, column]
        digits: npt.NDArray[np.uint8] = np.empty((len(chunk), 16), dtype=np.uint8)
        for half, offset in ((high, 0), (low, 8)):
            for index in range(7, -1, -1):
                digits[:, offset + index] = half % np.uint64(92)
                half = half // np.uint64(92)
        parts.append(_BASE92_CODES[digits.reshape(-1)].tobytes().decode("ascii"))
    return "".join(parts)


def quantize_values(
    values,
    precision: Literal["int8", "int6", "int4"],
    group_size: int = 64,
    scale_precision: Literal["float32", "float16"] = "float32",
) -> tuple[list[int], list[float]]:
    """Return signed integer codes and float32 reconstruction scales."""
    codes, scales = _quantize_arrays(values, precision, group_size, scale_precision)
    return codes.tolist(), scales.tolist()


def _quantize_arrays(
    values,
    precision: Literal["int8", "int6", "int4"],
    group_size: int,
    scale_precision: Literal["float32", "float16"],
) -> tuple[np.ndarray, np.ndarray]:
    """``quantize_values`` as int64 codes and float64 scales."""
    if precision not in {"int8", "int6", "int4"}:
        raise ValueError("precision must be 'int8', 'int6', or 'int4'")
    if not is_int(group_size) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    if scale_precision not in {"float32", "float16"}:
        raise ValueError("scale_precision must be 'float32' or 'float16'")

    numbers = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(numbers).all():
        raise ValueError("integer weight quantization requires finite values")
    maximum_code = {"int8": 127, "int6": 31, "int4": 7}[precision]
    if not numbers.size:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    starts = np.arange(0, numbers.size, group_size)
    maxima = np.maximum.reduceat(np.abs(numbers), starts)
    scales = group_scales(maxima, maximum_code, scale_precision)
    overflow = ~np.isfinite(scales)
    if overflow.any():
        scale_guidance = (
            "use scale_precision='float32'"
            if scale_precision == "float16"
            else "rescale the tensor before export"
        )
        raise ValueError(
            f"quantization scale {float(maxima[overflow][0] / maximum_code)!r} is outside "
            f"the finite {scale_precision} range; {scale_guidance}"
        )
    codes = np.rint(numbers / np.repeat(scales, group_size)[:numbers.size])
    return np.clip(codes, -maximum_code, maximum_code).astype(np.int64), scales


def group_scales(
    maxima: np.ndarray,
    maximum_code: int,
    scale_precision: Literal["float32", "float16"],
) -> np.ndarray:
    """Each group's scale, as float64, from its largest absolute value.

    This is the one scale rule of integer storage: quantization rounds with
    it, the encoder encodes with it, and storage checks values against it.
    Storage only sees reconstructed values, so the rule is a fixed point:
    applied to a group reconstructed with its scale, it gives that scale
    back. The scale nearest ``maximum / maximum_code`` does, except when
    rounding it to the scale precision, which is coarse for subnormal
    scales, leaves the group's largest code below ``maximum_code`` and the
    scale derived from that code different. Such a group instead takes the
    largest representable scale below ``maximum / maximum_code``, whose
    largest code is ``maximum_code``. A group of zeros has scale 1; a group
    whose scale is below the smallest subnormal has the smallest one.
    Scales beyond the format's range are infinite, for the caller to reject.
    """
    dtype = np.float32 if scale_precision == "float32" else np.float16
    smallest = math.ldexp(1.0, -149 if scale_precision == "float32" else -24)
    maxima = np.asarray(maxima, dtype=np.float64)
    nonzero = maxima != 0
    ideal = np.where(nonzero, maxima / maximum_code, 1.0)
    with np.errstate(over="ignore"):
        scales = ideal.astype(dtype).astype(np.float64)
    scales[nonzero & (scales == 0)] = smallest
    finite = np.isfinite(scales)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        top = np.minimum(np.rint(maxima / scales), maximum_code)
        recovered = (top * scales / maximum_code).astype(dtype).astype(np.float64)
    recovered[(top > 0) & (recovered == 0)] = smallest
    inconsistent = nonzero & finite & (top > 0) & (recovered != scales)
    if inconsistent.any():
        below = ideal[inconsistent].astype(dtype)
        above = below.astype(np.float64) > ideal[inconsistent]
        below[above] = np.nextafter(below[above], dtype(0))
        scales[inconsistent] = np.maximum(below.astype(np.float64), smallest)
    return scales


def quantize_codebook_values(
    values, *, entries: int = 64, iterations: int = 32,
) -> tuple[list[int], list[float]]:
    """Deterministically fit a scalar k-means codebook to one logical tensor."""
    if entries != 64:
        raise ValueError("codebook storage currently requires exactly 64 entries")
    numbers = torch.as_tensor(list(values), dtype=torch.float64)
    if numbers.numel() == 0:
        return [], [0.0] * entries
    if not bool(torch.isfinite(numbers).all()):
        raise ValueError("codebook quantization requires finite values")

    sorted_values = numbers.sort().values
    positions = torch.linspace(
        0, sorted_values.numel() - 1, entries, dtype=torch.float64,
    ).round().to(torch.int64)
    centers = sorted_values[positions].clone()
    for _ in range(iterations):
        boundaries = (centers[:-1] + centers[1:]) / 2
        assignments = torch.bucketize(numbers, boundaries)
        sums = torch.zeros(entries, dtype=torch.float64)
        counts = torch.zeros(entries, dtype=torch.float64)
        sums.scatter_add_(0, assignments, numbers)
        counts.scatter_add_(0, assignments, torch.ones_like(numbers))
        updated = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
        updated = updated.sort().values
        if torch.equal(updated, centers):
            break
        centers = updated
    boundaries = (centers[:-1] + centers[1:]) / 2
    assignments = torch.bucketize(numbers, boundaries)
    return assignments.tolist(), centers.tolist()


def _quantized_bytes(
    codes, precision: Literal["int8", "int6", "int4"],
) -> bytes:
    """Pack centered integer codes before their common Base92 encoding."""
    maximum_code = {"int8": 127, "int6": 31, "int4": 7}.get(precision)
    if maximum_code is None:
        raise ValueError("precision must be 'int8', 'int6', or 'int4'")
    codes = np.asarray(codes, dtype=np.int64).reshape(-1)
    if codes.size and np.abs(codes).max() > maximum_code:
        raise ValueError(f"{precision} codes must lie in [{-maximum_code}, {maximum_code}]")
    centered = codes + maximum_code
    if precision == "int8":
        # Code 255 is deliberately unused. Centering removes a sign branch
        # from the Scratch startup decoder.
        return centered.astype(np.uint8).tobytes()
    if precision == "int6":
        # Four centered six-bit codes occupy three bytes. Continuous Base92
        # packing approaches 12 characters per 13 bytes while
        # sharing the faster costume decoder with every format.
        group = np.pad(centered, (0, -centered.size % 4), constant_values=31).reshape(-1, 4)
        packed = np.stack((
            group[:, 0] * 4 + group[:, 1] // 16,
            (group[:, 1] % 16) * 16 + group[:, 2] // 4,
            (group[:, 2] % 4) * 64 + group[:, 3],
        ), axis=1)
        return packed.astype(np.uint8).tobytes()[:math.ceil(codes.size * 6 / 8)]
    pair = np.pad(centered, (0, centered.size % 2), constant_values=7).reshape(-1, 2)
    return (pair[:, 0] * 16 + pair[:, 1]).astype(np.uint8).tobytes()


def integer_storage_bytes(
    counts, precision: Literal["int8", "int6", "int4"], group_size: int,
    scale_precision: Literal["float32", "float16"], *, groups: int | None = None,
) -> int:
    """The payload and scale bytes integer storage spends on one tensor.

    ``counts`` says how often each code occurs, the most negative first; for
    int8 and int6 only its total matters. The cost is what the encoder
    writes: packed codes (for int4, a Huffman stream with a code built for
    this tensor alone) and a scale per group, ``groups`` of them or one per
    ``group_size`` values. Base92 text grows every format by the same
    ratio, so this compares directly with two bytes per value for float16.
    """
    counts = np.asarray(counts, dtype=np.int64).reshape(-1)
    values = int(counts.sum())
    if groups is None:
        groups = math.ceil(values / group_size)
    scale_bytes = groups * (4 if scale_precision == "float32" else 2)
    if precision == "int8":
        return values + scale_bytes
    if precision == "int6":
        return math.ceil(values * 6 / 8) + scale_bytes
    frequencies = Counter({symbol: int(count) for symbol, count in enumerate(counts) if count})
    lengths = _length_limited_huffman_lengths(frequencies)
    bits = sum(frequencies[symbol] * length_ for symbol, length_ in lengths.items())
    return math.ceil(bits / 8) + scale_bytes


def _int4_symbols(spec: EncodedList):
    """Yield the centered unsigned q4 symbols stored by one encoded list."""
    if spec.precision != "int4" or spec.payload_bytes is None:
        raise ValueError("Huffman coding requires an int4 byte payload")
    remaining = spec.value_count
    if remaining is None:
        remaining = len(spec.payload_bytes) * 2
    for byte in spec.payload_bytes:
        if remaining <= 0:
            break
        yield byte // 16
        remaining -= 1
        if remaining:
            yield byte % 16
            remaining -= 1


def _length_limited_huffman_lengths(
    frequencies: Counter[int], *, maximum_bits: int = 8,
) -> dict[int, int]:
    """Return optimal prefix lengths for this tiny alphabet.

    A dynamic program chooses how many leaves to place at each depth. The q4
    alphabet has only fifteen live symbols, so this is both simpler and more
    auditable than a general package-merge implementation.
    """
    ordered = sorted(
        (symbol for symbol, count in frequencies.items() if count > 0),
        key=lambda symbol: (-frequencies[symbol], symbol),
    )
    if not ordered:
        return {}
    if len(ordered) == 1:
        return {ordered[0]: 1}
    if len(ordered) > 2**maximum_bits:
        raise ValueError("Huffman alphabet exceeds its maximum code length")
    weights = tuple(frequencies[symbol] for symbol in ordered)
    prefix = [0]
    for weight in weights:
        prefix.append(prefix[-1] + weight)

    @lru_cache(maxsize=None)
    def solve(depth: int, assigned: int, slots: int):
        remaining = len(ordered) - assigned
        if depth == maximum_bits:
            if remaining <= slots:
                return (depth * (prefix[-1] - prefix[assigned]), (remaining,))
            return None
        best: tuple[int, tuple[int, ...]] | None = None
        for leaves in range(min(slots, remaining) + 1):
            after = remaining - leaves
            local = depth * (prefix[assigned + leaves] - prefix[assigned])
            candidate: tuple[int, tuple[int, ...]]
            if after == 0:
                candidate = (local, (leaves,))
            else:
                next_slots = (slots - leaves) * 2
                maximum_leaves = next_slots * 2 ** (maximum_bits - depth - 1)
                if next_slots == 0 or after > maximum_leaves:
                    continue
                suffix = solve(depth + 1, assigned + leaves, next_slots)
                if suffix is None:
                    continue
                candidate = (local + suffix[0], (leaves, *suffix[1]))
            if best is None or candidate < best:
                best = candidate
        return best

    solution = solve(1, 0, 2)
    if solution is None:
        raise ValueError("could not construct a length-limited Huffman code")
    lengths = {}
    cursor = 0
    for depth, leaves in enumerate(solution[1], 1):
        for symbol in ordered[cursor:cursor + leaves]:
            lengths[symbol] = depth
        cursor += leaves
    if cursor != len(ordered):
        raise AssertionError("Huffman construction did not assign every symbol")
    return lengths


def _canonical_huffman_codes(lengths: dict[int, int]) -> dict[int, tuple[int, int]]:
    codes = {}
    code = 0
    previous_length = 0
    for symbol, bit_length in sorted(lengths.items(), key=lambda item: (item[1], item[0])):
        code <<= bit_length - previous_length
        codes[symbol] = (code, bit_length)
        code += 1
        previous_length = bit_length
    return codes


def _huffman_prefix_table(
    codes: dict[int, tuple[int, int]], *, lookup_bits: int = 8,
) -> bytes:
    table = bytearray(2**lookup_bits)
    for symbol, (code, bit_length) in codes.items():
        if bit_length > lookup_bits:
            raise ValueError("Huffman code exceeds the prefix table width")
        start = code << (lookup_bits - bit_length)
        stop = (code + 1) << (lookup_bits - bit_length)
        table[start:stop] = bytes([symbol * 16 + bit_length]) * (stop - start)
    return bytes(table)


def _encode_huffman_symbols(
    symbols, codes: dict[int, tuple[int, int]],
) -> bytes:
    encoded = bytearray()
    bits = 0
    bit_count = 0
    for symbol in symbols:
        code, length_ = codes[symbol]
        bits = (bits << length_) | code
        bit_count += length_
        while bit_count >= 8:
            bit_count -= 8
            encoded.append((bits >> bit_count) & 255)
            bits &= (1 << bit_count) - 1
    if bit_count:
        encoded.append(bits << (8 - bit_count))
    return bytes(encoded)


def rounded_values(
    values,
    precision: Literal["float32", "float16", "int8", "int6", "int4"],
    group_size: int = 64,
    scale_precision: Literal["float32", "float16"] = "float32",
):
    """Round values to the exact numbers represented by the selected format."""
    if precision == "float32" or precision == "float16":
        dtype = ">f4" if precision == "float32" else ">f2"
        return np.frombuffer(_float_bytes(values, precision), dtype=dtype).astype(np.float64).tolist()
    codes, scales = _quantize_arrays(values, precision, group_size, scale_precision)
    return (codes * np.repeat(scales, group_size)[:codes.size]).tolist()


def power_table(precision: Literal["float32", "float16"]) -> list[float]:
    """Return exact multipliers for reconstructing normal IEEE values."""
    if precision == "float32":
        mantissa_bits, bias, maximum = 23, 127, 254
    else:
        mantissa_bits, bias, maximum = 10, 15, 30
    return [
        math.ldexp(1.0, exponent - bias - mantissa_bits)
        for exponent in range(1, maximum + 1)
    ]


@dataclass(frozen=True)
class EncodedList:
    """One physical Scratch list and its startup payload."""

    name: str
    payload_name: str
    payload: str
    precision: Literal[
        "float32", "float16", "uint8", "uint16", "uint24", "int8", "int6", "int4",
    ]
    value_count: int | None = None
    group_size: int | None = None
    scale_list_name: str | None = None
    scale_payload_name: str | None = None
    scale_payload: str | None = None
    scale_precision: Literal["float32", "float16"] = "float32"
    payload_bytes: bytes | None = None
    scale_values: tuple[float, ...] = ()
