"""The Scratch programs that decode stored tensors when a sprite initializes."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Literal, cast

from cattorch.scratch.dsl import (
    Program, Statement, add, append, call, change_var, clear, copy_list, costume_number, delete,
    div, eq, for_each, if_, if_else, item, length, letter, lt, mathop, mod, mul, repeat, set_var,
    string_length, sub, switch_costume, var,
)
from cattorch.scratch.sharding import SCRATCH_LIST_LIMIT
from cattorch.storage.codecs import (
    EncodedList, _canonical_huffman_codes, _encode_bytes, _encode_huffman_symbols,
    _huffman_prefix_table, _int4_symbols, _length_limited_huffman_lengths, encode_values,
)


def _decoded_value(precision):
    if precision == "float32":
        sign_divisor = 2**31
        exponent_divisor = 2**23
        exponent_modulus = 256
        maximum_exponent = 255
        hidden_bit = 2**23
        subnormal_scale = math.ldexp(1.0, -149)
        powers = "cattorch f32 powers"
    else:
        sign_divisor = 2**15
        exponent_divisor = 2**10
        exponent_modulus = 32
        maximum_exponent = 31
        hidden_bit = 2**10
        subnormal_scale = math.ldexp(1.0, -24)
        powers = "cattorch f16 powers"

    classify = (
        set_var("decode sign", mathop("floor", div(var("decode bits"), sign_divisor))),
        set_var(
            "decode exponent",
            mod(mathop("floor", div(var("decode bits"), exponent_divisor)), exponent_modulus),
        ),
        set_var("decode mantissa", mod(var("decode bits"), hidden_bit)),
        if_else(
            eq(var("decode exponent"), 0),
            (set_var("decode value", mul(var("decode mantissa"), subnormal_scale)),),
            (
                if_else(
                    eq(var("decode exponent"), maximum_exponent),
                    (
                        if_else(
                            eq(var("decode mantissa"), 0),
                            (set_var("decode value", div(1, 0)),),
                            (
                                # Applying a negative sign with multiplication
                                # would coerce NaN to zero in Scratch.
                                set_var("decode sign", 0),
                                set_var("decode value", div(0, 0)),
                            ),
                        ),
                    ),
                    (
                        set_var(
                            "decode value",
                            mul(
                                add(hidden_bit, var("decode mantissa")),
                                item(powers, var("decode exponent")),
                            ),
                        ),
                    ),
                ),
            ),
        ),
        if_(
            eq(var("decode sign"), 1),
            (set_var("decode value", mul(-1, var("decode value"))),),
        ),
    )
    return classify


def _consume_base92_digit(payload_name: str, offset: int | None, accumulator: str):
    cursor = var("decode cursor") if offset is None or offset == 0 else add(var("decode cursor"), offset)
    return (
        switch_costume(
            letter(var(payload_name), cursor),
        ),
        set_var("decode digit", sub(costume_number(), 1)),
        set_var(
            accumulator,
            add(mul(var(accumulator), 92), var("decode digit")),
        ),
    )


def _base92_decoded_bytes():
    return (
        mathop("floor", div(var("decode high"), 2**44)),
        mod(mathop("floor", div(var("decode high"), 2**36)), 256),
        mod(mathop("floor", div(var("decode high"), 2**28)), 256),
        mod(mathop("floor", div(var("decode high"), 2**20)), 256),
        mod(mathop("floor", div(var("decode high"), 2**12)), 256),
        mod(mathop("floor", div(var("decode high"), 2**4)), 256),
        add(
            mul(mod(var("decode high"), 16), 16),
            mathop("floor", div(var("decode low"), 2**48)),
        ),
        mod(mathop("floor", div(var("decode low"), 2**40)), 256),
        mod(mathop("floor", div(var("decode low"), 2**32)), 256),
        mod(mathop("floor", div(var("decode low"), 2**24)), 256),
        mod(mathop("floor", div(var("decode low"), 2**16)), 256),
        mod(mathop("floor", div(var("decode low"), 2**8)), 256),
        mod(var("decode low"), 256),
    )


_ACTIVE_PAYLOAD = "cattorch active payload"
_DECODED_BYTES = "cattorch decoded bytes"
_DECODED_VALUES = "cattorch decoded values"
_DECODED_SCALES = "cattorch decoded scales"
_HUFFMAN_TABLE = "cattorch huffman table"
_HUFFMAN_POWERS = "cattorch huffman powers"
_BYTE_DECODER = "cattorch decode costume base92 bytes"
SHARED_DECODER_PROCEDURES = frozenset((
    _BYTE_DECODER,
    *(
        f"cattorch decode {precision}"
        for precision in ("float32", "float16", "int8", "int6", "int4", "int4 huffman")
    ),
))


def _shared_base92_decoder() -> Program:
    """Decode the active costume-name Base92 payload into reusable bytes."""
    decoded_bytes = _base92_decoded_bytes()
    group: tuple[Statement, ...] = (
        set_var("decode high", 0),
        set_var("decode low", 0),
        repeat(8, (
            *_consume_base92_digit(_ACTIVE_PAYLOAD, None, "decode high"),
            change_var("decode cursor", 1),
        )),
        repeat(8, (
            *_consume_base92_digit(_ACTIVE_PAYLOAD, None, "decode low"),
            change_var("decode cursor", 1),
        )),
        *(append(_DECODED_BYTES, byte) for byte in decoded_bytes),
    )

    return Program(
        "shared_base92_decoder",
        variables=(
            _ACTIVE_PAYLOAD, "decode cursor", "decode padding",
            "decode high", "decode low", "decode digit", "decode raw length",
        ),
        lists=(_DECODED_BYTES,),
        body=(
            clear(_DECODED_BYTES),
            switch_costume(letter(var(_ACTIVE_PAYLOAD), 1)),
            set_var("decode padding", sub(costume_number(), 1)),
            set_var("decode cursor", 2),
            repeat(
                div(sub(string_length(var(_ACTIVE_PAYLOAD)), 1), 16),
                tuple(group),
            ),
            set_var(
                "decode raw length",
                sub(
                    mul(
                        13,
                        div(sub(string_length(var(_ACTIVE_PAYLOAD)), 1), 16),
                    ),
                    var("decode padding"),
                ),
            ),
            repeat(
                sub(length(_DECODED_BYTES), var("decode raw length")),
                (delete(_DECODED_BYTES, length(_DECODED_BYTES)),),
            ),
        ),
    )


def _shared_float_decoder(precision: Literal["float32", "float16"]) -> Program:
    byte_count = 4 if precision == "float32" else 2
    if precision == "float32":
        powers_list, min_exponent, max_exponent = "cattorch f32 powers", 1 - 127 - 23, 254
    else:
        powers_list, min_exponent, max_exponent = "cattorch f16 powers", 1 - 15 - 10, 30
    if max_exponent > SCRATCH_LIST_LIMIT:
        raise ValueError(
            f"list {f'_{powers_list}'!r} has {max_exponent:,} items, "
            f"which exceeds Scratch's limit of {SCRATCH_LIST_LIMIT:,}"
        )
    assemble = []
    for offset in range(byte_count):
        idx = add(var("decode cursor"), offset) if offset else var("decode cursor")
        assemble.append(set_var(
            "decode bits",
            add(
                mul(var("decode bits"), 256),
                item(_DECODED_BYTES, idx),
            ),
        ))
    init_powers = if_(
        lt(length(powers_list), max_exponent),
        (
            clear(powers_list),
            set_var("decode value", math.ldexp(1.0, min_exponent)),
            repeat(max_exponent, (
                append(powers_list, var("decode value")),
                set_var("decode value", mul(var("decode value"), 2)),
            )),
        ),
    )
    return Program(
        f"shared_{precision}_decoder",
        variables=(
            "decode cursor", "decode bits", "decode sign", "decode exponent",
            "decode mantissa", "decode value", "decode byte start",
            "decode byte length",
        ),
        lists=(_DECODED_BYTES, _DECODED_VALUES, powers_list),
        body=(
            init_powers,
            clear(_DECODED_VALUES),
            set_var("decode cursor", var("decode byte start")),
            repeat(
                mathop("floor", div(var("decode byte length"), byte_count)),
                (
                    set_var("decode bits", 0),
                    *assemble,
                    *_decoded_value(precision),
                    append(_DECODED_VALUES, var("decode value")),
                    change_var("decode cursor", byte_count),
                ),
            ),
        ),
    )


def _quant_append(code, *, track_count: bool = True):
    statements = [
        append(_DECODED_VALUES, mul(code, var("decode scale"))),
    ]
    if track_count:
        statements.append(change_var("decode value count", 1))
    statements.extend((
        change_var("decode group offset", 1),
        if_(
            eq(var("decode group offset"), var("decode group size")),
            (
                set_var("decode group offset", 0),
                change_var("decode scale index", 1),
                set_var("decode scale", item(_DECODED_SCALES, var("decode scale index"))),
            ),
        ),
    ))
    return tuple(statements)


def _shared_quant_decoder(
    precision: Literal["int8", "int6", "int4"],
) -> Program:
    setup = (
        clear(_DECODED_VALUES),
        set_var("decode cursor", var("decode byte start")),
        *((set_var("decode value count", 0),) if precision in ("int6", "int4") else ()),
        set_var("decode group offset", 0),
        set_var("decode scale index", var("decode scale start")),
        set_var("decode scale", item(_DECODED_SCALES, var("decode scale start"))),
    )
    extra_vars: tuple[str, ...] = ()
    if precision == "int8":
        loop = repeat(
            var("decode total values"),
            (
                *_quant_append(sub(item(_DECODED_BYTES, var("decode cursor")), 127), track_count=False),
                change_var("decode cursor", 1),
            ),
        )
        lists = (_DECODED_BYTES, _DECODED_VALUES, _DECODED_SCALES)
    elif precision == "int6":
        extra_vars = ("decode value count", "decode b0", "decode b1", "decode b2")
        first, second, third = var("decode b0"), var("decode b1"), var("decode b2")
        codes = (
            mathop("floor", div(first, 4)),
            add(mul(mod(first, 4), 16), mathop("floor", div(second, 16))),
            add(mul(mod(second, 16), 4), mathop("floor", div(third, 64))),
            mod(third, 64),
        )
        group: list[Statement] = [
            set_var("decode b0", item(_DECODED_BYTES, var("decode cursor"))),
            set_var("decode b1", item(_DECODED_BYTES, add(var("decode cursor"), 1))),
            set_var("decode b2", item(_DECODED_BYTES, add(var("decode cursor"), 2))),
        ]
        for code in codes:
            group.append(if_(
                lt(var("decode value count"), var("decode total values")),
                _quant_append(sub(code, 31)),
            ))
        group.append(change_var("decode cursor", 3))
        loop = repeat(
            mathop("ceiling", div(var("decode total values"), 4)),
            tuple(group),
        )
        lists = (_DECODED_BYTES, _DECODED_VALUES, _DECODED_SCALES)
    else:
        extra_vars = ("decode value count", "decode byte")
        first = _quant_append(sub(mathop(
            "floor", div(var("decode byte"), 16),
        ), 7))
        second = _quant_append(sub(
            mod(var("decode byte"), 16), 7,
        ))
        loop = repeat(
            mathop("ceiling", div(var("decode total values"), 2)),
            (
                set_var("decode byte", item(_DECODED_BYTES, var("decode cursor"))),
                *first,
                if_(lt(var("decode value count"), var("decode total values")), second),
                change_var("decode cursor", 1),
            ),
        )
        lists = (_DECODED_BYTES, _DECODED_VALUES, _DECODED_SCALES)
    return Program(
        f"shared_{precision}_decoder",
        variables=(
            _ACTIVE_PAYLOAD, "decode cursor", *extra_vars,
            "decode total values", "decode group offset", "decode group size",
            "decode scale index", "decode scale", "decode scale start",
            "decode byte start",
        ),
        lists=lists,
        body=(*setup, loop),
    )


def _shared_huffman_int4_decoder() -> Program:
    """Decode byte-aligned canonical q4 Huffman streams into float weights."""
    load_byte = (
        set_var(
            "huffman bits",
            add(
                mul(var("huffman bits"), 256),
                item(_DECODED_BYTES, var("decode cursor")),
            ),
        ),
        change_var("decode cursor", 1),
        change_var("huffman bit count", 8),
    )
    return Program(
        "shared_huffman_int4_decoder",
        variables=(
            "decode cursor", "decode byte start",
            "decode total values", "decode group offset", "decode group size",
            "decode scale index", "decode scale", "decode scale start",
            "huffman bits", "huffman bit count", "huffman prefix",
            "huffman entry", "huffman length",
        ),
        lists=(
            _DECODED_BYTES, _DECODED_VALUES, _DECODED_SCALES,
            _HUFFMAN_TABLE, _HUFFMAN_POWERS,
        ),
        list_values={_HUFFMAN_POWERS: [2**index for index in range(16)]},
        body=(
            clear(_DECODED_VALUES),
            set_var("decode cursor", var("decode byte start")),
            set_var("decode group offset", 0),
            set_var("decode scale index", var("decode scale start")),
            set_var("decode scale", item(_DECODED_SCALES, var("decode scale start"))),
            set_var("huffman bits", 0),
            set_var("huffman bit count", 0),
            repeat(
                var("decode total values"),
                (
                    if_(lt(var("huffman bit count"), 8), load_byte),
                    set_var(
                        "huffman prefix",
                        mathop("floor", div(
                            var("huffman bits"),
                            item(
                                _HUFFMAN_POWERS,
                                sub(var("huffman bit count"), 7),
                            ),
                        )),
                    ),
                    set_var(
                        "huffman entry",
                        item(_HUFFMAN_TABLE, add(var("huffman prefix"), 1)),
                    ),
                    set_var("huffman length", mod(var("huffman entry"), 16)),
                    *_quant_append(sub(
                        mathop("floor", div(var("huffman entry"), 16)), 7,
                    ), track_count=False),
                    change_var("huffman bit count", mul(-1, var("huffman length"))),
                    set_var(
                        "huffman bits",
                        mod(
                            var("huffman bits"),
                            item(
                                _HUFFMAN_POWERS,
                                add(var("huffman bit count"), 1),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )


_UINT_WIDTHS = {"uint8": 1, "uint16": 2, "uint24": 3}


def _shared_uint_decoder() -> Program:
    """Decode big-endian 1-, 2-, or 3-byte unsigned integers without power tables."""
    return Program(
        "shared_uint_decoder",
        variables=(
            "decode cursor", "decode byte start", "decode byte length",
            "decode byte width", "decode value",
        ),
        lists=(_DECODED_BYTES, _DECODED_VALUES),
        body=(
            clear(_DECODED_VALUES),
            set_var("decode cursor", var("decode byte start")),
            repeat(
                mathop("floor", div(var("decode byte length"), var("decode byte width"))),
                (
                    set_var("decode value", 0),
                    repeat(
                        var("decode byte width"),
                        (
                            set_var(
                                "decode value",
                                add(
                                    mul(var("decode value"), 256),
                                    item(_DECODED_BYTES, var("decode cursor")),
                                ),
                            ),
                            change_var("decode cursor", 1),
                        ),
                    ),
                    append(_DECODED_VALUES, var("decode value")),
                ),
            ),
        ),
    )


def build_decoder_programs(specs: list[EncodedList]) -> dict[str, Program]:
    """Return the shared startup procedures required by ``specs``."""
    precisions = {spec.precision for spec in specs}
    scale_precisions = {
        spec.scale_precision for spec in specs if spec.precision.startswith("int")
    }
    programs = {_BYTE_DECODER: _shared_base92_decoder()}
    for precision in sorted((precisions | scale_precisions) & {"float32", "float16"}):
        float_precision = cast(Literal["float32", "float16"], precision)
        programs[f"cattorch decode {precision}"] = _shared_float_decoder(float_precision)
    if precisions & set(_UINT_WIDTHS):
        programs["cattorch decode uint"] = _shared_uint_decoder()
    for precision in sorted(precisions & {"int8", "int6", "int4"}):
        integer_precision = cast(Literal["int8", "int6", "int4"], precision)
        programs[f"cattorch decode {precision}"] = _shared_quant_decoder(integer_precision)
    if "int4" in precisions:
        programs["cattorch decode int4 huffman"] = _shared_huffman_int4_decoder()
    return programs


def build_shared_unpack_program(specs: list[EncodedList]) -> Program:
    """Build the init program that decodes ``specs`` through the shared
    per-precision decoders, from each list's raw ``payload_bytes``."""
    if any(spec.payload_bytes is None for spec in specs):
        raise ValueError("shared unpacking needs every encoded list's payload_bytes")
    return _build_banked_unpack_program(specs)


def _huffman_bank(
    bank: list[EncodedList],
) -> tuple[dict[int, tuple[int, int]], list[bytes]]:
    """Return one bank's canonical codes and each tensor's byte-aligned stream."""
    frequencies: Counter[int] = Counter()
    for spec in bank:
        frequencies.update(_int4_symbols(spec))
    codes = _canonical_huffman_codes(_length_limited_huffman_lengths(frequencies))
    return codes, [_encode_huffman_symbols(_int4_symbols(spec), codes) for spec in bank]


def _fit_huffman_banks(
    banks: list[list[EncodedList]],
    encoded: dict[int, tuple[dict[int, tuple[int, int]], list[bytes]]],
) -> list[list[EncodedList]]:
    """Split int4 banks whose Huffman stream would overflow a Scratch list.

    Banks are sized by their 4-bit payloads. Byte-aligning each tensor's
    stream can make the Huffman form slightly longer, and Scratch silently
    drops appends past 200,000 items. A single tensor always fits, because a
    Huffman code built for it alone is never longer than fixed 4-bit codes.
    """
    fitted: list[list[EncodedList]] = []
    pending = list(reversed(banks))
    while pending:
        bank = pending.pop()
        codes, chunks = _huffman_bank(bank)
        if len(bank) > 1 and sum(len(chunk) for chunk in chunks) > SCRATCH_LIST_LIMIT:
            middle = len(bank) // 2
            pending.extend((bank[middle:], bank[:middle]))
            continue
        encoded[id(bank)] = (codes, chunks)
        fitted.append(bank)
    return fitted


@dataclass(frozen=True)
class _BankChunk:
    spec: EncodedList
    payload_bytes: bytes
    clear_first: bool = True


def _spec_bank_chunks(spec: EncodedList, integer_precisions: set[str]) -> list[_BankChunk]:
    """Split oversized float32/float16 payloads into bounded byte decode chunks."""
    assert spec.payload_bytes is not None
    weight_bytes = len(spec.payload_bytes)
    if spec.precision in integer_precisions:
        if weight_bytes > SCRATCH_LIST_LIMIT:
            raise ValueError(
                f"encoded list {spec.name!r} needs {weight_bytes} temporary "
                f"weight bytes, exceeding Scratch's {SCRATCH_LIST_LIMIT}-item limit"
            )
        return [_BankChunk(spec, spec.payload_bytes, clear_first=True)]

    byte_width = _UINT_WIDTHS.get(
        spec.precision, 4 if spec.precision == "float32" else 2,
    )
    if weight_bytes > SCRATCH_LIST_LIMIT * byte_width:
        raise ValueError(
            f"encoded list {spec.name!r} needs {weight_bytes} temporary "
            f"weight bytes, exceeding Scratch's {SCRATCH_LIST_LIMIT}-item value limit"
        )
    if weight_bytes <= SCRATCH_LIST_LIMIT:
        return [_BankChunk(spec, spec.payload_bytes, clear_first=True)]
    max_chunk = SCRATCH_LIST_LIMIT - (SCRATCH_LIST_LIMIT % byte_width)
    if max_chunk < byte_width:
        raise ValueError(
            f"encoded list {spec.name!r} needs {byte_width} temporary "
            f"weight bytes, exceeding Scratch's {SCRATCH_LIST_LIMIT}-item limit"
        )
    return [
        _BankChunk(
            spec,
            spec.payload_bytes[offset : offset + max_chunk],
            clear_first=(offset == 0),
        )
        for offset in range(0, weight_bytes, max_chunk)
    ]


def _build_banked_unpack_program(specs: list[EncodedList]) -> Program:
    """Decode jointly capped weight and quantization-scale banks.

    The Base92 decoder materializes bytes in a Scratch list. Vanilla Scratch
    silently ignores appends after 200,000 items, so neither a temporary byte
    stream nor a scale stream may exceed that limit. Oversized float32/float16
    weight payloads are chunked into aligned <=200,000-byte decode passes that
    append into the destination list, allowing single float lists up to 200,000
    values. Scales use bank-local offsets and are discarded before the next bank.
    Int4 banks use one canonical, length-limited Huffman table and byte-align each
    physical tensor so it can decode directly into its destination without a
    second oversized code list.
    """
    integer_precisions = {"int8", "int6", "int4"}
    body: list[Statement] = []
    payload_values: dict[str, str] = {}
    uses_uint = False
    for precision in ("float32", "float16", "uint8", "uint16", "uint24", "int8", "int6", "int4"):
        selected = [spec for spec in specs if spec.precision == precision]
        if not selected:
            continue
        banks: list[list[_BankChunk]] = []
        current: list[_BankChunk] = []
        current_weight_bytes = 0
        current_scale_bytes = {"float32": 0, "float16": 0}
        for spec in selected:
            assert spec.payload_bytes is not None
            scale_bytes = 0
            if spec.precision in integer_precisions:
                if spec.value_count is None or spec.group_size is None:
                    raise ValueError("quantized encoded lists require count and group metadata")
                expected_scales = math.ceil(spec.value_count / spec.group_size)
                if len(spec.scale_values) != expected_scales:
                    raise ValueError(
                        f"encoded list {spec.name!r} has {len(spec.scale_values)} "
                        f"scales, expected {expected_scales}"
                    )
                scale_bytes = len(spec.scale_values) * (
                    4 if spec.scale_precision == "float32" else 2
                )
            if scale_bytes > SCRATCH_LIST_LIMIT:
                raise ValueError(
                    f"encoded list {spec.name!r} needs {scale_bytes} temporary "
                    f"scale bytes, exceeding Scratch's {SCRATCH_LIST_LIMIT}-item limit"
                )
            for chunk in _spec_bank_chunks(spec, integer_precisions):
                weight_bytes = len(chunk.payload_bytes)
                exceeds_weight_bank = current_weight_bytes + weight_bytes > SCRATCH_LIST_LIMIT
                exceeds_scale_bank = (
                    spec.precision in integer_precisions
                    and current_scale_bytes[spec.scale_precision] + scale_bytes
                    > SCRATCH_LIST_LIMIT
                )
                if current and (exceeds_weight_bank or exceeds_scale_bank):
                    banks.append(current)
                    current = []
                    current_weight_bytes = 0
                    current_scale_bytes = {"float32": 0, "float16": 0}
                current.append(chunk)
                current_weight_bytes += weight_bytes
                if spec.precision in integer_precisions:
                    current_scale_bytes[spec.scale_precision] += scale_bytes
        if current:
            banks.append(current)
        huffman_banks: dict[int, tuple[dict[int, tuple[int, int]], list[bytes]]] = {}
        huffman_spec_banks: list[list[EncodedList]] = []
        if precision == "int4":
            huffman_spec_banks = _fit_huffman_banks(
                [[chunk.spec for chunk in bank] for bank in banks],
                huffman_banks,
            )
            banks = [
                [_BankChunk(spec, spec.payload_bytes or b"", True) for spec in spec_bank]
                for spec_bank in huffman_spec_banks
            ]

        for bank_index, bank in enumerate(banks, 1):
            suffix = f" {bank_index}" if len(banks) > 1 else ""
            scale_offsets: dict[int, int] = {}
            if precision in integer_precisions:
                body.append(clear(_DECODED_SCALES))
                scale_cursor = 1
                for scale_precision in ("float32", "float16"):
                    scale_specs = [
                        chunk.spec for chunk in bank
                        if chunk.spec.scale_precision == scale_precision
                    ]
                    if not scale_specs:
                        continue
                    scale_values: list[float] = []
                    for spec in scale_specs:
                        scale_offsets[id(spec)] = scale_cursor + len(scale_values)
                        scale_values.extend(spec.scale_values)
                    scale_name = (
                        f"cattorch {precision} {scale_precision} "
                        f"scale bank{suffix} payload"
                    )
                    payload_values[scale_name] = encode_values(
                        scale_values, scale_precision,
                    )
                    body.extend((
                        set_var(_ACTIVE_PAYLOAD, var(scale_name)),
                        call(_BYTE_DECODER),
                        set_var("decode byte start", 1),
                        set_var("decode byte length", length(_DECODED_BYTES)),
                        call(f"cattorch decode {scale_precision}"),
                        set_var("decode copy count", length(_DECODED_VALUES)),
                        for_each(
                            "decode copy index", var("decode copy count"),
                            (append(
                                _DECODED_SCALES,
                                item(_DECODED_VALUES, var("decode copy index")),
                            ),),
                        ),
                    ))
                    scale_cursor += len(scale_values)

            huffman_offsets: dict[int, int] = {}
            if precision == "int4":
                spec_bank = huffman_spec_banks[bank_index - 1]
                codes, chunks = huffman_banks[id(spec_bank)]
                table_name = f"cattorch int4 huffman bank{suffix} table"
                payload_values[table_name] = _encode_bytes(
                    _huffman_prefix_table(codes),
                )
                body.extend((
                    set_var(_ACTIVE_PAYLOAD, var(table_name)),
                    call(_BYTE_DECODER),
                    clear(_HUFFMAN_TABLE),
                    for_each(
                        "decode copy index", 256,
                        (append(
                            _HUFFMAN_TABLE,
                            item(_DECODED_BYTES, var("decode copy index")),
                        ),),
                    ),
                ))
                compressed_cursor = 1
                for spec, huffman_chunk in zip(spec_bank, chunks):
                    huffman_offsets[id(spec)] = compressed_cursor
                    compressed_cursor += len(huffman_chunk)
                raw = b"".join(chunks)
            else:
                raw = b"".join(chunk.payload_bytes for chunk in bank)

            payload_name = f"cattorch {precision} weight bank{suffix} payload"
            payload_values[payload_name] = _encode_bytes(raw)
            body.extend((
                set_var(_ACTIVE_PAYLOAD, var(payload_name)),
                call(_BYTE_DECODER),
            ))
            byte_offset = 1
            for chunk in bank:
                spec = chunk.spec
                body.extend((
                    set_var(
                        "decode byte start",
                        huffman_offsets.get(id(spec), byte_offset),
                    ),
                    set_var("decode byte length", len(chunk.payload_bytes)),
                ))
                if precision in integer_precisions:
                    body.extend((
                        set_var("decode scale start", scale_offsets[id(spec)]),
                        set_var("decode total values", spec.value_count or 0),
                        set_var("decode group size", spec.group_size or 1),
                        call(
                            "cattorch decode int4 huffman"
                            if precision == "int4"
                            else f"cattorch decode {precision}"
                        ),
                    ))
                elif precision in _UINT_WIDTHS:
                    uses_uint = True
                    body.extend((
                        set_var("decode byte width", _UINT_WIDTHS[precision]),
                        call("cattorch decode uint"),
                    ))
                else:
                    body.append(call(f"cattorch decode {precision}"))
                body.extend(copy_list(
                    _DECODED_VALUES,
                    spec.name,
                    "decode copy index",
                    clear_first=chunk.clear_first,
                ))
                byte_offset += len(chunk.payload_bytes)

    # Leave no copy of a payload behind: a saved project would store it.
    body.extend((
        clear(_DECODED_BYTES), clear(_DECODED_VALUES), clear(_DECODED_SCALES),
        clear(_HUFFMAN_TABLE), set_var(_ACTIVE_PAYLOAD, 0),
    ))
    return Program(
        "unpack_banked_weights",
        variables=(
            _ACTIVE_PAYLOAD, "decode copy index", "decode copy count", "decode total values",
            "decode group size", "decode byte start", "decode byte length",
            "decode scale start",
            *(("decode byte width",) if uses_uint else ()),
            *payload_values,
        ),
        variable_values=payload_values,
        lists=(
            _DECODED_BYTES, _DECODED_VALUES, _DECODED_SCALES, _HUFFMAN_TABLE,
            *(spec.name for spec in specs),
        ),
        body=tuple(body),
    )
