"""A self-contained Scratch decoder of stored weights, to check the encoders against.

It was the first decoder; exports now use the shared, banked one
(``build_shared_unpack_program``). ``tests/test_storage.py`` decodes what
``encode_values`` and the quantized encoding write with this one, in the
emulator, and compares with ``rounded_values``.
"""

from __future__ import annotations

from typing import Literal

from cattorch.scratch.dsl import (
    Program, Statement, add, append, change_var, clear, div, eq, if_, item, lt, mathop, mod,
    mul, repeat, set_var, sub, var,
)
from cattorch.storage.codecs import (
    BASE92_ALPHABET, EncodedList, _encode_bytes, _quantized_bytes, encode_values, power_table,
    quantize_values,
)
from cattorch.storage.decoders import _base92_decoded_bytes, _consume_base92_digit, _decoded_value


def encode_quantized_values(
    values,
    precision: Literal["int8", "int6", "int4"],
    group_size: int = 64,
    scale_precision: Literal["float32", "float16"] = "float32",
) -> tuple[str, str]:
    """Encode centered quantized values and their group scales."""
    codes, scales = quantize_values(
        values, precision, group_size, scale_precision,
    )
    payload = _encode_bytes(_quantized_bytes(codes, precision))
    return payload, encode_values(scales, scale_precision)


def _emit_quantized_value(code, spec: EncodedList, *, guard: bool = False):
    assert spec.scale_list_name is not None
    center = 127 if spec.precision == "int8" else 7
    statements = (
        set_var("decode value", sub(code, center)),
        append(spec.name, mul(var("decode value"), var("decode scale"))),
        change_var("decode value count", 1),
        change_var("decode group offset", 1),
        if_(
            eq(var("decode group offset"), spec.group_size),
            (
                set_var("decode group offset", 0),
                change_var("decode scale index", 1),
                set_var(
                    "decode scale",
                    item(spec.scale_list_name, var("decode scale index")),
                ),
            ),
        ),
    )
    if guard:
        return (if_(lt(var("decode value count"), spec.value_count), statements),)
    return statements


def _emit_byte(byte, spec: EncodedList):
    if spec.precision == "int8":
        return _emit_quantized_value(byte, spec)
    if spec.precision == "int4":
        return (
            *_emit_quantized_value(mathop("floor", div(byte, 16)), spec),
            *_emit_quantized_value(
                mod(byte, 16),
                spec,
                guard=bool(spec.value_count and spec.value_count % 2),
            ),
        )

    byte_count = 4 if spec.precision == "float32" else 2
    return (
        set_var("decode bits", add(mul(var("decode bits"), 256), byte)),
        change_var("decode byte count", 1),
        if_(
            eq(var("decode byte count"), byte_count),
            (
                *_decoded_value(spec.precision),
                append(spec.name, var("decode value")),
                set_var("decode bits", 0),
                set_var("decode byte count", 0),
            ),
        ),
    )


def _decode_payload(spec: EncodedList):
    if not spec.payload:
        raise ValueError("Base92 payload is missing its padding header")
    padding = BASE92_ALPHABET.index(spec.payload[0])
    data_characters = len(spec.payload) - 1
    if data_characters % 16:
        raise ValueError("invalid Base92 payload length")
    groups = data_characters // 16
    decoded_bytes = _base92_decoded_bytes()
    parser: list[Statement] = [
        set_var("decode high", 0), set_var("decode low", 0),
    ]
    for offset in range(8):
        parser.extend(_consume_base92_digit(
            spec.payload_name, offset, "decode high",
        ))
    for offset in range(8, 16):
        parser.extend(_consume_base92_digit(
            spec.payload_name, offset, "decode low",
        ))
    parser.append(change_var("decode cursor", 16))
    group_body = list(parser)
    for byte in decoded_bytes:
        group_body.extend(_emit_byte(byte, spec))
    body = [
        set_var("decode cursor", 2),
        set_var("decode bits", 0),
        set_var("decode byte count", 0),
    ]
    if groups > 1:
        body.append(repeat(groups - 1, tuple(group_body)))
    if groups:
        body.extend(parser)
        for byte in decoded_bytes[:13 - padding]:
            body.extend(_emit_byte(byte, spec))
    elif padding:
        raise ValueError("empty Base92 payload has nonzero padding")
    return tuple(body)


def _decode_list(spec: EncodedList):
    if spec.precision not in {"int8", "int4"}:
        return _decode_payload(spec)
    if (
        spec.value_count is None
        or spec.group_size is None
        or spec.scale_list_name is None
        or spec.scale_payload_name is None
        or spec.scale_payload is None
    ):
        raise ValueError("quantized encoded lists require count, group, and scale metadata")
    scale_spec = EncodedList(
        spec.scale_list_name,
        spec.scale_payload_name,
        spec.scale_payload,
        spec.scale_precision,
    )
    return (
        *_decode_payload(scale_spec),
        set_var("decode value count", 0),
        set_var("decode group offset", 0),
        set_var("decode scale index", 1),
        set_var("decode scale", item(spec.scale_list_name, 1)),
        *_decode_payload(spec),
        clear(spec.scale_list_name),
    )


def build_unpack_program(specs: list[EncodedList]) -> Program:
    """Build a self-contained decoder of each list's Base92 ``payload``.

    Exports decode with ``build_shared_unpack_program`` and the shared
    decoder procedures. This one runs on its own and shares only the Base92
    digit reader and the float layout with them, so the storage tests check
    what the encoders write against it.
    """
    if any(spec.precision == "int6" for spec in specs):
        raise ValueError("int6 requires the shared production decoder")
    variables = (
        "decode cursor", "decode bits", "decode byte count",
        "decode high", "decode low", "decode digit",
        "decode sign", "decode exponent", "decode mantissa", "decode value",
        "decode value count", "decode group offset", "decode scale index",
        "decode scale",
        *(spec.payload_name for spec in specs),
        *(spec.scale_payload_name for spec in specs if spec.scale_payload_name),
    )
    lists = (
        "cattorch f32 powers", "cattorch f16 powers",
        *(spec.name for spec in specs),
        *(spec.scale_list_name for spec in specs if spec.scale_list_name),
    )
    variable_values = {spec.payload_name: spec.payload for spec in specs}
    variable_values.update({
        spec.scale_payload_name: spec.scale_payload
        for spec in specs
        if spec.scale_payload_name and spec.scale_payload is not None
    })
    return Program(
        "unpack_weights",
        variables=variables,
        variable_values=variable_values,
        lists=lists,
        list_values={
            "cattorch f32 powers": power_table("float32"),
            "cattorch f16 powers": power_table("float16"),
        },
        body=tuple(statement for spec in specs for statement in _decode_list(spec)),
    )
