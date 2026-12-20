"""Equivalence checks for compiler rewrites and storage transformations."""
import math

import pytest
import torch
from hypothesis import given, strategies as st

from cattorch.scratch import dsl, sharding
from cattorch.scratch.block_combiner import _merge_slots
from cattorch.scratch.emulator import ScratchEmulator
from cattorch.storage.codecs import _uint_bytes
from cattorch.storage.static import _build_interleave_program, _interleave_static_values


def run(sprite):
    emulator = ScratchEmulator(sprite)
    emulator.run()
    return emulator


@given(st.integers(0, 20), st.integers(0, 5), st.booleans())
def test_loop_equivalence(count, delta, observe):
    def evaluate(optimize):
        program = dsl.Program(
            "loop", variables=("i",), lists=("out",), optimize_loops=optimize,
            body=(
                dsl.set_var("i", 0),
                dsl.repeat(count, (
                    dsl.change_var("i", 1),
                    dsl.append("out", dsl.add(dsl.var("i"), delta)),
                )),
                *((dsl.append("out", dsl.var("i")),) if observe else ()),
            ),
        )
        return run(program.compile()).lists["out"]
    assert evaluate(True) == evaluate(False)


@given(st.integers(2, 9), st.integers(-1, 1), st.integers(1, 3))
def test_shards_match_original(limit, delta, multiple):
    size = limit * multiple + delta
    initial = list(range(1, size + 1))
    program = dsl.Program(
        "shards", lists=("x", "out"), list_values={"x": initial},
        body=(
            dsl.append("x", 87), dsl.append("out", dsl.item("x", "last")),
            dsl.replace("x", size, 99), dsl.append("out", dsl.item("x", size)),
            dsl.delete("x", dsl.length("x")), dsl.append("out", dsl.item("x", "last")),
        ),
    )
    sprite = program.compile()
    layouts = sharding.shard_sprite_lists(sprite, {"x": size + 1}, limits={"x": limit})
    expected, actual = run(program.compile()), run(sprite)
    assert actual.lists["out"] == expected.lists["out"]
    assert [v for part in layouts["x"].shards for v in actual.lists[part.name]] == initial[:-1] + [99]


def test_sharded_text_and_unsafe_rewrites():
    def split(command):
        sprite = dsl.Program("text", lists=("x", "out"), list_values={"x": ["a", "b", "c"]},
                             body=(command,)).compile()
        sharding.shard_sprite_lists(sprite, {}, limits={"x": 2})
        return sprite

    assert run(split(dsl.append("out", dsl.item("x", 3)))).lists["out"] == ["c"]
    with pytest.raises(NotImplementedError, match="stable"):
        split(dsl.append("out", dsl.item("x", dsl.random(1, 3))))
    with pytest.raises(NotImplementedError, match="tail"):
        split(dsl.delete("x", 1))


@given(st.integers(1, 8), st.integers(0, 4), st.integers(0, 4))
def test_runtime_interleave_matches_storage(inner, start, tail):
    segments = ((start, 4, inner),)
    values = list(range(start + 4 * inner + tail))
    program = _build_interleave_program([("W", segments)])
    emulator = ScratchEmulator(program.compile())
    emulator.lists["W"] = values.copy()
    emulator.run()
    assert emulator.lists["W"] == _interleave_static_values(values, segments)


@given(st.sampled_from([8, 16, 24]), st.lists(st.integers(0, 255), max_size=30))
def test_integer_codec_boundaries(bits, values):
    precision = f"uint{bits}"
    values = [*values, (1 << bits) - 1]
    assert _uint_bytes(values, precision) == b"".join(v.to_bytes(bits // 8, "big") for v in values)
    for bad in (-1, 1 << bits, 1.5, math.nan):
        with pytest.raises(ValueError):
            _uint_bytes([bad], precision)


@given(st.integers(2, 10))
def test_local_names_remain_distinct(suffix):
    slots, _ = _merge_slots({"a": ["_x", []], "b": [f"_x_{suffix}", []]}, {"a": ["_x", []]})
    assert len({name for name, _ in slots.values()}) == 3


@pytest.mark.parametrize("module", [torch.nn.Linear(8, 8), torch.nn.Conv2d(8, 8, 3)])
def test_half_svd_preserves_dtype(module):
    from cattorch.models.compression import _factor_conv, _factor_linear

    factor = _factor_linear if isinstance(module, torch.nn.Linear) else _factor_conv
    assert all(p.dtype == torch.float16 for p in factor(module.half(), 2).parameters())


def test_pruning_preserves_tied_weights():
    from cattorch import CompressionConfig, LayerCompressionConfig
    from cattorch.models.compression import prepare_compressed_model

    model = torch.nn.Sequential(torch.nn.Embedding(8, 8), torch.nn.Linear(8, 8))
    model[1].weight = model[0].weight
    with pytest.warns(UserWarning, match="shared"):
        result = prepare_compressed_model(
            model, CompressionConfig(layers=LayerCompressionConfig(block_pruning=0.5)),
        )
    assert result[0].weight is result[1].weight
    assert torch.equal(result[0].weight, model[0].weight)


def test_folded_byte_token_merge_uses_scanned_id():
    from types import SimpleNamespace
    from cattorch.tokenizer.sentencepiece_bpe import SentencePieceBPETokenizer
    from cattorch.tokenizer.added import _Matching, _reference_ids

    tokenizer = SimpleNamespace(
        unknown_id=None, _special_ids=set(), scratch_casefold=True,
        processor=SimpleNamespace(
            is_byte=lambda i: i < 2, id_to_piece=lambda i: ("<0x51>", "<0x71>")[i],
            get_score=lambda i: float(i),
        ),
    )
    chars, ids, _, keys, merged = SentencePieceBPETokenizer._tables(tokenizer, ["Q", "q", "a", "qa"])
    assert (chars, ids, keys, merged) == (["q", "a"], [1, 2], [6], [3])
    matching = _Matching(tuple(chars), tuple(ids), (), ())
    assert _reference_ids("qa", matching, None, [(1, 2, 3), (1, 2, 4)]) == [3]


def test_nan_in_later_benchmark_output():
    from cattorch.projects.benchmark_analysis import _compare_outputs

    targets = {f"case {label}": {"lists": {"out": ["output", [0, value]]}}
               for label, value in (("a", 1.), ("b", math.nan))}
    assert _compare_outputs("case", 1, 1, targets, {}, "a", "b")["output_max_abs_error"] == math.inf


def test_callable_huggingface_gate():
    from cattorch.models.huggingface import _HuggingFaceGate

    class Gate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.act_fn = torch.nn.functional.silu

        def _apply_gate(self, x):
            return self.act_fn(x)

    x = torch.randn(3)
    torch.testing.assert_close(_HuggingFaceGate(Gate())(x), torch.nn.functional.silu(x))


@pytest.mark.parametrize("command, expected", [
    (dsl.clear("x"), []),
    (dsl.append("x", 4), [1, 2, 3, 4]),
    (dsl.replace("x", "last", 8), [1, 2, 8]),
    (dsl.delete("x", "last"), [1, 2]),
])
def test_sharded_root_commands(command, expected):
    program = dsl.Program("command", lists=("x",), list_values={"x": [1, 2, 3]}, body=(command,))
    sprite = program.compile()
    layout = sharding.shard_sprite_lists(sprite, {"x": 4}, limits={"x": 2})["x"]
    assert sum(bool(b.get("topLevel")) for b in sprite["blocks"].values()) == 1
    emulator = run(sprite)
    assert [v for shard in layout.shards for v in emulator.lists[shard.name]] == expected


def test_zero_quantization_values_have_no_cost_per_value():
    from cattorch import QuantizationConfig
    from cattorch.storage.quantization import _float16_reason
    assert _float16_reason(QuantizationConfig(bits=8), 64, 0) is None


def test_sharded_contains_rejects_non_shadow_reporter():
    sprite = {
        "isStage": False,
        "name": "S",
        "variables": {"v": ["out", 0]},
        "lists": {"L": ["L", [1, 2, 3]]},
        "broadcasts": {},
        "costumes": [],
        "sounds": [],
        "blocks": {
            "hat": {"opcode": "event_whenflagclicked", "next": "set", "parent": None, "inputs": {}, "fields": {}, "topLevel": True},
            "set": {"opcode": "data_setvariableto", "next": None, "parent": "hat", "inputs": {"VALUE": [2, "c"]}, "fields": {"VARIABLE": ["out", "v"]}},
            "c": {"opcode": "data_listcontainsitem", "next": None, "parent": "set", "inputs": {"ITEM": [1, "rnd"]}, "fields": {"LIST": ["L", "L"]}},
            "rnd": {"opcode": "operator_random", "next": None, "parent": "c", "inputs": {"FROM": [1, [4, "1"]], "TO": [1, [4, "2"]]}, "fields": {}},
        },
    }
    with pytest.raises(NotImplementedError, match="literal search value"):
        sharding.shard_sprite_lists(sprite, {"L": 4}, limits={"L": 2})
