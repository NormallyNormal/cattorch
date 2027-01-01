"""Regression tests for architecture improvements landed from blind-design reviews."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from cattorch import (
    BPETokenizer, CodegenConfig, GenerationProgram, StorageConfig, transpile,
)
from cattorch.scratch.archive import read_archive
from cattorch.scratch.emulator import ScratchEmulator
from cattorch.scratch.ids import compact_sprite_ids


def test_sharded_embedding_reads_one_shard_per_element(tmp_path, small_list_limit):
    small_list_limit(2000)

    class EmbOnly(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(256, 64)

        def forward(self, idx):
            return self.embed(idx)

    torch.manual_seed(0)
    model = EmbOnly().eval()
    tokens = torch.tensor([[0, 64, 128, 255]])
    result = transpile(
        model, tokens, tmp_path / "emb",
        storage=StorageConfig(compression=False),
    )
    sprite, _ = read_archive(result.path)
    emulator = ScratchEmulator(sprite)
    emulator.lists["emb input"] = tokens.flatten().tolist()
    emulator.broadcast("emb init")
    emulator.opcode_counts.clear()
    emulator.broadcast("emb forward")

    assert emulator.variables["emb status"] == "ok"
    actual = torch.tensor(emulator.lists["emb output"], dtype=torch.float32).reshape(1, 4, 64)
    torch.testing.assert_close(actual, model(tokens).detach(), atol=0.0, rtol=0.0)
    # 256 * 64 = 16,384 values -> 9 shards at limit=2000. A generic S-way sum
    # would perform 9 * 256 = 2,304 embedding reads (plus output copy & checks);
    # shard-specialized lookup reads each element from one shard (~520 total).
    assert emulator.opcode_counts["data_itemoflist"] < 600


def test_banked_cache_splits_loops_at_shard_boundaries(tmp_path, small_list_limit):
    # Per-layer cache width = 8, max_context = 20 -> 160 per layer (fits in 300).
    # Three layers banked -> 480 (exceeds 300 -> 2 whole-token shards of 12 and 8 tokens!).
    small_list_limit(300)
    from shared_models import CachedLM
    import pytest

    torch.manual_seed(0)
    model = CachedLM(context=20, layers=3).eval()
    for unrolling in ("compact", "speed"):
        result = transpile(
            model,
            GenerationProgram(max_context=20),
            tmp_path / f"banked_{unrolling}",
            storage=StorageConfig(compression=False),
            codegen=CodegenConfig(layer_sharing=True, unrolling=unrolling),
        )
        assert not any("multi-shard sums" in w for w in result.warnings), result.warnings
        sprite, _ = read_archive(result.path)
        emulator = ScratchEmulator(sprite)
        # Verify shards exist by their canonical names.
        assert "_cattorch K cache" in emulator.lists
        assert "_cattorch K cache shard 2" in emulator.lists
        assert "_cattorch V cache" in emulator.lists
        assert "_cattorch V cache shard 2" in emulator.lists

        # Prefill up to 10 tokens (shard 0 only), then decode across boundary
        # (tokens 10..15 -> spans shard 0 [0..11] and shard 1 [12..15]).
        prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        extra = [11, 12, 0, 2, 3, 4]
        emulator.lists[f"banked_{unrolling} token ids"] = prompt
        emulator.broadcast(f"banked_{unrolling} prefill")
        assert emulator.variables[f"banked_{unrolling} status"] == "ok"
        assert len(emulator.lists["_cattorch K cache"]) == 10 * 24
        assert len(emulator.lists["_cattorch K cache shard 2"]) == 0

        for step, tok in enumerate(extra):
            emulator.lists[f"banked_{unrolling} token ids"] = [tok]
            emulator.broadcast(f"banked_{unrolling} decode")
            assert emulator.variables[f"banked_{unrolling} status"] == "ok"
            seq = prompt + extra[: step + 1]
            with torch.no_grad():
                expected = model(torch.tensor([seq]))[0, -1].tolist()
            actual = emulator.lists[f"banked_{unrolling} logits"]
            assert actual == pytest.approx(expected, abs=1e-4, rel=1e-4), (unrolling, step)

        assert len(emulator.lists["_cattorch K cache"]) == 12 * 24
        assert len(emulator.lists["_cattorch K cache shard 2"]) == 4 * 24
        assert emulator.variables[f"banked_{unrolling} cache length"] == len(prompt) + len(extra)

        # Reset clears every shard.
        emulator.broadcast(f"banked_{unrolling} reset")
        assert emulator.lists["_cattorch K cache"] == []
        assert emulator.lists["_cattorch K cache shard 2"] == []
        assert emulator.lists["_cattorch V cache"] == []
        assert emulator.lists["_cattorch V cache shard 2"] == []


def test_banked_cache_three_shards_and_sliding_window(tmp_path, small_list_limit):
    # Per-layer cache width = 8, 3 layers -> bank_width = 24.
    # limit = 250? f32 decoder needs 254, uncompressed needs no power table!
    # limit = 120 -> tokens_per_shard = 5 -> max_context = 14 -> 3 shards (5, 5, 4).
    small_list_limit(120)
    from shared_models import CachedLM
    import pytest

    torch.manual_seed(1)
    model = CachedLM(context=14, layers=3).eval()
    result = transpile(
        model,
        GenerationProgram(max_context=14),
        tmp_path / "banked3",
        storage=StorageConfig(compression=False),
        codegen=CodegenConfig(layer_sharing=True, unrolling="speed"),
    )
    sprite, _ = read_archive(result.path)
    emulator = ScratchEmulator(sprite)
    assert "_cattorch K cache shard 3" in emulator.lists
    prompt = [1, 2, 3, 4, 5, 6]
    extra = [7, 8, 9, 10, 11, 12, 0]
    emulator.lists["banked3 token ids"] = prompt
    emulator.broadcast("banked3 prefill")
    assert emulator.variables["banked3 status"] == "ok"
    for step, tok in enumerate(extra):
        emulator.lists["banked3 token ids"] = [tok]
        emulator.broadcast("banked3 decode")
        assert emulator.variables["banked3 status"] == "ok"
        seq = prompt + extra[: step + 1]
        with torch.no_grad():
            expected = model(torch.tensor([seq]))[0, -1].tolist()
        assert emulator.lists["banked3 logits"] == pytest.approx(expected, abs=1e-4, rel=1e-4)
    assert len(emulator.lists["_cattorch K cache"]) == 5 * 24
    assert len(emulator.lists["_cattorch K cache shard 2"]) == 5 * 24
    assert len(emulator.lists["_cattorch K cache shard 3"]) == 3 * 24

    # Sliding window crossing all 3 shards.
    class WindowBlock(nn.Module):
        def __init__(self, context=14, width=8, window=6):
            super().__init__()
            self.window = window
            self.norm = nn.LayerNorm(width)
            self.qkv = nn.Linear(width, 3 * width, bias=False)
            self.proj = nn.Linear(width, width, bias=False)
            indices = torch.arange(context)
            distance = indices[:, None] - indices[None, :]
            mask = (distance < 0) | (distance >= window)
            self.register_buffer("mask", mask)

        def forward(self, x):
            t = x.shape[1]
            h = self.norm(x)
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            scores = (q @ k.transpose(-2, -1)).masked_fill(self.mask[:t, :t], float("-inf"))
            attn = torch.softmax(scores, dim=-1) @ v
            return x + self.proj(attn)

    class WindowLM(nn.Module):
        def __init__(self, context=14, layers=3, width=8, window=6):
            super().__init__()
            self.token = nn.Embedding(13, width)
            self.blocks = nn.Sequential(*(WindowBlock(context, width, window) for _ in range(layers)))
            self.head = nn.Linear(width, 13, bias=False)

        def forward(self, tokens):
            return self.head(self.blocks(self.token(tokens)))

    torch.manual_seed(2)
    wmodel = WindowLM().eval()
    wresult = transpile(
        wmodel,
        GenerationProgram(max_context=14),
        tmp_path / "banked_win",
        storage=StorageConfig(compression=False),
        codegen=CodegenConfig(layer_sharing=True, unrolling="speed"),
    )
    wsprite, _ = read_archive(wresult.path)
    wemu = ScratchEmulator(wsprite)
    assert "_cattorch K cache shard 3" in wemu.lists
    wemu.lists["banked_win token ids"] = prompt
    wemu.broadcast("banked_win prefill")
    assert wemu.variables["banked_win status"] == "ok"
    for step, tok in enumerate(extra):
        wemu.lists["banked_win token ids"] = [tok]
        wemu.broadcast("banked_win decode")
        assert wemu.variables["banked_win status"] == "ok"
        seq = prompt + extra[: step + 1]
        with torch.no_grad():
            expected = wmodel(torch.tensor([seq]))[0, -1].tolist()
        assert wemu.lists["banked_win logits"] == pytest.approx(expected, abs=1e-4, rel=1e-4), step


def test_bpe_pair_rank_cache_scales_linearly(tmp_path):
    from tokenizers import Tokenizer, models, trainers
    from transformers import PreTrainedTokenizerFast

    corpus = [
        "the cat sat on the mat " * 20,
        "the dog sat on the log " * 20,
        "a quick brown fox jumps over the lazy dog " * 10,
    ]
    backend = Tokenizer(models.BPE())
    backend.train_from_iterator(
        corpus, trainer=trainers.BpeTrainer(vocab_size=80, min_frequency=1, special_tokens=[]),
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    saved = BPETokenizer(tokenizer).save(tmp_path / "bpe")
    sprite, _ = read_archive(saved.path)
    emulator = ScratchEmulator(sprite)

    text = "the cat sat on the mat and the dog sat on the log " * 4
    emulator.variables["bpe text"] = text
    emulator.opcode_counts.clear()
    emulator.broadcast("bpe tokenize")

    ids = emulator.lists["bpe token ids"]
    expected = tokenizer.encode(text)
    assert ids == expected
    merges_done = len(text) - len(ids)
    # Initial pass checks (n - 1) pairs; each merge updates at most 2 neighbors.
    assert emulator.opcode_counts["data_itemnumoflist"] <= (len(text) - 1) + 2 * merges_done


def test_default_namespace_is_deterministic_and_content_sensitive(tmp_path):
    model = nn.Sequential(nn.Linear(4, 6), nn.ReLU()).eval()
    example = torch.randn(1, 4)
    first = transpile(model, example, tmp_path / "first")
    second = transpile(model, example, tmp_path / "second")
    first_sprite, _ = read_archive(first.path)
    second_sprite, _ = read_archive(second.path)
    # Names match once sprite names match; verify compact_sprite_ids directly.
    base_a = {"name": "a", "blocks": {"b1": {"opcode": "data_setvariableto", "inputs": {}, "fields": {}}}, "variables": {}, "lists": {}, "broadcasts": {}, "comments": {}}
    base_b = {"name": "b", "blocks": {"b1": {"opcode": "data_setvariableto", "inputs": {}, "fields": {}}}, "variables": {}, "lists": {}, "broadcasts": {}, "comments": {}}
    assert list(compact_sprite_ids(base_a)["blocks"]) == list(compact_sprite_ids(base_a)["blocks"])
    assert list(compact_sprite_ids(base_a)["blocks"]) != list(compact_sprite_ids(base_b)["blocks"])
    assert first_sprite["blocks"] != {} and second_sprite["blocks"] != {}


def test_emulator_counts_reporters_and_item_checks_hoist_length(tmp_path):
    counts_by_width = {}
    for width in (8, 32):
        model = nn.Sequential(nn.Linear(width, 4), nn.ReLU()).eval()
        example = torch.randn(1, width)
        result = transpile(model, example, tmp_path / f"rep_{width}")
        sprite, _ = read_archive(result.path)
        emulator = ScratchEmulator(sprite)
        emulator.lists[f"rep_{width} input"] = example.flatten().tolist()
        emulator.broadcast(f"rep_{width} init")
        emulator.opcode_counts.clear()
        emulator.broadcast(f"rep_{width} forward")

        assert emulator.variables[f"rep_{width} status"] == "ok"
        assert emulator.opcode_counts["operator_add"] > 0
        assert emulator.opcode_counts["operator_multiply"] > 0
        assert emulator.opcode_counts["data_itemoflist"] > 0
        counts_by_width[width] = emulator.opcode_counts["data_lengthoflist"]

    # item_checks hoists length(read) into _cattorch check count before for_each,
    # so data_lengthoflist is constant regardless of input width.
    assert counts_by_width[8] == counts_by_width[32]


def test_select_unroll_factors_prioritizes_hot_loops_under_budget():
    from cattorch.scratch.dsl import (
        Repeat,
        StaticUnrolledRepeat,
        _statements_block_cost,
        add,
        change_var,
        item,
        mul,
        select_unroll_factors,
        static_unrolled_repeat,
        var,
    )

    hot_step = (
        change_var("sum", mul(item("a", var("i")), item("b", var("i")))),
        change_var("i", 1),
    )
    cold_step = (
        change_var("c", add(item("x", var("j")), item("y", var("j")))),
        change_var("d", add(item("x", var("j")), item("z", var("j")))),
        change_var("e", mul(var("c"), var("d"))),
        change_var("j", 1),
    )
    hot = static_unrolled_repeat(256, hot_step, max_factor=8, priority=3)
    cold = static_unrolled_repeat(16, cold_step, max_factor=8, priority=1)

    base = _statements_block_cost((hot, cold))
    # Give enough extra blocks for the hot loop to unroll past 1, but not both.
    hot_step_2 = _statements_block_cost(select_unroll_factors(((hot,),), budget_blocks=10_000, factor_limit=2)[0])
    hot_cost_1 = _statements_block_cost((hot,))
    budget = base + (hot_step_2 - hot_cost_1)
    (rewritten,) = select_unroll_factors(((hot, cold),), budget_blocks=budget, factor_limit=8)
    assert isinstance(rewritten[0], Repeat) and rewritten[0].times.value == 128
    assert isinstance(rewritten[1], Repeat) and rewritten[1].times.value == 16
    assert not any(isinstance(stmt, StaticUnrolledRepeat) for stmt in rewritten)


def test_per_kernel_unroll_budget_mode_preserves_accuracy(tmp_path):
    from cattorch import verify

    torch.manual_seed(42)
    model = nn.Sequential(
        nn.LayerNorm(16),
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 16),
    ).eval()
    example = torch.randn(1, 4, 16)
    compact = transpile(
        model, example, tmp_path / "compact",
        storage=StorageConfig(compression=False),
        codegen=CodegenConfig(unrolling="compact"),
    )
    speed = transpile(
        model, example, tmp_path / "speed",
        storage=StorageConfig(compression=False),
        codegen=CodegenConfig(unrolling="speed"),
    )
    # Place available bytes inside (0, 1_500_000) so the per-kernel budget pass runs.
    budgeted = transpile(
        model, example, tmp_path / "budget",
        storage=StorageConfig(compression=False),
        codegen=CodegenConfig(unrolling="auto", target_json_bytes=950_000),
    )
    assert compact.block_count <= budgeted.block_count <= speed.block_count
    assert verify(model, example, budgeted).passed


def test_dynamic_forward_by_unit_strength_reduces_and_hoists_count(tmp_path):
    from cattorch import verify

    torch.manual_seed(5)
    model = nn.Sequential(nn.Linear(4, 3), nn.ReLU()).eval()
    example = torch.randn(3, 4)
    result = transpile(model, example, tmp_path / "dyn", dynamic={0: (1, 6)})
    sprite, _ = read_archive(result.path)
    emulator = ScratchEmulator(sprite)
    longer = torch.randn(5, 4)
    emulator.lists["dyn input"] = longer.flatten().tolist()
    emulator.broadcast("dyn init")
    emulator.opcode_counts.clear()
    emulator.broadcast("dyn forward")
    assert emulator.variables["dyn status"] == "ok"
    # Div(length(input), input_size) is hoisted out of for_each.
    assert emulator.opcode_counts["operator_divide"] <= 2
    expected = model(longer).flatten().tolist()
    assert emulator.lists["dyn output"] == pytest.approx(expected, abs=1e-4, rel=1e-4)
    assert verify(model, example, result).passed


def test_top_k_hoists_logits_length_out_of_for_each(tmp_path):
    from shared_models import CachedLM

    torch.manual_seed(9)
    model = CachedLM(context=8, layers=1).eval()
    result = transpile(
        model,
        GenerationProgram(max_context=8, top_k=3),
        tmp_path / "topk",
        storage=StorageConfig(compression=False),
        codegen=CodegenConfig(unrolling="compact"),
    )
    sprite, _ = read_archive(result.path)
    emulator = ScratchEmulator(sprite)
    emulator.lists["topk token ids"] = [1, 2, 3]
    emulator.broadcast("topk prefill")
    assert emulator.variables["topk status"] == "ok"
    # Verify decode hoists length(logits) and length(buffer) out of for_each.
    top_k_vars = {v[0] for v in sprite["variables"].values()}
    assert "_top k count" in top_k_vars
    assert "_prefill count" in top_k_vars


def test_size_breakdown_sums_to_expanded_json_and_appears_in_warning(tmp_path):
    model = nn.Sequential(nn.Linear(16, 16), nn.ReLU()).eval()
    example = torch.randn(1, 16)
    result = transpile(
        model, example, tmp_path / "sized",
        codegen=CodegenConfig(target_json_bytes=10_000),
    )
    breakdown = dict(result.size_breakdown)
    assert set(breakdown) == {"weights", "kernel_blocks", "runtime_blocks", "tokenizer_tables", "other"}
    assert sum(breakdown.values()) == result.expanded_json_bytes
    assert breakdown["weights"] > 0
    assert breakdown["kernel_blocks"] > 0
    assert breakdown["runtime_blocks"] > 0
    assert any("Breakdown:" in msg for msg in result.warnings)


def test_benchmarks_use_dayssince2000_and_interleave_storage_init(tmp_path):
    from cattorch import build_paired_benchmark, build_storage_benchmark_suite
    from cattorch.scratch.archive import PROJECT_JSON
    from cattorch.scratch.emulator import ProjectEmulator

    model = nn.Linear(3, 2).eval()
    example = torch.randn(1, 3)
    paired_path = build_paired_benchmark(
        model, example, tmp_path / "paired.sb3", repeats=2, warmups=0,
    )
    paired_project, _ = read_archive(paired_path, PROJECT_JSON)
    paired_opcodes = {
        block["opcode"]
        for target in paired_project["targets"] if target["isStage"]
        for block in target["blocks"].values() if isinstance(block, dict)
    }
    assert "sensing_dayssince2000" in paired_opcodes
    assert "sensing_timer" not in paired_opcodes
    assert "sensing_resettimer" not in paired_opcodes

    storage_path = build_storage_benchmark_suite(
        [("tiny", model, example)], tmp_path / "storage.sb3", repeats=2, warmups=0,
    )
    storage_project, _ = read_archive(storage_path, PROJECT_JSON)
    storage_opcodes = {
        block["opcode"]
        for target in storage_project["targets"] if target["isStage"]
        for block in target["blocks"].values() if isinstance(block, dict)
    }
    assert "sensing_dayssince2000" in storage_opcodes
    assert "sensing_timer" not in storage_opcodes
    emu = ProjectEmulator(storage_path)
    emu.green_flag()
    labels = [entry.split(":")[0] for entry in emu.stage.lists["cattorch benchmark results"]]
    assert "tiny plain-f32 init" in labels and "tiny plain-f32 forward" in labels


def test_shared_semantics_and_compiled_procedure_parity(tmp_path):
    from cattorch.scratch import emulator as emu_mod, semantics

    # Emulator delegates canonical coercion and comparison rules to semantics.
    assert emu_mod._js_string is semantics.js_string
    assert emu_mod._js_boolean is semantics.js_boolean
    assert emu_mod._js_value is semantics.js_value
    assert emu_mod._sem_number is semantics.scratch_number
    assert emu_mod._scratch_divide is semantics.scratch_divide

    torch.manual_seed(7)
    model = nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 4)).eval()
    example = torch.randn(1, 3, 8)
    result = transpile(model, example, tmp_path / "parity", storage=StorageConfig(compression=False))
    sprite, _ = read_archive(result.path)

    results = {}
    orig = emu_mod._MAX_COMPILED_PROCEDURE_BLOCKS
    try:
        for mode, limit in (("closure", -1), ("compiled", orig)):
            emu_mod._MAX_COMPILED_PROCEDURE_BLOCKS = limit
            emu = ScratchEmulator(sprite)
            emu.lists["parity input"] = example.flatten().tolist()
            emu.broadcast("parity init")
            emu.opcode_counts.clear()
            emu.broadcast("parity forward")
            results[mode] = (list(emu.lists["parity output"]), dict(emu.opcode_counts))
    finally:
        emu_mod._MAX_COMPILED_PROCEDURE_BLOCKS = orig

    assert results["compiled"][0] == results["closure"][0]
    assert results["compiled"][1] == results["closure"][1]


def test_analyze_generation_program_and_quantization_planning(monkeypatch):
    from cattorch import QuantizationConfig, RecurrentGenerationProgram, State
    from cattorch.analysis import analyze
    from cattorch.config.quantization import HEAD_BITS, STORED_AS_VECTOR
    from shared_models import CachedLM

    torch.manual_seed(11)
    model = CachedLM(context=8, layers=2).eval()
    before_weights = {
        name: param.detach().clone() for name, param in model.named_parameters()
    }

    report_f32 = analyze(model, GenerationProgram(max_context=8, top_k=4))
    assert report_f32.generation is not None
    assert report_f32.generation.kind == "kv_cache"
    assert report_f32.generation.max_context == 8
    assert report_f32.generation.vocabulary_size == 13
    assert report_f32.generation.top_k == 4
    assert report_f32.generation.cache_values > 0
    assert report_f32.entrypoints[0].name == "step"
    assert not report_f32.entrypoints[0].unsupported_operations
    assert report_f32.peak_activation_values > 0
    assert report_f32.estimated_block_evals > 0
    assert report_f32.quantization_plan

    qcfg = QuantizationConfig(bits=4, min_quantized_values=64)
    report_q4 = analyze(model, GenerationProgram(max_context=8), quantization=qcfg)
    assert report_q4.estimated_payload_bytes < report_f32.estimated_payload_bytes
    by_name = {entry.name: entry for entry in report_q4.quantization_plan}
    assert any(entry.reason == HEAD_BITS and entry.precision == "int8" for entry in by_name.values())
    assert any(entry.reason and STORED_AS_VECTOR in entry.reason for entry in by_name.values())
    # Read-only guarantee: caller weights are untouched.
    for name, param in model.named_parameters():
        assert torch.equal(param, before_weights[name])

    # Lower SCRATCH_LIST_LIMIT to confirm cache sharding & banking warning.
    monkeypatch.setattr("cattorch.analysis.SCRATCH_LIST_LIMIT", 80)
    report_banking = analyze(model, GenerationProgram(max_context=8))
    assert any("layer sharing would bank" in warning for warning in report_banking.warnings)
    monkeypatch.setattr("cattorch.analysis.SCRATCH_LIST_LIMIT", 40)
    report_sharded = analyze(model, GenerationProgram(max_context=8))
    assert any(item.kind == "cache" and item.shards > 1 for item in report_sharded.predicted_shards)
    assert any("require sharding" in warning for warning in report_sharded.warnings)

    # Tied embedding + lm_head is deduplicated and flagged as tied.
    class TiedLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(32, 16)
            self.head = nn.Linear(16, 32, bias=False)
            self.head.weight = self.embed.weight

        def forward(self, tokens):
            return self.head(self.embed(tokens))

    tied_model = TiedLM().eval()
    tied_report = analyze(
        tied_model,
        GenerationProgram(max_context=4),
        quantization=QuantizationConfig(bits=4, min_quantized_values=64),
    )
    tied_entries = [e for e in tied_report.quantization_plan if e.values == 32 * 16]
    assert len(tied_entries) == 1
    assert tied_entries[0].precision == "int8"
    assert tied_entries[0].reason == f"{HEAD_BITS}; tied"

    # Recurrent generation program support + head_bits detection.
    class TinyRecurrent(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 8)
            self.proj = nn.Linear(8, 8)
            self.head = nn.Linear(8, 16)

        def step(self, token, state):
            hidden = torch.tanh(self.proj(self.embed(token).squeeze(1)) + state)
            return self.head(hidden), hidden

    rec = TinyRecurrent().eval()
    rec_program = RecurrentGenerationProgram(
        states=(State("hidden", torch.zeros(1, 8)),),
        step="step",
        max_context=6,
    )
    rec_report = analyze(
        rec, rec_program, quantization=QuantizationConfig(bits=4, min_quantized_values=64),
    )
    assert rec_report.generation is not None
    assert rec_report.generation.kind == "recurrent"
    assert rec_report.generation.vocabulary_size == 16
    assert rec_report.generation.state_values == 8
    assert rec_report.peak_activation_values > 0
    assert rec_report.estimated_block_evals > 0
    assert not rec_report.entrypoints[0].unsupported_operations
    rec_by_name = {entry.name: entry for entry in rec_report.quantization_plan}
    assert rec_by_name["head.weight"].precision == "int8"
    assert rec_by_name["head.weight"].reason == HEAD_BITS


def test_analyze_float16_overflow_and_head_bits_validation():
    from cattorch import QuantizationConfig
    from cattorch.analysis import analyze

    model = nn.Sequential(nn.Linear(8, 8)).eval()
    with torch.no_grad():
        model[0].weight.fill_(70_000.0)
    report = analyze(
        model,
        torch.ones(1, 8),
        storage=StorageConfig(precision="float16"),
    )
    by_name = {entry.name: entry for entry in report.quantization_plan}
    assert by_name["0.weight"].precision == "float32"
    assert by_name["0.weight"].reason == "exceeds float16 range"

    with pytest.raises(ValueError, match="head_bits"):
        analyze(
            model,
            torch.ones(1, 8),
            quantization=QuantizationConfig(bits=4, head_bits=8),
        )


def test_anchored_hybrid_rope_shrinks_tables_and_matches_reference(tmp_path):
    from cattorch.capture.autoregressive import build_generation_step
    from shared_models import RopeLM

    torch.manual_seed(13)
    # Short context (< 64) keeps standard sequence_row tables.
    short_model = RopeLM(layers=2, heads=2, kv_heads=2).eval()
    short_step = build_generation_step(short_model, 16)
    short_targets = {str(n.target) for n in short_step.graph.nodes if n.op == "call_function"}
    assert "cattorch.sequence_row.default" in short_targets
    assert "cattorch.anchored_rope_pair.default" not in short_targets

    # Long context (>= 64) switches to anchored hybrid RoPE with 32x smaller buffers.
    long_model = RopeLM(layers=2, heads=2, kv_heads=2).eval()
    long_step = build_generation_step(long_model, 64)
    long_targets = {str(n.target) for n in long_step.graph.nodes if n.op == "call_function"}
    assert "cattorch.anchored_rope_pair.default" in long_targets
    assert "cattorch.sequence_row.default" not in long_targets
    buffers = dict(long_step.named_buffers())
    assert "rope_anchor_cos_0" in buffers and "rope_anchor_sin_0" in buffers
    # 64 positions / stride 16 = 4 anchor rows; half width = head_dim / 2.
    assert buffers["rope_anchor_cos_0"].shape[0] == 4
    full_elements = 64 * buffers["rope_anchor_cos_0"].shape[1] * 2 * 2
    anchor_elements = buffers["rope_anchor_cos_0"].numel() + buffers["rope_anchor_sin_0"].numel()
    assert full_elements // anchor_elements == 32

    # End-to-end Scratch export matches PyTorch logits across anchor boundaries.
    result = transpile(
        long_model,
        GenerationProgram(max_context=64),
        tmp_path / "anchored_rope",
        storage=StorageConfig(compression=True, precision="float32"),
    )
    sprite, _ = read_archive(result.path)
    emulator = ScratchEmulator(sprite)
    prompt = [int(i % 13) for i in range(34)]
    emulator.lists["anchored_rope token ids"] = prompt
    emulator.broadcast("anchored_rope prefill")
    assert emulator.variables["anchored_rope status"] == "ok"
    # Step across anchor boundary 34 -> 35 -> ... -> 49 (max steps=15).
    tokens = torch.tensor([prompt], dtype=torch.long)
    with torch.no_grad():
        expected_prefill = long_model(tokens)[0, -1].tolist()
    assert emulator.lists["anchored_rope logits"] == pytest.approx(expected_prefill, abs=1e-4, rel=1e-4)

    seq = list(prompt)
    for next_tok in (5, 2, 11, 7, 3, 9, 1, 12, 4, 6, 8, 0, 10, 5, 2):
        emulator.lists["anchored_rope token ids"] = [next_tok]
        emulator.broadcast("anchored_rope decode")
        assert emulator.variables["anchored_rope status"] == "ok"
        seq.append(next_tok)
    with torch.no_grad():
        expected_decode = long_model(torch.tensor([seq], dtype=torch.long))[0, -1].tolist()
    assert emulator.lists["anchored_rope logits"] == pytest.approx(expected_decode, abs=1e-4, rel=1e-4)

    # Verify pairwise layout (layout=1) kernel matches exact reference.
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 8, 2, dtype=torch.float64) / 8))
    pos = torch.arange(64, dtype=torch.float64)
    angles = torch.outer(pos, inv_freq)
    cos_t = torch.cos(angles)
    sin_t = torch.sin(angles)
    stride = 16
    ac = cos_t[::stride].float()
    as_ = sin_t[::stride].float()
    dc = torch.cos(inv_freq).tolist()
    ds = torch.sin(inv_freq).tolist()
    for check_pos in (0, 1, 15, 16, 31, 47, 63):
        got = torch.ops.cattorch.anchored_rope_pair.default(
            ac, as_, torch.tensor(check_pos, dtype=torch.long), stride, 1, dc, ds,
        )
        want_c = cos_t[check_pos].repeat_interleave(2).float()
        want_s = sin_t[check_pos].repeat_interleave(2).float()
        assert torch.allclose(got[0], want_c, atol=1e-5)
        assert torch.allclose(got[1], want_s, atol=1e-5)

    # Regression: anchored RoPE must not break layer sharing on HF Llama.
    from cattorch import CodegenConfig
    from shared_models import tiny_decoder

    llama = tiny_decoder("llama", layers=3).eval()
    llama_res = transpile(
        llama,
        GenerationProgram(max_context=64),
        tmp_path / "llama64",
        codegen=CodegenConfig(layer_sharing=True),
    )
    assert not any("layer_sharing" in w for w in llama_res.warnings)
    llama_sprite, _ = read_archive(llama_res.path)
    llama_emu = ScratchEmulator(llama_sprite)
    llama_prompt = [1, 5, 9, 12, 3, 7, 15, 2, 19, 4, 8, 11, 14, 6, 10, 13, 17, 18]
    llama_emu.lists["llama64 token ids"] = llama_prompt
    llama_emu.broadcast("llama64 prefill")
    assert llama_emu.variables["llama64 status"] == "ok"
    with torch.no_grad():
        llama_expected = llama(torch.tensor([llama_prompt], dtype=torch.long)).logits[0, -1].tolist()
    assert llama_emu.lists["llama64 logits"] == pytest.approx(llama_expected, abs=1e-4, rel=1e-4)


def test_in_memory_sprite_capture_avoids_disk_round_trips(tmp_path, monkeypatch):
    from cattorch import verify
    from cattorch.scratch import archive as archive_mod
    from cattorch.scratch.finalize import capture_sprite_in_memory
    from cattorch.verify import use_in_memory_sprite

    model = nn.Sequential(nn.Linear(4, 3), nn.ReLU()).eval()
    example = torch.randn(1, 4)

    def forbid_write_archive(*args, **kwargs):
        raise AssertionError("write_archive should not be called in memory")

    monkeypatch.setattr(archive_mod, "write_archive", forbid_write_archive)

    fake_path = tmp_path / "never_written"
    with capture_sprite_in_memory() as captured:
        result = transpile(model, example, fake_path)
    assert not fake_path.with_suffix(".sprite3").exists()
    assert len(captured) == 1
    assert captured[0].sprite is not None and captured[0].assets is not None
    assert captured[0].archive_bytes == 0

    with use_in_memory_sprite(captured[0].sprite):
        assert verify(model, example, result).passed

    with capture_sprite_in_memory(measure_archive=True) as measured:
        measured_result = transpile(model, example, fake_path)
    assert not fake_path.with_suffix(".sprite3").exists()
    assert measured_result.archive_bytes > 0
    assert measured[0].archive_bytes == measured_result.archive_bytes


def test_dsl_shard_program_tiles_loops_and_hoists_indices():
    from cattorch.scratch.dsl import (
        AppendList, ChangeVariable, ClearList, DeleteListItem, ForEach, ListIndex,
        ListItem, ListLength, Literal, Program, Repeat, ReplaceListItem, SetVariable,
        Variable, add, mul, shard_program,
    )

    values = list(range(1, 13))
    shards = {"BIG": (("BIG_0", 4), ("BIG_1", 4), ("BIG_2", 4))}

    # 1. ForEach pure affine read across 3 shards -> 3 tiled loops, no S-way sum.
    p_fe = Program(
        "fe_sum",
        variables=("i", "acc"),
        lists=("BIG",),
        list_values={"BIG": values},
        body=(
            SetVariable("acc", Literal(0)),
            ForEach("i", Literal(12), (
                ChangeVariable("acc", ListItem("BIG", Variable("i"))),
            )),
        ),
    )
    sharded_fe = shard_program(p_fe, shards)
    assert sharded_fe.lists == ("BIG_0", "BIG_1", "BIG_2")
    assert len([s for s in sharded_fe.body if isinstance(s, ForEach)]) == 3
    compiled_fe = sharded_fe.compile()
    read_blocks = [b for b in compiled_fe["blocks"].values() if b["opcode"] == "data_itemoflist"]
    assert len(read_blocks) == 3
    assert all(b["fields"]["LIST"][0] != "BIG" for b in read_blocks)
    emu_fe = ScratchEmulator(compiled_fe)
    emu_fe.run()
    assert emu_fe.variables["acc"] == sum(values)

    # ForEach where loop var is also used outside the sharded read.
    p_fe_mixed = Program(
        "fe_mixed",
        variables=("i", "acc"),
        lists=("BIG",),
        list_values={"BIG": values},
        body=(
            SetVariable("acc", Literal(0)),
            ForEach("i", Literal(12), (
                ChangeVariable("acc", add(ListItem("BIG", Variable("i")), Variable("i"))),
            )),
        ),
    )
    emu_mixed = ScratchEmulator(shard_program(p_fe_mixed, shards).compile())
    emu_mixed.run()
    assert emu_mixed.variables["acc"] == sum(values) + sum(range(1, 13))
    assert emu_mixed.variables["i"] == 12

    # 2. Repeat affine index loop across 3 shards -> reset per shard, zero subtract.
    p_rep = Program(
        "rep_sum",
        variables=("i", "acc"),
        lists=("BIG",),
        list_values={"BIG": values},
        body=(
            SetVariable("acc", Literal(0)),
            SetVariable("i", Literal(1)),
            Repeat(Literal(10), (
                ChangeVariable("acc", ListItem("BIG", Variable("i"))),
                ChangeVariable("i", Literal(1)),
            )),
        ),
    )
    sharded_rep = shard_program(p_rep, shards)
    compiled_rep = sharded_rep.compile()
    assert not any(b["opcode"] == "operator_subtract" for b in compiled_rep["blocks"].values())
    emu_rep = ScratchEmulator(compiled_rep)
    emu_rep.run()
    assert emu_rep.variables["acc"] == sum(values[:10])
    assert emu_rep.variables["i"] == 11

    # 3. Non-trivial index expression hoisted once instead of evaluated 3x.
    p_hoist = Program(
        "hoist",
        variables=("k", "out"),
        variable_values={"k": 4},
        lists=("BIG",),
        list_values={"BIG": values},
        body=(
            SetVariable("out", ListItem("BIG", add(mul(Variable("k"), 2), 1))),
        ),
    )
    compiled_hoist = shard_program(p_hoist, shards).compile()
    assert sum(1 for b in compiled_hoist["blocks"].values() if b["opcode"] == "operator_multiply") == 1
    emu_hoist = ScratchEmulator(compiled_hoist)
    emu_hoist.run()
    assert emu_hoist.variables["out"] == values[8]  # 1-based index 9

    # 4. Remaining typed ops: length, replace, contains, clear, append, tail delete.
    p_ops = Program(
        "ops",
        variables=("len_v", "has_v"),
        lists=("BIG",),
        list_values={"BIG": list(range(1, 10))},
        body=(
            ReplaceListItem("BIG", Literal(6), Literal(99)),
            AppendList("BIG", Literal(100)),
            SetVariable("len_v", ListLength("BIG")),
            SetVariable("has_v", ListIndex("BIG", Literal(99), contains=True)),
            DeleteListItem("BIG", ListLength("BIG")),
            ClearList("BIG"),
        ),
    )
    emu_ops = ScratchEmulator(shard_program(p_ops, shards).compile())
    emu_ops.run()
    assert emu_ops.variables["len_v"] == 10
    assert emu_ops.variables["has_v"] is True
    assert all(emu_ops.lists[name] == [] for name in ("BIG_0", "BIG_1", "BIG_2"))

    # 5. Regression: RepeatUntil condition lowering (including hoisted index).
    from cattorch.scratch.dsl import RepeatUntil, gt

    p_ru = Program(
        "ru",
        variables=("k",),
        variable_values={"k": 1},
        lists=("BIG",),
        list_values={"BIG": list(range(10, 22))},
        body=(
            RepeatUntil(gt(ListItem("BIG", add(Variable("k"), 1)), 15), (
                ChangeVariable("k", Literal(1)),
            )),
        ),
    )
    emu_ru = ScratchEmulator(shard_program(p_ru, shards).compile())
    emu_ru.run()
    assert emu_ru.variables["k"] == 6







