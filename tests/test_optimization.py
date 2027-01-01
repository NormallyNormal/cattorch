from cattorch import interface
import copy
import json
import zipfile

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cattorch import (
    CattorchWarning,
    CodegenConfig,
    CompressionConfig,
    LayerCompressionConfig,
    GenerationProgram,
    StorageConfig,
    TranspileResult,
    transpile,
    UnsupportedModelError,
    UnsupportedOperationError,
    verify,
)
from cattorch.capture.graph import _prepare_graph
from cattorch.models.compression import prepare_compressed_matmul_weights, prepare_compressed_model
from cattorch.projects.benchmark import (
    build_benchmark_suite, build_generation_benchmark_suite, build_paired_benchmark,
)
from cattorch.projects.benchmark_analysis import (
    BASELINE_TIMINGS, COMPRESSED_TIMINGS, SUITE_RESULTS, analyze_benchmark,
)
from cattorch.scratch.dsl import (
    Program,
    add,
    append,
    change_var,
    clear,
    costume_number,
    for_each,
    item,
    mul,
    random,
    repeat,
    round_,
    set_var,
    switch_costume,
    var,
)
from cattorch.kernels import linear as optimized_linear
from cattorch.interface import TOKEN_IDS
from shared_models import CachedAttention, CachedLM, CachedMQALM
from cattorch.scratch.globals import global_references
from cattorch.scratch.archive import PROJECT_JSON, read_archive, write_archive
from sprite_helpers import SpriteEmulator, load_project, load_sprite


class LinearActivation(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 4)

    def forward(self, x):
        return torch.relu(self.linear(x) * 0.5)


class LinearGelu(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 4)

    def forward(self, x):
        return F.gelu(self.linear(x), approximate="tanh")


class GroupedLinearEpilogue(nn.Module):
    def __init__(self, inner=128, outputs=384):
        super().__init__()
        self.linear = nn.Linear(inner, outputs)

    def forward(self, value, residual):
        return torch.relu(self.linear(value) * 0.5 + residual)


class ArithmeticChain(nn.Module):
    def forward(self, x, y, residual):
        return (x + y) * 0.5 - residual


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(8, 16)
        self.value = nn.Linear(8, 16)

    def forward(self, x):
        # Deliberately compute the value branch after SiLU to exercise fused
        # lifetime management when the other operand appears later in FX order.
        return F.silu(self.gate(x)) * self.value(x)


class CausalMask(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mask", torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1))

    def forward(self, x):
        return x.masked_fill(self.mask, float("-inf"))


class MultiHeadCausalSoftmax(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mask", torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1))

    def forward(self, scores):
        return F.softmax(scores.masked_fill(self.mask, float("-inf")), dim=-1)


class NonDivisibleAdaptivePool(nn.Module):
    def forward(self, x):
        return F.adaptive_avg_pool2d(x, (3, 2))


def _run(sprite, values):
    emulator = SpriteEmulator(sprite)
    emulator.lists["input"] = list(values)
    emulator.run()
    return [float(value) for value in emulator.lists["output"]]


@pytest.mark.parametrize(
    "model",
    [
        nn.Tanh(),
        nn.Sequential(nn.Linear(2, 2, bias=False), nn.Tanh()),
        nn.GELU(approximate="tanh"),
        nn.Sequential(
            nn.Linear(2, 2, bias=False), nn.GELU(approximate="tanh"),
        ),
    ],
    ids=("tanh", "fused_tanh", "gelu_tanh", "fused_gelu_tanh"),
)
def test_exact_tanh_kernels_stay_finite_at_extreme_inputs(tmp_path, model):
    for module in model.modules():
        if isinstance(module, nn.Linear):
            with torch.no_grad():
                module.weight.copy_(torch.eye(2))
    model.eval()
    value = torch.tensor([[-1000.0, 1000.0]])
    result = transpile(model, value, tmp_path / type(model).__name__)
    comparison = verify(model, value, result, atol=1e-5)
    assert comparison.passed, comparison


def test_dsl_compiles_and_renders_readable_kernel():
    program = Program(
        "dot",
        variables=("i", "sum"),
        lists=("T1", "T2"),
        body=(
            clear("T2"),
            set_var("i", 1),
            set_var("sum", 0),
            repeat(3, (
                change_var("sum", mul(item("T1", var("i")), 2)),
                change_var("i", 1),
            )),
            append("T2", add(var("sum"), 1)),
        ),
    )
    sprite = program.compile()
    emulator = SpriteEmulator(sprite)
    emulator.lists["T1"] = [1, 2, 3]
    emulator.run()
    assert emulator.lists["T2"] == [13]
    assert "repeat 3" in program.pseudocode()
    assert "T1[i]" in program.pseudocode()


def test_dsl_round_reporter():
    program = Program(
        "round",
        lists=("output",),
        body=(append("output", round_(2.6)),),
    )
    sprite = program.compile()
    emulator = SpriteEmulator(sprite)
    emulator.run()
    assert emulator.lists["output"] == [3]
    assert "round(2.6)" in program.pseudocode()


def test_dsl_random_reporter():
    program = Program(
        "random",
        variables=("sample",),
        body=(set_var("sample", random(2, 2)),),
    )
    sprite = program.compile()
    emulator = SpriteEmulator(sprite)
    emulator.run()
    assert emulator.variables["sample"] == 2
    assert "random(2, 2)" in program.pseudocode()
    assert "operator_random" in {
        block["opcode"] for block in sprite["blocks"].values()
    }


def test_dsl_costume_lookup_blocks():
    program = Program(
        "costume lookup",
        variables=("index",),
        body=(
            switch_costume("A"),
            set_var("index", costume_number()),
        ),
    )
    sprite = program.compile()
    blocks = sprite["blocks"].values()
    opcodes = {block["opcode"] for block in blocks}
    assert "looks_switchcostumeto" in opcodes
    assert "looks_costumenumbername" in opcodes
    reporter = next(
        block for block in blocks
        if block["opcode"] == "looks_costumenumbername"
    )
    assert reporter["fields"]["NUMBER_NAME"] == ["number", None]
    switch = next(
        block for block in blocks
        if block["opcode"] == "looks_switchcostumeto"
    )
    shadow_id = switch["inputs"]["COSTUME"][1]
    shadow = sprite["blocks"][shadow_id]
    assert shadow["opcode"] == "looks_costume"
    assert shadow["fields"]["COSTUME"] == ["A", None]
    assert shadow["shadow"] is True
    assert "switch costume to 'A'" in program.pseudocode()
    assert "costume_number()" in program.pseudocode()


def test_dsl_dynamic_costume_lookup_uses_costume_menu_shadow():
    program = Program(
        "dynamic costume lookup",
        variables=("encoded",),
        body=(switch_costume(var("encoded")),),
    )
    sprite = program.compile()
    switch = next(
        block for block in sprite["blocks"].values()
        if block["opcode"] == "looks_switchcostumeto"
    )
    input_value = switch["inputs"]["COSTUME"]
    assert input_value[0] == 3
    assert input_value[1][0] == 12
    shadow = sprite["blocks"][input_value[2]]
    assert shadow["opcode"] == "looks_costume"
    assert shadow["fields"]["COSTUME"] == ["!", None]
    assert shadow["shadow"] is True


def test_dsl_for_each_uses_one_based_indices():
    program = Program(
        "for each",
        variables=("index", "sum"),
        lists=("output",),
        body=(
            set_var("sum", 0),
            for_each("index", 4, (change_var("sum", var("index")),)),
            append("output", var("sum")),
        ),
    )
    sprite = program.compile()
    emulator = SpriteEmulator(sprite)
    emulator.run()

    assert emulator.lists["output"] == [10]
    assert any(
        block["opcode"] == "control_for_each"
        for block in sprite["blocks"].values()
    )
    assert "for each index in 4:" in program.pseudocode()


def test_dsl_auto_lowers_safe_index_mutation_to_for_each():
    program = Program(
        "automatic for each",
        variables=("index",),
        lists=("source", "output"),
        list_values={"source": [2, 4, 6]},
        body=(
            set_var("index", 0),
            repeat(3, (
                change_var("index", 1),
                append("output", item("source", var("index"))),
            )),
        ),
    )
    sprite = program.compile()
    emulator = SpriteEmulator(sprite)
    emulator.run()

    assert emulator.lists["output"] == [2, 4, 6]
    opcodes = [block["opcode"] for block in sprite["blocks"].values()]
    assert "control_for_each" in opcodes
    assert "data_changevariableby" not in opcodes


def test_export_preserves_results(tmp_path):
    torch.manual_seed(4)
    model = LinearActivation().eval()
    x = torch.randn(2, 3)
    expected = model(x).flatten().tolist()
    path = tmp_path / "exact"
    transpile(model, x, str(path))
    actual = _run(load_sprite(path.with_suffix(".sprite3")), x.flatten().tolist())
    torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected), atol=1e-4, rtol=0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"block_pruning": 1.0},
        {"block_pruning": True},
        {"rank": 2.5},
        {"rank": 0},
        {"rank_ratio": 0},
        {"rank": 2, "rank_ratio": 0.5},
    ],
)
def test_layer_compression_config_rejects_invalid_values(kwargs):
    with pytest.raises((TypeError, ValueError)):
        LayerCompressionConfig(**kwargs)


def test_multi_head_causal_softmax_broadcasts_mask_and_stays_finite(tmp_path):
    torch.manual_seed(8)
    model = MultiHeadCausalSoftmax().eval()
    scores = torch.randn(1, 2, 4, 4)
    path = tmp_path / "causal"
    transpile(model, scores, str(path))
    actual = torch.tensor(
        _run(load_sprite(path.with_suffix(".sprite3")), scores.flatten().tolist())
    ).reshape_as(scores)
    expected = model(scores)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)


def test_exact_lifecycle_is_idempotent_and_repeatable(tmp_path):
    torch.manual_seed(5)
    model = LinearActivation().eval()
    first = torch.randn(2, 3)
    second = torch.randn(2, 3)
    path = tmp_path / "lifecycle"
    transpile(model, first, str(path))
    sprite = load_sprite(path.with_suffix(".sprite3"))
    opcodes = {block["opcode"] for block in sprite["blocks"].values()}
    assert {"procedures_definition", "procedures_prototype", "procedures_call"} <= opcodes

    emulator = SpriteEmulator(sprite)
    emulator.lists["input"] = first.flatten().tolist()
    emulator.run()
    torch.testing.assert_close(
        torch.tensor(emulator.lists["output"]), model(first).flatten(), atol=1e-4, rtol=0,
    )
    emulator.lists["input"] = second.flatten().tolist()
    emulator.run()
    torch.testing.assert_close(
        torch.tensor(emulator.lists["output"]), model(second).flatten(), atol=1e-4, rtol=0,
    )
    assert emulator.variables["cattorch initialized"] == 1


def test_exact_linear_uses_direct_weight_layout_and_fuses_epilogue(tmp_path):
    model = LinearActivation().eval()
    x = torch.randn(2, 3)
    base = tmp_path / "exact"
    transpile(model, x, str(base))
    sprite = load_sprite(base.with_suffix(".sprite3"))
    exact_variables = {entry[0] for entry in sprite["variables"].values()}
    assert "_weight_index" in exact_variables
    assert "_weight_offset" not in exact_variables


def test_grouped_linear_matches_previous_kernel_with_rows_bias_residual_and_relu(
    tmp_path, monkeypatch,
):
    torch.manual_seed(49)
    model = GroupedLinearEpilogue().eval()
    value = torch.randn(2, 128)
    residual = torch.randn(2, 384)
    sprites = {}
    outputs = {}
    for name, threshold in (("previous", float("inf")), ("grouped", 49_152)):
        monkeypatch.setattr(optimized_linear, "GROUPED_MIN_MACS", threshold)
        base = tmp_path / name
        transpile(
            model, (value, residual), str(base),
            storage=StorageConfig(compression=False),
        )
        sprite = load_sprite(base.with_suffix(".sprite3"))
        sprites[name] = sprite
        emulator = SpriteEmulator(sprite)
        emulator.lists["input"] = value.flatten().tolist()
        emulator.lists["input_1"] = residual.flatten().tolist()
        emulator.run()
        outputs[name] = emulator.lists["output"]

    assert outputs["grouped"] == outputs["previous"]
    torch.testing.assert_close(
        torch.tensor(outputs["grouped"]), model(value, residual).flatten(),
        atol=2e-4, rtol=0,
    )
    previous_variables = {entry[0] for entry in sprites["previous"]["variables"].values()}
    grouped_variables = {entry[0] for entry in sprites["grouped"]["variables"].values()}
    assert "_sum a" not in previous_variables
    assert {"_sum a", "_sum b", "_sum c", "_sum d", "_sum e", "_sum f", "_sum g", "_sum h", "_v0"} <= grouped_variables
    grouped_mutations = {
        block.get("fields", {}).get("VARIABLE", [None])[0]
        for block in sprites["grouped"]["blocks"].values()
    }
    assert {"_w0", "_w1"} <= grouped_mutations
    assert not {"_weight a", "_weight b", "_weight c", "_weight d"} & grouped_mutations

    weight = model.linear.weight.detach()
    expected_prefix = weight[:4, :2].T.flatten().tolist()
    stored = next(
        entry[1]
        for entry in sprites["grouped"]["lists"].values()
        if entry[0].startswith("_W_linear_")
    )
    assert stored[:8] == expected_prefix


def test_large_grouped_linear_uses_row_aligned_physical_weights(tmp_path):
    torch.manual_seed(50)
    model = nn.Linear(128, 1564).eval()
    value = torch.randn(1, 128)
    path = tmp_path / "row_sharded_linear"
    result = transpile(
        model,
        value,
        str(path),
        storage=StorageConfig(compression=False),
    )
    sprite = load_sprite(path.with_suffix(".sprite3"))
    physical = [
        entry
        for entry in sprite["lists"].values()
        if entry[0].startswith("_W_linear_")
    ]
    assert [len(entry[1]) for entry in physical] == [199_680, 512]
    assert not any(name.startswith("_W_linear_") for name in result.sharded_lists)

    emulator = SpriteEmulator(sprite)
    emulator.lists["input"] = value.flatten().tolist()
    emulator.run()
    torch.testing.assert_close(
        torch.tensor(emulator.lists["output"]),
        model(value).flatten(),
        atol=1e-4,
        rtol=0,
    )


class _RightMatmul(nn.Module):
    def __init__(self, inner, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(inner, outputs) / inner**0.5)

    def forward(self, x):
        return x @ self.weight


@pytest.mark.parametrize("precision", ["float32", "float16"])
@pytest.mark.parametrize("outputs", [64, 63])
@pytest.mark.parametrize("kind", ["linear", "matmul"])
def test_weight_is_row_sharded_at_the_float_storage_cap(
    tmp_path, small_list_limit, kind, precision, outputs,
):
    # Chunked Base92 decoding lets float32/float16 weights use full physical
    # lists up to SCRATCH_LIST_LIMIT; only weights larger than the limit are
    # cut into whole rows by the kernel instead of mid-row by the generic
    # sharder.
    limit = small_list_limit(1_500)
    torch.manual_seed(0)
    model = (nn.Linear(32, outputs) if kind == "linear" else _RightMatmul(32, outputs)).eval()
    value = torch.randn(1, 32)
    assert model.weight.numel() > limit
    result = transpile(
        model, value, tmp_path / f"{kind}_{precision}_{outputs}",
        storage=StorageConfig(precision=precision),
    )
    names = [entry[0] for entry in load_sprite(result.path)["lists"].values()]
    weights = [name for name in names if name.startswith(f"_W_{kind}_")]
    assert len(weights) > 1
    assert not any(" shard " in name for name in names)
    # Storage rounds the weights to its precision before Scratch computes.
    stored = copy.deepcopy(model)
    with torch.no_grad():
        for parameter in stored.parameters():
            parameter.copy_(parameter.to(getattr(torch, precision)).float())
    assert verify(stored, value, result).passed


class _SwiGLU(nn.Module):
    def __init__(self, inner, hidden):
        super().__init__()
        self.gate = nn.Linear(inner, hidden, bias=False)
        self.up = nn.Linear(inner, hidden, bias=False)

    def forward(self, x):
        return nn.functional.silu(self.gate(x)) * self.up(x)


@pytest.mark.parametrize("precision", ["float32", "float16"])
def test_swiglu_weights_are_row_sharded_at_the_float_storage_cap(
    tmp_path, small_list_limit, precision,
):
    # The gate and value weights of a gated MLP are cut at whole rows within
    # what one stored list holds, as a Linear's are, not left for the
    # generic sharder to split mid-row.
    limit = small_list_limit(1_500)
    torch.manual_seed(0)
    model = _SwiGLU(32, 64).eval()
    value = torch.randn(1, 32)
    assert model.gate.weight.numel() > limit
    result = transpile(
        model, value, tmp_path / f"swiglu_{precision}", storage=StorageConfig(precision=precision),
    )
    names = [entry[0] for entry in load_sprite(result.path)["lists"].values()]
    assert sum("gate_weight" in name for name in names) > 1
    assert not any(" shard " in name for name in names)
    stored = copy.deepcopy(model)
    with torch.no_grad():
        for parameter in stored.parameters():
            parameter.copy_(parameter.to(getattr(torch, precision)).float())
    assert verify(stored, value, result).passed


@pytest.mark.parametrize("inner,outputs", [(16, 16), (384, 3)])
def test_grouped_linear_keeps_fallback_for_small_or_non_multiple_shapes(
    tmp_path, inner, outputs,
):
    model = nn.Linear(inner, outputs).eval()
    value = torch.randn(1, inner)
    base = tmp_path / f"fallback_{inner}_{outputs}"
    transpile(
        model, value, str(base),
        storage=StorageConfig(compression=False),
    )
    sprite = load_sprite(base.with_suffix(".sprite3"))
    variables = {entry[0] for entry in sprite["variables"].values()}
    assert "_sum a" not in variables
    assert "_weight_index" in variables


def test_linear_epilogue_keeps_two_residuals_apart(tmp_path):
    class TwoResiduals(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(16, 16)
            self.second = nn.Linear(16, 16)

        def forward(self, value):
            return value + (self.first(value) + self.second(value * 2))

    torch.manual_seed(5)
    model = TwoResiduals().eval()
    value = torch.randn(1, 4, 16)
    result = transpile(model, value, str(tmp_path / "two_residuals"))
    assert verify(model, value, result, atol=1e-5).passed


def test_exact_fuses_same_shape_arithmetic_chain(tmp_path):
    torch.manual_seed(27)
    model = ArithmeticChain().eval()
    inputs = tuple(torch.randn(2, 3) for _ in range(3))
    graph = _prepare_graph(model, inputs)
    assert len(graph.elementwise_fusions) == 1
    assert len(next(iter(graph.elementwise_fusions.values()))) == 3

    base = tmp_path / "arithmetic_exact"
    transpile(model, inputs, str(base))
    sprite = load_sprite(base.with_suffix(".sprite3"))

    emulator = SpriteEmulator(sprite)
    for index, value in enumerate(inputs):
        name = "input" if index == 0 else f"input_{index}"
        emulator.lists[name] = value.flatten().tolist()
    emulator.run()
    actual = [float(value) for value in emulator.lists["output"]]
    expected = model(*inputs).flatten()
    torch.testing.assert_close(
        torch.tensor(actual), expected, atol=1e-6, rtol=0,
    )


def test_paired_benchmark_project_and_analyzer(tmp_path):
    project_path = build_paired_benchmark(
        LinearActivation().eval(), torch.randn(2, 3), tmp_path / "paired.sb3",
        compression=CompressionConfig(layers=LayerCompressionConfig(block_pruning=0.5)),
        warmups=1, repeats=3,
    )
    project, assets = read_archive(project_path, PROJECT_JSON)
    assert [target["name"] for target in project["targets"]] == [
        "Stage", "cattorch baseline", "cattorch compressed",
    ]
    stage = project["targets"][0]
    for entry in stage["lists"].values():
        if entry[0] == BASELINE_TIMINGS:
            entry[1] = [2.0, 2.2, 1.8]
        elif entry[0] == COMPRESSED_TIMINGS:
            entry[1] = [1.0, 1.1, 0.9]
    write_archive(project_path, project, assets, PROJECT_JSON)

    report = analyze_benchmark(project_path)
    assert (report.kind, report.baseline, report.candidate) == ("paired", "baseline", "compressed")
    assert (report.repeats, report.warmups) == (3, 1)
    (case,) = report.cases
    assert case.baseline_timings == (2.0, 2.2, 1.8)
    assert case.baseline_seconds == pytest.approx(2.0)
    assert case.speedup == pytest.approx(2.0)
    assert case.output_max_abs_error is None  # Project was built, not run.

    for entry in stage["lists"].values():
        if entry[0] == BASELINE_TIMINGS:
            entry[1] = [0.033, 0.033]
        elif entry[0] == COMPRESSED_TIMINGS:
            entry[1] = [0, 0]
    # A sprite's output is the global, on the stage, named after it.
    baseline_output = next(
        entry for entry in stage["lists"].values() if entry[0] == "cattorch baseline output"
    )
    baseline_output[1] = [1.0]
    write_archive(project_path, project, assets, PROJECT_JSON)

    (below_resolution,) = analyze_benchmark(project_path).cases
    assert below_resolution.speedup is None
    assert below_resolution.speedup_95_percent_interval is None
    assert below_resolution.output_length_match is False
    assert below_resolution.baseline_output_values == 1
    assert below_resolution.candidate_output_values == 0


def test_benchmark_suite_runs_init_before_timed_repeats_and_analyzes(tmp_path):
    suite_path = build_benchmark_suite(
        [
            ("first", LinearActivation().eval(), torch.randn(2, 3)),
            ("second", LinearActivation().eval(), torch.randn(2, 3)),
        ],
        tmp_path / "suite.sb3",
        repeats=3,
    )
    project, assets = read_archive(suite_path, PROJECT_JSON)

    assert [target["name"] for target in project["targets"]] == [
        "Stage", "first forward", "second forward",
    ]
    stage = project["targets"][0]
    result_list = next(
        entry for entry in stage["lists"].values() if entry[0] == SUITE_RESULTS
    )
    result_id = next(
        identifier
        for identifier, entry in stage["lists"].items()
        if entry[0] == SUITE_RESULTS
    )
    monitor = next(item for item in project["monitors"] if item["id"] == result_id)
    assert monitor["visible"] is True

    hat_id = next(
        identifier
        for identifier, block in stage["blocks"].items()
        if block["opcode"] == "event_whenflagclicked"
    )
    opcodes = []
    block_id = stage["blocks"][hat_id]["next"]
    while block_id:
        block = stage["blocks"][block_id]
        opcodes.append(block["opcode"])
        block_id = block["next"]
    assert opcodes[:5] == [
        "data_deletealloflist",
        "event_broadcastandwait",  # init
        "data_setvariableto",      # start timestamp (days since 2000)
        "control_repeat",          # forwards
        "data_addtolist",
    ]
    timed_repeats = [
        block for block in stage["blocks"].values()
        if block["opcode"] == "control_repeat"
    ]
    assert all(block["inputs"]["TIMES"][1][1] == 3 for block in timed_repeats)

    result_list[1] = ["first forward: 3.0", "second forward: 8.0"]
    write_archive(suite_path, project, assets, PROJECT_JSON)

    report = analyze_benchmark(suite_path)
    assert report.kind == "suite"
    assert (report.baseline, report.candidate) == ("forward", None)
    assert report.repeats == 3
    assert [item.speedup for item in report.cases] == [None, None]
    # Seconds per call: the timed total over the repeats.
    assert [item.baseline_seconds for item in report.cases] == [1.0, pytest.approx(8 / 3)]


def test_compression_benchmark_suite_compares_baseline_and_compressed(tmp_path):
    case_config = CompressionConfig(
        layers=LayerCompressionConfig(block_pruning=0.5),
    )
    suite_path = build_benchmark_suite(
        [("linear", nn.Linear(16, 12).eval(), torch.randn(2, 16), case_config)],
        tmp_path / "compressed_suite.sb3",
        repeats=10,
    )
    project, assets = read_archive(suite_path, PROJECT_JSON)
    assert [target["name"] for target in project["targets"]] == [
        "Stage", "linear baseline", "linear compressed",
    ]
    compressed_target = project["targets"][2]
    assert "_linear_block_offsets" in {
        entry[0] for entry in compressed_target["lists"].values()
    }
    stage = project["targets"][0]
    results = next(entry for entry in stage["lists"].values() if entry[0] == SUITE_RESULTS)
    results[1] = ["linear baseline: 2.0", "linear compressed: 1.0"]
    write_archive(suite_path, project, assets, PROJECT_JSON)

    report = analyze_benchmark(suite_path)
    assert (report.baseline, report.candidate) == ("baseline", "compressed")
    (case,) = report.cases
    assert (case.baseline_seconds, case.candidate_seconds) == (0.2, 0.1)
    assert case.speedup == 2.0


def test_nonfinite_values_are_valid_json_and_keep_scratch_semantics(tmp_path):
    path = tmp_path / "causal"
    transpile(CausalMask().eval(), torch.randn(3, 3), str(path))
    with zipfile.ZipFile(path.with_suffix(".sprite3")) as archive:
        raw = archive.read("sprite.json").decode()

    def reject_nonstandard_number(token):
        raise AssertionError(f"Non-standard JSON number: {token}")

    sprite = json.loads(raw, parse_constant=reject_nonstandard_number)
    assert '"-Infinity"' in raw
    actual = _run(sprite, list(range(9)))
    assert actual[1] == float("-inf")


def test_exact_adaptive_pool_handles_nonuniform_receptive_fields(tmp_path):
    torch.manual_seed(19)
    model = NonDivisibleAdaptivePool().eval()
    x = torch.randn(1, 2, 5, 7)
    expected = model(x)
    path = tmp_path / "adaptive_nonuniform"
    transpile(model, x, str(path))
    actual = torch.tensor(
        _run(load_sprite(path.with_suffix(".sprite3")), x.flatten().tolist())
    ).reshape_as(expected)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)


def test_swiglu_fusion_is_exact(tmp_path):
    torch.manual_seed(22)
    model = SwiGLU().eval()
    x = torch.randn(3, 8)
    path = tmp_path / "swiglu"
    transpile(model, x, str(path))
    actual = torch.tensor(
        _run(load_sprite(path.with_suffix(".sprite3")), x.flatten().tolist())
    ).reshape_as(model(x))
    torch.testing.assert_close(actual, model(x), atol=1e-4, rtol=0)
    graph = _prepare_graph(model, (x,))
    assert len(graph.paired_swiglu_fusions) == 1
    sprite = load_sprite(path.with_suffix(".sprite3"))
    variables = {entry[0] for entry in sprite["variables"].values()}
    assert {"_gate sum", "_value sum", "_input value"} <= variables


class NamedLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(16, 12)

    def forward(self, x):
        return self.projection(x)


class StaticMatmul(nn.Module):
    def __init__(self, inner=16, columns=12):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(inner, columns))

    def forward(self, x):
        return x @ self.weight


class TransposedStaticMatmul(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(12, 16))

    def forward(self, x):
        return x @ self.weight.T


class DynamicMatmul(nn.Module):
    def forward(self, left, right):
        return left @ right


def test_oversized_static_matmul_uses_row_aligned_output_groups(tmp_path):
    torch.manual_seed(32)
    model = StaticMatmul(inner=128, columns=1564).eval()
    value = torch.randn(1, 128)
    path = tmp_path / "row_sharded_matmul"
    result = transpile(
        model,
        value,
        str(path),
        storage=StorageConfig(compression=False),
    )
    sprite = load_sprite(path.with_suffix(".sprite3"))
    weights = [
        entry
        for entry in sprite["lists"].values()
        if entry[0].startswith("_W_matmul_")
    ]
    assert [len(entry[1]) for entry in weights] == [199_680, 512]
    assert not any(name.startswith("_W_matmul_") for name in result.sharded_lists)

    emulator = SpriteEmulator(sprite)
    emulator.lists["input"] = value.flatten().tolist()
    emulator.run()
    torch.testing.assert_close(
        torch.tensor(emulator.lists["output"]),
        model(value).flatten(),
        atol=1e-4,
        rtol=0,
    )


@pytest.mark.parametrize(
    "policy",
    [
        LayerCompressionConfig(rank=4),
        LayerCompressionConfig(block_pruning=0.5),
        LayerCompressionConfig(rank=4, block_pruning=0.5),
    ],
    ids=("low_rank", "pruned", "low_rank_pruned"),
)
def test_compressed_weight_transforms_match_the_transformed_pytorch_model(tmp_path, policy):
    torch.manual_seed(29)
    model = NamedLinear().eval()
    original_weight = model.projection.weight.detach().clone()
    x = torch.randn(3, 16)
    config = CompressionConfig(layers=policy)
    transformed = prepare_compressed_model(model, config)
    expected = transformed(x)

    path = tmp_path / "compressed_weights"
    transpile(model, x, str(path), compression=config)
    actual = torch.tensor(
        _run(load_sprite(path.with_suffix(".sprite3")), x.flatten().tolist())
    ).reshape_as(expected)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)
    torch.testing.assert_close(model.projection.weight, original_weight)


def test_compression_module_override_replaces_global_weight_policy():
    model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
    config = CompressionConfig(
        layers=LayerCompressionConfig(block_pruning=0.5),
        overrides={"1": LayerCompressionConfig()},
    )
    transformed = prepare_compressed_model(model, config)
    assert torch.count_nonzero(transformed[0].weight) < transformed[0].weight.numel()
    assert torch.count_nonzero(transformed[1].weight) == transformed[1].weight.numel()


def test_compression_unknown_module_override_is_rejected():
    with pytest.raises(ValueError, match="missing"):
        prepare_compressed_model(
            nn.Linear(8, 8),
            CompressionConfig(overrides={"missing": LayerCompressionConfig(block_pruning=0.5)}),
        )


def test_pruned_linear_preserves_non_block_remainder(tmp_path):
    torch.manual_seed(31)
    model = nn.Linear(10, 8).eval()
    x = torch.randn(3, 10)
    config = CompressionConfig(layers=LayerCompressionConfig(block_pruning=0.5))
    expected = prepare_compressed_model(model, config)(x)
    path = tmp_path / "pruned_remainder"
    transpile(model, x, str(path), compression=config)
    actual = torch.tensor(
        _run(load_sprite(path.with_suffix(".sprite3")), x.flatten().tolist())
    ).reshape_as(expected)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)


@pytest.mark.parametrize(
    "policy",
    [
        LayerCompressionConfig(block_pruning=0.5),
        LayerCompressionConfig(rank=4),
        LayerCompressionConfig(rank=4, block_pruning=0.5),
    ],
    ids=("pruned", "low_rank", "low_rank_pruned"),
)
def test_static_matmul_matches_export_time_weight_transform(tmp_path, policy):
    torch.manual_seed(33)
    model = StaticMatmul().eval()
    original = model.weight.detach().clone()
    x = torch.randn(3, 16)
    factors = prepare_compressed_matmul_weights(model.weight, policy)
    expected = x
    for factor in factors:
        expected = expected @ factor
    config = CompressionConfig(layers=policy)
    path = tmp_path / "static_matmul"
    transpile(model, x, str(path), compression=config)
    actual = torch.tensor(
        _run(load_sprite(path.with_suffix(".sprite3")), x.flatten().tolist())
    ).reshape_as(expected)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)
    torch.testing.assert_close(model.weight, original)


def test_static_matmul_pruning_preserves_remainder(tmp_path):
    torch.manual_seed(35)
    model = StaticMatmul(inner=10, columns=8).eval()
    x = torch.randn(3, 10)
    policy = LayerCompressionConfig(block_pruning=0.5)
    expected = x @ prepare_compressed_matmul_weights(model.weight, policy)[0]
    config = CompressionConfig(layers=policy)
    path = tmp_path / "static_matmul_remainder"
    transpile(model, x, str(path), compression=config)
    actual = torch.tensor(
        _run(load_sprite(path.with_suffix(".sprite3")), x.flatten().tolist())
    ).reshape_as(expected)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)


def test_transposed_static_matmul_is_transformed(tmp_path):
    torch.manual_seed(36)
    model = TransposedStaticMatmul().eval()
    x = torch.randn(3, 16)
    policy = LayerCompressionConfig(rank=4)
    factors = prepare_compressed_matmul_weights(model.weight.T, policy)
    expected = x @ factors[0] @ factors[1]
    path = tmp_path / "transposed_static_matmul"
    transpile(
        model, x, str(path),
        compression=CompressionConfig(layers=policy),
    )
    actual = torch.tensor(
        _run(load_sprite(path.with_suffix(".sprite3")), x.flatten().tolist())
    ).reshape_as(expected)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)


def test_dynamic_matmul_remains_exact_with_weight_policy(tmp_path):
    torch.manual_seed(38)
    model = DynamicMatmul().eval()
    left = torch.randn(2, 3, 8)
    right = torch.randn(2, 8, 5)
    path = tmp_path / "dynamic_matmul"
    transpile(
        model, (left, right), str(path),
        compression=CompressionConfig(layers=LayerCompressionConfig(rank_ratio=0.25)),
    )
    sprite = load_sprite(path.with_suffix(".sprite3"))
    # Multiple inputs occupy distinct Scratch lists; use the emulator directly.
    emulator = SpriteEmulator(sprite)
    emulator.lists["input"] = left.flatten().tolist()
    emulator.lists["input_1"] = right.flatten().tolist()
    emulator.run()
    actual = torch.tensor(emulator.lists["output"]).reshape(2, 3, 5)
    torch.testing.assert_close(actual, model(left, right), atol=1e-4, rtol=0)
    assert not any(
        entry[0].startswith("_W_compressed_") for entry in sprite["lists"].values()
    )


@pytest.mark.parametrize(
    ("model", "x", "policy"),
    [
        (nn.Conv1d(4, 8, 3, padding=1), torch.randn(1, 4, 7), LayerCompressionConfig(block_pruning=0.5)),
        (nn.Conv2d(4, 8, 3, padding=1), torch.randn(1, 4, 4, 5), LayerCompressionConfig(block_pruning=0.5)),
        (nn.Conv1d(8, 12, 3, padding=1), torch.randn(1, 8, 7), LayerCompressionConfig(rank=3)),
        (nn.Conv2d(8, 12, 3, padding=1), torch.randn(1, 8, 4, 5), LayerCompressionConfig(rank=3)),
    ],
    ids=("conv1d_pruned", "conv2d_pruned", "conv1d_low_rank", "conv2d_low_rank"),
)
def test_convolution_transforms_match_transformed_model(tmp_path, model, x, policy):
    torch.manual_seed(37)
    model.eval()
    config = CompressionConfig(layers=policy)
    expected = prepare_compressed_model(model, config)(x)
    path = tmp_path / "compressed_conv"
    transpile(model, x, str(path), compression=config)
    actual = torch.tensor(
        _run(load_sprite(path.with_suffix(".sprite3")), x.flatten().tolist())
    ).reshape_as(expected)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)


def test_exact_causal_attention_is_recognized_as_one_structural_path():
    torch.manual_seed(40)
    model = CachedAttention(width=8, heads=2, context=16).eval()
    x = torch.randn(1, 16, 8)
    graph = _prepare_graph(model, (x,))
    assert len(graph.causal_score_fusions) == 1
    assert len(graph.causal_softmaxes) == 1
    assert len(graph.causal_value_matmuls) == 1
    assert len(graph.qkv_linear_fusions) == 1


def test_embedding_add_fuses_token_and_position_lookups():
    model = CachedLM(context=4, layers=1).eval()
    tokens = torch.randint(0, 13, (1, 4))
    graph = _prepare_graph(model, (tokens,))
    assert len(graph.embedding_add_fusions) == 1


def test_generation_prefill_decode_reset_and_overflow(tmp_path):
    torch.manual_seed(41)
    model = CachedLM(context=5, layers=2).eval()
    path = tmp_path / "cached_generation"
    transpile(
        model,
        GenerationProgram(max_context=5),
        str(path),
    )
    sprite = load_sprite(path.with_suffix(".sprite3"))
    emulator = SpriteEmulator(sprite)
    assert {
        "_cattorch token step for epoch %s", "_cattorch init", "_cattorch reset",
        "_cattorch prefill", "_cattorch decode",
    } <= set(emulator._procedures)
    # Messages are the stage's: the sprite sends and answers them.
    assert sprite["broadcasts"] == {}
    name = sprite["name"]
    assert set(global_references(sprite)["broadcasts"].values()) == {
        f"{name} {block}{suffix}"
        for block in ("init", "reset", "prefill", "decode", "prepare for save")
        for suffix in ("", " complete")
    } | {"cattorch prepare for save"}
    assert emulator.variables["cattorch max context"] == 5
    assert emulator.variables["cattorch cache length"] == 0

    emulator.run_procedure("cattorch init")
    assert emulator.variables["cattorch status"] == "ok"

    prompt = [1, 3, 5]
    emulator.lists[TOKEN_IDS] = prompt
    emulator.run_procedure("cattorch prefill")
    # Each call sends its own completion broadcast, and only that.
    assert emulator.broadcasts == [
        "cached_generation init complete", "cached_generation prefill complete",
    ]
    expected = model(torch.tensor([prompt]))[0, -1]
    torch.testing.assert_close(
        torch.tensor(emulator.lists["cattorch logits"]), expected, atol=1e-4, rtol=0,
    )
    assert emulator.variables["cattorch cache length"] == 3
    assert len(emulator.lists["_cattorch K cache 1"]) == 3 * 8
    assert len(emulator.lists["_cattorch K cache 2"]) == 3 * 8

    for token in (2, 4):
        prompt.append(token)
        emulator.lists[TOKEN_IDS] = [token]
        emulator.run_procedure("cattorch decode")
        expected = model(torch.tensor([prompt]))[0, -1]
        torch.testing.assert_close(
            torch.tensor(emulator.lists["cattorch logits"]), expected, atol=1e-4, rtol=0,
        )
    assert emulator.variables["cattorch cache length"] == 5

    kept = list(emulator.lists["cattorch logits"])
    emulator.lists[TOKEN_IDS] = [6]
    emulator.run_procedure("cattorch decode")
    assert emulator.variables["cattorch status"] == interface.CONTEXT_FULL
    assert emulator.lists["cattorch logits"] == kept
    assert emulator.variables["cattorch cache length"] == 5

    emulator.run_procedure("cattorch reset")
    assert emulator.variables["cattorch status"] == "ok"
    assert emulator.variables["cattorch cache length"] == 0
    assert emulator.lists["_cattorch K cache 1"] == []
    assert emulator.lists["_cattorch V cache 2"] == []


def test_generation_rejects_malformed_runtime_inputs_without_mutating_cache(tmp_path):
    model = CachedLM(context=5, layers=1).eval()
    path = tmp_path / "cached_generation_guards"
    transpile(
        model,
        GenerationProgram(max_context=5, top_k=3),
        path,
    )
    emulator = SpriteEmulator(load_sprite(path.with_suffix(".sprite3")))

    for invalid in ([], [1, 2]):
        emulator.lists[TOKEN_IDS] = invalid
        emulator.run_procedure("cattorch decode")
        assert emulator.variables["cattorch status"] == interface.wrong_number_of_items(
            emulator.public(interface.TOKEN_IDS),
        )
        assert emulator.variables["cattorch cache length"] == 0
        assert emulator.lists["cattorch logits"] == []
        assert emulator.lists["cattorch top k ids"] == []

    emulator.lists[TOKEN_IDS] = []
    emulator.run_procedure("cattorch prefill")
    assert emulator.variables["cattorch status"] == interface.too_few_items(
        emulator.public(interface.TOKEN_IDS),
    )
    assert emulator.variables["cattorch cache length"] == 0

    emulator.lists[TOKEN_IDS] = [1, 2, 3, 4, 5, 6]
    emulator.run_procedure("cattorch prefill")
    assert emulator.variables["cattorch status"] == interface.too_many_items(
        emulator.public(interface.TOKEN_IDS),
    )
    assert emulator.variables["cattorch cache length"] == 0
    assert emulator.lists["cattorch logits"] == []


def test_generation_mqa_caches_one_kv_head_and_matches_full_forward(tmp_path):
    torch.manual_seed(45)
    model = CachedMQALM(context=5, layers=2).eval()
    path = tmp_path / "cached_mqa_generation"
    transpile(
        model,
        GenerationProgram(max_context=5),
        str(path),
    )
    emulator = SpriteEmulator(load_sprite(path.with_suffix(".sprite3")))

    prompt = [1, 3, 5]
    emulator.lists[TOKEN_IDS] = prompt
    emulator.run_procedure("cattorch prefill")
    expected = model(torch.tensor([prompt]))[0, -1]
    torch.testing.assert_close(
        torch.tensor(emulator.lists["cattorch logits"]), expected, atol=1e-4, rtol=0,
    )
    assert len(emulator.lists["_cattorch K cache 1"]) == 3 * 4
    assert len(emulator.lists["_cattorch V cache 2"]) == 3 * 4

    emulator.lists[TOKEN_IDS] = [2]
    emulator.run_procedure("cattorch decode")
    expected = model(torch.tensor([[*prompt, 2]]))[0, -1]
    torch.testing.assert_close(
        torch.tensor(emulator.lists["cattorch logits"]), expected, atol=1e-4, rtol=0,
    )


def test_generation_layer_sharing_banks_caches_and_matches_full_forward(tmp_path):
    torch.manual_seed(145)
    model = CachedLM(context=5, layers=2).eval()
    path = tmp_path / "cached_shared_layers"
    result = transpile(
        model,
        GenerationProgram(max_context=5),
        path,
        codegen=CodegenConfig(layer_sharing=True, unrolling="compact"),
    )
    baseline = transpile(
        model,
        GenerationProgram(max_context=5),
        tmp_path / "cached_unshared_layers",
        codegen=CodegenConfig(layer_sharing=False, unrolling="compact"),
    )
    assert result.block_count < baseline.block_count * 0.8
    sprite = load_sprite(result.path)
    emulator = SpriteEmulator(sprite)
    assert "_cattorch shared transformer layer" in emulator._procedures
    assert "_cattorch K cache" in emulator.lists
    assert "_cattorch V cache" in emulator.lists
    assert "_cattorch K cache 1" not in emulator.lists

    prompt = [1, 3, 5]
    emulator.lists[TOKEN_IDS] = prompt
    emulator.run_procedure("cattorch prefill")
    torch.testing.assert_close(
        torch.tensor(emulator.lists["cattorch logits"]),
        model(torch.tensor([prompt]))[0, -1],
        atol=1e-4,
        rtol=0,
    )
    assert len(emulator.lists["_cattorch K cache"]) == len(prompt) * 2 * 8
    assert emulator.variables["cattorch cache length"] == len(prompt)

    emulator.lists[TOKEN_IDS] = [2]
    emulator.run_procedure("cattorch decode")
    torch.testing.assert_close(
        torch.tensor(emulator.lists["cattorch logits"]),
        model(torch.tensor([[*prompt, 2]]))[0, -1],
        atol=1e-4,
        rtol=0,
    )
    assert emulator.variables["cattorch cache length"] == len(prompt) + 1


def test_generation_single_pass_top_k_matches_torch_and_clears_state(tmp_path):
    torch.manual_seed(47)
    model = CachedLM(context=5, layers=1).eval()
    path = tmp_path / "cached_top_k"
    transpile(
        model,
        GenerationProgram(max_context=5, top_k=5),
        str(path),
    )
    emulator = SpriteEmulator(load_sprite(path.with_suffix(".sprite3")))
    assert "_cattorch select top k" in emulator._procedures

    prompt = [1, 3, 5]
    emulator.lists[TOKEN_IDS] = prompt
    emulator.run_procedure("cattorch prefill")
    expected_logits = model(torch.tensor([prompt]))[0, -1]
    expected_values, expected_ids = torch.topk(expected_logits, 5)
    assert emulator.lists["cattorch top k ids"] == expected_ids.tolist()
    assert emulator.lists["cattorch top k values"] == [
        emulator.lists["cattorch logits"][index] for index in expected_ids.tolist()
    ]
    torch.testing.assert_close(
        torch.tensor(emulator.lists["cattorch top k values"]),
        expected_values,
        atol=2e-4,
        rtol=0,
    )

    emulator.lists[TOKEN_IDS] = [2]
    emulator.run_procedure("cattorch decode")
    expected_logits = model(torch.tensor([[*prompt, 2]]))[0, -1]
    expected_values, expected_ids = torch.topk(expected_logits, 5)
    assert emulator.lists["cattorch top k ids"] == expected_ids.tolist()
    assert emulator.lists["cattorch top k values"] == [
        emulator.lists["cattorch logits"][index] for index in expected_ids.tolist()
    ]
    torch.testing.assert_close(
        torch.tensor(emulator.lists["cattorch top k values"]),
        expected_values,
        atol=2e-4,
        rtol=0,
    )

    emulator.lists[TOKEN_IDS] = [4]
    emulator.run_procedure("cattorch decode")
    assert len(emulator.lists["cattorch top k values"]) == 5
    kept = [list(emulator.lists[name]) for name in (
        "cattorch logits", "cattorch top k values", "cattorch top k ids",
    )]
    emulator.lists[TOKEN_IDS] = [6]
    emulator.run_procedure("cattorch decode")
    assert emulator.variables["cattorch status"] == interface.CONTEXT_FULL
    assert [emulator.lists[name] for name in (
        "cattorch logits", "cattorch top k values", "cattorch top k ids",
    )] == kept

    emulator.run_procedure("cattorch reset")
    assert emulator.lists["cattorch top k values"] == []
    assert emulator.lists["cattorch top k ids"] == []


def test_hidden_prefill_skips_intermediate_output_heads(tmp_path):
    torch.manual_seed(46)
    model = CachedLM(context=5, layers=1).eval()
    prompt = [1, 3, 5, 2]
    emulators = {}
    for hidden_prefill in (False, True):
        path = tmp_path / f"prefill_{hidden_prefill}"
        transpile(
            model,
            GenerationProgram(max_context=5, hidden_prefill=hidden_prefill),
            str(path),
        )
        emulator = SpriteEmulator(load_sprite(path.with_suffix(".sprite3")))
        emulator.lists[TOKEN_IDS] = prompt
        emulator.run_procedure("cattorch prefill")
        emulators[hidden_prefill] = emulator

    expected = model(torch.tensor([prompt]))[0, -1]
    for emulator in emulators.values():
        torch.testing.assert_close(
            torch.tensor(emulator.lists["cattorch logits"]), expected, atol=1e-4, rtol=0,
        )
        assert emulator.variables["cattorch cache length"] == len(prompt)
    assert (
        emulators[True].opcode_counts["data_changevariableby"]
        < emulators[False].opcode_counts["data_changevariableby"]
    )


def test_generation_config_validates_hidden_prefill():
    with pytest.raises(TypeError, match="hidden_prefill must be a boolean"):
        GenerationProgram(max_context=5, hidden_prefill=1)


@pytest.mark.parametrize("top_k", [True, 1.5, "5"])
def test_generation_config_validates_top_k_type(top_k):
    with pytest.raises(TypeError, match="top_k must be an integer or None"):
        GenerationProgram(max_context=5, top_k=top_k)


@pytest.mark.parametrize("top_k", [0, 65])
def test_generation_config_validates_top_k_range(top_k):
    with pytest.raises(ValueError, match="top_k must be between 1 and 64"):
        GenerationProgram(max_context=5, top_k=top_k)


def test_generation_top_k_cannot_exceed_output_size(tmp_path):
    model = CachedLM(context=4, layers=1).eval()
    with pytest.raises(ValueError, match=r"top_k \(14\) exceeds output size \(13\)"):
        transpile(
            model,
            GenerationProgram(max_context=4, top_k=14),
            str(tmp_path / "top_k_too_large"),
        )


def test_generation_names_max_context_beyond_the_position_table(tmp_path):
    model = CachedLM(context=4, layers=1).eval()
    with pytest.raises(UnsupportedModelError, match=r"max_context \(5\) is probably larger"):
        transpile(model, GenerationProgram(max_context=5), str(tmp_path / "overflow"))


def test_eval_conv_batchnorm_is_folded_without_mutating_model(tmp_path):
    torch.manual_seed(42)
    model = nn.Sequential(nn.Conv1d(3, 4, 3, padding=1), nn.BatchNorm1d(4)).eval()
    original_weight = model[0].weight.detach().clone()
    x = torch.randn(1, 3, 5)
    path = tmp_path / "folded_batchnorm"
    transpile(model, x, str(path))
    actual = torch.tensor(
        _run(load_sprite(path.with_suffix(".sprite3")), x.flatten().tolist())
    ).reshape_as(model(x))
    torch.testing.assert_close(actual, model(x), atol=1e-4, rtol=0)
    torch.testing.assert_close(model[0].weight, original_weight)
    assert isinstance(model[1], nn.BatchNorm1d)


def test_whole_neuron_pruning_changes_hidden_shape_and_exports(tmp_path):
    torch.manual_seed(43)
    model = nn.Sequential(
        nn.Linear(6, 12), nn.GELU(approximate="tanh"), nn.Linear(12, 4),
    ).eval()
    config = CompressionConfig(neuron_pruning=0.5)
    transformed = prepare_compressed_model(model, config)
    assert transformed[0].out_features == 6
    assert transformed[2].in_features == 6
    assert model[0].out_features == 12
    x = torch.randn(2, 6)
    path = tmp_path / "neuron_pruned"
    transpile(model, x, str(path), compression=config)
    actual = torch.tensor(
        _run(load_sprite(path.with_suffix(".sprite3")), x.flatten().tolist())
    ).reshape_as(transformed(x))
    torch.testing.assert_close(actual, transformed(x), atol=1e-4, rtol=0)


def test_generation_benchmark_suite_bundles_stateless_and_cached(tmp_path):
    model = CachedLM(context=4, layers=1).eval()
    tokens = torch.tensor([[1, 2, 3, 4]])
    path = build_generation_benchmark_suite(
        [("cached_lm", model, GenerationProgram(4), tokens[:, :2])],
        tmp_path / "generation_suite.sb3",
        repeats=2,
    )
    project = load_project(path)
    assert [target["name"] for target in project["targets"]] == [
        "Stage", "cached_lm stateless", "cached_lm cached",
    ]
    results = next(
        entry for entry in project["targets"][0]["lists"].values()
        if entry[0] == "cattorch benchmark results"
    )
    assert results[1] == []


def test_parameter_resolution_uses_export_signature_without_name_collisions(tmp_path):
    class Nested(nn.Module):
        def __init__(self):
            super().__init__()
            self.bar = nn.Linear(2, 2, bias=False)

    class CollidingNames(nn.Module):
        def __init__(self):
            super().__init__()
            self.foo_bar = nn.Linear(2, 2, bias=False)
            self.foo = Nested()
            self.foo_bar.weight.data.fill_(1)
            self.foo.bar.weight.data.fill_(2)

        def forward(self, value):
            return self.foo_bar(value) + self.foo.bar(value)

    model = CollidingNames().eval()
    value = torch.tensor([[1.0, 2.0]])
    path = tmp_path / "colliding_state_names"
    transpile(model, value, str(path), storage=StorageConfig(compression=False))
    sprite = load_sprite(path.with_suffix(".sprite3"))
    input_names = {
        name for name in global_references(sprite)["lists"].values()
        if name.startswith("colliding_state_names input")
    }
    assert input_names == {"colliding_state_names input"}
    torch.testing.assert_close(
        torch.tensor(_run(sprite, value.flatten().tolist())),
        model(value).flatten(),
        atol=1e-5,
        rtol=0,
    )


def test_batchnorm_folding_requires_real_dataflow_connection(tmp_path):
    class Branched(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(3, 3)
            self.bn = nn.BatchNorm1d(3)

        def forward(self, value):
            return self.linear(value) + self.bn(value)

    torch.manual_seed(61)
    model = Branched().eval()
    model.bn.running_mean.copy_(torch.tensor([0.2, -0.3, 0.5]))
    model.bn.running_var.copy_(torch.tensor([0.5, 1.5, 2.0]))
    value = torch.randn(2, 3)
    path = tmp_path / "branched_batchnorm"
    transpile(model, value, str(path), storage=StorageConfig(compression=False))
    actual = torch.tensor(
        _run(load_sprite(path.with_suffix(".sprite3")), value.flatten().tolist())
    ).reshape_as(model(value))
    torch.testing.assert_close(actual, model(value), atol=1e-4, rtol=0)


@pytest.mark.parametrize(
    "left_shape,right_shape",
    [((2, 3), (2, 1)), ((2, 1), (2, 3)), ((2, 3, 4), (1, 3, 1))],
)
def test_exact_elementwise_supports_general_pytorch_broadcasting(
    tmp_path, left_shape, right_shape,
):
    class Add(nn.Module):
        def forward(self, left, right):
            return left + right

    left = torch.randn(left_shape)
    right = torch.randn(right_shape)
    path = tmp_path / f"broadcast_{len(left_shape)}_{len(right_shape)}"
    transpile(Add().eval(), (left, right), str(path), storage=StorageConfig(compression=False))
    emulator = SpriteEmulator(load_sprite(path.with_suffix(".sprite3")))
    emulator.lists["input"] = left.flatten().tolist()
    emulator.lists["input_1"] = right.flatten().tolist()
    emulator.run()
    torch.testing.assert_close(
        torch.tensor(emulator.lists["output"]),
        (left + right).flatten(),
        atol=1e-6,
        rtol=0,
    )


def test_identity_model_materializes_a_distinct_output(tmp_path):
    class Identity(nn.Module):
        def forward(self, value):
            return value

    value = torch.randn(2, 3)
    path = tmp_path / "identity"
    transpile(Identity().eval(), value, str(path))
    sprite = load_sprite(path.with_suffix(".sprite3"))
    assert set(global_references(sprite)["lists"].values()) >= {"identity input", "identity output"}
    torch.testing.assert_close(
        torch.tensor(_run(sprite, value.flatten().tolist())), value.flatten(),
    )


def test_multiple_model_outputs_are_preserved(tmp_path):
    class Pair(nn.Module):
        def forward(self, value):
            return value + 1, value * 2

    result = transpile(Pair().eval(), torch.ones(2), str(tmp_path / "pair"))
    assert tuple(value.list_name for value in result.outputs) == ("pair output", "pair output_1")


def test_training_dropout_is_exported_as_an_evaluation_copy(tmp_path):
    model = nn.Dropout(0.5).train()
    with pytest.warns(UserWarning, match="training mode"):
        result = transpile(model, torch.ones(4), str(tmp_path / "dropout"))
    assert model.training
    with pytest.warns(UserWarning, match="training mode"):
        assert verify(model, torch.ones(4), result).passed


def test_runtime_integer_cast_truncates_toward_zero(tmp_path):
    class ToInteger(nn.Module):
        def forward(self, value):
            return value.to(torch.int64)

    value = torch.tensor([1.2, -2.8, 0.0, 3.0])
    path = tmp_path / "dtype"
    transpile(ToInteger().eval(), value, str(path))
    assert _run(load_sprite(path.with_suffix(".sprite3")), value.tolist()) == [1, -2, 0, 3]


def test_evaluation_dropout_remains_a_safe_alias(tmp_path):
    value = torch.randn(4)
    path = tmp_path / "eval_dropout"
    transpile(nn.Dropout(0.5).eval(), value, str(path))
    torch.testing.assert_close(
        torch.tensor(_run(load_sprite(path.with_suffix(".sprite3")), value.tolist())),
        value,
    )


def test_masked_fill_supports_non_suffix_broadcasting(tmp_path):
    class Mask(nn.Module):
        def forward(self, value, mask):
            return value.masked_fill(mask, -10.0)

    value = torch.randn(2, 3)
    mask = torch.tensor([[True], [False]])
    path = tmp_path / "broadcast_mask"
    transpile(
        Mask().eval(), (value, mask), str(path),
        storage=StorageConfig(compression=False),
    )
    emulator = SpriteEmulator(load_sprite(path.with_suffix(".sprite3")))
    emulator.lists["input"] = value.flatten().tolist()
    emulator.lists["input_1"] = mask.flatten().tolist()
    emulator.run()
    torch.testing.assert_close(
        torch.tensor(emulator.lists["output"]),
        value.masked_fill(mask, -10.0).flatten(),
    )


def test_masked_fill_casts_its_value_to_the_tensors_dtype(tmp_path):
    class Fill(nn.Module):
        def forward(self, value):
            flags = value > 1
            filled = value.masked_fill(value > 2, 1.5)
            filled.masked_fill_(value == 0, -2.7)
            return filled + flags.masked_fill(value > 3, 0.5)

    model = Fill().eval()
    value = torch.tensor([[0, 1, 2], [3, 4, 2]])
    result = transpile(model, value, tmp_path / "integer")
    assert verify(model, value, result).passed


def test_neuron_pruning_requires_real_linear_activation_linear_dataflow():
    class BranchedMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.up = nn.Linear(4, 8)
            self.activation = nn.GELU()
            self.down = nn.Linear(8, 3)

        def forward(self, value, unrelated_hidden):
            return self.activation(self.up(value)), self.down(unrelated_hidden)

    model = BranchedMLP().eval()
    transformed = prepare_compressed_model(
        model,
        CompressionConfig(neuron_pruning=0.5),
    )
    assert transformed.up.out_features == 8
    assert transformed.down.in_features == 8


def test_transpile_returns_metadata_and_separates_path_from_sprite_name(tmp_path):
    model = nn.Linear(3, 2).eval()
    value = torch.randn(1, 3)
    result = transpile(
        model,
        value,
        tmp_path / "nested" / "model.sprite3",
        name="Friendly model",
    )
    assert isinstance(result, TranspileResult)
    assert result.path == tmp_path / "nested" / "model.sprite3"
    assert result.sprite_name == "Friendly model"
    assert result.archive_bytes == result.path.stat().st_size
    assert result.expanded_json_bytes > result.archive_bytes
    assert result.block_count > 0
    assert result.list_count > 0
    assert result.inputs[0].shape == (1, 3)
    assert result.output.shape == (1, 2)
    assert result.broadcasts == (
        "Friendly model init", "Friendly model forward", "Friendly model prepare for save",
    )
    assert result.inputs[0].list_name == "Friendly model input"
    assert load_sprite(result.path)["name"] == "Friendly model"


def test_transpile_defaults_sprite_name_to_path_stem_and_avoids_double_extension(tmp_path):
    result = transpile(nn.ReLU().eval(), torch.ones(2), tmp_path / "folder" / "relu.sprite3")
    assert result.path.name == "relu.sprite3"
    assert result.sprite_name == "relu"


@pytest.mark.parametrize("sig_figs", [True, 0, -1, 1.5])
def test_transpile_validates_significant_figures(tmp_path, sig_figs):
    with pytest.raises(ValueError, match="sig_figs"):
        transpile(nn.ReLU().eval(), torch.ones(2), tmp_path / "bad_sig_figs", sig_figs=sig_figs)


def test_verify_reports_exact_and_lossy_export_error(tmp_path):
    model = nn.Linear(3, 2, bias=False).eval()
    model.weight.data.copy_(torch.tensor([[0.1234567, -0.7654321, 0.3333333], [1.234567, 0.2, -0.4]]))
    value = torch.tensor([[0.7, -1.1, 2.3]])

    exact = transpile(model, value, tmp_path / "verify_exact")
    exact_report = verify(model, value, exact)
    assert exact_report.passed
    assert exact_report.expected_shape == (1, 2)
    assert exact_report.actual_values == 2

    lossy = transpile(
        model,
        value,
        tmp_path / "verify_lossy",
        storage=StorageConfig(precision="float16"),
    )
    lossy_report = verify(model, value, lossy, atol=0, rtol=0)
    assert not lossy_report.passed
    assert lossy_report.max_abs_error > 0
    assert lossy_report.worst_index in {0, 1}


def test_unsupported_operation_error_names_the_operation_and_module(tmp_path):
    class DigammaBlock(nn.Module):
        def forward(self, value):
            return torch.digamma(value)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = DigammaBlock()

        def forward(self, value):
            return self.features(value)

    with pytest.raises(UnsupportedOperationError) as caught:
        transpile(Model().eval(), torch.ones(2), tmp_path / "digamma")
    message = str(caught.value)
    assert "aten.digamma.default" in message
    assert "in module 'features'" in message
    assert "node" not in message


class _MLPReadElsewhere(nn.Module):
    """A Linear -> ReLU -> Linear path whose parameters ``read`` also uses directly."""

    def __init__(self, read):
        super().__init__()
        self.read = read
        self.up = nn.Linear(4, 16)
        self.activation = nn.ReLU()
        self.down = nn.Linear(16, 4)
        self.lin = nn.Linear(4, 4)

    def forward(self, value):
        mlp = self.down(self.activation(self.up(value)))
        if self.read == "up_weight":
            return mlp, value @ self.up.weight.T
        if self.read == "down_sum":
            return mlp + self.down.weight.sum()
        if self.read == "bias_mean":
            return mlp + self.up.bias.mean()
        return mlp, self.lin(value) + self.lin.weight.sum()


@pytest.mark.parametrize("read", ["up_weight", "down_sum", "bias_mean"])
def test_neuron_pruning_leaves_mlps_whose_parameters_are_read_elsewhere(tmp_path, read):
    torch.manual_seed(0)
    model = _MLPReadElsewhere(read).eval()
    value = torch.randn(2, 4)
    config = CompressionConfig(neuron_pruning=0.5)
    with pytest.warns(CattorchWarning, match="left 'up' and 'down' without neuron pruning"):
        result = transpile(model, value, tmp_path / read, compression=config)
    assert any("without neuron pruning" in message for message in result.warnings)
    expected = model(value)
    expected = expected if isinstance(expected, tuple) else (expected,)
    assert [tuple(spec.shape) for spec in result.outputs] == [tuple(item.shape) for item in expected]
    assert verify(model, value, result).passed


def test_weight_transforms_leave_modules_whose_parameters_are_read_elsewhere(tmp_path):
    torch.manual_seed(0)
    model = _MLPReadElsewhere("lin").eval()
    config = CompressionConfig(layers=LayerCompressionConfig(rank=1, block_pruning=0.5))
    with pytest.warns(CattorchWarning, match="left 'lin' without its low-rank"):
        transformed = prepare_compressed_model(model, config)
    assert isinstance(transformed.lin, nn.Linear)
    assert torch.equal(transformed.lin.weight, model.lin.weight)
    assert isinstance(transformed.up, nn.Sequential)


class _ClampLinear(nn.Linear):
    """A Linear subclass whose forward does more than read its weight."""

    def forward(self, value):
        return super().forward(value).clamp(min=0.0) * 3.0


class _ClampConv(nn.Conv1d):
    def forward(self, value):
        return super().forward(value).clamp(min=0.0) * 3.0


@pytest.mark.parametrize("kind", ["linear", "conv"])
def test_factorization_keeps_a_layer_whose_class_has_its_own_forward(tmp_path, kind):
    # Factoring puts two plain layers in place of the module, which would
    # drop the clamp and the scale.
    torch.manual_seed(0)
    if kind == "linear":
        model = nn.Sequential(_ClampLinear(16, 16), nn.Linear(16, 16)).eval()
        value = torch.randn(3, 16)
    else:
        model = nn.Sequential(_ClampConv(8, 8, 3), nn.Conv1d(8, 8, 1)).eval()
        value = torch.randn(1, 8, 6)
    config = CompressionConfig(layers=LayerCompressionConfig(rank=2))
    with pytest.warns(CattorchWarning, match="left '0' without its low-rank factorization: its class"):
        transformed = prepare_compressed_model(model, config)
    assert type(transformed[0]) is type(model[0])
    assert torch.equal(transformed[0].weight, model[0].weight)
    assert isinstance(transformed[1], nn.Sequential)
    with pytest.warns(CattorchWarning, match="has its own forward"):
        result = transpile(model, value, tmp_path / kind, compression=config)
    # Only the plain second layer is compressed.
    reference = prepare_compressed_model(model, config)
    assert verify(reference, value, result).passed


def test_factorization_keeps_a_layer_with_forward_hooks():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 16)).eval()
    model[0].register_forward_hook(lambda module, args, output: output * 2)
    config = CompressionConfig(layers=LayerCompressionConfig(rank=2))
    with pytest.warns(CattorchWarning, match="left '0' without its low-rank factorization: it has forward hooks"):
        transformed = prepare_compressed_model(model, config)
    assert type(transformed[0]) is nn.Linear and transformed[0]._forward_hooks
    assert isinstance(transformed[2], nn.Sequential)


def test_neuron_pruning_keeps_layers_with_forward_hooks():
    model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 4)).eval()
    model[2].register_forward_pre_hook(lambda module, args: (args[0] * 2,))
    with pytest.warns(CattorchWarning, match="left '2' without neuron pruning: it has forward hooks"):
        transformed = prepare_compressed_model(model, CompressionConfig(neuron_pruning=0.5))
    assert transformed[0].out_features == 16


@pytest.mark.parametrize("layer", ["attention", "encoder"])
def test_factorization_keeps_layers_a_torch_module_reads_itself(tmp_path, layer):
    # nn.MultiheadAttention reads out_proj.weight itself, and the encoder
    # layer may take a fast path that reads every weight.
    torch.manual_seed(0)
    if layer == "attention":
        inner = nn.MultiheadAttention(16, 2, batch_first=True)
        names = ["m.out_proj"]
    else:
        inner = nn.TransformerEncoderLayer(16, 2, 32, dropout=0.0, batch_first=True)
        names = ["m.self_attn.out_proj", "m.linear1", "m.linear2"]

    class Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = inner

        def forward(self, value):
            if layer == "attention":
                return self.m(value, value, value, need_weights=False)[0]
            return self.m(value)

    model = Wrap().eval()
    value = torch.randn(1, 3, 16)
    config = CompressionConfig(layers=LayerCompressionConfig(rank=2))
    with pytest.warns(CattorchWarning) as caught:
        result = transpile(model, value, tmp_path / layer, compression=config)
    messages = [str(item.message) for item in caught]
    for name in names:
        assert any(
            f"left {name!r} without its low-rank factorization: it belongs to 'm'" in message
            for message in messages
        ), (name, messages)
    assert verify(model, value, result).passed


def test_weight_transforms_check_every_program_method():
    class TwoMethods(nn.Module):
        def __init__(self):
            super().__init__()
            self.up = nn.Linear(4, 16)
            self.activation = nn.ReLU()
            self.down = nn.Linear(16, 4)

        def forward(self, value):
            return self.down(self.activation(self.up(value)))

        def weights(self, value):
            return value @ self.up.weight.T

    model = TwoMethods().eval()
    config = CompressionConfig(neuron_pruning=0.5)
    assert prepare_compressed_model(model, config).up.out_features == 8
    with pytest.warns(CattorchWarning, match="without neuron pruning"):
        transformed = prepare_compressed_model(model, config, methods=("forward", "weights"))
    assert transformed.up.out_features == 16


@pytest.mark.parametrize("inner,outputs", [(32, 29), (384, 129), (16, 35)])
def test_unaligned_grouped_linear_matches_pytorch(tmp_path, inner, outputs):
    torch.manual_seed(11)
    model = nn.Linear(inner, outputs).eval()
    value = torch.randn(3, inner)
    base = tmp_path / f"unaligned_{inner}_{outputs}"
    result = transpile(
        model, value, str(base),
        storage=StorageConfig(compression=False),
    )
    assert verify(model, value, result, atol=1e-4).passed
    sprite = load_sprite(base.with_suffix(".sprite3"))
    variables = {entry[0] for entry in sprite["variables"].values()}
    assert "_sum a" in variables


def test_causal_value_transpose_eliminates_head_concat_copy(tmp_path):
    class CausalHeadBlock(nn.Module):
        def __init__(self, embed=32, heads=2, seq=16):
            super().__init__()
            self.heads = heads
            self.head_dim = embed // heads
            self.qkv = nn.Linear(embed, 3 * embed)
            self.proj = nn.Linear(embed, embed)
            self.register_buffer("mask", torch.triu(torch.ones(seq, seq, dtype=torch.bool), 1))

        def forward(self, x):
            bsz, seq, embed = x.shape
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            q = q.view(bsz, seq, self.heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, seq, self.heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, seq, self.heads, self.head_dim).transpose(1, 2)
            scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
            attn = torch.softmax(scores.masked_fill(self.mask, float("-inf")), dim=-1)
            context = (attn @ v).transpose(1, 2).contiguous().view(bsz, seq, embed)
            return self.proj(context)

    torch.manual_seed(12)
    model = CausalHeadBlock().eval()
    value = torch.randn(1, 16, 32)
    base = tmp_path / "causal_transpose"
    result = transpile(
        model, value, str(base),
        storage=StorageConfig(compression=False),
    )
    assert verify(model, value, result, atol=1e-4).passed
    sprite = load_sprite(base.with_suffix(".sprite3"))
    variables = {entry[0] for entry in sprite["variables"].values()}
    assert "_transpose_input_order" not in variables


@pytest.mark.parametrize(
    "left_shape,right_shape,transposed",
    [
        ((8, 32), (32, 64), False),
        ((2, 12, 16), (2, 16, 32), False),
        ((6, 20), (29, 20), True),
    ],
)
def test_grouped_matmul_matches_pytorch(tmp_path, left_shape, right_shape, transposed):
    class MatMulPair(nn.Module):
        def forward(self, a, b):
            return a @ (b.transpose(-2, -1) if transposed else b)

    torch.manual_seed(13)
    a = torch.randn(*left_shape)
    b = torch.randn(*right_shape)
    result = transpile(
        MatMulPair().eval(), (a, b), str(tmp_path / "mm"),
        storage=StorageConfig(compression=False),
    )
    assert verify(MatMulPair().eval(), (a, b), result, atol=1e-4).passed


def test_elementwise_chain_fuses_broadcast_operands_and_unary_math(tmp_path):
    class BroadcastMath(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.randn(16))
            self.bias = nn.Parameter(torch.randn(16))
            self.row_bias = nn.Parameter(torch.randn(4, 1))

        def forward(self, x, var):
            inv = torch.rsqrt(var + 1e-5)
            return torch.relu(torch.sigmoid(x * inv) * self.scale + self.bias + self.row_bias)

    torch.manual_seed(91)
    model = BroadcastMath().eval()
    x = torch.randn(2, 4, 16)
    var = torch.rand(2, 4, 1) + 0.1
    graph = _prepare_graph(model, (x, var))
    # Both [add, rsqrt] and [mul, sigmoid, mul, add, add, relu] fuse.
    assert len(graph.elementwise_fusions) == 2
    result = transpile(model, (x, var), str(tmp_path / "bcast_chain"))
    assert verify(model, (x, var), result, atol=1e-4).passed


def test_elementwise_chain_broadcasts_with_dynamic_extent(tmp_path):
    class DynamicScaleShift(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.randn(8))
            self.bias = nn.Parameter(torch.randn(8))

        def forward(self, x):
            return torch.tanh(self.scale * x + self.bias)

    torch.manual_seed(92)
    model = DynamicScaleShift().eval()
    example = torch.randn(1, 3, 8)
    graph = _prepare_graph(model, (example,), dynamic_inputs={0: ("seq", 1, 8, 1)})
    assert len(graph.elementwise_fusions) == 1
    result = transpile(
        model, example, str(tmp_path / "dyn_bcast"),
        dynamic={0: {1: (1, 8)}},
    )
    longer = torch.randn(1, 5, 8)
    assert verify(model, longer, result, atol=1e-4).passed


def test_multi_input_cat_uses_single_pass_without_accumulators(tmp_path):
    class MultiCat(nn.Module):
        def forward(self, a, b, c):
            return torch.cat((a, b, c, a), dim=-1)

    torch.manual_seed(93)
    model = MultiCat().eval()
    a = torch.randn(2, 3, 4)
    b = torch.randn(2, 3, 5)
    c = torch.randn(2, 3, 2)
    result = transpile(
        model, (a, b, c), str(tmp_path / "multi_cat"),
        storage=StorageConfig(compression=False),
    )
    assert verify(model, (a, b, c), result, atol=1e-4).passed
    sprite = load_sprite(result.path)
    variables = {entry[0] for entry in sprite["variables"].values()}
    assert "_cat_index_3" in variables
    assert not any("temporary" in str(entry[0]) for entry in sprite["lists"].values())


@pytest.mark.parametrize("mode", ["chunk", "split", "slice"])
@pytest.mark.parametrize("gate_first", [True, False])
def test_packed_gate_up_swiglu_fusion_is_exact(tmp_path, mode, gate_first):
    class PackedSwiGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Linear(12, 16)
            self.down = nn.Linear(8, 6)

        def forward(self, x):
            proj = self.gate_up_proj(x)
            if mode == "chunk":
                a, b = proj.chunk(2, dim=-1)
            elif mode == "split":
                a, b = torch.split(proj, 8, dim=-1)
            else:
                a, b = proj[..., :8], proj[..., 8:]
            gated = (nn.functional.silu(a) * b) if gate_first else (a * nn.functional.silu(b))
            return self.down(gated)

    torch.manual_seed(94)
    model = PackedSwiGLU().eval()
    x = torch.randn(2, 5, 12)
    graph = _prepare_graph(model, (x,))
    assert len(graph.paired_swiglu_fusions) == 1
    result = transpile(model, x, str(tmp_path / f"packed_{mode}_{gate_first}"))
    assert verify(model, x, result, atol=1e-4).passed
    sprite = load_sprite(result.path)
    lists = {entry[0] for entry in sprite["lists"].values()}
    assert not any("gate_up_proj" in name for name in lists)
    assert any("gate_weight" in name for name in lists)
    assert any("value_weight" in name for name in lists)


def test_packed_gate_up_swiglu_quantized_and_sharded(tmp_path, small_list_limit):
    from cattorch import QuantizationConfig

    small_list_limit(260)

    class PackedSwiGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Linear(16, 48, bias=False)

        def forward(self, x):
            g, u = self.gate_up_proj(x).chunk(2, dim=-1)
            return nn.functional.silu(g) * u

    torch.manual_seed(95)
    model = PackedSwiGLU().eval()
    x = torch.randn(2, 16)
    result = transpile(
        model, x, str(tmp_path / "packed_q"),
        quantization=QuantizationConfig(bits=8, group_size=16, min_quantized_values=64),
    )
    assert verify(model, x, result, atol=0.1).passed
    sprite = load_sprite(result.path)
    lists = {entry[0] for entry in sprite["lists"].values()}
    assert sum("gate_weight_" in name for name in lists) > 1
    assert sum("value_weight_" in name for name in lists) > 1


@pytest.mark.parametrize("largest", [True, False])
def test_one_pass_sorted_topk_matches_pytorch_without_taken_list(tmp_path, largest):
    class TopKPair(nn.Module):
        def __init__(self, k, dim):
            super().__init__()
            self.k = k
            self.dim = dim

        def forward(self, x):
            vals, ids = torch.topk(x, self.k, dim=self.dim, largest=largest)
            return vals, ids.float()

    # Distinct values verify exact match with torch.topk across partial and strided cases.
    distinct = torch.tensor([
        [[3.1, 1.2, 4.5, 2.0, 5.4, 0.3], [4.1, 3.9, 4.8, -1.0, 2.2, 6.0]],
        [[1.4, 5.1, 2.3, 5.9, 3.0, 4.2], [-2.5, 0.1, -2.0, 7.3, 3.2, 1.1]],
    ])
    for name, k, dim in [("partial_last", 3, -1), ("full_strided", 2, 1)]:
        model = TopKPair(k, dim).eval()
        result = transpile(model, distinct, str(tmp_path / f"topk_{largest}_{name}"))
        assert verify(model, distinct, result, atol=1e-6).passed
        sprite = load_sprite(result.path)
        lists = {str(entry[0]) for entry in sprite["lists"].values()}
        assert not any("topk_taken" in item for item in lists)

    # Equal values preserve lower position first, matching Scratch top-k tie semantics,
    # and single-group top-k omits `topk_bases`.
    from sprite_helpers import SpriteEmulator

    ties = torch.tensor([3.0, 1.0, 3.0, 2.0, 5.0, 0.0])
    tie_res = transpile(TopKPair(3, -1).eval(), ties, str(tmp_path / f"topk_{largest}_ties"))
    tie_sprite = load_sprite(tie_res.path)
    tie_lists = {str(entry[0]) for entry in tie_sprite["lists"].values()}
    assert not any("topk_bases" in item for item in tie_lists)
    em = SpriteEmulator(tie_sprite)
    em.lists["input"] = ties.tolist()
    em.run_procedure("cattorch forward")
    assert em.lists["output_1"] == ([4, 0, 2] if largest else [5, 1, 3])


def test_static_program_outputs_omit_redundant_length_checks(tmp_path):
    from cattorch import EntryPoint, ExportProgram, Input, Output, State, StateInput, StateUpdate

    class StaticAndDynamic(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("buf", torch.zeros(3))

        def forward_static(self, x, buf):
            next_buf = buf + x
            return next_buf * 2, next_buf

        def forward_dynamic(self, x):
            return x + 1

    model = StaticAndDynamic().eval()
    program = ExportProgram(
        entrypoints=(
            EntryPoint(
                "static",
                method="forward_static",
                arguments=(Input("x", torch.randn(3)), StateInput("buf")),
                returns=(Output("out"), StateUpdate("buf")),
            ),
            EntryPoint(
                "dynamic",
                method="forward_dynamic",
                arguments=(Input("x", torch.randn(2, 2), dynamic=(1, 4)),),
                returns=(Output("dyn_out"),),
            ),
        ),
        states=(State("buf", model.buf, mode="replace"),),
    )
    result = transpile(model, program, str(tmp_path / "prog_checks"))
    sprite = load_sprite(result.path)
    literals = [
        str(val)
        for block in sprite["blocks"].values()
        for inp in block.get("inputs", {}).values()
        if isinstance(inp, list) and len(inp) > 1 and isinstance(inp[1], list) and len(inp[1]) > 1
        for val in inp[1][1:]
    ]
    assert literals.count("wrong number of items: prog_checks static out") == 0
    assert literals.count("wrong number of items: prog_checks state buf") == 1
    assert literals.count("wrong number of items: prog_checks dynamic dyn_out") == 1


@pytest.mark.parametrize("half", [False, True])
def test_rope_shares_index_map_when_cos_sin_shapes_match(tmp_path, half):
    import cattorch  # noqa: F401 - registers torch.ops.cattorch

    op = torch.ops.cattorch.rotary_half if half else torch.ops.cattorch.rotary_embedding

    class NonSuffixRoPE(nn.Module):
        def forward(self, value, cos, sin):
            return op(value, cos, sin)

    torch.manual_seed(97)
    # Broadcast across dim -2 (not a suffix), so _broadcast_index emits an index table.
    value = torch.randn(1, 3, 2, 8)
    angles = torch.randn(1, 3, 1, 8)
    cos, sin = torch.cos(angles), torch.sin(angles)
    result = transpile(NonSuffixRoPE().eval(), (value, cos, sin), str(tmp_path / f"rope_{half}"))
    assert verify(NonSuffixRoPE().eval(), (value, cos, sin), result, atol=1e-5).passed
    list_names = {str(entry[0]) for entry in load_sprite(result.path)["lists"].values()}
    assert sum("_rope index map" in name for name in list_names) == 1
    assert not any("_rope cos map" in name or "_rope sin map" in name for name in list_names)
