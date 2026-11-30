import copy

import pytest
import torch
import torch.nn.functional as F

from cattorch import CodegenConfig, QuantizationConfig, StorageConfig, transpile
from cattorch.storage.quantization import _symmetric_matrix, quantize_model
from cattorch.config.quantization import effective_group_size
from cattorch.interface import TOKEN_IDS
from cattorch.verify import round_as_stored
from sprite_helpers import SpriteEmulator, load_sprite


def test_quantization_config_validation_and_row_aligned_groups():
    assert effective_group_size(112, 64) == 56
    assert effective_group_size(192, 64) == 64
    for bits in (4, 6, 8):
        assert QuantizationConfig(bits=bits).bits == bits
    with pytest.raises(ValueError, match="bits"):
        QuantizationConfig(bits=3)
    with pytest.raises(ValueError, match="method"):
        QuantizationConfig(bits=4, method="awq")
    with pytest.raises(ValueError, match="damp_percent"):
        QuantizationConfig(bits=4, damp_percent=0)


def test_gptq_improves_activation_weighted_error_over_symmetric():
    torch.manual_seed(9)
    source = torch.nn.Linear(12, 7, bias=False).eval()
    with torch.no_grad():
        source.weight.mul_(3)
    calibration = torch.randn(128, 12)
    calibration[:, 0] *= 20
    calibration[:, 1] *= 0.05
    symmetric = copy.deepcopy(source)
    gptq = copy.deepcopy(source)

    common = dict(bits=4, group_size=6, min_quantized_values=1)
    quantize_model(symmetric, QuantizationConfig(method="symmetric", **common), None)
    report = quantize_model(
        gptq,
        QuantizationConfig(
            method="gptq", min_calibration_rows=1, **common,
        ),
        [calibration],
    )

    symmetric_error = (symmetric(calibration) - source(calibration)).square().mean()
    gptq_error = (gptq(calibration) - source(calibration)).square().mean()
    assert gptq_error < symmetric_error
    assert report.gptq_values == source.weight.numel()
    assert report.symmetric_values == 0


class _FunctionalLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(6, 5))

    def forward(self, value):
        return F.linear(value, self.weight)


class _StackedExperts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(3, 4, 5))

    def forward(self, value):
        return sum(F.linear(value, self.weight[index]) for index in range(3))


def test_gptq_captures_functional_linear_and_stacked_weight_views():
    functional = _FunctionalLinear().eval()
    functional_report = quantize_model(
        functional,
        QuantizationConfig(
            bits=4, method="gptq", min_quantized_values=1,
            min_calibration_rows=1,
        ),
        [torch.randn(4, 5)],
    )
    assert [item.name for item in functional_report.tensors] == ["weight"]
    assert functional_report.gptq_values == 30

    experts = _StackedExperts().eval()
    expert_report = quantize_model(
        experts,
        QuantizationConfig(
            bits=4, method="gptq", min_quantized_values=1,
            min_calibration_rows=1,
        ),
        [torch.randn(4, 5)],
    )
    assert expert_report.gptq_values == experts.weight.numel()
    assert len(expert_report.tensors) == 3


def test_unobserved_stacked_experts_fall_back_independently():
    class OneExpert(_StackedExperts):
        # The bank is read whole, as an expert family's operation reads it,
        # so export stores every expert; only the first one is observed.
        def forward(self, value):
            return F.linear(value, self.weight[0]) + (self.weight * value.mean()).sum()

    model = OneExpert().eval()
    report = quantize_model(
        model,
        QuantizationConfig(
            bits=4, method="gptq", min_quantized_values=1,
            min_calibration_rows=1,
        ),
        [torch.randn(4, 5)],
    )
    assert report.gptq_values == 20
    assert report.symmetric_values == 40
    assert [item.method for item in report.tensors] == [
        "gptq", "symmetric", "symmetric",
    ]


@torch.no_grad()
def test_a_weight_read_in_two_layouts_is_quantized_once_and_its_float16_copy_reported(
    tmp_path,
):
    # ``weight`` and ``weight.T`` group the same values along different axes.
    # One layout is quantized once; storage keeps the other use's copy in
    # float16, and the report and warnings say so.
    class Bidirectional(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(8, 8))

        def forward(self, value):
            return F.linear(F.linear(value, self.weight), self.weight.T)

    torch.manual_seed(3)
    model = Bidirectional().eval()
    config = QuantizationConfig(
        bits=4, method="gptq", min_quantized_values=1, min_calibration_rows=1,
    )
    report = quantize_model(copy.deepcopy(model), config, [torch.randn(4, 8)])
    assert [(item.name, item.method) for item in report.tensors] == [("weight", "gptq")]
    result = transpile(
        model, torch.randn(4, 8), tmp_path / "both", quantization=config,
        calibration=[torch.randn(4, 8)],
    )
    assert [
        (item.name, item.method, item.values) for item in result.quantization.tensors
    ] == [("weight", "gptq", 64), ("weight[float16]", "float16", 64)]
    assert result.quantization.gptq_values == result.quantization.quantized_values == 64
    copy_reason = result.quantization.tensors[1].fallback_reason
    assert copy_reason.startswith("64 of these values are also stored in integers")
    assert [warning for warning in result.warnings if "quantized weight" in warning] == [
        "quantized weight 'weight': 64 of its values are stored as float16, not int4 "
        "(a second copy): storage reads the values in groups along a different axis "
        "than they were quantized in"
    ]


def test_missing_gptq_statistics_use_reported_symmetric_fallback():
    class EmbeddingOnly(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(32, 8)

        def forward(self, tokens):
            return self.embedding(tokens)

    model = EmbeddingOnly().eval()
    report = quantize_model(
        model,
        QuantizationConfig(
            bits=4, method="gptq", min_quantized_values=1,
            min_calibration_rows=1,
        ),
        [torch.tensor([[1, 2, 3]])],
    )
    assert report.gptq_values == 0
    assert report.symmetric_values == model.embedding.weight.numel()
    assert report.tensors[0].fallback_reason == "no compatible linear activation statistics"


@pytest.mark.parametrize("bits", [4, 6, 8])
def test_transpile_gptq_reconstructs_expected_weights_in_scratch(tmp_path, bits):
    torch.manual_seed(bits)
    model = torch.nn.Linear(8, 4, bias=False).eval()
    value = torch.randn(2, 8)
    calibration = [torch.randn(8, 8)]
    config = QuantizationConfig(
        bits=bits,
        method="gptq",
        group_size=4,
        min_quantized_values=1,
        min_calibration_rows=1,
    )
    expected_model = copy.deepcopy(model)
    quantize_model(expected_model, config, calibration)
    original_weight = model.weight.detach().clone()

    result = transpile(
        model,
        value,
        tmp_path / f"gptq-{bits}",
        quantization=config,
        calibration=calibration,
        codegen=CodegenConfig(unrolling="compact", id_namespace=""),
    )
    emulator = SpriteEmulator(load_sprite(result.path))
    emulator.lists["input"] = value.flatten().tolist()
    emulator.run()

    torch.testing.assert_close(
        torch.tensor(emulator.lists["output"]),
        expected_model(value).flatten(),
        atol=1e-5,
        rtol=0,
    )
    assert torch.equal(model.weight, original_weight)
    assert result.quantization is not None
    assert result.quantization.bits == bits
    assert emulator.variables["cattorch quantization method"] == "gptq"
    assert emulator.variables["cattorch quantization bits"] == bits


def test_transpile_quantization_validation(tmp_path):
    model = torch.nn.Linear(3, 2).eval()
    value = torch.randn(1, 3)
    gptq = QuantizationConfig(
        bits=4, method="gptq", min_quantized_values=1,
    )
    with pytest.raises(ValueError, match="GPTQ needs calibration="):
        transpile(model, value, tmp_path / "missing", quantization=gptq)
    with pytest.raises(ValueError, match=r"QuantizationConfig\(bits=4\)"):
        StorageConfig(precision="int4")


def test_row_aligned_quantization_preserves_large_grouped_linear(tmp_path):
    torch.manual_seed(21)
    model = torch.nn.Linear(384, 128, bias=False).eval()
    value = torch.randn(1, 384)
    config = QuantizationConfig(
        bits=4, method="symmetric", group_size=64,
        min_quantized_values=1,
    )
    expected_model = copy.deepcopy(model)
    quantize_model(expected_model, config, None)
    result = transpile(
        model,
        value,
        tmp_path / "grouped-row-aligned",
        quantization=config,
        codegen=CodegenConfig(unrolling="compact", id_namespace=""),
    )
    emulator = SpriteEmulator(load_sprite(result.path))
    assert "_cattorch interleave grouped weights for epoch %s" in emulator._procedures
    emulator.lists["input"] = value.flatten().tolist()
    emulator.run()
    torch.testing.assert_close(
        torch.tensor(emulator.lists["output"]),
        expected_model(value).flatten(),
        atol=1e-5,
        rtol=1e-5,
    )


@torch.no_grad()
def test_quantization_keeps_float_buffers_out_of_integer_storage(tmp_path):
    from cattorch import verify

    class TableModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            generator = torch.Generator().manual_seed(5)
            self.register_buffer(
                "table", torch.rand((4, 8), generator=generator) * 2 - 1,
            )

        def forward(self, value):
            return value + self.table

    model = TableModel().eval()
    example = torch.zeros(4, 8)
    result = transpile(
        model, example, tmp_path / "table",
        quantization=QuantizationConfig(bits=4, min_quantized_values=1),
    )
    comparison = verify(model, example, result, atol=1e-3)
    assert comparison.passed, comparison


@torch.no_grad()
def test_quantization_exports_nonfinite_float_mask_buffers(tmp_path):
    from cattorch import verify

    class MaskModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer(
                "mask", torch.full((8, 8), float("-inf")).triu(1),
            )

        def forward(self, value):
            return torch.softmax(value + self.mask, dim=-1)

    model = MaskModel().eval()
    example = torch.randn(8, 8)
    result = transpile(
        model, example, tmp_path / "mask",
        quantization=QuantizationConfig(bits=4, min_quantized_values=1),
    )
    comparison = verify(model, example, result, atol=1e-4)
    assert comparison.passed, comparison


class _RightHandMatMul(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(64, 48))

    def forward(self, value):
        return value @ self.weight


class _TiedHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(96, 32)
        self.mix = torch.nn.Linear(32, 32, bias=False)

    def forward(self, tokens):
        hidden = torch.relu(self.mix(self.embedding(tokens)))
        return hidden @ self.embedding.weight.T


@pytest.mark.parametrize("method", ["symmetric", "gptq"])
@pytest.mark.parametrize("model_type", [_RightHandMatMul, _TiedHead])
@torch.no_grad()
def test_right_hand_matmul_weights_use_integer_storage_that_matches_eager(
    tmp_path, monkeypatch, method, model_type,
):
    import cattorch.storage.static as static_storage

    torch.manual_seed(4)
    model = model_type().eval()
    if model_type is _TiedHead:
        example = torch.randint(0, 96, (4,))
        calibration = [torch.randint(0, 96, (16,)) for _ in range(20)]
    else:
        example = torch.randn(4, 64)
        calibration = [torch.randn(16, 64) for _ in range(20)]
    config = QuantizationConfig(
        bits=4, method=method, min_quantized_values=1,
        **({"min_calibration_rows": 64} if method == "gptq" else {}),
    )
    expected_model = copy.deepcopy(model)
    quantize_model(
        expected_model, config, calibration if method == "gptq" else None,
        orientation_inputs=[(example,)],
    )

    precisions = []
    original = static_storage._static_storage_precision

    def record(tensor, storage, *args):
        precision = original(tensor, storage, *args)
        if isinstance(tensor, torch.Tensor) and tensor.ndim == 2:
            precisions.append(precision)
        return precision

    monkeypatch.setattr(static_storage, "_static_storage_precision", record)
    result = transpile(
        model, example, tmp_path / f"{model_type.__name__}-{method}",
        quantization=config,
        calibration=calibration if method == "gptq" else None,
    )
    assert precisions and set(precisions) == {"int4"}
    names = [tensor.name for tensor in result.quantization.tensors]
    assert len(names) == len(set(names)), names

    emulator = SpriteEmulator(load_sprite(result.path))
    emulator.lists["input"] = example.flatten().tolist()
    emulator.run_procedure("cattorch forward")
    expected = expected_model(example).flatten()
    torch.testing.assert_close(
        torch.tensor([float(value) for value in emulator.lists["output"]]),
        expected, atol=1e-4, rtol=1e-5,
    )


class _QuantizedAndPlainMatMuls(torch.nn.Module):
    """Two same-shaped right-hand weights, only one of them quantized."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(384, 400) * 0.05)
        self.register_buffer("table", torch.randn(384, 400) * 0.05)

    def forward(self, value):
        return value @ self.weight + value @ self.table


@torch.no_grad()
def test_same_shaped_matmul_weights_are_each_sharded_at_their_own_storage_cap(tmp_path):
    # Each weight is laid out as a transposed copy. The quantized one fits
    # one list in int8; the buffer is stored in float16, capped at half a
    # list, and so must be cut into whole four-row groups. Its copy can reuse
    # the first copy's freed memory, which must not make it reuse that
    # copy's shard size.
    torch.manual_seed(0)
    model = _QuantizedAndPlainMatMuls().eval()
    example = torch.randn(1, 384)
    config = QuantizationConfig(bits=8)
    result = transpile(model, example, tmp_path / "matmuls", quantization=config)

    expected_model = copy.deepcopy(model)
    quantize_model(expected_model, config, None, orientation_inputs=[(example,)])
    emulator = SpriteEmulator(load_sprite(result.path))
    emulator.lists["input"] = example.flatten().tolist()
    emulator.run_procedure("cattorch forward")
    torch.testing.assert_close(
        torch.tensor([float(value) for value in emulator.lists["output"]]),
        expected_model(example).flatten(),
        atol=1e-3,
        rtol=1e-4,
    )


class _Conv1D(torch.nn.Module):
    """Transformers' ``Conv1D``: an ``(in, out)`` weight used through ``addmm``."""

    def __init__(self, width, outputs):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(width, outputs) * 0.2)
        self.bias = torch.nn.Parameter(torch.randn(outputs) * 0.2)

    def forward(self, value):
        shape = value.shape[:-1] + (self.weight.shape[-1],)
        flat = value.reshape(-1, value.shape[-1])
        return torch.addmm(self.bias, flat, self.weight).view(shape)


class _Conv1DPair(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = _Conv1D(64, 96)
        self.down = _Conv1D(96, 48)

    def forward(self, value):
        return self.down(torch.relu(self.up(value)))


def _record_matrix_precisions(monkeypatch):
    import cattorch.storage.static as static_storage

    precisions = []
    original = static_storage._static_storage_decision

    def record(tensor, storage, *args, **kwargs):
        decision = original(tensor, storage, *args, **kwargs)
        if isinstance(tensor, torch.Tensor) and tensor.ndim == 2:
            precisions.append((tuple(tensor.shape), decision[0]))
        return decision

    monkeypatch.setattr(static_storage, "_static_storage_decision", record)
    return precisions


@pytest.mark.parametrize(
    ("bits", "method", "fold_limit"),
    [(8, "symmetric", None), (4, "symmetric", None), (4, "gptq", None), (8, "symmetric", 1000)],
    ids=["int8", "int4", "int4-gptq", "int8-above-fold-limit"],
)
@torch.no_grad()
def test_addmm_weights_are_stored_as_integers_grouped_over_their_inputs(
    tmp_path, monkeypatch, bits, method, fold_limit,
):
    # ``addmm(bias, x, weight)`` is a linear layer whose weight is stored
    # transposed. It must be quantized over its input width, the layout it is
    # stored in, or storage cannot hold it in integers. A weight above the
    # constant-folding size limit (GPT-2's at full width) is still stored
    # transposed instead of transposed at run time.
    if fold_limit is not None:
        import cattorch.capture.graph as graph_module

        monkeypatch.setitem(
            graph_module.fold_static_values.__kwdefaults__, "element_limit", fold_limit,
        )
    torch.manual_seed(6)
    model = _Conv1DPair().eval()
    example = torch.randn(1, 3, 64)
    calibration = [torch.randn(1, 16, 64) for _ in range(8)] if method == "gptq" else None
    config = QuantizationConfig(
        bits=bits, method=method, group_size=32, min_quantized_values=1,
        **({"min_calibration_rows": 64} if method == "gptq" else {}),
    )
    expected_model = copy.deepcopy(model)
    report = quantize_model(
        expected_model, config, calibration, orientation_inputs=[(example,)],
    )
    expected_method = "gptq" if method == "gptq" else "symmetric"
    weights = {item.name: item for item in report.tensors if item.name.endswith("weight")}
    assert set(weights) == {"up.weight", "down.weight"}
    for name, item in weights.items():
        assert (item.method, item.fallback_reason) == (expected_method, None), name
        assert item.effective_group_size == 32
    # Every group runs along an input row of the stored (out, in) matrix.
    for module in (expected_model.up, expected_model.down):
        stored = module.weight.T
        assert torch.equal(_symmetric_matrix(stored, config)[0], stored)
        # Biases are vectors; storage keeps them in float16.
        module.bias.copy_(module.bias.half().float())

    precisions = _record_matrix_precisions(monkeypatch)
    result = transpile(
        model, example, tmp_path / f"conv1d-{bits}-{method}",
        quantization=config, calibration=calibration,
    )
    assert {shape for shape, _ in precisions} == {(96, 64), (48, 96)}
    assert {precision for _, precision in precisions} == {f"int{bits}"}
    assert [item.method for item in result.quantization.tensors if item.name.endswith("weight")] == [
        expected_method, expected_method,
    ]

    emulator = SpriteEmulator(load_sprite(result.path))
    emulator.lists["input"] = example.flatten().tolist()
    emulator.run_procedure("cattorch forward")
    torch.testing.assert_close(
        torch.tensor([float(value) for value in emulator.lists["output"]]),
        expected_model(example).flatten(),
        atol=1e-4, rtol=1e-5,
    )


@pytest.mark.parametrize("method", ["symmetric", "gptq"])
@torch.no_grad()
def test_gpt2_conv1d_weights_are_stored_as_integers_in_generation(
    tmp_path, monkeypatch, method,
):
    transformers = pytest.importorskip("transformers")
    from cattorch import GenerationProgram

    torch.manual_seed(2)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=96, n_positions=8, n_embd=32, n_layer=1, n_head=2,
        bos_token_id=0, eos_token_id=0,
    )).eval()
    assert model.lm_head.weight is model.transformer.wte.weight
    config = QuantizationConfig(
        bits=8, method=method, min_quantized_values=512,
        **({"min_calibration_rows": 32} if method == "gptq" else {}),
    )
    calibration = (
        [torch.randint(0, 96, (1, 8)) for _ in range(8)] if method == "gptq" else None
    )
    expected_model = copy.deepcopy(model)
    quantize_model(
        expected_model, config, calibration,
        orientation_inputs=[(torch.zeros(1, 8, dtype=torch.long),)],
    )

    precisions = _record_matrix_precisions(monkeypatch)
    result = transpile(
        model, GenerationProgram(max_context=8), tmp_path / f"gpt2-{method}",
        quantization=config, calibration=calibration,
    )
    # c_attn, c_proj, c_fc and the MLP's c_proj, the tied table and positions.
    assert {precision for _, precision in precisions} == {"int8"}, precisions
    by_name = {item.name: item for item in result.quantization.tensors}
    for name in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
        item = by_name[f"transformer.h.0.{name}.weight"]
        assert item.method == ("gptq" if method == "gptq" else "symmetric"), item
        assert item.fallback_reason is None, item

    tokens = [3, 1, 95]
    emulator = SpriteEmulator(load_sprite(result.path))
    emulator.run_procedure("cattorch init")
    emulator.lists[TOKEN_IDS] = tokens
    emulator.run_procedure("cattorch prefill")
    assert emulator.variables["cattorch status"] == "ok"
    logits = torch.tensor([float(value) for value in emulator.lists["cattorch logits"]])
    expected = expected_model(torch.tensor([tokens])).logits[0, -1]
    # Biases and layer norms are stored in float16.
    torch.testing.assert_close(logits, expected, atol=2e-3, rtol=0)


@torch.no_grad()
def test_addmm_weights_are_stored_as_integers_in_export_programs(tmp_path, monkeypatch):
    from cattorch import EntryPoint, ExportProgram, Input, Output, verify

    torch.manual_seed(7)
    model = _Conv1DPair().eval()
    program = ExportProgram(entrypoints=(
        EntryPoint(
            "run", method="forward",
            arguments=(Input("value", torch.randn(1, 2, 64)),),
            returns=(Output("result"),),
        ),
    ))
    config = QuantizationConfig(bits=8, min_quantized_values=1)
    precisions = _record_matrix_precisions(monkeypatch)
    result = transpile(model, program, tmp_path / "conv1d-program", quantization=config)
    assert {shape for shape, _ in precisions} == {(96, 64), (48, 96)}
    assert {precision for _, precision in precisions} == {"int8"}
    comparison = verify(model, program, result, atol=2e-3, quantization=config)
    assert comparison.passed, comparison


class _Functional(torch.nn.Module):
    """Parameters used through ``forward(self, value)``, a plain function."""

    def __init__(self, forward, **parameters):
        super().__init__()
        self._forward = forward
        for name, value in parameters.items():
            if isinstance(value, torch.nn.Module):
                setattr(self, name, value)
            else:
                setattr(self, name, torch.nn.Parameter(torch.randn(*value) * 0.3))

    def forward(self, value):
        return self._forward(self, value)


_MATRIX_PRODUCTS = {
    "einsum-bi,oi": (lambda s, x: torch.einsum("bi,oi->bo", x, s.w), {"w": (24, 32)}, (4, 32)),
    "einsum-bi,io": (lambda s, x: torch.einsum("bi,io->bo", x, s.w), {"w": (32, 24)}, (4, 32)),
    "einsum-...i,oi": (
        lambda s, x: torch.einsum("...i,oi->...o", x, s.w), {"w": (24, 32)}, (2, 3, 32),
    ),
    "einsum-bhi,hoi": (
        lambda s, x: torch.einsum("bhi,hoi->bho", x.view(4, 2, 16), s.w),
        {"w": (2, 24, 16)}, (4, 32),
    ),
    "tensordot": (
        lambda s, x: torch.tensordot(x, s.w, dims=([1], [0])), {"w": (32, 24)}, (4, 32),
    ),
    "bilinear": (
        lambda s, x: s.bilinear(x, x[:, :16]),
        {"bilinear": torch.nn.Bilinear(32, 16, 8)}, (4, 32),
    ),
    "bmm": (lambda s, x: torch.bmm(torch.stack((x, -x)), s.w), {"w": (2, 32, 24)}, (4, 32)),
    "matmul-broadcast": (
        lambda s, x: (x @ s.w).sum(0) + (s.v @ x.T).transpose(-1, -2).sum(0),
        {"w": (2, 32, 24), "v": (3, 24, 32)}, (4, 32),
    ),
    "weight-on-left": (
        lambda s, x: (s.w @ x.T).T + torch.mv(s.w, x[0]) + torch.addmv(s.b, s.w, x[1]),
        {"w": (24, 32), "b": (24,)}, (4, 32),
    ),
}


@pytest.mark.parametrize(
    ("case", "bits", "method", "fold_limit"),
    [
        *((case, bits, method, None) for case in _MATRIX_PRODUCTS
          for bits, method in ((8, "symmetric"), (4, "gptq"))),
        ("einsum-bi,io", 8, "symmetric", 100),
        ("bilinear", 8, "symmetric", 100),
    ],
    ids=str,
)
@torch.no_grad()
def test_matrix_product_weights_are_stored_as_integers_grouped_over_their_inputs(
    tmp_path, monkeypatch, case, bits, method, fold_limit,
):
    # einsum, tensordot, bilinear, bmm and products with the weight on the
    # left each read a weight as matrices. Each is quantized over its input
    # width, the axis storage groups it along, so it is stored in integers,
    # and GPTQ calibrates it. A weight above the folding size limit is still
    # rearranged at export, not in Scratch.
    import cattorch.storage.static as static_storage

    if fold_limit is not None:
        import cattorch.capture.graph as graph_module

        monkeypatch.setitem(
            graph_module.fold_static_values.__kwdefaults__, "element_limit", fold_limit,
        )
    forward, parameters, shape = _MATRIX_PRODUCTS[case]
    torch.manual_seed(11)
    model = _Functional(forward, **parameters).eval()
    example = torch.randn(*shape)
    calibration = [torch.randn(*shape) for _ in range(8)] if method == "gptq" else None
    config = QuantizationConfig(
        bits=bits, method=method, group_size=8, min_quantized_values=1,
        **({"min_calibration_rows": 16} if method == "gptq" else {}),
    )
    expected_model = copy.deepcopy(model)
    report = quantize_model(expected_model, config, calibration, orientation_inputs=[(example,)])
    assert report.tensors
    for item in report.tensors:
        assert (item.method, item.fallback_reason) == (method, None), item
    for parameter in expected_model.parameters():
        if parameter.ndim == 1:
            # Storage keeps vectors such as biases in float16.
            parameter.copy_(parameter.half().float())

    precisions = []
    original = static_storage._static_storage_precision

    def record(tensor, storage, *args):
        precision = original(tensor, storage, *args)
        if isinstance(tensor, torch.Tensor) and tensor.ndim >= 2:
            precisions.append((tuple(tensor.shape), precision))
        return precision

    monkeypatch.setattr(static_storage, "_static_storage_precision", record)
    result = transpile(
        model, example, tmp_path / "product", quantization=config,
        calibration=calibration,
    )
    assert precisions
    assert {precision for _, precision in precisions} == {f"int{bits}"}, precisions
    assert not [warning for warning in result.warnings if "quantized weight" in warning]
    assert [item.method for item in result.quantization.tensors] == [
        item.method for item in report.tensors
    ]

    emulator = SpriteEmulator(load_sprite(result.path))
    emulator.lists["input"] = example.flatten().tolist()
    emulator.run_procedure("cattorch forward")
    torch.testing.assert_close(
        torch.tensor([float(value) for value in emulator.lists["output"]]),
        expected_model(example).flatten(),
        atol=1e-4, rtol=1e-5,
    )


@pytest.mark.parametrize(
    ("module", "names"),
    [
        (torch.nn.LSTM(16, 8, batch_first=True), ("r.weight_ih_l0", "r.weight_hh_l0")),
        (torch.nn.GRU(16, 8), ("r.weight_ih_l0", "r.weight_hh_l0")),
        (torch.nn.RNN(16, 8, batch_first=True), ("r.weight_ih_l0", "r.weight_hh_l0")),
        (
            torch.nn.LSTM(16, 8, num_layers=2, batch_first=True),
            ("r.weight_ih_l0", "r.weight_hh_l0", "r.weight_ih_l1", "r.weight_hh_l1"),
        ),
        (
            torch.nn.GRU(16, 8, num_layers=2, bidirectional=True),
            tuple(
                f"r.weight_{kind}_l{layer}{suffix}"
                for kind in ("ih", "hh") for layer in (0, 1) for suffix in ("", "_reverse")
            ),
        ),
        # The projection reads the cell output before projection, which no
        # output shows; it falls back.
        (
            torch.nn.LSTM(16, 8, proj_size=4, batch_first=True),
            ("r.weight_ih_l0", "r.weight_hh_l0"),
        ),
        (
            torch.nn.MultiheadAttention(16, 2, batch_first=True),
            ("r.in_proj_weight", "r.out_proj.weight"),
        ),
    ],
    ids=[
        "lstm", "gru", "rnn", "lstm-2-layers", "gru-2-layers-bidirectional",
        "lstm-projected", "multihead-attention",
    ],
)
@torch.no_grad()
def test_gptq_calibrates_recurrent_and_fused_attention_weights(module, names):
    # In inference mode each of these runs as one fused operation. Weights
    # whose inputs the operation shows are calibrated; the rest fall back,
    # and say so.
    torch.manual_seed(12)
    model = _Functional(
        (lambda s, x: s.r(x, x, x, need_weights=False)[0])
        if isinstance(module, torch.nn.MultiheadAttention) else (lambda s, x: s.r(x)[0]),
        r=copy.deepcopy(module),
    ).eval()
    config = QuantizationConfig(
        bits=4, method="gptq", group_size=8, min_quantized_values=1, min_calibration_rows=16,
    )
    reference = copy.deepcopy(model)
    report = quantize_model(model, config, [torch.randn(2, 5, 16) for _ in range(4)])
    by_name = {item.name: item for item in report.tensors}
    assert {name for name, item in by_name.items() if item.method == "gptq"} == set(names)
    for item in report.tensors:
        assert (item.method == "gptq") == (item.fallback_reason is None), item
    value = torch.randn(2, 5, 16)
    torch.testing.assert_close(model(value), reference(value), atol=0.3, rtol=0)


@torch.no_grad()
def test_weights_computed_from_parameters_are_quantized_as_computed(tmp_path, monkeypatch):
    # A weight computed from parameters is quantized as the matrix product
    # reads it, with GPTQ; its parameters stay unrounded, the sprite stores
    # it in integers, and PyTorch then computes with the stored values.
    from torch.nn.utils import parametrizations

    torch.manual_seed(13)
    models = {
        "scaled": (_Functional(lambda s, x: F.linear(x, s.w * s.g), w=(24, 32), g=(24, 1)),
                   "weight computed from g, w", ("g", "w")),
        # LoRA: the sum is computed, and ``w`` is also read on its own.
        "lora": (_Functional(
            lambda s, x: F.linear(x, s.w + s.b @ s.a) + x @ s.w.T, w=(24, 32), a=(2, 32), b=(24, 2),
        ), "weight computed from a, b, w", ("a", "b", "w")),
        "weight-norm": (_Functional(
            lambda s, x: s.l(x), l=parametrizations.weight_norm(torch.nn.Linear(32, 24)),
        ), "l.weight", ("l.parametrizations.weight.original0", "l.parametrizations.weight.original1")),
    }
    config = QuantizationConfig(
        bits=4, method="gptq", group_size=8, min_quantized_values=1, min_calibration_rows=16,
    )
    example = torch.randn(2, 32)
    calibration = [torch.randn(4, 32) for _ in range(8)]
    for case, (model, name, sources) in models.items():
        model.eval()
        original = copy.deepcopy(model.state_dict())
        precisions = _record_matrix_precisions(monkeypatch)
        result = transpile(
            model, example, tmp_path / case, quantization=config, calibration=calibration,
        )
        assert all(torch.equal(value, model.state_dict()[key]) for key, value in original.items())
        computed = [item for item in result.quantization.tensors if item.sources]
        assert [(item.name, item.method, item.sources) for item in computed] == [
            (name, "gptq", sources),
        ], case
        assert {precision for _, precision in precisions} == {"int4"}, case
        assert not [warning for warning in result.warnings if "float16" in warning], case

        reference = copy.deepcopy(model)
        quantize_model(reference, config, calibration)
        for key in ("g", "a", "b", "l.parametrizations.weight.original1"):
            if key in original:
                assert torch.equal(reference.state_dict()[key], original[key]), (case, key)
        round_as_stored(reference, StorageConfig(), quantization=config)
        emulator = SpriteEmulator(load_sprite(result.path))
        emulator.lists["input"] = example.flatten().tolist()
        emulator.run_procedure("cattorch forward")
        torch.testing.assert_close(
            torch.tensor([float(value) for value in emulator.lists["output"]]),
            reference(example).flatten(), atol=1e-5, rtol=1e-5,
        )


@torch.no_grad()
def test_einsum_and_bilinear_weights_are_stored_as_integers_in_export_programs(
    tmp_path, monkeypatch,
):
    from cattorch import EntryPoint, ExportProgram, Input, Output, verify

    torch.manual_seed(14)
    model = _Functional(
        lambda s, x: s.bilinear(torch.einsum("bi,oi->bo", x, s.w), x),
        w=(24, 32), bilinear=torch.nn.Bilinear(24, 32, 8),
    ).eval()
    program = ExportProgram(entrypoints=(
        EntryPoint(
            "run", method="forward",
            arguments=(Input("value", torch.randn(3, 32)),),
            returns=(Output("result"),),
        ),
    ))
    config = QuantizationConfig(bits=8, group_size=8, min_quantized_values=1)
    precisions = _record_matrix_precisions(monkeypatch)
    result = transpile(model, program, tmp_path / "program", quantization=config)
    assert {shape for shape, _ in precisions} == {(24, 32), (256, 24)}
    assert {precision for _, precision in precisions} == {"int8"}
    comparison = verify(model, program, result, atol=1e-4, quantization=config)
    assert comparison.passed, comparison


@torch.no_grad()
def test_gptq_calibrates_grouped_and_transposed_convolutions(tmp_path, monkeypatch):
    # A convolution maps every input window linearly, so GPTQ calibrates
    # each group of kernels over its windows. Its groups run over each
    # output channel's whole fan-in (2 x 3 x 3 here, so 6 of at most 8), and
    # a transposed convolution's within one kernel (3), as storage reads
    # them, so the kernels stay integers.
    import cattorch.storage.static as static_storage

    torch.manual_seed(15)
    model = _Functional(
        lambda s, x: s.up(torch.relu(s.grouped(x.view(1, 4, 4, 4))).view(1, 8, 16)).flatten(),
        grouped=torch.nn.Conv2d(4, 8, 3, padding=1, groups=2),
        up=torch.nn.ConvTranspose1d(8, 4, 3, stride=2),
    ).eval()
    example = torch.randn(1, 64)
    calibration = [torch.randn(1, 64) for _ in range(8)]
    config = QuantizationConfig(
        bits=4, method="gptq", group_size=8, min_quantized_values=1, min_calibration_rows=16,
    )
    expected_model = copy.deepcopy(model)
    report = quantize_model(expected_model, config, calibration)
    weights = {item.name: item for item in report.tensors if "weight" in item.name}
    assert set(weights) == {
        "grouped.weight[offset=0,shape=(4, 2, 3, 3)]",
        "grouped.weight[offset=72,shape=(4, 2, 3, 3)]",
        "up.weight",
    }
    for name, item in weights.items():
        assert (item.method, item.fallback_reason, item.effective_group_size) == (
            "gptq", None, 3 if name == "up.weight" else 6,
        )
        # A window per output position: 4 x 4, and 33 from the transpose.
        assert item.calibration_rows == 8 * (33 if name == "up.weight" else 16)
    for parameter in expected_model.parameters():
        if parameter.ndim == 1:
            parameter.copy_(parameter.half().float())

    precisions = []
    original = static_storage._static_storage_precision

    def record(tensor, storage, *args):
        precision = original(tensor, storage, *args)
        if isinstance(tensor, torch.Tensor) and tensor.ndim >= 3:
            precisions.append((tuple(tensor.shape), precision))
        return precision

    monkeypatch.setattr(static_storage, "_static_storage_precision", record)
    result = transpile(
        model, example, tmp_path / "convolutions", quantization=config,
        calibration=calibration,
    )
    # The transposed kernel is stored flipped, as a plain convolution's.
    kernels = {(8, 2, 3, 3), (4, 8, 3)}
    assert kernels <= {shape for shape, _ in precisions}
    assert {precision for shape, precision in precisions if shape in kernels} == {"int4"}
    assert not [warning for warning in result.warnings if "GPTQ fallback" in warning]

    emulator = SpriteEmulator(load_sprite(result.path))
    emulator.lists["input"] = example.flatten().tolist()
    emulator.run_procedure("cattorch forward")
    torch.testing.assert_close(
        torch.tensor([float(value) for value in emulator.lists["output"]]),
        expected_model(example).flatten(),
        atol=1e-4, rtol=1e-5,
    )


@torch.no_grad()
def test_weights_copied_into_another_layout_are_stored_as_integers(tmp_path, monkeypatch):
    # A model can copy a weight into the layout it uses, or use a view of
    # such a copy. The parameter is quantized as the copy is used, so the
    # copy the model makes from it is on storage's grid, and GPTQ calibrates
    # it.
    torch.manual_seed(16)
    model = _Functional(
        lambda s, x: torch.relu(F.linear(x, s.w.t().contiguous())) @ s.v.T.contiguous().T,
        w=(32, 24), v=(24, 16),
    ).eval()
    example = torch.randn(4, 32)
    calibration = [torch.randn(4, 32) for _ in range(8)]
    config = QuantizationConfig(
        bits=4, method="gptq", group_size=8, min_quantized_values=1, min_calibration_rows=16,
    )
    expected_model = copy.deepcopy(model)
    report = quantize_model(expected_model, config, calibration)
    assert [(item.name, item.method, item.fallback_reason) for item in report.tensors] == [
        ("w", "gptq", None), ("v", "gptq", None),
    ]

    precisions = _record_matrix_precisions(monkeypatch)
    result = transpile(
        model, example, tmp_path / "copies", quantization=config,
        calibration=calibration,
    )
    assert sorted(set(precisions)) == [((16, 24), "int4"), ((24, 32), "int4")]
    assert not [warning for warning in result.warnings if "quantized weight" in warning]

    emulator = SpriteEmulator(load_sprite(result.path))
    emulator.lists["input"] = example.flatten().tolist()
    emulator.run_procedure("cattorch forward")
    torch.testing.assert_close(
        torch.tensor([float(value) for value in emulator.lists["output"]]),
        expected_model(example).flatten(),
        atol=1e-4, rtol=1e-5,
    )


_REGIONS = {
    # Fused QKV slices cover the parameter between them.
    "slices": (lambda s, x: sum(F.linear(x, s.w[i * 8:(i + 1) * 8]) for i in range(3)), (24, 16)),
    # Disjoint interleaved rows.
    "even-odd-rows": (lambda s, x: F.linear(x, s.w[::2]) + F.linear(x, s.w[1::2]), (16, 16)),
    # A linear half and a right-hand half, each grouped over its own inputs.
    "linear-and-right-halves": (
        lambda s, x: F.linear(x, s.w[:16]) + x @ s.w[16:], (32, 16),
    ),
    # Two uses that read one matrix the same way share one region.
    "linear-and-transposed-right": (
        lambda s, x: F.linear(x, s.w) + torch.tanh(x) @ s.w.T, (16, 16),
    ),
}


@pytest.mark.parametrize("case", sorted(_REGIONS))
@torch.no_grad()
def test_each_region_of_a_parameter_is_quantized_once_in_its_uses_layout(case):
    forward, shape = _REGIONS[case]
    torch.manual_seed(21)
    model = _Functional(forward, w=shape).eval()
    original = model.w.detach().clone()
    gptq = QuantizationConfig(
        bits=4, method="gptq", group_size=8, min_quantized_values=1, min_calibration_rows=1,
    )
    report = quantize_model(copy.deepcopy(model), gptq, [torch.randn(32, 16)])
    assert report.quantized_values == report.gptq_values == original.numel(), report
    assert all(item.fallback_reason is None for item in report.tensors), report
    symmetric = QuantizationConfig(bits=4, group_size=8, min_quantized_values=1)
    report = quantize_model(model, symmetric, None, orientation_inputs=[torch.randn(2, 16)])
    assert report.quantized_values == original.numel(), report
    if case == "linear-and-right-halves":
        # Each half is rounded once, over its own inputs.
        assert torch.equal(model.w[:16], _symmetric_matrix(original[:16], symmetric)[0])
        assert torch.equal(model.w[16:], _symmetric_matrix(original[16:].T, symmetric)[0].T)


@torch.no_grad()
def test_report_follows_storage_for_parameter_slices(tmp_path, monkeypatch):
    # Column halves on the right of matrix products are stored transposed,
    # grouped over their inputs as quantized, so storage keeps them in int4.
    torch.manual_seed(22)
    model = _Functional(
        lambda s, x: torch.cat([x @ half for half in s.w.chunk(2, 1)], -1), w=(32, 64),
    ).eval()
    precisions = _record_matrix_precisions(monkeypatch)
    result = transpile(
        model, torch.randn(2, 32), tmp_path / "halves",
        quantization=QuantizationConfig(bits=4, min_quantized_values=1),
    )
    assert {precision for _, precision in precisions} == {"int4"}
    assert [(item.method, item.values) for item in result.quantization.tensors] == [
        ("symmetric", 1024), ("symmetric", 1024),
    ]
    assert not [warning for warning in result.warnings if "float16" in warning]


@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("scale_precision", ["float16", "float32"])
def test_quantized_values_are_a_fixed_point_of_the_storage_codec(bits, scale_precision):
    # Group maxima across the subnormal scale range, where rounding the scale
    # used to leave a group's largest code one short and storage then
    # rejected the whole tensor.
    from cattorch.storage.static import _check_integer_codec_grid
    from cattorch.storage.codecs import StorageConfig, quantized_storage

    generator = torch.Generator().manual_seed(bits)
    low = -150 if scale_precision == "float32" else -30
    for exponent in range(low, 2, 3):
        for group in (1, 3, 8):
            config = QuantizationConfig(
                bits=bits, group_size=group, scale_precision=scale_precision,
            )
            values = torch.randn(16, group * 2, generator=generator) * 2.0 ** exponent
            quantized, size, _ = _symmetric_matrix(values, config)
            storage = quantized_storage(StorageConfig(), config)
            assert _check_integer_codec_grid(quantized, storage, size, ()), (exponent, group)


@torch.no_grad()
def test_small_weights_stay_in_integers(tmp_path, monkeypatch):
    model = torch.nn.Linear(64, 64, bias=False).eval()
    model.weight[0].copy_(torch.linspace(-0.000784, 0.000784, 64))
    precisions = _record_matrix_precisions(monkeypatch)
    result = transpile(
        model, torch.randn(1, 64), tmp_path / "small",
        quantization=QuantizationConfig(bits=8, min_quantized_values=1),
    )
    assert {precision for _, precision in precisions} == {"int8"}
    assert [item.method for item in result.quantization.tensors] == ["symmetric"]


@torch.no_grad()
def test_vectors_stay_float16_and_derived_weights_leave_parameters_unrounded():
    from torch.nn.utils import parametrizations

    torch.manual_seed(23)
    attention = torch.nn.MultiheadAttention(16, 2, batch_first=True, add_bias_kv=True)
    model = _Functional(
        lambda s, x: s.a(x, x, x, need_weights=False)[0] + s.n(x.flatten(1)).view(x.shape),
        a=attention, n=parametrizations.weight_norm(torch.nn.Linear(32, 32, bias=False)),
    ).eval()
    reference = copy.deepcopy(model)
    report = quantize_model(
        model, QuantizationConfig(bits=4, min_quantized_values=1), None,
        orientation_inputs=[torch.randn(1, 2, 16)],
    )
    # ``bias_k`` and ``bias_v`` are (1, 1, 16) vectors and the weight norm's
    # gain a (32, 1) one; the weight norm's direction is only an ingredient
    # of the weight it computes, which is what is quantized.
    assert {item.name for item in report.tensors} == {
        "a.in_proj_weight", "a.out_proj.weight", "n.weight",
    }
    for name in (
        "a.bias_k", "a.bias_v", "n.parametrizations.weight.original0",
        "n.parametrizations.weight.original1",
    ):
        assert torch.equal(model.get_parameter(name), reference.get_parameter(name)), name


@torch.no_grad()
def test_program_quantization_reports_user_names_and_forwards_storage_warnings(tmp_path):
    from cattorch import EntryPoint, ExportProgram, Input, Output

    torch.manual_seed(24)
    model = _Functional(lambda s, x: F.linear(x, s.w) + x @ s.w, w=(16, 16)).eval()
    program = ExportProgram(entrypoints=(EntryPoint(
        "run", method="forward",
        arguments=(Input("value", torch.randn(2, 16)),), returns=(Output("result"),),
    ),))
    result = transpile(
        model, program, tmp_path / "program",
        quantization=QuantizationConfig(bits=8, min_quantized_values=1),
    )
    assert [item.name for item in result.quantization.tensors] == ["w", "w[float16]"]
    assert [warning for warning in result.warnings if warning.startswith("quantized weight")]


def test_quantization_errors_name_the_calibration_item_and_the_parameter():
    model = torch.nn.Linear(8, 4).eval()
    config = QuantizationConfig(
        bits=4, method="gptq", min_quantized_values=1, min_calibration_rows=1,
    )
    with pytest.raises(ValueError, match=r"calibration\[1\] \(inputs \(2, 5\) float32\)"):
        quantize_model(copy.deepcopy(model), config, [torch.randn(2, 8), torch.randn(2, 5)])
    with torch.no_grad():
        model.weight[0, 0] = float("inf")
    with pytest.raises(ValueError, match=r"finite values \(parameter 'weight'\)"):
        quantize_model(model, config, [torch.randn(2, 8)])


def _forward(result, example):
    emulator = SpriteEmulator(load_sprite(result.path))
    emulator.lists["input"] = example.flatten().tolist()
    emulator.run_procedure("cattorch forward")
    return torch.tensor([float(value) for value in emulator.lists["output"]])


@torch.no_grad()
@pytest.mark.parametrize("quantized", [False, True], ids=["float32", "int8"])
def test_right_hand_matmul_weight_whose_four_rows_never_fit_a_list(
    tmp_path, small_list_limit, monkeypatch, quantized,
):
    # The weight runs as 36 outputs of 1,500 inputs, four at a time, but a
    # list holds at most two of its rows: it was cut into one- or two-row
    # shards, which the four-row kernel rejects. Float storage reads it with
    # the plain matmul instead; integer storage keeps it whole in the
    # output-major layout it was quantized in, for the generic sharder.
    small_list_limit(4000)
    torch.manual_seed(0)
    model = _Functional(lambda s, x: x @ s.w, w=(1500, 36)).eval()
    example = torch.randn(1, 1500)
    config = QuantizationConfig(bits=8, min_quantized_values=1024) if quantized else None
    precisions = _record_matrix_precisions(monkeypatch)
    result = transpile(model, example, tmp_path / "matmul", quantization=config)
    expected_model = copy.deepcopy(model)
    if quantized:
        quantize_model(expected_model, config, None, orientation_inputs=[(example,)])
        assert set(precisions) == {((36, 1500), "int8")}
    torch.testing.assert_close(
        _forward(result, example), expected_model(example).flatten(), atol=1e-4, rtol=1e-4,
    )


@torch.no_grad()
@pytest.mark.parametrize("compression", [True, False], ids=["compressed", "uncompressed"])
def test_every_row_shard_of_a_quantized_weight_keeps_its_integers(
    tmp_path, small_list_limit, compression,
):
    # 11 rows of 416 values are cut into shards of nine rows and two. The
    # weight is above min_quantized_values, so it is quantized; its last
    # shard, below the threshold on its own, was stored in float16.
    small_list_limit(4000)
    torch.manual_seed(0)
    model = torch.nn.Linear(416, 11).eval()
    example = torch.randn(1, 416)
    config = QuantizationConfig(bits=8, min_quantized_values=1024)
    result = transpile(
        model, example, tmp_path / "linear", quantization=config,
        storage=StorageConfig(compression=compression),
    )
    expected_model = copy.deepcopy(model)
    quantize_model(expected_model, config, None, orientation_inputs=[(example,)])
    # The float16 shard put the last two outputs 2e-4 off.
    torch.testing.assert_close(
        _forward(result, example), expected_model(example).flatten(), atol=5e-5, rtol=0,
    )


@torch.no_grad()
def test_grouped_weight_stored_in_float16_beside_integers_is_cut_at_its_cap(
    tmp_path, small_list_limit,
):
    # Integer storage keeps the buffer in float16, capping each of its lists
    # at half a list: 2,000 values, which ends inside a four-row group of its
    # 96-value rows. The Linear's row shards must be cut to that cap, not to
    # the list limit, or storage splits a group.
    small_list_limit(4000)
    torch.manual_seed(0)
    model = _Functional(lambda s, x: F.linear(s.linear(x), s.table), linear=torch.nn.Linear(96, 96))
    model.register_buffer("table", torch.randn(512, 96) * 0.05)
    model.eval()
    example = torch.randn(1, 96)
    config = QuantizationConfig(bits=8, min_quantized_values=1024)
    result = transpile(model, example, tmp_path / "linear", quantization=config)
    expected_model = copy.deepcopy(model)
    quantize_model(expected_model, config, None, orientation_inputs=[(example,)])
    torch.testing.assert_close(
        _forward(result, example), expected_model(example).flatten(), atol=1e-3, rtol=1e-3,
    )


@torch.no_grad()
def test_integers_no_smaller_than_float16_stay_float16(tmp_path, monkeypatch):
    # A prime input width has only groups of one value, so int8 codes and a
    # float16 scale each take 24 bits, more than float16's 16; the matrix
    # stays float16, unrounded, and the report says why. A 1x1 convolution is
    # grouped over its input channels like a linear layer, so it is int8.
    torch.manual_seed(25)
    model = _Functional(
        lambda s, x: s.prime(x) + s.point(x[:, :64].reshape(1, 64, 1, 1)).flatten()[None, :97],
        prime=torch.nn.Linear(97, 97, bias=False), point=torch.nn.Conv2d(64, 128, 1, bias=False),
    ).eval()
    example = torch.randn(1, 97)
    config = QuantizationConfig(bits=8, min_quantized_values=1024)
    precisions = []
    import cattorch.storage.static as static_storage
    original = static_storage._static_storage_precision

    def record(tensor, storage, *args):
        precision = original(tensor, storage, *args)
        if isinstance(tensor, torch.Tensor) and tensor.numel() >= 1024:
            precisions.append((tuple(tensor.shape), precision))
        return precision

    monkeypatch.setattr(static_storage, "_static_storage_precision", record)
    result = transpile(model, example, tmp_path / "skip", quantization=config)
    report = {item.name: item for item in result.quantization.tensors}
    assert (report["prime.weight"].method, report["prime.weight"].fallback_reason) == (
        "float16",
        "int8 storage would take 24 bits per value (groups of 1, each with a 16-bit "
        "scale), no fewer than float16's 16",
    )
    assert (report["point.weight"].method, report["point.weight"].effective_group_size) == (
        "symmetric", 64,
    )
    assert sorted(set(precisions)) == [((97, 97), "float16"), ((128, 64, 1, 1), "int8")]
    reference = copy.deepcopy(model)
    quantize_model(reference, config, None, orientation_inputs=[(example,)])
    assert torch.equal(reference.prime.weight, model.prime.weight)
    round_as_stored(reference, StorageConfig(), quantization=config)
    torch.testing.assert_close(
        _forward(result, example), reference(example).flatten(), atol=1e-5, rtol=1e-5,
    )


@torch.no_grad()
def test_overrides_choose_each_weights_precision(tmp_path, monkeypatch):
    # Everything int4 but the tied embedding, read as the output head, which
    # an override keeps in int8; one sprite decodes both formats.
    from cattorch import QuantizationOverride

    torch.manual_seed(26)
    model = _TiedHead().eval()
    example = torch.tensor([3, 7, 95])
    config = QuantizationConfig(bits=4, min_quantized_values=1, overrides={"embedding": 8})
    precisions = _record_matrix_precisions(monkeypatch)
    result = transpile(model, example, tmp_path / "tied", quantization=config)
    assert sorted(set(precisions)) == [((32, 32), "int4"), ((96, 32), "int8")]
    assert [
        (item.name, item.bits, item.override) for item in result.quantization.tensors
    ] == [("mix.weight", 4, None), ("embedding.weight", 8, "embedding")]
    reference = copy.deepcopy(model)
    quantize_model(reference, config, None, orientation_inputs=[(example,)])
    torch.testing.assert_close(
        _forward(result, example), reference(example).flatten(), atol=1e-5, rtol=1e-5,
    )

    # The longest key wins; None keeps float16; a QuantizationOverride sets
    # the group size too.
    config = QuantizationConfig(bits=8, min_quantized_values=1, overrides={
        "mix": QuantizationOverride(bits=4, group_size=8), "embedding.weight": None,
        "embedding": 6,
    })
    report = quantize_model(
        copy.deepcopy(model), config, None, orientation_inputs=[(example,)],
    )
    assert [
        (item.name, item.method, item.bits, item.effective_group_size, item.override)
        for item in report.tensors
    ] == [
        ("mix.weight", "symmetric", 4, 8, "mix"),
        ("embedding.weight", "float16", None, None, "embedding.weight"),
    ]
    with pytest.raises(ValueError, match="unknown quantization override key.*'head'"):
        quantize_model(
            copy.deepcopy(model), QuantizationConfig(bits=4, overrides={"head": 8}), None,
            orientation_inputs=[(example,)],
        )
    with pytest.raises(ValueError, match="needs a QuantizationConfig with method='gptq'"):
        QuantizationConfig(bits=4, overrides={"mix": QuantizationOverride(bits=4, method="gptq")})


def _sequential_gptq(matrix, hessian, config):
    """GPTQ with its error feedback applied after every column."""
    from cattorch.storage.codecs import group_scales

    work = matrix.double().clone()
    width = work.shape[1]
    group = effective_group_size(width, config.group_size)
    hessian = hessian.clone()
    hessian.diagonal().add_(config.damp_percent * float(hessian.diagonal().mean()))
    factor = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True,
    )
    qmax = (1 << (config.bits - 1)) - 1
    result = torch.empty_like(work)
    for column in range(width):
        if column % group == 0:
            scales = torch.from_numpy(group_scales(
                work[:, column:column + group].abs().amax(dim=1).numpy(), qmax,
                config.scale_precision,
            ))
        result[:, column] = torch.round(work[:, column] / scales).clamp(-qmax, qmax) * scales
        error = (work[:, column] - result[:, column]) / factor[column, column]
        work[:, column + 1:] -= error[:, None] * factor[column, column + 1:]
    return result


def test_blocked_gptq_matches_column_by_column_error_feedback(monkeypatch):
    # Lazy batch updates only reorder the arithmetic; blocks hold whole
    # groups, so every group's scale sees the same columns.
    from cattorch.storage.quantization import _gptq_matrix

    torch.manual_seed(27)
    matrix = torch.randn(12, 48, dtype=torch.float64) * 0.2
    inputs = torch.randn(200, 48, dtype=torch.float64) @ torch.randn(48, 48, dtype=torch.float64)
    hessian = inputs.T @ inputs
    config = QuantizationConfig(bits=4, method="gptq", group_size=12, block_size=20)
    blocked, group = _gptq_matrix(matrix, hessian, config)
    assert group == 12
    torch.testing.assert_close(blocked, _sequential_gptq(matrix, hessian, config), rtol=0, atol=1e-12)

    # A matrix too wide for a Hessian falls back to symmetric quantization.
    import cattorch.storage.quantization as quantization

    monkeypatch.setattr(quantization, "_GPTQ_MAX_WIDTH", 16)
    model = _Functional(lambda s, x: F.linear(x, s.w), w=(8, 32)).eval()
    report = quantize_model(model, QuantizationConfig(
        bits=4, method="gptq", min_quantized_values=1, min_calibration_rows=1,
    ), [torch.randn(4, 32)])
    (item,) = report.tensors
    assert (item.method, item.fallback_reason) == (
        "symmetric", "input width 32 is above 16; its GPTQ Hessian would take 0.0 GiB",
    )


class _UntiedLM(torch.nn.Module):
    """A hand-written language model: untied head with a bias, then a scale."""

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(96, 32)
        self.mix = torch.nn.Linear(32, 48)
        self.head = torch.nn.Linear(48, 96)

    def forward(self, tokens):
        return self.head(torch.tanh(self.mix(self.embedding(tokens)))) * 0.5


class _RecurrentLM(_UntiedLM):
    def __init__(self):
        super().__init__()
        self.mix = torch.nn.GRU(32, 48, batch_first=True)

    def forward(self, tokens):
        return self.head(self.mix(self.embedding(tokens))[0]) * 0.5

    def step(self, token, hidden):
        output, hidden = self.mix(self.embedding(token), hidden)
        return self.head(output) * 0.5, hidden


def _gpt2_lm(tied=True):
    transformers = pytest.importorskip("transformers")
    return transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=80, n_positions=8, n_embd=32, n_layer=1, n_head=2,
        bos_token_id=0, eos_token_id=0, tie_word_embeddings=tied,
    ))


@pytest.mark.parametrize("kind", ["tied", "untied", "recurrent"])
@torch.no_grad()
def test_generation_output_head_is_int8_by_default_at_4_bits(tmp_path, monkeypatch, kind):
    # The head is the weight of the last matrix product before the logits:
    # GPT-2's tied table or its untied head, or a hand-written head followed
    # by a bias and a scale in a recurrent generation export. The default
    # stores exactly what an explicit int8 override would.
    from cattorch import GenerationProgram, RecurrentGenerationProgram, State

    torch.manual_seed(31)
    model = {
        "tied": _gpt2_lm, "untied": lambda: _gpt2_lm(tied=False), "recurrent": _RecurrentLM,
    }[kind]().eval()
    head, shape = {
        "tied": ("transformer.wte.weight", (80, 32)),
        "untied": ("lm_head.weight", (80, 32)), "recurrent": ("head.weight", (96, 48)),
    }[kind]
    program = (
        RecurrentGenerationProgram((State("hidden", torch.zeros(1, 1, 48)),))
        if kind == "recurrent" else GenerationProgram(max_context=8)
    )
    config = QuantizationConfig(bits=4, min_quantized_values=512)
    precisions = _record_matrix_precisions(monkeypatch)
    result = transpile(model, program, tmp_path / kind, quantization=config)
    report = {item.name: item for item in result.quantization.tensors}
    assert (report[head].bits, report[head].override) == (8, "head_bits")
    assert {
        item.bits for name, item in report.items() if name != head and item.bits
    } == {4}
    # GPT-2's untied embedding has the head's shape, and stays int4.
    assert {precision for found, precision in precisions if found == shape} == (
        {"int4", "int8"} if kind == "untied" else {"int8"}
    )
    assert "int4" in {precision for _, precision in precisions}

    tokens = [3, 1, 79]
    explicit = QuantizationConfig(
        bits=4, min_quantized_values=512, overrides={head.rsplit(".", 1)[0]: 8},
    )
    emulator = SpriteEmulator(load_sprite(result.path))
    emulator.run_procedure("cattorch init")
    emulator.lists[TOKEN_IDS] = tokens
    emulator.run_procedure("cattorch prefill")
    assert emulator.variables["cattorch status"] == "ok"
    logits = torch.tensor([float(value) for value in emulator.lists["cattorch logits"]])
    expected_model = copy.deepcopy(model)
    quantize_model(
        expected_model, explicit, None,
        orientation_inputs=[(torch.zeros(1, 8, dtype=torch.long),)],
    )
    round_as_stored(expected_model, StorageConfig(), quantization=explicit)
    expected = expected_model(torch.tensor([tokens]))
    expected = getattr(expected, "logits", expected)[0, -1]
    torch.testing.assert_close(logits, expected.float(), atol=1e-4, rtol=0)


@torch.no_grad()
def test_explicit_settings_take_precedence_over_the_output_head_default():
    from cattorch import QuantizationOverride

    torch.manual_seed(32)
    model = _UntiedLM().eval()
    example = (torch.tensor([[3, 7, 95]]),)

    def head(config, logits=True):
        report = quantize_model(
            copy.deepcopy(model), QuantizationConfig(min_quantized_values=512, **config), None,
            orientation_inputs=[example], _logits_of=(lambda output: output) if logits else None,
        )
        found = {item.name: item for item in report.tensors}
        assert found["mix.weight"].bits == config["bits"]
        item = found["head.weight"]
        return item.bits, item.override, item.effective_group_size

    assert head(dict(bits=4)) == (8, "head_bits", 48)
    assert head(dict(bits=6)) == (8, "head_bits", 48)
    assert head(dict(bits=8)) == (8, None, 48)
    assert head(dict(bits=4, head_bits=6)) == (6, "head_bits", 48)
    assert head(dict(bits=4, head_bits=4)) == (4, None, 48)
    assert head(dict(bits=4, head_bits=None)) == (None, "head_bits", None)
    # An override that selects the head, lowering or raising it, decides.
    assert head(dict(bits=4, overrides={"head": 4})) == (4, "head", 48)
    assert head(dict(bits=4, overrides={"head.weight": None})) == (None, "head.weight", None)
    assert head(dict(bits=6, overrides={"head": QuantizationOverride(bits=8, group_size=16)})) == (
        8, "head", 16,
    )
    assert head(dict(bits=8, overrides={"head": 4})) == (4, "head", 48)
    # Exports that aren't generation exports have no output head.
    assert head(dict(bits=4), logits=False) == (4, None, 48)
    for value in (True, 5, "int8"):
        with pytest.raises(ValueError, match="head_bits"):
            QuantizationConfig(bits=4, head_bits=value)
