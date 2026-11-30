"""Reporting operations that run as PyTorch decompositions."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cattorch import transpile, verify
from cattorch.analysis import analyze
from cattorch.programs.program import EntryPoint, ExportProgram, Input, Output


class Mixed(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)
        self.register_buffer("table", torch.arange(4.0))

    def forward(self, x):
        # Computed from a buffer at export, so it never runs in Scratch.
        table = F.hardsigmoid(self.table)
        return F.mish(self.linear(x)) + F.mish(x) + F.hardsigmoid(x) + table


def test_transpile_reports_decomposed_operations(tmp_path):
    torch.manual_seed(0)
    model = Mixed().eval()
    inputs = (torch.randn(2, 4),)
    result = transpile(model, inputs, tmp_path / "mixed")
    assert result.fallback_operations == (
        ("aten.hardsigmoid.default", 1), ("aten.mish.default", 2),
    )
    assert any("aten.mish.default (2 calls)" in warning for warning in result.warnings)
    assert verify(model, inputs, result).passed


def test_supported_models_report_no_fallbacks(tmp_path):
    model = nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.LayerNorm(8)).eval()
    result = transpile(model, (torch.randn(1, 4),), tmp_path / "plain")
    assert result.fallback_operations == ()
    assert not any("decomposition" in warning for warning in result.warnings)


def test_analyze_reports_fallbacks():
    program = ExportProgram(entrypoints=(EntryPoint(
        "forward", arguments=(Input("value", torch.randn(2, 4)),),
        returns=(Output("value"),),
    ),))
    report = analyze(Mixed().eval(), program)
    assert dict(report.entrypoints[0].fallback_operations)["aten.mish.default"] == 2
    assert any("aten.mish.default" in warning for warning in report.warnings)


def test_programs_report_fallbacks_and_approximations_over_their_entry_points(tmp_path):
    class Two(Mixed):
        def gelu(self, x):
            return F.gelu(F.mish(x))

    program = ExportProgram(entrypoints=(
        EntryPoint("forward", arguments=(Input("value", torch.randn(2, 4)),), returns=(Output("y"),)),
        EntryPoint(
            "gelu", method="gelu", arguments=(Input("value", torch.randn(2, 4)),),
            returns=(Output("y"),),
        ),
    ))
    torch.manual_seed(0)
    result = transpile(Two().eval(), program, tmp_path / "two", optimization="fast")
    assert result.fallback_operations == (
        ("aten.hardsigmoid.default", 1), ("aten.mish.default", 3),
    )
    assert any("aten.mish.default (3 calls)" in warning for warning in result.warnings)
    assert result.approximate_operations == (("aten.gelu.default", 1),)


def test_addmm_with_a_bias_vector_is_a_linear_layer(tmp_path):
    """GPT-2's Conv1D calls ``addmm``; it should use the linear kernel."""
    torch.manual_seed(1)

    class Conv1D(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(4, 6))
            self.bias = nn.Parameter(torch.randn(6))

        def forward(self, x):
            return torch.addmm(self.bias, x.view(-1, 4), self.weight)

    model = Conv1D().eval()
    inputs = (torch.randn(3, 4),)
    result = transpile(model, inputs, tmp_path / "conv1d")
    assert result.fallback_operations == ()
    assert verify(model, inputs, result).passed


@pytest.mark.parametrize("operation", [torch.sign, torch.round, lambda x: x % 1.5])
def test_pointwise_decompositions_match(tmp_path, operation):
    model = type("Model", (nn.Module,), {"forward": lambda self, x: operation(x)})().eval()
    inputs = (torch.tensor([[-2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5, 3.7]]),)
    assert verify(model, inputs, transpile(model, inputs, tmp_path / "pointwise")).passed


def test_a_decomposition_cycle_keeps_the_operation():
    """``aten.sign`` decomposed to ``prims.sign``, which mapped back to it.

    The guard makes the inner call keep the operation, so lowering can name
    it instead of the trace recursing.
    """
    from cattorch.capture.frontend import _without_cycles

    calls = []

    def decomposition(value):
        calls.append(value)
        return guarded(value)

    guarded = _without_cycles(torch.ops.aten.sign.default, decomposition)
    assert guarded(1) is NotImplemented
    assert calls == [1]


def test_tensor_exponents_match(tmp_path):
    model = type("Model", (nn.Module,), {"forward": lambda self, x, y: x ** y})().eval()
    inputs = (torch.tensor([-2.0, -2.0, 0.0, 0.0, 3.0, -1.5]), torch.tensor([3.0, 2.0, 0.0, 2.0, 0.5, 0.5]))
    assert verify(model, inputs, transpile(model, inputs, tmp_path / "pow")).passed
