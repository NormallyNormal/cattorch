"""Verification of ordinary tensor and pytree model outputs."""

import pytest
import torch

from cattorch import (
    CodegenConfig, MultiOutputVerifyResult, UnsupportedModelError, VerifyResult,
    transpile, verify,
)


class Outputs(torch.nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function
        self.eval()

    def forward(self, value):
        return self.function(value)


@pytest.mark.parametrize("use_path", [False, True])
def test_verify_nested_outputs_in_export_order(tmp_path, use_path):
    model = Outputs(lambda x: {"z": x, "a": (-x, [x.mean(dim=1), x])})
    value = torch.tensor([[1.0, 2.0, 3.0], [-4.0, 5.0, -6.0]])
    artifact = transpile(
        model, value, tmp_path / "nested",
        codegen=CodegenConfig(compact_internal_names=True),
    )
    result = verify(model, value, artifact.path if use_path else artifact)
    assert isinstance(result, MultiOutputVerifyResult)
    assert result.passed
    assert [output.expected_shape for output in result.outputs] == [
        (2, 3), (2, 3), (2,), (2, 3),
    ]
    assert all(output.passed and output.max_abs_error < 1e-6 for output in result.outputs)


@pytest.mark.parametrize("wrapped", [False, True])
def test_single_tensor_verification_keeps_existing_result(tmp_path, wrapped):
    model = Outputs(lambda x: (x,) if wrapped else x)
    value = torch.ones(2)
    artifact = transpile(model, value, tmp_path / "single")
    result = verify(model, value, artifact)
    assert isinstance(result, VerifyResult)
    assert result.passed
    assert result.expected_shape == (2,)


@pytest.mark.parametrize("length_mismatch", [False, True])
def test_verify_checks_later_outputs_independently(tmp_path, length_mismatch):
    value = torch.tensor([1.0, 2.0, 4.0])
    artifact = transpile(Outputs(lambda x: (x, -x)), value, tmp_path / "pair")
    reference = Outputs(lambda x: (x, -x[:1] if length_mismatch else -x + 1))
    result = verify(reference, value, artifact)
    assert not result.passed
    assert result.outputs[0].passed
    assert not result.outputs[1].passed
    assert result.outputs[1].max_abs_error == (float("inf") if length_mismatch else 1.0)


@pytest.mark.parametrize("reference", [
    lambda x: x,
    lambda x: (x, -x, x),
    lambda x: (x, 3),
    lambda x: (),
])
def test_verify_rejects_incompatible_output_contract(tmp_path, reference):
    value = torch.ones(2)
    artifact = transpile(Outputs(lambda x: (x, -x)), value, tmp_path / "pair")
    with pytest.raises(UnsupportedModelError, match="output"):
        verify(Outputs(reference), value, artifact.path)


def test_verify_empty_output_and_sharded_later_output(tmp_path):
    model = Outputs(lambda x: (x[:0], x))
    value = torch.arange(200_001, dtype=torch.float32)
    artifact = transpile(
        model, value, tmp_path / "sharded",
        codegen=CodegenConfig(compact_internal_names=True),
    )
    assert "sharded output_1" in artifact.sharded_lists
    result = verify(model, value, artifact.path)
    assert result.passed
    assert result.outputs[0].values_compared == 0
    assert result.outputs[0].worst_index is None
    assert result.outputs[1].values_compared == value.numel()


@pytest.mark.parametrize("bad", [torch.ones(3), torch.tensor([1., float("nan")])])
def test_failed_execution_cannot_match_empty_output(tmp_path, bad):
    model = Outputs(lambda x: x[:0])
    artifact = transpile(model, torch.ones(2), tmp_path / "empty")
    assert verify(model, torch.ones(2), artifact).passed
    assert not verify(model, bad, artifact).passed


@pytest.mark.parametrize("ids", [[], [0, 0], [-1, 1], [0.5, 1], [0, 3], ["abc", 1], ["", 1], [True, 1]])
def test_corrupt_top_k_ids_fail_even_with_nan_ties(ids):
    from cattorch.verify import _check_top_ids
    logits = torch.full((3,), float("nan"))
    assert not _check_top_ids(logits, logits[:2], ids, 0, 0).passed
    assert _check_top_ids(logits, logits[:2], [2, 0], 0, 0).passed


def test_output_types_and_invalid_token():
    from cattorch.verify import _compare_values, _expected_generation_status
    for dtype in (torch.bool, torch.float32):
        result = _compare_values(torch.ones(1, dtype=dtype), [True], atol=0, rtol=0)
        assert result.passed == (dtype == torch.bool)
    assert _expected_generation_status("tokens", "decode", ["abc"], 0, 3, 4) == "invalid item: tokens"
    assert _expected_generation_status("tokens", "decode", [True], 0, 3, 4) == "invalid item: tokens"


def test_path_verification_requires_exact_top_k(tmp_path, monkeypatch):
    from cattorch import GenerationProgram, ProgramCall, interface
    from cattorch.scratch.emulator import ScratchEmulator
    from shared_models import nano

    model = nano()
    program = GenerationProgram(max_context=16, top_k=2)
    export = transpile(model, program, tmp_path / "top")
    calls = (ProgramCall("prefill", (torch.tensor([[1, 2]]),)),)
    assert verify(model, program, export.path, calls=calls).passed
    original = ScratchEmulator.read_public_list

    def truncated(self, name):
        if name in (interface.TOP_K_IDS, interface.TOP_K_VALUES):
            return []
        return original(self, name)

    monkeypatch.setattr(ScratchEmulator, "read_public_list", truncated)
    assert not verify(model, program, export.path, calls=calls).passed
