"""Exercise optimization boundaries against a separately exported reference."""
import copy

import pytest
import torch
from torch import nn

from cattorch import transpile, verify
from cattorch.capture.graph import _prepare_graph


def compare_exports(tmp_path, monkeypatch, model, inputs, family):
    import cattorch.capture.graph as capture

    model.eval()
    attribute = {"qkv": "qkv_linear_fusions", "causal_attention": "causal_score_fusions"}[family]
    for enabled in (False, True):
        with monkeypatch.context() as patch:
            if not enabled:
                patch.setattr(capture, "_match_" + family, lambda *args: None)
            instance = copy.deepcopy(model)
            assert bool(getattr(_prepare_graph(instance, inputs), attribute)) == enabled
            export = transpile(instance, inputs, tmp_path / str(enabled))
            report = verify(instance, inputs, export)
            assert report.passed, report


def test_tied_qkv(tmp_path, monkeypatch):
    from test_adversarial_regressions import CombinedQKV

    class Tied(CombinedQKV):
        def __init__(self):
            super().__init__(width=8, heads=2)
            self.embedding = nn.Embedding(24, 8)
            self.c_attn.weight = self.embedding.weight

        def forward(self, ids):
            return super().forward(self.embedding(ids))

    torch.manual_seed(1)
    monkeypatch.setattr("cattorch.kernels.linear.GROUPED_MIN_MACS", 1)
    compare_exports(tmp_path, monkeypatch, Tied(), (torch.arange(16)[None],), "qkv")


@pytest.mark.parametrize("width", [1, 2])
def test_reused_key(tmp_path, monkeypatch, width):
    class Attention(nn.Module):
        def forward(self, q, x, v):
            k = x + 1
            scores = q @ k.transpose(-1, -2)
            mask = torch.triu(torch.ones(16, 16, dtype=torch.bool), 1)
            y = scores.masked_fill(mask, -torch.inf).softmax(-1) @ v
            return y, k * 3 + 1

    torch.manual_seed(1)
    inputs = tuple(torch.randn(1, 2, 16, width) for _ in range(3))
    compare_exports(tmp_path, monkeypatch, Attention(), inputs, "causal_attention")


@pytest.mark.parametrize("reverse", [False, True])
def test_row_loop_with_static_output(tmp_path, reverse):
    class Rows(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("fixed", torch.ones(3))
            self.gn = nn.GroupNorm(2, 4)

        def forward(self, x):
            pair = self.fixed, self.gn(x)
            return pair[::-1] if reverse else pair

    model = Rows().eval()
    x = torch.randn(4, 4, 3)
    result = transpile(model, x[:1], tmp_path / "rows", dynamic={0: (1, 4)})
    for size in (1, 2, 4):
        assert verify(model, x[:size], result).passed


class Exceptional(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, x):
        if self.mode == "domain":
            return (x ** 1.5, x ** -0.5, x.rsqrt(), x.rsqrt().clamp(-1, 1),
                    x.log2(), x.asin(), x.acos(), (x + .5).rsqrt())
        if self.mode == "softmax":
            return x.softmax(-1), x.log_softmax(-1), x.T.softmax(0)
        y = x.sqrt()
        if self.mode == "compare":
            return (y == y, y != y, y < 1, y > 1, y >= 1, y <= 1, x < y,
                    torch.minimum(x, y), torch.minimum(y, x), y.min(), y.argmin())
        if self.mode == "norm":
            return (torch.nn.functional.layer_norm(y, (3,)),
                    torch.nn.functional.rms_norm(y, (3,)), y.lgamma())
        if self.mode == "norm_inf":
            return (torch.nn.functional.layer_norm(x, (3,)),
                    torch.nn.functional.rms_norm(x, (3,)),
                    torch.nn.functional.rms_norm(x, (3,), weight=torch.tensor([2., 3., 4.])))
        return y.softmax(-1), y.log_softmax(-1)


@pytest.mark.parametrize("mode", ["domain", "softmax", "compare", "norm", "norm_inf", "internal"])
def test_exceptional_values(tmp_path, mode):
    x = torch.tensor([[1., -2., 2.], [2., 3., 1.]])
    if mode == "softmax":
        x = torch.tensor([[-torch.inf] * 3, [1., torch.inf, torch.inf], [1., -torch.inf, 2.]])
    elif mode == "norm_inf":
        x = torch.tensor([[1., torch.inf, 2.], [1., -torch.inf, 2.], [1., 2., 3.]])
    model = Exceptional(mode).eval()
    report = verify(model, x, transpile(model, x, tmp_path / mode))
    assert report.passed, report


def test_interior_rsqrt_does_not_fuse_unguarded(tmp_path):
    class RsqrtAdd(nn.Module):
        def forward(self, x):
            return x.rsqrt() + 1

    model = RsqrtAdd().eval()
    x = torch.tensor([-2., 4.])
    graph = _prepare_graph(model, (x,))
    assert "rsqrt" not in graph.fused_nodes
    # Downstream Scratch addition coerces NaN to 0 (giving 1.0, not +inf).
    result = transpile(model, x, tmp_path / "rsqrt_add")
    from sprite_helpers import load_emulator
    emulator = load_emulator(result)
    emulator.write_public_list(result.inputs[0].list_name, x.tolist())
    emulator.run_procedure("_cattorch forward")
    assert emulator.read_public_list(result.outputs[0].list_name) == [1.0, 1.5]


def test_nan_padding_and_scatter_min(tmp_path):
    class Pad(nn.Module):
        def forward(self, x, index):
            return (torch.nn.functional.pad(x, (1, 1), value=torch.nan),
                    x.scatter_reduce(0, index, x.sqrt(), "amin"))

    model = Pad().eval()
    inputs = (torch.tensor([2., -1., 1.]), torch.tensor([0, 0, 0]))
    assert verify(model, inputs, transpile(model, inputs, tmp_path / "pad")).passed


def test_generated_linear_graphs():
    from tempfile import TemporaryDirectory
    from pathlib import Path

    from hypothesis import given, strategies as st

    @given(st.integers(1, 4), st.sampled_from([4, 8, 12]), st.booleans(), st.booleans())
    def exercise(rows, width, residual, reuse):
        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = nn.Linear(width, width)

            def forward(self, x):
                y = self.layer(x)
                z = torch.relu(y + x if residual else y * 2)
                return (z, y) if reuse else z

        with torch.random.fork_rng(devices=[]), TemporaryDirectory() as directory:
            torch.manual_seed(19)
            model = Network().eval()
            x = torch.randn(rows, width)
            for enabled in (False, True):
                with pytest.MonkeyPatch.context() as patch:
                    patch.setattr("cattorch.kernels.linear.GROUPED_MIN_MACS", 1 if enabled else 10**9)
                    if not enabled:
                        patch.setattr("cattorch.capture.graph._match_linear_epilogues", lambda *args: None)
                    graph = _prepare_graph(model, (x,))
                    assert bool(graph.linear_fusions) == (enabled and not reuse)
                    result = transpile(model, x, Path(directory) / str(enabled))
                    report = verify(model, x, result)
                    assert report.passed, report

    exercise()
