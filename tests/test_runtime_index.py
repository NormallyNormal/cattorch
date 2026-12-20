"""gather and scatter whose indices are computed at run time."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from cattorch import UnsupportedModelError, interface, transpile, verify
from sprite_helpers import load_emulator


@pytest.mark.parametrize("computed", [False, True])
def test_empty_index_range_rejects_both_endpoints(tmp_path, computed):
    class Check(nn.Module):
        def forward(self, ids):
            index = ids + 1 if computed else ids
            return torch.ops.cattorch.check_index(index, 0, 0, 0)

    result = transpile(Check().eval(), torch.tensor([0]), tmp_path / "bounds")
    emulator = load_emulator(result)
    for index in (0, -1, 1):
        emulator.lists["input"] = [index - int(computed)]
        emulator.run_procedure("cattorch forward")
        assert emulator.variables[interface.STATUS_VARIABLE] == interface.invalid_item("bounds input")
        assert emulator.lists["output"] == []


@pytest.mark.parametrize(("value", "index"), [
    (torch.tensor(3.), torch.tensor(0)),
    (torch.tensor(3.), torch.tensor([0, 0])),
    (torch.tensor([3., 4.]), torch.tensor(1)),
])
def test_scalar_gather(tmp_path, value, index):
    class Gather(nn.Module):
        def forward(self, x, ids):
            return torch.gather(x, -1, ids)

    model = Gather().eval()
    result = transpile(model, (value, index), tmp_path / "gather")
    assert verify(model, (value, index), result).passed
    emulator = load_emulator(result)
    emulator.lists["input"] = value.flatten().tolist()
    emulator.lists["input_1"] = [value.numel()] * index.numel()
    emulator.run_procedure("cattorch forward")
    assert emulator.variables[interface.STATUS_VARIABLE] == interface.invalid_item("gather input_1")


def test_scalar_scatter_and_reductions(tmp_path):
    class Scatter(nn.Module):
        def forward(self, value, index, source):
            return (
                value.scatter(0, index, source),
                value.scatter_add(-1, index, source),
                value.scatter_reduce(0, index, source, "mean"),
            )

    model = Scatter().eval()
    inputs = (torch.tensor(3.), torch.tensor(0), torch.tensor(4.))
    result = transpile(model, inputs, tmp_path / "scatter")
    assert verify(model, inputs, result).passed


@pytest.mark.parametrize("k", [0, 1])
@pytest.mark.parametrize("dim", [-1, 0])
def test_scalar_topk_keeps_both_scalar_outputs(tmp_path, k, dim):
    class TopK(nn.Module):
        def forward(self, x):
            return x.topk(k, dim=dim)

    model, x = TopK().eval(), torch.tensor(-3.)
    result = transpile(model, x, tmp_path / "topk")
    assert verify(model, x, result).passed
    assert [spec.shape for spec in result.outputs] == [(), ()]


class TopKGather(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, scores):
        ids = torch.topk(scores, 2, dim=self.dim)[1]
        return scores.exp().gather(self.dim, ids)


class GroupMask(nn.Module):
    """DeepSeek-V3's group mask: scatter ones at the chosen groups."""

    def forward(self, scores):
        ids = torch.topk(scores, 2, dim=-1)[1]
        mask = torch.zeros_like(scores).scatter(1, ids, 1.0)
        return scores.masked_fill(mask == 0, -1.0)


class ScatterSource(nn.Module):
    def forward(self, scores):
        ids = torch.topk(scores, 3, dim=-1)[1]
        picked = scores.gather(-1, ids)
        return torch.full((4, 6), 0.5).scatter(-1, ids, picked * 2)


class ScatterAlongRows(nn.Module):
    def forward(self, scores):
        ids = torch.topk(scores, 1, dim=0)[1]
        return torch.zeros(4, 6).scatter(0, ids, scores[:1] + 1)


@pytest.mark.parametrize("model", [
    TopKGather(-1), TopKGather(0), GroupMask(), ScatterSource(), ScatterAlongRows(),
], ids=lambda model: type(model).__name__ + str(getattr(model, "dim", "")))
def test_runtime_index_gather_and_scatter_match_pytorch(tmp_path, model):
    torch.manual_seed(0)
    value = torch.randn(4, 6)
    result = transpile(model.eval(), value, tmp_path / "index")
    assert verify(model, value, result).passed


@pytest.mark.parametrize("reduce", ["sum", "prod", "mean", "amax", "amin"])
@pytest.mark.parametrize("include_self", [True, False])
def test_scatter_reductions(tmp_path, reduce, include_self):
    """Duplicate targets combine; untouched positions keep the input."""
    class Reduce(nn.Module):
        def forward(self, scores):
            ids = torch.topk(scores, 2, dim=-1)[1] % 3
            return scores.scatter_reduce(1, ids, scores[:, :2] * 2, reduce, include_self=include_self)

    value = torch.randn(4, 6)
    result = transpile(Reduce().eval(), value, tmp_path / "reduce")
    assert verify(Reduce().eval(), value, result).passed


def test_legacy_scatter_reduce_argument(tmp_path):
    class Reduce(nn.Module):
        def forward(self, scores):
            ids = torch.topk(scores, 2, dim=-1)[1]
            return torch.zeros(4, 6).scatter(1, ids, 1.0, reduce="add")

    value = torch.randn(4, 6)
    assert verify(Reduce().eval(), value, transpile(Reduce().eval(), value, tmp_path / "add")).passed


class Indexing(nn.Module):
    """Indices computed from the input, as in a router or a lookup."""

    def __init__(self, operation):
        super().__init__()
        self.operation = operation

    def forward(self, value, scores):
        return self.operation(value, torch.topk(scores, 3, dim=-1)[1])


INDEXING = {
    "index_select": lambda x, ids: x.index_select(1, ids),
    "rows": lambda x, ids: x[ids],
    "columns": lambda x, ids: x[:, ids],
    "pairs": lambda x, ids: x[ids, ids.flip(0)],
    "non-adjacent": lambda x, ids: x[ids, :, ids % 2],
    "take": lambda x, ids: torch.take(x, ids * 7),
    "index_add": lambda x, ids: x.index_add(0, ids, torch.ones(3, 5, 2), alpha=2),
    "index_fill": lambda x, ids: x.index_fill(1, ids, -1.5),
    "index_put": lambda x, ids: x.index_put((ids, ids), torch.ones(3, 2) * 4),
    "index_put accumulate": lambda x, ids: x.index_put((ids,), torch.ones(5, 2), accumulate=True),
    "setitem": lambda x, ids: x.clone().index_put_((ids,), torch.tensor(0.0)),
    "mask assignment": lambda x, ids: x.index_put((x[:, 0, 0] > 0,), torch.ones(5, 2)),
}


@pytest.mark.parametrize("name", sorted(INDEXING))
def test_input_dependent_indexing(tmp_path, name):
    torch.manual_seed(4)
    model = Indexing(INDEXING[name]).eval()
    inputs = (torch.randn(5, 5, 2), torch.randn(5))
    result = transpile(model, inputs, tmp_path / "indexing")
    assert verify(model, inputs, result).passed


class Bags(nn.Module):
    """``nn.EmbeddingBag`` with offsets fixed in the model or given as an input."""

    def __init__(self, offsets=None, **options):
        super().__init__()
        self.bags = nn.EmbeddingBag(10, 4, **options)
        self.offsets = offsets

    def forward(self, indices, *inputs):
        if self.offsets is not None:
            inputs = (torch.tensor(self.offsets), *inputs)
        return self.bags(indices, *inputs)


INDICES = torch.tensor([1, 2, 0, 0, 5, 7, 2, 0, 3])
BAGS = {
    # Bags of one size reduce a reshaped lookup.
    "2D max with padding": (dict(mode="max", padding_idx=0), (INDICES[:8].reshape(4, 2),)),
    "2D mean with padding": (dict(mode="mean", padding_idx=0), (INDICES[:8].reshape(2, 4),)),
    # Other offsets scatter each row into its bag, here with an empty bag.
    "fixed offsets": (dict(mode="mean", offsets=[0, 2, 2, 5]), (INDICES,)),
    "offsets input": (
        dict(mode="sum", include_last_offset=True),
        (INDICES, torch.tensor([0, 3, 3, 9]), torch.randn(9)),
    ),
    "offsets input mean with padding": (
        dict(mode="mean", padding_idx=0), (INDICES, torch.tensor([0, 4, 4, 7])),
    ),
}


@pytest.mark.parametrize("name", sorted(BAGS))
def test_embedding_bag(tmp_path, name):
    torch.manual_seed(5)
    options, inputs = BAGS[name]
    model = Bags(**options).eval()
    result = transpile(model, inputs, tmp_path / "bags")
    assert verify(model, inputs, result).passed
    assert not result.fallback_operations


def test_embedding_bag_follows_a_variable_number_of_bags(tmp_path):
    torch.manual_seed(6)
    model = Bags(mode="mean").eval()
    result = transpile(
        model, torch.randint(0, 10, (3, 4)), tmp_path / "bags", dynamic={0: (1, 6)},
    )
    for count in (1, 6):
        assert verify(model, torch.randint(0, 10, (count, 4)), result).passed


@pytest.mark.parametrize(("options", "message"), [
    (dict(max_norm=1.0, offsets=[0, 4]), "max_norm is not supported"),
    (dict(offsets=[0, 3, 8], include_last_offset=True), "last offset must be"),
])
def test_unsupported_embedding_bag_options_are_named(tmp_path, options, message):
    with pytest.raises(UnsupportedModelError, match=message):
        transpile(Bags(**options).eval(), INDICES, tmp_path / "bags")


@pytest.mark.parametrize("bad", ["abc", "NaN", 1.5, -1, 5])
def test_integer_and_bounds_checked_together(bad):
    from cattorch.scratch import dsl
    from cattorch.scratch.emulator import ScratchEmulator

    value = dsl.var("index")
    checks = interface._index_checks(value, 0, 5, (dsl.set_var("invalid", 1),))
    sprite = dsl.Program("check", variables=("index", "invalid"),
                         variable_values={"index": bad, "invalid": 0}, body=checks).compile()
    emulator = ScratchEmulator(sprite)
    emulator.run()
    assert emulator.variables["invalid"] == 1
