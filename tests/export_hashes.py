"""Hash what cattorch writes for a fixed corpus of small exports.

A change that should not alter behaviour should not alter one byte of what an
export writes. Each corpus entry here exports a small seeded model (or
tokenizer, project, or benchmark) through one code path, and the harness
records the SHA-256 of every member of the archives it writes: the
``sprite.json`` or ``project.json`` text as stored, and each asset's bytes.
The zip container itself is not hashed. ::

    python tests/export_hashes.py --write        # record tests/export_hashes.json
    python tests/export_hashes.py --check        # compare, list what differs
    python tests/export_hashes.py --check NAME   # a few entries only
    python tests/export_hashes.py --diff NAME    # the documents, before and now
    python tests/export_hashes.py --list         # the corpus entries

``tests/test_export_hashes.py`` runs the check.

Nothing is normalized away; the harness pins what would otherwise vary:

- ``uuid.uuid4``, which cattorch names global, temporary and project-level
  identifiers with (and a sprite's ID namespace, unless ``CodegenConfig``
  sets one), draws from a generator seeded from the entry's name whenever
  cattorch calls it.
- Python's, NumPy's and PyTorch's generators are seeded from the entry's
  name, and PyTorch runs on one thread.
- The interpreter runs with ``ENVIRONMENT`` below: a fixed string hash seed,
  because some declarations are made in the iteration order of a set, and
  PyTorch's and MKL's portable kernels, because the vectorized ones give
  different last bits on different CPUs.

Entries are therefore independent of one another and of the order they run
in. The hashes still hold numbers PyTorch computed (weights, folded and
quantized values), so they belong to one PyTorch release and one machine
type: the recorded file names what it was written with, and an entry is
skipped when the machine type, or the major or minor version of PyTorch or of
a package the entry depends on, differs.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
import uuid
import warnings
import zipfile
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import numpy
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
RECORDED = Path(__file__).with_name("export_hashes.json")
DOCUMENTS = ("sprite.json", "project.json")

if __name__ == "__main__":
    # Hash the checkout this file is in, not another installed cattorch.
    sys.path.insert(0, str(ROOT))

import cattorch  # noqa: E402 - after the path is set
from cattorch import (  # noqa: E402
    BPETokenizer, CharTokenizer, CodegenConfig, EntryPoint, ExportProgram, FastConfig,
    FastLayerConfig, GenerationProgram, Input, ModuleAdapter, Output, ProgramCall,
    QuantizationConfig, QuantizationOverride, RecurrentGenerationProgram,
    SentencePieceBPETokenizer, State, StateInput, StateUpdate, StorageConfig, add_to_project,
    build_project, transpile, transpile_tokenizer,
)

import shared_models  # noqa: E402 - tests/ is on the path in both uses

# A fixed namespace for the compact block IDs of every sprite.
IDS = CodegenConfig(id_namespace="hsh")


# ── The corpus ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Entry:
    name: str
    build: Callable[[Path], object]
    # Optional packages whose version the entry's output depends on.
    needs: tuple[str, ...] = ()


CORPUS: dict[str, Entry] = {}


def entry(name: str, *, needs: tuple[str, ...] = ()):
    """Register ``build(directory)``; it returns the results or paths it wrote."""

    def register(build):
        assert name not in CORPUS, name
        CORPUS[name] = Entry(name, build, needs)
        return build

    return register


def _plain(name: str, make_model, make_inputs, **options):
    """A fixed-interface export of ``make_model()`` called with ``make_inputs()``."""
    options.setdefault("codegen", IDS)

    @entry(name)
    def build(directory):
        model = make_model().eval()
        return transpile(model, make_inputs(), directory / name.replace("/", "_"), **options)

    return build


# Plain models: one family of layers each.

def _mlp():
    return nn.Sequential(nn.Linear(6, 12), nn.ReLU(), nn.Linear(12, 4), nn.Softmax(dim=-1))


_plain("plain/mlp", _mlp, lambda: torch.randn(2, 6))


class _Activations(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = nn.Linear(5, 5)

    def forward(self, value):
        hidden = self.inner(value)
        stacked = torch.stack([
            F.gelu(hidden), F.silu(hidden), torch.tanh(hidden), torch.sigmoid(hidden),
            F.elu(hidden), F.leaky_relu(hidden, 0.1), F.softplus(hidden), F.hardswish(hidden),
            hidden.abs().sqrt(), torch.exp(-hidden.clamp(-2, 2)), F.mish(hidden),
        ])
        return stacked.sum(0) / (1 + hidden.pow(2)), stacked.amax(0), F.log_softmax(hidden, -1)


_plain("plain/activations", _Activations, lambda: torch.randn(3, 5))


def _cnn():
    return nn.Sequential(
        nn.Conv2d(1, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(4, 6, 3, stride=2), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(6, 3),
    )


_plain("plain/cnn", _cnn, lambda: torch.randn(1, 1, 10, 10))


class _ConvVariants(nn.Module):
    def __init__(self):
        super().__init__()
        self.depthwise = nn.Conv2d(4, 4, 3, groups=4, padding=1, bias=False)
        self.grouped = nn.Conv2d(4, 6, 1, groups=2)
        self.dilated = nn.Conv2d(6, 3, 3, dilation=2, padding=2)
        self.up = nn.ConvTranspose2d(3, 2, 2, stride=2)
        self.pool = nn.AvgPool2d(2)
        self.line = nn.Conv1d(2, 3, 3, stride=2, padding=1)
        self.line_up = nn.ConvTranspose1d(3, 2, 3)

    def forward(self, image):
        image = self.pool(self.up(self.dilated(self.grouped(self.depthwise(image)))))
        line = self.line_up(self.line(image.flatten(2)))
        return F.max_pool1d(line, 2), F.adaptive_avg_pool2d(image, (2, 3))


_plain("plain/conv_variants", _ConvVariants, lambda: torch.randn(1, 4, 6, 6))


class _Norms(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.LayerNorm(8)
        self.group = nn.GroupNorm(2, 4)
        self.batch = nn.BatchNorm1d(4)
        self.instance = nn.InstanceNorm1d(4, affine=True)
        self.rms = nn.RMSNorm(8)
        with torch.no_grad():
            self.batch.running_mean.uniform_(-1, 1)
            self.batch.running_var.uniform_(0.5, 2)

    def forward(self, value):  # [2, 4, 8]
        value = self.rms(self.layer(value))
        return self.instance(self.batch(self.group(value)))


_plain("plain/norms", _Norms, lambda: torch.randn(2, 4, 8))


class _Pooling(nn.Module):
    def forward(self, image):
        return (
            F.max_pool2d(image, 3, stride=2, padding=1),
            F.avg_pool2d(image, 2, ceil_mode=True, count_include_pad=False),
            F.adaptive_max_pool2d(image, 2),
            F.interpolate(image, scale_factor=2, mode="nearest"),
            F.pad(image, (1, 2, 0, 1)).mean((2, 3)),
        )


_plain("plain/pooling", _Pooling, lambda: torch.randn(1, 2, 7, 7))


class _Recurrent(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.cell = {
            "rnn": lambda: nn.RNN(4, 5, batch_first=True),
            "gru": lambda: nn.GRU(4, 5, batch_first=True, bidirectional=True),
            "lstm": lambda: nn.LSTM(4, 5, num_layers=2, batch_first=True),
        }[kind]()
        self.head = nn.Linear(10 if kind == "gru" else 5, 3)

    def forward(self, sequence):
        output, _ = self.cell(sequence)
        return self.head(output[:, -1])


for _kind in ("rnn", "gru", "lstm"):
    _plain(f"plain/{_kind}", lambda kind=_kind: _Recurrent(kind), lambda: torch.randn(1, 4, 4))


_plain(
    "plain/transformer_encoder_layer",
    lambda: nn.TransformerEncoderLayer(8, 2, dim_feedforward=16, dropout=0.0, batch_first=True),
    lambda: torch.randn(1, 5, 8),
)
_plain(
    "plain/multihead_attention_masked",
    lambda: _Attention(),
    lambda: (torch.randn(1, 4, 8), torch.randn(1, 6, 8)),
)


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(8, 2, batch_first=True)

    def forward(self, query, memory):
        mixed, _ = self.attention(query, memory, memory, need_weights=False)
        causal = F.scaled_dot_product_attention(query, query, query, is_causal=True)
        return mixed + causal


class _TiedLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(20, 8)
        self.position = nn.Embedding(6, 8)
        self.mix = nn.Linear(8, 8)
        self.head = nn.Linear(8, 20, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, tokens):
        hidden = self.embed(tokens) + self.position(torch.arange(tokens.shape[1]))
        return self.head(torch.tanh(self.mix(hidden)))


_plain("plain/embedding_tied_head", _TiedLM, lambda: torch.randint(0, 20, (1, 6)))


class _Shapes(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("table", torch.randn(3, 4))

    def forward(self, left, right, *, scale):
        joined = torch.cat([left, right.transpose(0, 1)], dim=0)
        picked = joined[:, 1:3].reshape(-1, 1) * self.table[0]
        first, second = (picked * scale).chunk(2, dim=0)
        return (
            torch.where(first > 0, first, second.flip(0)), joined.argmax(-1),
            torch.einsum("ij,kj->ik", left, self.table), joined.cumsum(0).permute(1, 0),
        )


@entry("plain/shapes_kwargs_multi_output")
def _shapes(directory):
    return transpile(
        _Shapes().eval(), (torch.randn(2, 4), torch.randn(4, 3)), directory / "shapes",
        example_kwargs={"scale": torch.tensor(1.5)}, name="Shape Ops", codegen=IDS,
    )


# Code generation options.

def _wide():
    return nn.Sequential(nn.Linear(12, 24), nn.GELU(), nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 6))


for _label, _codegen in {
    "unrolling_speed": CodegenConfig(id_namespace="hsh", unrolling="speed"),
    "unrolling_compact": CodegenConfig(id_namespace="hsh", unrolling="compact"),
    "compact_names_schema": CodegenConfig(
        id_namespace="", compact_internal_names=True, compact_schema=True,
    ),
    "small_json_budget": CodegenConfig(id_namespace="a-_", target_json_bytes=20_000),
    "random_namespace": None,
}.items():
    _plain(f"codegen/{_label}", _wide, lambda: torch.randn(1, 12), codegen=_codegen)


# Fast mode, storage and quantization.

class _Residual(nn.Module):
    def __init__(self, width=32, hidden=64):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, hidden)
        self.down = nn.Linear(hidden, width)
        self.head = nn.Linear(width, 5)

    def forward(self, value):
        value = value + self.down(F.gelu(self.up(self.norm(value))))
        return F.softmax(self.head(value), dim=-1)


_plain("fast/default", _Residual, lambda: torch.randn(2, 32), optimization="fast")
_plain(
    "fast/pruned_low_rank", _Residual, lambda: torch.randn(2, 32), optimization="fast",
    fast_config=FastConfig(
        softmax=False, neuron_pruning=0.25, layers=FastLayerConfig(rank_ratio=0.5),
        overrides={"head": FastLayerConfig(block_pruning=0.2)},
    ),
)


def _matrices():
    return nn.Sequential(nn.Linear(160, 128), nn.ReLU(), nn.Linear(128, 136), nn.Tanh(), nn.Linear(136, 4))


for _label, _options in {
    "float32": dict(storage=StorageConfig(precision="float32")),
    "float16": dict(storage=StorageConfig(precision="float16")),
    "uncompressed": dict(storage=StorageConfig(compression=False)),
    "sig_figs": dict(sig_figs=4),
}.items():
    _plain(f"storage/{_label}", _matrices, lambda: torch.randn(1, 160), **_options)

for _label, _quantization in {
    "int8": QuantizationConfig(bits=8),
    "int4": QuantizationConfig(bits=4, group_size=32, scale_precision="float32"),
    "int6_overrides": QuantizationConfig(
        bits=6, min_quantized_values=1024,
        overrides={"0": QuantizationOverride(bits=4, group_size=16), "4": None},
    ),
}.items():
    _plain(f"quantization/{_label}", _matrices, lambda: torch.randn(1, 160), quantization=_quantization)


@entry("quantization/gptq_calibrated")
def _gptq(directory):
    model = _matrices().eval()
    return transpile(
        model, torch.randn(1, 160), directory / "gptq", codegen=IDS,
        quantization=QuantizationConfig(bits=4, method="gptq", min_calibration_rows=32),
        calibration=[torch.randn(16, 160) for _ in range(4)],
    )


@contextlib.contextmanager
def _list_limit(limit: int) -> Iterator[None]:
    """Lower Scratch's 200,000-item list limit, as the ``small_list_limit`` fixture does."""
    patched = [
        module for name, module in list(sys.modules.items())
        if name.startswith("cattorch") and hasattr(module, "SCRATCH_LIST_LIMIT")
    ]
    previous = [module.SCRATCH_LIST_LIMIT for module in patched]
    for module in patched:
        module.SCRATCH_LIST_LIMIT = limit
    try:
        yield
    finally:
        for module, value in zip(patched, previous):
            module.SCRATCH_LIST_LIMIT = value


@entry("sharding/weight_rows")
def _sharded_weights(directory):
    with _list_limit(3_000):
        return [
            transpile(
                _matrices().eval(), torch.randn(1, 160), directory / label, codegen=IDS, **options,
            )
            for label, options in {
                "sharded": {},
                "sharded_int8": {"quantization": QuantizationConfig(bits=8, min_quantized_values=1024)},
            }.items()
        ]


@entry("sharding/input_and_output")
def _sharded_interface(directory):
    with _list_limit(500):
        return transpile(
            nn.Sequential(nn.Conv1d(2, 3, 3, padding=1), nn.ReLU()).eval(), torch.randn(1, 2, 300),
            directory / "wide", codegen=IDS,
        )


# Variable-length inputs.

class _Pooled(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = nn.Linear(4, 6)
        self.head = nn.Linear(6, 3)

    def forward(self, rows):
        return self.head(torch.relu(self.inner(rows)).mean(0))


_plain("dynamic/rows", _Pooled, lambda: torch.randn(5, 4), dynamic={0: (1, 12)})


class _Sequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(12, 6)
        self.head = nn.Linear(6, 12)

    def forward(self, tokens, bias):
        return torch.tanh(self.head(self.embed(tokens))) + bias


_plain(
    "dynamic/second_dimension", _Sequence,
    lambda: (torch.randint(0, 12, (1, 4)), torch.randn(12)), dynamic={0: {1: (2, 9)}},
)


# Programs.

class _Machine(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(3, 4)
        self.head = nn.Linear(4, 2)

    def step(self, value, hidden):
        hidden = self.cell(value, hidden)
        return self.head(hidden), hidden

    def log(self, row, history):
        return torch.cat([history, row.reshape(1, 3)]), row.sum()

    def summary(self, history, hidden):
        return history.mean(0), hidden.abs().max()

    def scale(self, rows):
        return self.head.weight.sum() * rows


def _machine_program():
    return ExportProgram(
        states=(
            State("hidden", torch.zeros(1, 4)),
            State("history", torch.zeros(0, 3), mode="append", capacity=5),
        ),
        entrypoints=(
            EntryPoint(
                "step", method="step",
                arguments=(Input("value", torch.ones(1, 3)), StateInput("hidden")),
                returns=(Output("result"), StateUpdate("hidden")),
            ),
            EntryPoint(
                "log", method="log",
                arguments=(Input("row", torch.ones(3)), StateInput("history")),
                returns=(StateUpdate("history"), Output("total")),
            ),
            EntryPoint(
                "summary", method="summary",
                arguments=(StateInput("history"), StateInput("hidden")),
                returns=(Output("mean"), Output("peak")),
            ),
            EntryPoint(
                "scale", method="scale",
                arguments=(Input("rows", torch.ones(3, 2), dynamic=(1, 6)),),
                returns=(Output("scaled"),),
            ),
        ),
    )


@entry("program/states_and_entry_points")
def _program(directory):
    return transpile(_Machine().eval(), _machine_program(), directory / "machine", codegen=IDS)


@entry("program/quantized_gptq_calls")
def _program_gptq(directory):
    class Wide(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = nn.Linear(136, 128)
            self.head = nn.Linear(128, 4)

        def step(self, value, total):
            total = total + self.head(torch.relu(self.inner(value)))
            return total, total

    program = ExportProgram(
        states=(State("total", torch.zeros(1, 4)),),
        entrypoints=(EntryPoint(
            "step", method="step",
            arguments=(Input("value", torch.ones(1, 136)), StateInput("total")),
            returns=(Output("result"), StateUpdate("total")),
        ),),
    )
    return transpile(
        Wide().eval(), program, directory / "wide_program", codegen=IDS,
        quantization=QuantizationConfig(bits=8, method="gptq", min_calibration_rows=8),
        calibration=[ProgramCall("step", (torch.randn(1, 136),)) for _ in range(8)],
    )


# Markers.

class _Tally(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("total", torch.zeros(3))
        self.register_buffer("seen", torch.zeros(0, 3))
        self.weight = nn.Parameter(torch.randn(3))

    @cattorch.entrypoint(example_inputs=lambda: (torch.ones(3),))
    def add(self, value):
        self.total += value * self.weight
        return self.total.sum()

    @cattorch.entrypoint(example_inputs=lambda: (torch.ones(3),), capacity={"seen": 8})
    def remember(self, row):
        self.seen = torch.cat([self.seen, row.reshape(1, 3)])
        return row.max()

    @cattorch.entrypoint(
        name="rate", input_names=("weights",), output_names=("scores",),
        example_inputs=lambda: (torch.ones(3),),
    )
    def score(self, weights):
        return torch.relu(self.seen @ weights)

    @cattorch.entrypoint(example_inputs=lambda: (torch.ones(2, 3),), dynamic={"rows": (1, 4)})
    def norm(self, rows):
        return rows.pow(2).sum(-1)


@entry("markers/entrypoints_and_state")
def _markers(directory):
    return transpile(_Tally().eval(), None, directory / "tally", codegen=IDS)


class _Gate(nn.Module):
    def forward(self, value):
        if float(value.max()) > 1:
            return value.clamp(max=1)
        return value

    @cattorch.export_forward
    def clamped(self, value):
        return value.clamp(max=1)


@cattorch.example_inputs(lambda: (torch.linspace(-2, 2, 8).reshape(2, 4),))
class _Marked(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = nn.Linear(4, 4)
        self.gate = _Gate()

    def forward(self, value):
        return self.gate(self.inner(value))


@entry("markers/example_inputs_export_forward")
def _marked_forward(directory):
    return transpile(_Marked().eval(), None, directory / "marked", codegen=IDS)


class _ThirdParty(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.randn(4))

    def forward(self, value):
        return value * self.scale if bool((value == value).all()) else value


class _Scaled(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, value):
        return value * self.scale


@cattorch.adapter(_ThirdParty)
def _third_party(module, context):
    return _Scaled(module.scale)


@entry("adapters/marker_and_module_adapter")
def _adapters(directory):
    make = lambda: nn.Sequential(nn.Linear(4, 4), _ThirdParty()).eval()  # noqa: E731
    return [
        transpile(make(), torch.randn(1, 4), directory / "adapter_marker", codegen=IDS,
                  adapters=[_third_party]),
        transpile(make(), torch.randn(1, 4), directory / "adapter_class", codegen=IDS,
                  adapters=(ModuleAdapter(_ThirdParty, lambda module, context: _Scaled(module.scale)),)),
    ]


# Custom kernels and operations.

@entry("kernels/custom_kernel_and_op")
def _custom_kernels(directory):
    from cattorch.experimental import Kernel, op
    from cattorch.scratch import (
        add, append, change_var, clear, div, item, mathop, mul, repeat, set_var, sub, var,
    )

    def emit_mish(ctx):
        value, out = ctx.inputs["self"], ctx.output.list
        index = ctx.temp_var("mish index")
        x = item(value.list, var(index))
        softplus = mathop("ln", add(1, mathop("e ^", x)))
        tanh = sub(div(2, add(1, mathop("e ^", mul(-2, softplus)))), 1)
        return (
            clear(out), set_var(index, 1),
            repeat(value.numel, (append(out, mul(x, tanh)), change_var(index, 1))),
        )

    @op(name="hashes::squash")
    def squash(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        return x / (1 + alpha * x.abs())

    def emit_squash(ctx):
        value, out = ctx.inputs["x"], ctx.output.list
        index = ctx.temp_var("squash index")
        current = item(value.list, var(index))
        scaled = mul(ctx.scalars["alpha"], mathop("abs", current))
        return (
            clear(out), set_var(index, 1),
            repeat(value.numel, (append(out, div(current, add(1, scaled))), change_var(index, 1))),
        )

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = nn.Linear(4, 4)

        def forward(self, value):
            return squash(F.mish(self.inner(value)), 0.5)

    kernels = [
        Kernel(torch.ops.aten.mish, emit_mish, name="mish"),
        Kernel(squash, emit_squash, name="squash"),
    ]
    return [
        transpile(Model().eval(), torch.randn(2, 4), directory / "kernels", codegen=IDS,
                  kernels=kernels),
        # Without a kernel the operation exports through its function.
        transpile(Model().eval(), torch.randn(2, 4), directory / "decomposed", codegen=IDS),
    ]


# Mixture of experts.

def _router(width=8, experts=4):
    return nn.Sequential(nn.Linear(width, experts, bias=False), nn.Softmax(dim=-1))


@entry("moe/sparse_generic_experts")
def _sparse_moe(directory):
    from cattorch.experimental import ExpertFamily, SparseMoE

    example = torch.randn(3, 8)
    experts = [nn.Sequential(nn.Linear(8, 12), nn.GELU(), nn.Linear(12, 8)) for _ in range(4)]
    family = ExpertFamily.from_modules(experts, example_input=torch.zeros(1, 8))
    return transpile(
        SparseMoE(_router(), family, top_k=2).eval(), example, directory / "sparse_moe",
        codegen=IDS,
    )


@entry("moe/stacked_swiglu")
def _stacked_moe(directory):
    from cattorch.experimental import StackedSwiGLUMoE

    model = StackedSwiGLUMoE(
        torch.randn(4, 8), torch.randn(4, 12, 8), torch.randn(4, 12, 8), torch.randn(4, 8, 12),
        top_k=2,
    )
    return transpile(model.eval(), torch.randn(3, 8), directory / "stacked_moe", codegen=IDS)


class _Expert(nn.Module):
    def __init__(self, width=8, hidden=12):
        super().__init__()
        self.up = nn.Linear(width, hidden)
        self.down = nn.Linear(hidden, width)

    def forward(self, value):
        return self.down(F.silu(self.up(value)))


class _HandWrittenMoE(nn.Module):
    """The usual loop over experts, which cattorch detects by itself."""

    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(8, 4, bias=False)
        self.experts = nn.ModuleList(_Expert() for _ in range(4))

    def forward(self, value):
        weights, chosen = F.softmax(self.gate(value), dim=-1).topk(2, dim=-1)
        output = torch.zeros_like(value)
        for index, expert in enumerate(self.experts):
            token, slot = torch.where(chosen == index)
            if token.numel():
                output.index_add_(0, token, expert(value[token]) * weights[token, slot, None])
        return output


@cattorch.moe(router="gate", experts="experts", top_k=2, normalize=True, shared="shared")
class _MarkedMoE(_HandWrittenMoE):
    def __init__(self):
        super().__init__()
        self.shared = _Expert()

    def forward(self, value):
        weights, chosen = F.softmax(self.gate(value), dim=-1).topk(2, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        output = self.shared(value)
        for index, expert in enumerate(self.experts):
            mask = chosen == index
            output = output + expert(value) * (weights * mask).sum(-1, keepdim=True)
        return output


@entry("moe/detected_and_marked_blocks")
def _moe_blocks(directory):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cattorch.CustomMoEWarning)
        return [
            transpile(
                nn.Sequential(nn.Linear(8, 8), block()).eval(), torch.randn(3, 8),
                directory / label, codegen=IDS,
            )
            for label, block in {"moe_detected": _HandWrittenMoE, "moe_marked": _MarkedMoE}.items()
        ]


# Generation.

def _generation(name, make_model, program, **options):
    options.setdefault("codegen", IDS)

    @entry(name)
    def build(directory):
        return transpile(
            make_model().eval(), program, directory / name.replace("/", "_"), **options,
        )


def _nano(**arguments):
    return lambda: shared_models.NanoGPT(**{"layers": 2, "width": 16, "heads": 2, **arguments})


_generation("generation/nano", _nano(), GenerationProgram(max_context=8))
_generation(
    "generation/top_k_logits_prefill", _nano(),
    GenerationProgram(max_context=8, top_k=5, hidden_prefill=False),
)
_generation(
    "generation/layer_sharing", _nano(layers=3), GenerationProgram(max_context=8, top_k=3),
    codegen=CodegenConfig(id_namespace="hsh", layer_sharing=True),
)
_generation(
    "generation/layer_sharing_compact", _nano(layers=3), GenerationProgram(max_context=8),
    codegen=CodegenConfig(
        id_namespace="hsh", layer_sharing=True, compact_internal_names=True, compact_schema=True,
    ),
)
_generation("generation/rope_grouped_query", shared_models.RopeLM, GenerationProgram(max_context=8))
_generation(
    "generation/multi_query", shared_models.NanoMQA, GenerationProgram(max_context=8),
)
_generation(
    "generation/fast_float16", _nano(), GenerationProgram(max_context=8), optimization="fast",
    storage=StorageConfig(precision="float16"),
)


class _Chat(shared_models.CachedLM):
    @cattorch.generate
    def logits(self, tokens):
        return shared_models.CachedLM.forward(self, tokens)

    def forward(self, tokens):
        raise RuntimeError("the marked method is exported")


_generation("generation/marked_method", _Chat, GenerationProgram(max_context=6))


@entry("generation/quantized_gptq")
def _generation_gptq(directory):
    model = shared_models.NanoGPT(layers=2, width=64, heads=2).eval()
    return transpile(
        model, GenerationProgram(max_context=8), directory / "generation_gptq", codegen=IDS,
        quantization=QuantizationConfig(
            bits=4, method="gptq", min_quantized_values=2048, min_calibration_rows=16,
        ),
        calibration=[torch.randint(0, shared_models.VOCAB, (1, 8)) for _ in range(6)],
    )


for _kind in shared_models.RECURRENT_MODELS:
    @entry(f"recurrent/{_kind}")
    def _recurrent(directory, kind=_kind):
        model = shared_models.RECURRENT_MODELS[kind]().eval()
        program = RecurrentGenerationProgram(
            model.states(), reference="forward",
            **({"top_k": 4, "max_context": 12} if kind == "gru" else {}),
            **({"hidden_prefill": False} if kind == "lstm" else {}),
        )
        return transpile(model, program, directory / f"recurrent_{kind}", codegen=IDS)


# Hugging Face models: what transformers builds decides the graph.

def _transformers_entry(name):
    return entry(name, needs=("transformers",))


for _kind in ("gpt2", "llama", "qwen2"):
    @_transformers_entry(f"huggingface/{_kind}_generation")
    def _huggingface_generation(directory, kind=_kind):
        model = shared_models.tiny_decoder(kind).eval()
        return transpile(
            model, GenerationProgram(max_context=8), directory / f"hf_{kind}", codegen=IDS,
        )


@_transformers_entry("huggingface/gpt2_forward")
def _huggingface_forward(directory):
    model = shared_models.tiny_decoder("gpt2", layers=1).eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cattorch.CattorchWarning)
        return transpile(model, torch.randint(0, 64, (1, 5)), directory / "hf_forward", codegen=IDS)


@_transformers_entry("huggingface/bert_encoder")
def _huggingface_bert(directory):
    import transformers

    model = transformers.BertModel(transformers.BertConfig(
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
        vocab_size=40, max_position_embeddings=16,
    )).eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cattorch.CattorchWarning)
        return transpile(model, torch.randint(0, 40, (1, 6)), directory / "hf_bert", codegen=IDS)


for _kind in ("mamba", "mamba2", "rwkv"):
    @_transformers_entry(f"huggingface/{_kind}_recurrent")
    def _huggingface_recurrent(directory, kind=_kind):
        import transformers

        if kind == "mamba":
            model = transformers.MambaForCausalLM(transformers.MambaConfig(
                vocab_size=32, hidden_size=16, state_size=4, num_hidden_layers=2,
                use_mambapy=False,
            ))
        elif kind == "mamba2":
            model = transformers.Mamba2ForCausalLM(transformers.Mamba2Config(
                vocab_size=32, hidden_size=16, state_size=8, num_hidden_layers=2, num_heads=4,
                head_dim=8, expand=2, n_groups=1, chunk_size=8,
            ))
        else:
            model = transformers.RwkvForCausalLM(transformers.RwkvConfig(
                vocab_size=32, hidden_size=16, attention_hidden_size=16, num_hidden_layers=2,
                context_length=16,
            ))
        return transpile(
            model.eval(), RecurrentGenerationProgram(max_context=8), directory / f"hf_{kind}",
            codegen=IDS,
        )


# Tokenizers.

class _SentencePiece:
    """The SentencePiece processor methods cattorch reads, over a fixed BPE vocabulary."""

    pieces = ("<|pad|>", "<|unk|>", "<0x5F>", "ab", "▁ab", "▁", "a", "b", "!", "<0xF0>")

    def get_piece_size(self):
        return len(self.pieces)

    def id_to_piece(self, token_id):
        return self.pieces[token_id]

    def is_byte(self, token_id):
        return token_id in {2, 9}

    def is_control(self, token_id):
        return token_id == 0

    def get_score(self, token_id):
        return -float(token_id)

    def unk_id(self):
        return 1


@entry("tokenizer/sentencepiece_bpe")
def _sentencepiece(directory):
    return [
        SentencePieceBPETokenizer(_SentencePiece(), scratch_casefold=True).save(
            directory / "sentencepiece",
        ),
        transpile_tokenizer(
            _SentencePiece(), directory / "sentencepiece_named", name="Pieces",
            scratch_casefold=True, codegen=IDS,
        ),
    ]


def _char_tokenizer(characters):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(models.WordLevel(
        vocab={character: index for index, character in enumerate(characters)},
        unk_token=characters[0],
    ))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer)


def _bpe_tokenizer():
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    alphabet = "?abcdehlnortw 1"
    merges = [("l", "l"), ("h", "e"), ("he", "ll"), ("o", " "), ("t", "h"), ("th", "e")]
    tokens = list(alphabet) + [left + right for left, right in merges]
    vocab = {token: index for index, token in enumerate(tokens)}
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="?")),
    )


_TOKENIZER_PACKAGES = ("tokenizers", "transformers")


@entry("tokenizer/char", needs=_TOKENIZER_PACKAGES)
def _char(directory):
    return [
        # Lowercase only: Scratch's own case-insensitive lookup.
        CharTokenizer(_char_tokenizer("?abcdefgh .")).save(directory / "char_lower"),
        # Mixed case and digits: costumes tell the characters apart.
        transpile_tokenizer(
            _char_tokenizer("?aAbB019 "), directory / "char_cased", name="Letters", codegen=IDS,
        ),
    ]


@entry("tokenizer/bpe", needs=_TOKENIZER_PACKAGES)
def _bpe(directory):
    return [
        BPETokenizer(_bpe_tokenizer()).save(directory / "bpe"),
        transpile_tokenizer(
            _bpe_tokenizer(), directory / "bpe_compact",
            codegen=CodegenConfig(id_namespace="", compact_internal_names=True),
        ),
    ]


# Projects.

@entry("project/classifier")
def _classifier_project(directory):
    model = _cnn().eval()
    example = torch.randn(1, 1, 10, 10)
    sprite = transpile(model, example, directory / "digits", codegen=IDS)
    return [
        sprite,
        build_project(
            sprite, directory / "classifier", example_inputs=example,
            labels=("cat", "dog", "bird"),
        ),
        build_project(sprite, directory / "plain_model"),
    ]


@entry("project/program")
def _program_project(directory):
    sprite = transpile(_Machine().eval(), _machine_program(), directory / "machine", codegen=IDS)
    return build_project(sprite, directory / "machine_project")


@entry("project/generator_with_tokenizer")
def _generator_project(directory):
    model = shared_models.NanoGPT(layers=1, width=16, heads=2).eval()
    sprite = transpile(
        model, GenerationProgram(max_context=8, top_k=4), directory / "writer", codegen=IDS,
    )
    tokenizer = SentencePieceBPETokenizer(_SentencePiece(), scratch_casefold=True).save(
        directory / "pieces", codegen=IDS,
    )
    return [
        build_project(sprite, directory / "generator", tokenizer=tokenizer),
        build_project(
            sprite, directory / "generator_options", tokenizer=tokenizer, max_new_tokens=5,
            temperature=0.0, eos_token_id=0, prompt="Say something",
        ),
    ]


@entry("project/add_to_project")
def _added_project(directory):
    first = transpile(_mlp().eval(), torch.randn(1, 6), directory / "first", codegen=IDS)
    second = transpile(
        _Pooled().eval(), torch.randn(5, 4), directory / "second", dynamic={0: (1, 12)},
        codegen=CodegenConfig(id_namespace="two"),
    )
    tokenizer = SentencePieceBPETokenizer(_SentencePiece(), scratch_casefold=True).save(
        directory / "pieces",
    )
    project = build_project(first, directory / "base", example_inputs=torch.randn(1, 6))
    added = add_to_project(project, [second, tokenizer.path], directory / "added")
    retrained = transpile(_mlp().eval(), torch.randn(1, 6), directory / "first", codegen=IDS)
    return [added, add_to_project(added, retrained, directory / "replaced", replace=True)]


# Benchmarks.

@entry("benchmark/paired")
def _paired_benchmark(directory):
    from cattorch import build_paired_benchmark

    return build_paired_benchmark(
        _Residual().eval(), torch.randn(1, 32), directory / "paired", repeats=3, warmups=1,
        codegen=IDS,
    )


@entry("benchmark/suite")
def _benchmark_suite(directory):
    from cattorch import build_benchmark_suite

    cases = [
        ("mlp", _mlp().eval(), torch.randn(1, 6)),
        ("residual", _Residual().eval(), torch.randn(1, 32)),
    ]
    return build_benchmark_suite(cases, directory / "suite", repeats=2, codegen=IDS)


@entry("benchmark/storage_suite")
def _storage_suite(directory):
    from cattorch import build_storage_benchmark_suite

    return build_storage_benchmark_suite(
        [("matrices", _matrices().eval(), torch.randn(1, 160))], directory / "storage",
        repeats=2, codegen=IDS,
    )


@entry("benchmark/generation_suite")
def _generation_suite(directory):
    from cattorch import build_generation_benchmark_suite

    model = shared_models.NanoGPT(layers=1, width=16, heads=2).eval()
    cases = [("nano", model, GenerationProgram(max_context=8), torch.randint(0, 40, (1, 5)))]
    return build_generation_benchmark_suite(cases, directory / "generation", repeats=2, codegen=IDS)


# ── Running and hashing ──────────────────────────────────────────────────────

# What has to be set before Python starts. ``main`` restarts the interpreter
# with these, and the test runs this file in a process that has them.
ENVIRONMENT = {
    # The iteration order of sets of names, which decides the order some
    # variables and blocks are declared in, and so their IDs.
    "PYTHONHASHSEED": "0",
    # PyTorch, MKL and oneDNN choose kernels by the CPU's instruction sets,
    # and the vectorized ones round differently (even the random numbers a
    # model is initialized with differ in their last bits).
    "ATEN_CPU_CAPABILITY": "default",
    "MKL_CBWR": "COMPATIBLE",
    "ONEDNN_MAX_CPU_ISA": "SSE41",
}


def _seed(name: str) -> int:
    return zlib.crc32(name.encode())


@contextlib.contextmanager
def pinned(name: str) -> Iterator[None]:
    """Make everything random a function of ``name`` while one entry runs."""
    seed = _seed(name)
    identifiers = random.Random(seed)
    states = random.getstate(), numpy.random.get_state(), torch.random.get_rng_state()
    threads, original = torch.get_num_threads(), uuid.uuid4

    def seeded_uuid4():
        # cattorch's modules call ``uuid.uuid4()`` through the module. Other
        # libraries call it too, some only the first time they are used in a
        # process, so they don't draw from the entry's sequence.
        caller = sys._getframe(1).f_globals.get("__name__", "")
        if caller.partition(".")[0] != "cattorch":
            return original()
        return uuid.UUID(int=identifiers.getrandbits(128), version=4)

    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    uuid.uuid4 = seeded_uuid4
    try:
        yield
    finally:
        uuid.uuid4 = original
        torch.set_num_threads(threads)
        random.setstate(states[0])
        numpy.random.set_state(states[1])
        torch.random.set_rng_state(states[2])


def _paths(value) -> list[Path]:
    if isinstance(value, (list, tuple)):
        return [path for item in value for path in _paths(item)]
    return [Path(getattr(value, "path", value))]


def export(name: str, directory: Path) -> dict[str, bytes]:
    """Run one entry; ``{"FILE/MEMBER": bytes}`` for every member of what it wrote."""
    members: dict[str, bytes] = {}
    with pinned(name), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        written = _paths(CORPUS[name].build(Path(directory)))
    for path in written:
        with zipfile.ZipFile(path) as archive:
            for member in sorted(archive.namelist()):
                key = f"{path.name}/{member}"
                assert key not in members, f"{name} wrote {key} twice"
                members[key] = archive.read(member)
    return members


def digests(name: str) -> dict[str, str]:
    """``{"FILE/MEMBER": SHA-256}`` for one entry, exported into a scratch directory."""
    with tempfile.TemporaryDirectory(prefix="cattorch-hashes-") as directory:
        members = export(name, Path(directory))
    return {key: hashlib.sha256(data).hexdigest() for key, data in members.items()}


def _minor(version: str) -> str:
    return ".".join(version.split("+")[0].split(".")[:2])


def versions() -> dict[str, str | None]:
    """What an entry's bytes can depend on: the machine type, and the major
    and minor version of PyTorch and of each optional package an entry needs."""
    packages = {"torch"} | {package for item in CORPUS.values() for package in item.needs}
    found: dict[str, str | None] = {"machine": platform.machine()}
    for package in sorted(packages):
        try:
            found[package] = _minor(metadata.version(package))
        except metadata.PackageNotFoundError:
            found[package] = None
    return found


def recorded() -> dict:
    return json.loads(RECORDED.read_text())


def version_mismatch(needs: tuple[str, ...] = ()) -> str | None:
    """Why the recorded hashes don't apply here, to entries that need ``needs``."""
    wanted, installed = recorded()["versions"], versions()
    for package in ("machine", "torch", *needs):
        if wanted.get(package) != installed.get(package):
            have = installed.get(package) or "not installed"
            what = "on" if package == "machine" else f"with {package}"
            return (
                f"the export hashes were recorded {what} {wanted.get(package)}, not {have}; "
                "refresh them with `python tests/export_hashes.py --write` on a commit "
                "whose exports are known to be right"
            )
    return None


def compare(name: str, current: dict[str, str]) -> list[str]:
    """Lines describing how ``current`` differs from the recorded hashes of ``name``."""
    expected = recorded()["exports"].get(name)
    if expected is None:
        return [f"{name}: not recorded; run `python tests/export_hashes.py --write`"]
    lines = []
    for key in sorted(expected.keys() | current.keys()):
        if key not in current:
            lines.append(f"{name}: {key} is no longer written")
        elif key not in expected:
            lines.append(f"{name}: {key} is new")
        elif expected[key] != current[key]:
            lines.append(f"{name}: {key} changed")
    return lines


def _run(names) -> dict[str, dict[str, str]]:
    results = {}
    for name in names:
        started = time.perf_counter()
        results[name] = digests(name)
        seconds = time.perf_counter() - started
        print(f"{seconds:6.2f}s  {name}  ({len(results[name])} members)", flush=True)
    return results


def dump(name: str, directory: Path) -> dict[str, str]:
    """Write an entry's members to ``directory``, the JSON documents indented
    so that they diff by line, and return the digests of what was exported."""
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cattorch-hashes-") as scratch:
        members = export(name, Path(scratch))
    for key, data in members.items():
        text = data
        if key.rsplit("/", 1)[-1] in DOCUMENTS:
            text = (json.dumps(json.loads(data), indent=1, ensure_ascii=False) + "\n").encode()
        (directory / key.replace("/", "__")).write_bytes(text)
    return {key: hashlib.sha256(data).hexdigest() for key, data in members.items()}


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _diff(name: str, directory: Path, baseline: str | None) -> int:
    """Dump ``name`` as this checkout exports it and as ``baseline`` did.

    Hashes can't be turned back into documents, so the recorded side is
    exported again by the cattorch of a git revision: by default the commit
    that last changed the recorded file. This corpus is used for both sides.
    """
    current = dump(name, directory / "current")
    revision = baseline or _git("log", "-1", "--format=%H", "--", str(RECORDED)) or "HEAD"
    checkout = Path(tempfile.mkdtemp(prefix="cattorch-hash-baseline-")) / "checkout"
    _git("worktree", "add", "--detach", str(checkout), revision)
    try:
        code = (
            "import sys, pathlib; sys.path[:0] = sys.argv[1:3]; import export_hashes; "
            "export_hashes.dump(sys.argv[3], pathlib.Path(sys.argv[4]))"
        )
        subprocess.run(
            [sys.executable, "-c", code, str(checkout), str(Path(__file__).parent), name,
             str((directory / "baseline").resolve())],
            check=True, cwd=checkout,
        )
    finally:
        _git("worktree", "remove", "--force", str(checkout))
    print(f"{name}: baseline is {revision[:12]}")
    for line in compare(name, current) or [f"{name}: matches the recorded hashes"]:
        print(line)
    result = subprocess.run(
        ["diff", "-r", "-U0", str(directory / "baseline"), str(directory / "current")],
        capture_output=True, text=True,
    )
    lines = result.stdout.splitlines()
    print("\n".join(line[:200] for line in lines[:40]))
    if len(lines) > 40:
        print(f"... {len(lines) - 40} more lines")
    print(f"compare the documents with: diff -r {directory / 'baseline'} {directory / 'current'}")
    return result.returncode


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="limit the run to these entries")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true", help="record the hashes")
    action.add_argument("--check", action="store_true", help="compare with the recorded hashes")
    action.add_argument(
        "--diff", metavar="NAME",
        help="write one entry's documents, as exported now and by the baseline, to a directory",
    )
    action.add_argument("--list", action="store_true", help="list the corpus entries")
    parser.add_argument(
        "--directory", type=Path, help="where --diff writes (default: a new temporary directory)",
    )
    parser.add_argument(
        "--baseline", metavar="REVISION",
        help="with --diff: the git revision to compare with (default: the commit that "
             "last changed the recorded hashes)",
    )
    parser.add_argument("--results", type=Path, help="also save the current hashes as JSON")
    args = parser.parse_args(argv)

    unknown = sorted(set(args.names + ([args.diff] if args.diff else [])) - CORPUS.keys())
    if unknown:
        parser.error(f"unknown entries: {', '.join(unknown)}")
    if args.list:
        for name, item in CORPUS.items():
            print(name + (f"  (needs {', '.join(item.needs)})" if item.needs else ""))
        return 0
    if any(os.environ.get(key) != value for key, value in ENVIRONMENT.items()):
        if argv is not None:
            parser.error(f"run with this environment: {ENVIRONMENT}")
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, **ENVIRONMENT})
    if args.diff:
        directory = args.directory or Path(tempfile.mkdtemp(prefix="cattorch-hash-diff-"))
        return _diff(args.diff, directory, args.baseline)

    installed = versions()
    names = args.names or list(CORPUS)
    if args.write:
        if args.names:
            parser.error("--write needs a full run")
        missing = sorted(package for package, version in installed.items() if version is None)
        if missing:
            parser.error(f"--write needs every optional package; missing: {', '.join(missing)}")
    skipped = {}
    if args.check:
        skipped = {
            name: reason for name in names if (reason := version_mismatch(CORPUS[name].needs))
        }
        names = [name for name in names if name not in skipped]

    started = time.perf_counter()
    results = _run(names)
    members = sum(len(result) for result in results.values())
    print(f"{len(results)} entries, {members} members, {time.perf_counter() - started:.1f}s")
    if args.results:
        args.results.write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")

    if args.write:
        RECORDED.write_text(json.dumps(
            {"versions": installed, "exports": results}, indent=1, sort_keys=True,
        ) + "\n")
        print(f"wrote {RECORDED}")
    if args.check:
        for reason in sorted(set(skipped.values())):
            affected = [name for name, why in skipped.items() if why == reason]
            print(f"skipped {len(affected)} entries: {reason}")
        stale = [] if args.names else sorted(recorded()["exports"].keys() - CORPUS.keys())
        lines = [line for name in names for line in compare(name, results[name])]
        lines += [f"{name}: recorded, but no longer in the corpus" for name in stale]
        for line in lines:
            print(line)
        if lines:
            changed = sorted({line.split(":", 1)[0] for line in lines})
            print(f"{len(changed)} of {len(names)} entries differ: {', '.join(changed)}")
            print("see what changed in one with `python tests/export_hashes.py --diff NAME`")
            return 1
        print("every checked entry matches the recorded hashes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
