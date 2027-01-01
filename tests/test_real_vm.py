"""Exported sprites in the official Scratch VM, compared with PyTorch.

The rest of the suite runs sprites in ``ScratchEmulator``. These run them in
``@scratch/scratch-vm``, so a difference between the emulator and Scratch
shows up here. They need Node.js and ``npm ci`` in ``benchmarks/``, and skip
without them unless ``CATTORCH_REQUIRE_VM`` is set, as it is in CI.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cattorch import (
    CharTokenizer, CodegenConfig, GenerationProgram, QuantizationConfig, StorageConfig, build_project,
    entrypoint, transpile,
)
from cattorch.scratch.archive import dumps
from cattorch.scratch.emulator import ProjectEmulator
from cattorch import interface
from sprite_helpers import SpriteEmulator

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "benchmarks" / "run_project_vm.cjs"
MODULES = ROOT / "benchmarks" / "node_modules"

pytestmark = [pytest.mark.vm, pytest.mark.usefixtures("scratch_vm")]


def run_vm(project, tmp_path, *, answers=(), lists=None, calls=(), flag=True, sprites=()) -> dict:
    """Run a project in scratch-vm and return what it left on the stage.

    ``sprites`` are uploaded into it first, as the editor's Upload sprite
    does. ``lists`` are set before the green flag. Each of ``calls`` is
    ``(message, lists)``: the lists are set, then the message is broadcast and
    waited for.
    """
    output = tmp_path / "vm.json"
    command = ["node", str(RUNNER), str(project.path), f"--out={output}"]
    command += [f"--sprite={sprite}" for sprite in sprites]
    command += [f"--answer={answer}" for answer in answers]
    command += [f"--list={name}={dumps(values)}" for name, values in (lists or {}).items()]
    for message, inputs in calls:
        command += [f"--list={name}={dumps(values)}" for name, values in inputs.items()]
        command.append(f"--broadcast={message}")
    if not flag:
        command.append("--no-flag")
    environment = {**os.environ, "NODE_PATH": str(MODULES)}
    completed = subprocess.run(
        command, capture_output=True, text=True, env=environment, timeout=600,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    return json.loads(output.read_text())


def values(stage, name) -> torch.Tensor:
    # The runner writes infinities and NaN as strings, which float() reads.
    return torch.tensor([float(value) for value in stage[name]])


# ── Using an exported sprite without opening it ─────────────────────────────

FLAG = {"opcode": "event_whenflagclicked", "fields": {}}


def project_file(tmp_path, name="project", build=None) -> SimpleNamespace:
    """A project of the stage alone, or what ``build(builder)`` adds to it."""
    from cattorch.projects.project import _Builder

    builder = _Builder()
    if build is not None:
        build(builder)
    path = tmp_path / f"{name}.sb3"
    builder.write(path)
    return SimpleNamespace(path=path)


def driver(tmp_path, scripts, *, name="Driver") -> Path:
    """A ``.sprite3`` of a sprite that runs ``scripts`` on the green flag.

    Each script is ``(body, lists, variables)``. Every list and variable
    whose name has a space and doesn't start with ``_`` is used as a global:
    the sprite refers to it without defining it, as an exported sprite does,
    so uploading binds it to the global of that name or creates one.
    """
    from cattorch.projects.project import _Builder
    from cattorch.scratch.archive import SPRITE_JSON, write_archive

    builder = _Builder()
    sprite = builder.add_demo_sprite()
    sprite["name"] = name
    for position, (body, lists, variables) in enumerate(scripts):
        builder.script(
            sprite, FLAG, body, lists=lists, variables=(*variables, "_index", "_waits"),
            y=400 * position,
        )
    for section in ("lists", "variables"):
        for identifier in list(sprite[section]):
            entry = sprite[section][identifier][0]
            if " " in entry and not entry.startswith("_"):
                del sprite[section][identifier]
    # Messages are the stage's.
    sprite["broadcasts"] = {}
    for block in sprite["blocks"].values():
        menu = block.get("inputs", {}).get("BROADCAST_INPUT")
        if menu is not None:
            menu[1][2] = f"driver message {menu[1][1]}"
    path = tmp_path / f"{name}.sprite3"
    write_archive(path, sprite, {
        key: value for key, value in builder.assets.items()
        if key == sprite["costumes"][0]["md5ext"]
    }, SPRITE_JSON)
    return path


def run_uploaded(tmp_path, sprites, project=None, **options) -> dict:
    """Upload each of ``sprites`` into ``project`` (by default an empty one), in
    order, as the editor's Upload sprite does, then run it as ``run_vm`` does."""
    project = project or project_file(tmp_path, "empty")
    return run_vm(project, tmp_path, sprites=[str(path) for path in sprites], **options)


def fill(list_name, items) -> tuple:
    from cattorch.scratch.dsl import append, clear

    return (clear(list_name), *(append(list_name, value) for value in items))


def copy_into(source, target) -> tuple:
    from cattorch.scratch.dsl import append, clear, for_each, item, length, var

    return (clear(target), for_each("_index", length(source), (
        append(target, item(source, var("_index"))),
    )))


def test_an_uploaded_model_runs_from_another_sprite(tmp_path):
    """Load an empty project, upload the model, and drive it from another sprite."""
    from cattorch.scratch.dsl import broadcast_and_wait

    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 3)).eval()
    value = torch.randn(1, 4)
    result = transpile(model, value, tmp_path / "net", name="net")
    assert [spec.list_name for spec in result.inputs] == ["net input"]
    assert result.broadcasts == ("net init", "net forward", "net prepare for save")
    calls = driver(tmp_path, [(
        (*fill("net input", value.flatten().tolist()), broadcast_and_wait("net forward")),
        ("net input",), (),
    )])
    run = run_uploaded(tmp_path, [result.path, calls])
    stage = run["stage"]
    assert stage["net status"] == "ok"
    torch.testing.assert_close(values(stage, "net output"), model(value).detach().flatten(),
                               atol=1e-5, rtol=1e-5)
    # Only what a project uses is global: no constant, weight or working list.
    assert {name for name in stage if name.startswith("net ")} == {
        "net input", "net output", "net status",
    }
    # Uploading selects the uploaded sprite: the driver, uploaded last.
    assert run["editing"] == "Driver"


def test_an_uploaded_generator_and_tokenizer_run_from_another_sprite(tmp_path):
    from cattorch.scratch.dsl import broadcast_and_wait
    from shared_models import Language, char_tokenizer
    from sprite_helpers import logits_of

    torch.manual_seed(2)
    model = Language().eval()
    result = transpile(model, GenerationProgram(max_context=16, top_k=2), tmp_path / "lm")
    words = CharTokenizer(char_tokenizer()).save(tmp_path / "chars")
    calls = driver(tmp_path, [(
        (
            set_text("chars text", "the"),
            broadcast_and_wait("chars tokenize"),
            *copy_into("chars token ids", "lm token ids"),
            broadcast_and_wait("lm prefill"),
            *copy_into("lm top k ids", "chars token ids"),
            broadcast_and_wait("chars detokenize"),
        ),
        ("chars token ids", "lm token ids", "lm top k ids"), ("chars text",),
    )])
    stage = run_uploaded(tmp_path, [result.path, words.path, calls])["stage"]
    assert stage["lm status"] == "ok" and stage["chars status"] == "ok"
    from shared_models import CHARACTERS

    prompt = [CHARACTERS.index(character) for character in "the"]
    expected = logits_of(model, prompt)
    torch.testing.assert_close(values(stage, "lm logits"), expected, atol=1e-4, rtol=0)
    best = torch.topk(expected, 2).indices.tolist()
    assert [int(float(token)) for token in stage["lm top k ids"]] == best
    assert stage["chars text"] == "".join(CHARACTERS[index] for index in best)
    assert stage["lm cache length"] == 3


def set_text(variable, text):
    from cattorch.scratch.dsl import set_var

    return set_var(variable, text)


def test_an_uploaded_program_keeps_its_state_between_calls(tmp_path):
    from cattorch.scratch.dsl import broadcast_and_wait

    torch.manual_seed(3)
    model = Tally().eval()
    result = transpile(model, None, tmp_path / "tally")
    rows = torch.randn(3, 3)
    body: tuple = ()
    for row in rows:
        body += (*fill("tally add row", row.tolist()), broadcast_and_wait("tally add"))
    calls = driver(tmp_path, [(body, ("tally add row",), ())])
    stage = run_uploaded(tmp_path, [result.path, calls])["stage"]
    expected = None
    for row in rows:
        expected = model.add(row)
    assert stage["tally status"] == "ok"
    torch.testing.assert_close(
        values(stage, "tally add output"), expected.detach(), atol=1e-4, rtol=1e-4,
    )
    # The state starts empty on upload; the first call filled it.
    assert len(stage["tally state seen"]) == 9


def test_an_upload_reuses_an_existing_global_of_the_same_name(tmp_path):
    from cattorch.scratch.dsl import broadcast_and_wait

    model = nn.Linear(2, 2).eval()
    value = torch.tensor([[1.0, -2.0]])
    result = transpile(model, value, tmp_path / "pair")

    def existing(builder):
        builder.global_list("pair input", value.flatten().tolist())
        builder.global_list("pair output", ["stale"])
        builder.global_variable("pair status", "stale")
        sprite = builder.add_demo_sprite()
        builder.script(sprite, FLAG, (broadcast_and_wait("pair forward"),),
                       lists=("pair input", "pair output"), variables=("pair status",))

    run = run_uploaded(tmp_path, [result.path], project_file(tmp_path, "existing", existing))
    stage = run["stage"]
    assert stage["pair status"] == "ok"
    torch.testing.assert_close(values(stage, "pair output"), model(value).detach().flatten())
    # No second global of either name.
    assert not [name for name in stage if name.startswith("pair input") and name != "pair input"]
    assert not [name for name in stage if name.startswith("pair status") and name != "pair status"]


def test_two_uploaded_models_keep_their_own_globals(tmp_path):
    from cattorch.scratch.dsl import broadcast_and_wait

    torch.manual_seed(8)
    first, second = nn.Linear(3, 2).eval(), nn.Linear(3, 4).eval()
    value = torch.randn(1, 3)
    # The same file name: the sprites are told apart by their names.
    a = transpile(first, value, tmp_path / "a" / "model", name="first")
    b = transpile(second, value, tmp_path / "b" / "model", name="second")
    calls = driver(tmp_path, [(
        (
            *fill("first input", value.flatten().tolist()),
            *fill("second input", (value * 2).flatten().tolist()),
            broadcast_and_wait("first forward"), broadcast_and_wait("second forward"),
        ),
        ("first input", "second input"), (),
    )])
    stage = run_uploaded(tmp_path, [a.path, b.path, calls])["stage"]
    assert stage["first status"] == stage["second status"] == "ok"
    torch.testing.assert_close(values(stage, "first output"), first(value).detach().flatten())
    torch.testing.assert_close(values(stage, "second output"), second(value * 2).detach().flatten())


def test_a_project_opens_with_its_demo_selected(tmp_path):
    result = transpile(nn.Linear(2, 2).eval(), torch.ones(1, 2), tmp_path / "small")
    project = build_project(result, tmp_path / "small")
    assert project.sprites == ("Demo", "small")
    assert run_vm(project, tmp_path, flag=False)["editing"] == "Demo"


def users_project(tmp_path, scripts, lists=(), variables=()) -> SimpleNamespace:
    """A project of the user's own: a Game sprite running ``scripts`` on the green flag,
    then a Cat sprite. ``lists`` and ``variables`` are its globals, which the
    scripts use: a project whose scripts use a sprite's interface already
    has its globals."""
    def build(builder):
        for name in lists:
            builder.global_list(name)
        for name in variables:
            builder.global_variable(name, "")
        cat = builder.add_demo_sprite()
        cat["name"] = "Cat"
        game = builder.add_demo_sprite()
        game["name"] = "Game"
        for position, (body, used_lists, used_variables) in enumerate(scripts):
            builder.script(game, FLAG, body, lists=used_lists,
                           variables=(*used_variables, "_index"), y=400 * position)

    return project_file(tmp_path, "mine", build)


def test_a_model_added_to_a_project_runs_from_the_users_sprite(tmp_path):
    from cattorch import add_to_project
    from cattorch.scratch.dsl import broadcast_and_wait

    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 3)).eval()
    value = torch.randn(1, 4)
    result = transpile(model, value, tmp_path / "net", name="net")
    mine = users_project(tmp_path, [(
        (
            *fill("net input", value.flatten().tolist()),
            # As the user typed it: Scratch matches messages ignoring case.
            broadcast_and_wait("Net Forward"),
            *copy_into("net output", "game result"),
        ),
        ("net input", "net output", "game result"), (),
    )], lists=("net input", "net output", "game result"), variables=("net status",))
    project = add_to_project(mine.path, result, tmp_path / "with net")
    assert project.sprites == ("Game", "Cat", "net")
    run = run_vm(project, tmp_path)
    # Loading the project selects the user's first sprite, not the model.
    assert run["editing"] == "Game"
    stage = run["stage"]
    assert stage["net status"] == "ok"
    torch.testing.assert_close(values(stage, "game result"), model(value).detach().flatten(),
                               atol=1e-5, rtol=1e-5)
    # The user's globals were used: no second one of a name.
    assert {name for name in stage if name.startswith("net ")} == {
        "net input", "net output", "net status",
    }


def test_a_generator_and_tokenizer_added_together_run_from_the_users_sprite(tmp_path):
    from cattorch import add_to_project
    from cattorch.scratch.dsl import broadcast_and_wait
    from shared_models import CHARACTERS, Language, char_tokenizer
    from sprite_helpers import logits_of

    torch.manual_seed(2)
    model = Language().eval()
    result = transpile(model, GenerationProgram(max_context=16, top_k=2), tmp_path / "lm")
    words = CharTokenizer(char_tokenizer()).save(tmp_path / "chars")
    lists = ("chars token ids", "lm token ids", "lm top k ids")
    mine = users_project(tmp_path, [(
        (
            set_text("chars text", "the"),
            broadcast_and_wait("chars tokenize"),
            *copy_into("chars token ids", "lm token ids"),
            broadcast_and_wait("lm prefill"),
            *copy_into("lm top k ids", "chars token ids"),
            broadcast_and_wait("chars detokenize"),
        ),
        lists, ("chars text",),
    )], lists=lists, variables=("chars text",))
    project = add_to_project(mine.path, [result, words], tmp_path / "story")
    assert project.sprites == ("Game", "Cat", "lm", "chars")
    run = run_vm(project, tmp_path)
    assert run["editing"] == "Game"
    stage = run["stage"]
    assert stage["lm status"] == "ok" and stage["chars status"] == "ok"
    prompt = [CHARACTERS.index(character) for character in "the"]
    expected = logits_of(model, prompt)
    torch.testing.assert_close(values(stage, "lm logits"), expected, atol=1e-4, rtol=0)
    best = torch.topk(expected, 2).indices.tolist()
    assert [int(float(token)) for token in stage["lm top k ids"]] == best
    assert stage["chars text"] == "".join(CHARACTERS[index] for index in best)


def test_a_restarted_call_never_reads_an_earlier_status(tmp_path):
    # A second broadcast of a message whose script is running restarts that
    # script in Scratch: the first call stops where it was, and the first
    # caller's broadcast and wait returns at once, while the second call is
    # still running. The first caller must not read an earlier call's ok,
    # nor ok from the working status the blocks set while they run.
    from cattorch.scratch.dsl import (
        append, broadcast_and_wait, change_var, div, eq, for_each, length, mod, mul,
        repeat_until, set_var, sub, var,
    )

    class Deep(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(6)
            self.layers = nn.ModuleList(nn.Linear(64, 64) for _ in range(6))

        def forward(self, x):
            for _ in range(4):
                for layer in self.layers:
                    x = torch.tanh(layer(x))
            return x

    model = Deep().eval()
    result = transpile(model, torch.zeros(2, 64), tmp_path / "deep", dynamic={0: (1, 64)})

    def rows(count):
        return (
            *fill("deep input", ()),
            for_each("_index", 64 * count, (
                append("deep input", sub(div(mod(mul(var("_index"), 37), 101), 101), 0.5)),
            )),
        )

    calls = driver(tmp_path, [
        (
            (
                # An earlier call that ended ok.
                *rows(1), broadcast_and_wait("deep forward"),
                *rows(64), set_var("started", 1), broadcast_and_wait("deep forward"),
                append("first results", var("deep status")),
                append("first results", var("second done")),
                append("first results", length("deep output")),
            ),
            ("deep input", "deep output", "first results"),
            ("deep status", "started", "second done"),
        ),
        (
            (
                repeat_until(eq(var("started"), 1), (change_var("_waits", 1),)),
                # Once the long call has started, and Scratch has paused it.
                repeat_until(eq(var("deep status"), interface.NOT_FINISHED), (
                    change_var("_waits", 1),
                )),
                # At once, on the same 64 rows: a long call too, so that the
                # first caller gets back while it runs. (Had it ended first,
                # the first caller would read its status, as any script can
                # read another call's.)
                broadcast_and_wait("deep forward"),
                append("second results", var("deep status")),
                append("second results", length("deep output")),
                set_var("second done", 1),
            ),
            ("deep input", "deep output", "second results"),
            ("deep status", "started", "second done"),
        ),
    ])

    def results(builder):
        for name in ("first results", "second results"):
            builder.global_list(name)
        for name in ("started", "second done"):
            builder.global_variable(name, 0)
        sprite = builder.add_demo_sprite()
        # Declares the globals on the stage.
        builder.script(sprite, {"opcode": "event_whenthisspriteclicked", "fields": {}}, (
            set_var("started", 0), set_var("second done", 0),
        ), lists=("first results", "second results"), variables=("started", "second done"))

    stage = run_uploaded(tmp_path, [result.path, calls], project_file(tmp_path, "r", results))[
        "stage"
    ]
    # The first caller got back while the second call was running, and read
    # that the call hadn't finished.
    assert stage["first results"][:2] == [interface.NOT_FINISHED, 0]
    assert stage["second results"] == ["ok", 64 * 64]
    # The second call's outputs, which the stopped first one didn't touch.
    rows = torch.tensor([((index * 37) % 101) / 101 - 0.5 for index in range(1, 4097)])
    torch.testing.assert_close(
        values(stage, "deep output"), model(rows.reshape(64, 64)).detach().flatten(),
        atol=1e-4, rtol=0,
    )


class Convolutional(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(4, 4, 3, groups=2), nn.GELU(), nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(4, 3)

    def forward(self, image):
        return self.head(self.features(image).flatten(1)).log_softmax(-1)


MODELS = {
    "mlp": (
        lambda: nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.LayerNorm(16), nn.Linear(16, 3)),
        lambda: torch.randn(2, 4),
    ),
    "cnn": (Convolutional, lambda: torch.randn(1, 1, 8, 8)),
    "transformer": (
        lambda: nn.TransformerEncoderLayer(8, 2, 16, dropout=0.0, batch_first=True),
        lambda: torch.randn(1, 5, 8),
    ),
}


@pytest.mark.parametrize("name", MODELS)
def test_models_match_pytorch(tmp_path, name):
    build, example = MODELS[name]
    torch.manual_seed(0)
    model, value = build().eval(), example()
    result = transpile(model, value, tmp_path / name)
    project = build_project(result, tmp_path / name, example_inputs=value)
    stage = run_vm(project, tmp_path)["stage"]
    torch.testing.assert_close(
        values(stage, f"{name} output"), model(value).detach().flatten(), atol=1e-4, rtol=1e-4,
    )


@pytest.mark.parametrize(("storage", "quantization"), [
    (StorageConfig(precision="float16"), None),
    (StorageConfig(), QuantizationConfig(bits=8, min_quantized_values=1)),
    (StorageConfig(), QuantizationConfig(bits=4, min_quantized_values=1)),
    (StorageConfig(compression=False), None),
], ids=["float16", "int8", "int4", "uncompressed"])
def test_stored_weights_decode_as_in_the_emulator(tmp_path, storage, quantization):
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 4)).eval()
    value = torch.randn(1, 64)
    result = transpile(
        model, value, tmp_path / "stored", storage=storage, quantization=quantization,
    )
    project = build_project(result, tmp_path / "stored", example_inputs=value)
    stage = run_vm(project, tmp_path)["stage"]
    emulator = ProjectEmulator(project.path)
    emulator.green_flag()
    expected = values(emulator.stage.lists, "stored output")
    torch.testing.assert_close(values(stage, "stored output"), expected, atol=1e-9, rtol=1e-9)


class Pool(nn.Module):
    """Attention from a learned query over a variable-length memory."""

    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(8, 2, batch_first=True)
        self.query = nn.Parameter(torch.randn(1, 1, 8))
        self.recurrent = nn.GRU(8, 8, batch_first=True)

    def forward(self, memory):
        pooled = self.attention(self.query, memory, memory, need_weights=False)[0]
        return pooled[:, 0] + self.recurrent(memory)[1][0] + memory.mean(1)


def test_variable_lengths_match_pytorch(tmp_path):
    torch.manual_seed(2)
    model = Pool().eval()
    result = transpile(model, torch.randn(1, 3, 8), tmp_path / "pool", dynamic={0: {1: (1, 12)}})
    project = build_project(result, tmp_path / "pool")
    for length in (1, 9):
        memory = torch.randn(1, length, 8)
        stage = run_vm(
            project, tmp_path, lists={"pool input": memory.flatten().tolist()},
        )["stage"]
        torch.testing.assert_close(
            values(stage, "pool output"), model(memory).detach().flatten(), atol=1e-4, rtol=1e-4,
        )


class Tally(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("seen", torch.zeros(0, 3))
        self.weights = nn.Parameter(torch.randn(3))

    @entrypoint(example_inputs=lambda: (torch.ones(3),), capacity={"seen": 6})
    def add(self, row):
        self.seen = torch.cat([self.seen, row.reshape(1, 3)])
        return (self.seen @ self.weights).softmax(0) @ self.seen


def test_program_state_carries_between_calls(tmp_path):
    torch.manual_seed(3)
    model = Tally().eval()
    result = transpile(model, None, tmp_path / "tally")
    project = build_project(result, tmp_path / "tally")
    rows = torch.randn(3, 3)
    stage = run_vm(project, tmp_path, flag=False, calls=[
        ("tally add", {"tally add row": row.tolist()}) for row in rows
    ])["stage"]
    expected = None
    for row in rows:
        expected = model.add(row)
    torch.testing.assert_close(
        values(stage, "tally add output"), expected.detach(), atol=1e-4, rtol=1e-4,
    )


class Readout(nn.Module):
    """A five-value output reduced from a product longer than a Scratch list."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([[0.5], [1.0], [1.5], [2.0], [2.5]]))
        self.bias = nn.Parameter(torch.arange(5.0))

    def read(self, memory):
        return (memory.reshape(5, -1) * self.weight).sum(-1) + self.bias


def test_an_output_list_holding_a_longer_intermediate_is_sharded(tmp_path):
    # The output's list holds the 200,005-value product before the reduction.
    from cattorch import EntryPoint, ExportProgram, Output, State, StateInput

    program = ExportProgram(
        states=(State("memory", torch.ones(200_005)),),
        entrypoints=(EntryPoint(
            "read", method="read", arguments=(StateInput("memory"),), returns=(Output("value"),),
        ),),
    )
    model = Readout().eval()
    result = transpile(model, program, tmp_path / "readout")
    project = build_project(result, tmp_path / "readout")
    stage = run_vm(project, tmp_path, flag=False, calls=[("readout read", {})])["stage"]
    assert stage["readout status"] == interface.OK
    expected = model.read(torch.ones(200_005)).detach()
    torch.testing.assert_close(values(stage, "readout read value"), expected, atol=1e-6, rtol=1e-6)


def _layered_language():
    from shared_models import Language

    class Layered(Language):
        """Two ``blocks.N`` layers, which layer sharing factors into one."""

        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(
                nn.TransformerEncoderLayer(8, 2, 16, dropout=0.0, batch_first=True)
                for _ in range(2)
            )
            del self.layer

        def forward(self, tokens):
            length = tokens.shape[1]
            x = self.tokens(tokens) + self.positions(torch.arange(length))
            mask = nn.Transformer.generate_square_subsequent_mask(length)
            for block in self.blocks:
                x = block(x, src_mask=mask, is_causal=True)
            return self.head(x)

    return Layered()


@pytest.mark.parametrize("sharing", ["off", "auto"])
def test_generation_with_its_tokenizer_matches_pytorch(tmp_path, sharing):
    from shared_models import CHARACTERS, Language, char_tokenizer, greedy

    torch.manual_seed(2)
    model = (Language() if sharing == "off" else _layered_language()).eval()
    result = transpile(
        model, GenerationProgram(max_context=16), tmp_path / "lm",
        codegen=CodegenConfig(layer_sharing=sharing == "auto"),
    )
    if sharing == "auto":
        with zipfile.ZipFile(result.path) as archive:
            assert b"_cattorch shared transformer layer" in archive.read("sprite.json")
    tokenizer = CharTokenizer(char_tokenizer()).save(tmp_path / "chars", name="chars")
    project = build_project(
        result, tmp_path / "demo", tokenizer=tokenizer, max_new_tokens=6, temperature=0,
    )
    said = [entry["text"] for entry in run_vm(project, tmp_path, answers=["the cat", ""])["said"]]
    text = "".join(CHARACTERS[index] for index in greedy(model, "the cat", 6))
    assert "the cat" + text in said


def test_internal_nan_survives_decoding_and_activation_branches(tmp_path):
    class Nonfinite(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("stored", torch.tensor([-math.nan, math.nan, -math.inf]))

        def forward(self, x, y):
            z = x / y
            return self.stored, torch.nn.functional.leaky_relu(z), z.clamp(-1., 1.)

    model = Nonfinite().eval()
    inputs = (torch.tensor([0., 1., -1., -2.]), torch.tensor([0., 0., 0., 1.]))
    result = transpile(model, inputs, tmp_path / "internal")
    project = build_project(result, tmp_path / "internal", example_inputs=inputs)
    stage = run_vm(project, tmp_path)["stage"]
    for spec, expected in zip(result.outputs, model(*inputs), strict=True):
        torch.testing.assert_close(values(stage, spec.list_name), expected, equal_nan=True)


def test_non_finite_example_values_load_and_round_trip(tmp_path):
    # Bare Infinity and NaN aren't JSON; the VM refused such a project.
    class Scale(nn.Module):
        def forward(self, x):
            return x * 2

    value = torch.tensor([1.5, math.inf, -math.inf, math.nan])
    result = transpile(Scale().eval(), value, tmp_path / "scale")
    project = build_project(result, tmp_path / "scale", example_inputs=value)
    with zipfile.ZipFile(project.path) as archive:
        stored = json.loads(archive.read("project.json"), parse_constant=pytest.fail)
    assert [1.5, "Infinity", "-Infinity", "NaN"] in [
        entry[1] for entry in stored["targets"][0]["lists"].values()
    ]
    stage = run_vm(project, tmp_path)["stage"]
    # Scratch would read "NaN" as 0 wherever it wants a number, so the
    # forward refuses it, and writes no output.
    assert stage["scale status"] == interface.invalid_item("scale input")
    assert stage["scale output"] == []
    stage = run_vm(project, tmp_path, lists={"scale input": [math.inf, 2.0, 0.0, -1.0]})["stage"]
    assert values(stage, "scale output").tolist() == [math.inf, 4.0, 0.0, -2.0]


def test_tokenizers_tell_characters_apart_by_case(tmp_path):
    # Scratch compares text case-insensitively, so tokenizer sprites look
    # characters up by costume name, which the VM matches exactly.
    from cattorch.projects.project import _Builder
    from cattorch.scratch.dsl import (
        append, broadcast_and_wait, clear, for_each, item, join, length, set_var, var,
    )
    from test_tokenizer import (
        _MIXED_CASE_CORPUS, _make_bpe_tokenizer, _mixed_case_strings, _train_sentencepiece,
    )
    from cattorch import BPETokenizer, SentencePieceBPETokenizer

    processor = _train_sentencepiece(
        corpus=_MIXED_CASE_CORPUS, vocab_size=400, byte_fallback=True, character_coverage=0.98,
    )
    bpe = _make_bpe_tokenizer(_MIXED_CASE_CORPUS, vocab_size=120)
    texts = [text for text in _mixed_case_strings(60) if "☃" not in text]
    builder = _Builder()
    expected = {}
    for name, result, encode in (
        ("sp", SentencePieceBPETokenizer(processor).save(tmp_path / "sp"), processor.encode),
        ("bpe", BPETokenizer(bpe).save(tmp_path / "bpe"), bpe.encode),
    ):
        sprite = builder.add_sprite(result.path, visible=False)
        inputs = builder.global_list(f"{name} texts", texts)
        outputs = builder.global_list(f"{name} ids")
        builder.script(sprite, {"opcode": "event_whenflagclicked", "fields": {}}, (
            clear(outputs),
            for_each("text index", length(inputs), (
                set_var(f"{name} text", item(inputs, var("text index"))),
                broadcast_and_wait(f"{name} tokenize"),
                set_var("joined", ""),
                for_each("id index", length(f"{name} token ids"), (
                    set_var("joined", join(var("joined"), join(
                        item(f"{name} token ids", var("id index")), " ",
                    ))),
                )),
                append(outputs, var("joined")),
            )),
        ), lists=(inputs, outputs, f"{name} token ids"),
            variables=(f"{name} text", "text index", "id index", "joined"))
        expected[outputs] = ["".join(f"{token} " for token in encode(text)) for text in texts]
    path = tmp_path / "tokenizers.sb3"
    builder.write(path)
    stage = run_vm(SimpleNamespace(path=path), tmp_path)["stage"]
    for outputs, want in expected.items():
        assert stage[outputs] == want


def test_a_benchmark_suite_runs(tmp_path):
    from cattorch import build_benchmark_suite

    path = build_benchmark_suite(
        [("first", nn.Linear(3, 2).eval(), torch.randn(2, 3))], tmp_path / "suite.sb3",
        repeats=2,
    )
    stage = run_vm(SimpleNamespace(path=path), tmp_path)["stage"]
    results = stage["cattorch benchmark results"]
    assert [entry.split(":")[0] for entry in results] == ["first forward"]


def test_a_reset_while_a_prefill_is_paused_stops_the_prefill(tmp_path):
    # Scratch pauses the prefill once it has run for 500 ms, and runs the
    # second script, which resets: the prefill must not then report ok, and
    # decode must fail until the next prefill. Each script calls the sprite
    # as a project does, with a broadcast and wait.
    from cattorch.projects.project import _Builder
    from cattorch.scratch.dsl import (
        add, append, broadcast_and_wait, change_var, clear, eq, for_each, gt, item, length,
        repeat_until, set_var, var,
    )
    from shared_models import NanoGPT
    from scratch_status import INTERRUPTED, OVERTAKEN
    from sprite_helpers import logits_of

    torch.manual_seed(4)
    model = NanoGPT(layers=4, width=96, heads=4, context=32).eval()
    result = transpile(model, GenerationProgram(max_context=32), tmp_path / "lm")
    builder = _Builder()
    sprite = builder.add_sprite(result.path, visible=False)
    first, second, logits = (
        builder.global_list(name) for name in ("first results", "second results", "logits")
    )
    done = builder.global_variable("first done", 0)
    flag = {"opcode": "event_whenflagclicked", "fields": {}}
    # The scripts are in the sprite, to read whether it is busy; the calls
    # are broadcasts, as anywhere.
    status, busy = "lm status", "_cattorch busy"
    tokens = "lm token ids"

    def run(block, values, results):
        return (
            clear(tokens), *(append(tokens, value) for value in values),
            broadcast_and_wait(f"lm {block}"), append(results, var(status)),
        )

    builder.script(sprite, flag, (
        broadcast_and_wait("lm init"),
        *run("prefill", list(range(1, 25)), first),
        set_var(done, 1),
    ), lists=(tokens, first), variables=(status, done))
    builder.script(sprite, flag, (
        repeat_until(gt(add(var(busy), var(done)), 0), (change_var("waits", 1),)),
        # 0 if the prefill was still running.
        append(second, var(done)),
        broadcast_and_wait("lm reset"), append(second, var(status)),
        repeat_until(eq(var(done), 1), (change_var("waits", 1),)),
        *run("decode", [6], second),
        *run("prefill", [5, 3], second),
        *run("decode", [7], second),
        for_each("index", length("lm logits"), (
            append(logits, item("lm logits", var("index"))),
        )),
    ), lists=(tokens, second, logits, "lm logits"),
        variables=(status, busy, done, "waits", "index"), y=400)
    path = tmp_path / "overlap.sb3"
    builder.write(path)
    stage = run_vm(SimpleNamespace(path=path), tmp_path)["stage"]
    assert stage["first results"] == [OVERTAKEN]
    assert stage["second results"] == [0, "ok", INTERRUPTED, "ok", "ok"]
    torch.testing.assert_close(
        values(stage, "logits"), logits_of(model, [5, 3, 7]), atol=1e-4, rtol=0,
    )


def test_a_reset_while_a_program_call_is_paused_stops_the_call(tmp_path):
    # Scratch pauses the step once it has run for 500 ms, and runs the second
    # script, which resets: the step must then neither commit nor report ok.
    from cattorch import (
        EntryPoint, ExportProgram, Input, Output, ProgramCall, State, StateInput, StateUpdate,
    )
    from cattorch.programs.runtime import ProgramReplay
    from cattorch.projects.project import _Builder
    from cattorch.scratch.dsl import (
        append, broadcast_and_wait, change_var, div, eq, for_each, item, length, mod, mul,
        repeat_until, set_var, sub, var,
    )
    from scratch_status import OVERTAKEN

    class Slow(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(5)
            self.weight = nn.Parameter(torch.randn(64, 64) / 8)

        def step(self, x, counter):
            for _ in range(24):
                x = torch.tanh(x @ self.weight)
            counter = counter + x.mean(0)[:4]
            return counter, counter

    program = ExportProgram(
        states=(State("counter", torch.zeros(4)),),
        entrypoints=(EntryPoint(
            "step", method="step",
            arguments=(Input("x", torch.zeros(64, 64)), StateInput("counter")),
            returns=(Output("value"), StateUpdate("counter")),
        ),),
    )
    model = Slow().eval()
    result = transpile(model, program, tmp_path / "slow")
    builder = _Builder()
    sprite = builder.add_sprite(result.path, visible=False)
    first, second, counter = (
        builder.global_list(name) for name in ("first results", "second results", "counter")
    )
    stepping, done = (builder.global_variable(name, 0) for name in ("stepping", "first done"))
    flag = {"opcode": "event_whenflagclicked", "fields": {}}
    status, x, state = "slow status", "slow step x", "slow state counter"

    builder.script(sprite, flag, (
        broadcast_and_wait("slow init"),
        for_each("index", 4096, (
            append(x, sub(div(mod(mul(var("index"), 37), 101), 101), 0.5)),
        )),
        set_var(stepping, 1),
        broadcast_and_wait("slow step"), append(first, var(status)),
        set_var(done, 1),
    ), lists=(x, first), variables=(status, stepping, done, "index"))
    builder.script(sprite, flag, (
        repeat_until(eq(var(stepping), 1), (change_var("waits", 1),)),
        # Once the step has started.
        repeat_until(eq(var(status), interface.NOT_FINISHED), (change_var("waits", 1),)),
        # 0 if the step was still running.
        append(second, var(done)),
        broadcast_and_wait("slow reset"), append(second, var(status)),
        repeat_until(eq(var(done), 1), (change_var("waits", 1),)),
        # The states as the first step left them.
        for_each("position", length(state), (append(second, item(state, var("position"))),)),
        broadcast_and_wait("slow step"), append(second, var(status)),
        for_each("position", length(state), (append(counter, item(state, var("position"))),)),
    ), lists=(second, counter, state), variables=(status, stepping, done, "waits", "position"),
        y=400)
    path = tmp_path / "overlap.sb3"
    builder.write(path)
    stage = run_vm(SimpleNamespace(path=path), tmp_path)["stage"]
    assert stage["first results"] == [OVERTAKEN]
    assert stage["second results"] == [0, "ok", 0, 0, 0, 0, "ok"]
    replay = ProgramReplay(model, program)
    inputs = torch.tensor([((index * 37) % 101) / 101 - 0.5 for index in range(1, 4097)])
    (expected, _) = replay.run(ProgramCall("step", (inputs.reshape(64, 64),)))
    torch.testing.assert_close(values(stage, "counter"), expected, atol=1e-4, rtol=0)


def test_init_while_a_decode_is_decoding_the_weights_fails_the_decode(tmp_path):
    # In a freshly loaded project the first decode decodes the weights, and
    # Scratch pauses it once it has run for 500 ms. An init run by another
    # script meanwhile shares the decoder's variables: the decode must then
    # not report ok, and the weights must be right for the next blocks.
    from cattorch.projects.project import _Builder
    from cattorch.scratch.dsl import (
        add, append, broadcast_and_wait, change_var, clear, eq, for_each, gt, item, length,
        repeat_until, set_var, var,
    )
    from shared_models import NanoGPT
    from scratch_status import OVERTAKEN
    from sprite_helpers import logits_of

    torch.manual_seed(4)
    model = NanoGPT(layers=4, width=96, heads=4, context=32).eval()
    result = transpile(model, GenerationProgram(max_context=32), tmp_path / "lm")
    builder = _Builder()
    sprite = builder.add_sprite(result.path, visible=False)
    first, second, logits = (
        builder.global_list(name) for name in ("first results", "second results", "logits")
    )
    done = builder.global_variable("first done", 0)
    flag = {"opcode": "event_whenflagclicked", "fields": {}}
    status, busy, initialized = "lm status", "_cattorch busy", "cattorch initialized"
    tokens = "lm token ids"

    def run(block, values, results):
        return (
            clear(tokens), *(append(tokens, value) for value in values),
            broadcast_and_wait(f"lm {block}"), append(results, var(status)),
        )

    builder.script(sprite, flag, (
        *run("decode", [4], first),
        set_var(done, 1),
    ), lists=(tokens, first), variables=(status, done))
    builder.script(sprite, flag, (
        repeat_until(gt(add(var(busy), var(done)), 0), (change_var("waits", 1),)),
        # 0 and 0 if the decode was still running, decoding the weights.
        append(second, var(done)), append(second, var(initialized)),
        broadcast_and_wait("lm init"),
        repeat_until(eq(var(done), 1), (change_var("waits", 1),)),
        *run("prefill", [5, 3], second),
        *run("decode", [7], second),
        for_each("index", length("lm logits"), (
            append(logits, item("lm logits", var("index"))),
        )),
    ), lists=(tokens, second, logits, "lm logits"),
        variables=(status, busy, done, initialized, "waits", "index"), y=400)
    path = tmp_path / "overlap.sb3"
    builder.write(path)
    stage = run_vm(SimpleNamespace(path=path), tmp_path)["stage"]
    assert stage["first results"] == [OVERTAKEN]
    assert stage["second results"] == [0, 0, "ok", "ok"]
    torch.testing.assert_close(
        values(stage, "logits"), logits_of(model, [5, 3, 7]), atol=1e-4, rtol=0,
    )


def test_an_init_taken_over_while_decoding_stops_writing_the_weights(tmp_path, monkeypatch):
    # Scratch pauses init once it has run for 500 ms, and runs the second
    # script, whose reset takes over. Resumed, the init must stop decoding
    # rather than write the weights again, where a block running meanwhile
    # could read them, and leave them for the next block to decode. The
    # guard is off by default, for its cost.
    monkeypatch.setattr("cattorch.sprite.guards._GUARD_DECODERS", True)
    from cattorch.projects.project import _Builder
    from cattorch.scratch.dsl import (
        append, broadcast_and_wait, change_var, clear, eq, for_each, item, length, repeat_until,
        set_var, var,
    )
    from shared_models import NanoGPT
    from sprite_helpers import load_sprite, logits_of

    torch.manual_seed(4)
    model = NanoGPT(layers=4, width=96, heads=4, context=32).eval()
    result = transpile(model, GenerationProgram(max_context=32), tmp_path / "lm")
    # The weight lists: empty as stored, filled by init.
    sprite_json = load_sprite(result.path)
    emulator = SpriteEmulator(sprite_json)
    emulator.run_procedure("cattorch init")
    weights = {
        entry[0]: len(emulator.lists[entry[0]]) for entry in sprite_json["lists"].values()
        if not entry[1] and emulator.lists[entry[0]]
    }
    assert weights
    builder = _Builder()
    sprite = builder.add_sprite(result.path, visible=False)
    results, lengths, logits = (
        builder.global_list(name) for name in ("results", "lengths", "logits")
    )
    started, done = builder.global_variable("started", 0), builder.global_variable("done", 0)
    flag = {"opcode": "event_whenflagclicked", "fields": {}}
    status, initialized, tokens = "lm status", "cattorch initialized", "lm token ids"

    def run(block, values):
        return (
            clear(tokens), *(append(tokens, value) for value in values),
            broadcast_and_wait(f"lm {block}"), append(results, var(status)),
        )

    builder.script(sprite, flag, (
        set_var(started, 1), broadcast_and_wait("lm init"), set_var(done, 1),
    ), variables=(started, done))
    builder.script(sprite, flag, (
        repeat_until(eq(var(started), 1), (change_var("waits", 1),)),
        # Once the init has started.
        repeat_until(eq(var(status), interface.NOT_FINISHED), (change_var("waits", 1),)),
        # 0 if the init was still running.
        append(results, var(done)),
        broadcast_and_wait("lm reset"), append(results, var(status)),
        repeat_until(eq(var(done), 1), (change_var("waits", 1),)),
        append(results, var(initialized)),
        *(append(lengths, length(name)) for name in weights),
        *run("prefill", [5, 3]),
        *run("decode", [7]),
        for_each("index", length("lm logits"), (
            append(logits, item("lm logits", var("index"))),
        )),
    ), lists=(tokens, results, lengths, logits, "lm logits", *weights),
        variables=(status, started, done, initialized, "waits", "index"), y=400)
    path = tmp_path / "overlap.sb3"
    builder.write(path)
    stage = run_vm(SimpleNamespace(path=path), tmp_path)["stage"]
    assert stage["results"] == [0, "ok", 0, "ok", "ok"]
    # It stopped part way, rather than decode them all again.
    assert [int(value) for value in stage["lengths"]] != list(weights.values())
    torch.testing.assert_close(
        values(stage, "logits"), logits_of(model, [5, 3, 7]), atol=1e-4, rtol=0,
    )


def test_inputs_are_checked_and_every_block_ends_with_its_broadcast(tmp_path):
    # A forward given the wrong number of items, or an index outside its
    # table, reports why, writes no output, and still sends its completion
    # broadcast; so does prepare for save.
    from cattorch.projects.project import _Builder
    from cattorch.scratch.dsl import append, broadcast_and_wait, clear, length, var

    class Lookup(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(7)
            self.table = nn.Embedding(5, 2)

        def forward(self, index):
            return self.table(index)

    model = Lookup().eval()
    result = transpile(model, torch.tensor([[1, 3]]), tmp_path / "lookup")
    project = build_project(result, tmp_path / "lookup")
    calls = [
        ("lookup forward", {"lookup input": [1, 3]}),
        ("lookup forward", {"lookup input": [1]}),
        ("lookup forward", {"lookup input": [1, 5]}),
        ("lookup forward", {"lookup input": [1, "a"]}),
    ]
    stage = run_vm(project, tmp_path, flag=False, calls=calls[:1])["stage"]
    expected = model(torch.tensor([[1, 3]])).detach().flatten()
    torch.testing.assert_close(values(stage, "lookup output"), expected, atol=1e-6, rtol=0)
    assert stage["lookup status"] == interface.OK
    for call_, status in zip(calls[1:], (
        interface.wrong_number_of_items("lookup input"), interface.invalid_item("lookup input"),
        interface.invalid_item("lookup input"),
    )):
        stage = run_vm(project, tmp_path, flag=False, calls=[calls[0], call_])["stage"]
        assert stage["lookup status"] == status
        # A call that fails writes no output: the first call's stay.
        torch.testing.assert_close(values(stage, "lookup output"), expected, atol=1e-6, rtol=0)

    # Listeners: each call's completion broadcast, and the status then.
    builder = _Builder()
    builder.add_sprite(result.path, visible=False)
    sprite = builder.add_demo_sprite()
    heard = builder.global_list("heard")
    status = "lookup status"
    for position, message in enumerate((
        "lookup forward complete", "lookup init complete", "lookup prepare for save complete",
    )):
        builder.script(sprite, {
            "opcode": "event_whenbroadcastreceived",
            "fields": {"BROADCAST_OPTION": [message, message.replace(" ", "_")]},
        }, (append(heard, message), append(heard, var(status))),
            lists=(heard,), variables=(status,), y=200 * (position + 1))
    builder.script(sprite, {"opcode": "event_whenflagclicked", "fields": {}}, (
        clear("lookup input"), append("lookup input", 9), broadcast_and_wait("lookup forward"),
        append(heard, length("lookup output")), broadcast_and_wait("lookup prepare for save"),
    ), lists=("lookup input", "lookup output", heard))
    path = tmp_path / "heard.sb3"
    builder.write(path)
    stage = run_vm(SimpleNamespace(path=path), tmp_path)["stage"]
    # The forward decoded the weights itself, which sends no init broadcast.
    assert stage["heard"][:3] == [
        "lookup forward complete", interface.wrong_number_of_items("lookup input"), 0,
    ]
    assert stage["heard"][3:] == ["lookup prepare for save complete", interface.OK]


def test_a_project_holds_every_shard_of_a_long_input_and_output(tmp_path):
    from cattorch.scratch.sharding import SCRATCH_LIST_LIMIT

    torch.manual_seed(0)
    size = SCRATCH_LIST_LIMIT + 5
    model = nn.Linear(size, 1, bias=False).eval()
    wide = nn.Sequential(model, nn.Linear(1, size)).eval()
    example = torch.randn(1, size)
    result = transpile(wide, example, tmp_path / "wide")
    assert set(result.sharded_lists) == {"wide input", "wide output"}
    project = build_project(result, tmp_path / "wide", example_inputs=example)
    assert {"wide input shard 2", "wide output shard 2"} <= set(project.lists)
    stage = run_vm(project, tmp_path)["stage"]
    assert stage["wide status"] == interface.OK
    assert len(stage["wide input"]) == SCRATCH_LIST_LIMIT
    assert len(stage["wide input shard 2"]) == 5
    actual = torch.cat([values(stage, "wide output"), values(stage, "wide output shard 2")])
    with torch.no_grad():
        expected = wide(example).flatten()
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-4)


def demo_said(run) -> list[str]:
    """What the Demo said, without its questions, which a sprite says too."""
    return [
        entry["text"] for entry in run["said"]
        if entry["text"] and "Type the start of some text" not in entry["text"]
    ]


def test_the_demo_stops_and_says_a_tokenizer_failure(tmp_path):
    import warnings

    from shared_models import CHARACTERS, Language, char_tokenizer

    class Padded(Language):
        """A vocabulary padded past the tokenizer's, preferring a padding ID."""

        def __init__(self, size):
            super().__init__()
            self.tokens = nn.Embedding(size, 8)
            self.head = nn.Linear(8, size)
            with torch.no_grad():
                self.head.bias[size - 2] = 50.0

    torch.manual_seed(1)
    tokenizer = CharTokenizer(char_tokenizer()).save(tmp_path / "chars", name="chars")
    result = transpile(Padded(32).eval(), GenerationProgram(max_context=16), tmp_path / "lm")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        project = build_project(
            result, tmp_path / "padded", tokenizer=tokenizer, temperature=0, max_new_tokens=4,
        )
    message = f"the model has 32 token IDs and the tokenizer {len(CHARACTERS)}"
    assert any(message in str(item.message) for item in caught)
    assert any(message in text for text in project.warnings)
    run = run_vm(project, tmp_path, answers=["hi", ""])
    said = demo_said(run)
    failure = f"chars detokenize: {interface.invalid_item('chars token ids')}"
    # The prompt, then the failure, instead of the prompt again and again.
    assert said == ["hi...", failure], said
    asked = [entry["text"] for entry in run["said"] if "Type the start" in entry["text"]]
    assert asked[-1].startswith(failure)
    assert run["stage"]["lm status"] == interface.OK

    # A tokenizer with IDs past the model's: the prefill refuses them.
    small = transpile(Padded(16).eval(), GenerationProgram(max_context=16), tmp_path / "small")
    with pytest.warns(UserWarning, match=f"the tokenizer has {len(CHARACTERS)} token IDs"):
        project = build_project(small, tmp_path / "small", tokenizer=tokenizer, temperature=0)
    run = run_vm(project, tmp_path, answers=["zz", ""])
    said = demo_said(run)
    assert said == ["zz...", f"small prefill: {interface.invalid_item('small token ids')}"]


# Values whose casts, comparisons and string forms differ between JavaScript
# and Python: whitespace JavaScript's trim keeps or removes, number forms
# JavaScript's Number reads or refuses (non-ASCII digits, radix prefixes,
# Infinity), case-insensitive text (dotted I, sharp s, final sigma, the
# Kelvin sign), characters outside the BMP, and numbers whose JavaScript
# string form differs from Python's.
SEMANTICS_VALUES = [
    "0x" + "f" * 256, "0b" + "1" * 1024, "1e+21", "last",
    "", " ", "0", "1", "-0", "+5", ".5", "5.", "1e3", "1E3", "1e+3", "1e-3", "1e", "e3",
    "0x10", "0X1f", "-0x10", "0o17", "0b101", "0b2", "0x", "Infinity", "-Infinity",
    "+Infinity", "infinity", "inf", "NaN", "nan", "true", "false", "TRUE", "False",
    " 12 ", "\t7\n", " 5 ", "﻿3", " 3", "　4", "\x1c5", "\x855",
    "᠎5", "​5", "１", "٣", "1_000", "1,5", "12abc", "abc", "ABC", "İ", "i̇", "ß", "SS",
    "ẞ", "Σ", "σ", "ς", "ΑΣ", "ας", "ασ", "K", "k", "K", "ı", "I", "i", "ǅ", "ǆ", "Ǆ",
    "😀", "�", "a😀b", "1.0", "01", "00", "1.50", "9007199254740993", "1e400",
    "-1e400", "2.5", "-2.5", "0.1", "0x1fffffffffffff1", "0x" + "f" * 300,
    0, 1, -1, 2.5, -2.5, 0.5, 1.5, 1e21, 1e-7, 1.5e-7, 123456789012, 0.1, 3, 1e300, 1e16,
    1e-5, 0.000001, 100, 12345678901234567890, True, False,
]
# Costume requests and loop counts (finite ones: a for each of Infinity never ends).
SEMANTICS_SMALL = [
    "", " ", "0", "1", "2", "3", "4", "5", "-1", "1.5", "2.5", "0.5", "-0.5", "a", "3 ",
    " 2", "0x2", "Five", "five", "x y", "1e0", "NaN", "true", "next costume",
    "previous costume", "１", 2, 3.0, 2.5, -1, 0, 7, True, False,
]


def _same_value(vm_value, emulated) -> bool:
    """Equal as the VM's JSON output can show: strings and booleans exactly,
    numbers as doubles (JSON writes -0 as 0 and rounds integers past 2**53)."""
    def normal(value):
        if isinstance(value, float) and not math.isfinite(value):
            return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
        return value

    vm_value, emulated = normal(vm_value), normal(emulated)
    if type(vm_value) is bool or type(emulated) is bool:
        return vm_value is emulated
    if isinstance(vm_value, str) or isinstance(emulated, str):
        return vm_value == emulated and type(vm_value) is type(emulated)
    return float(vm_value) == float(emulated)


def test_the_emulator_casts_compares_and_formats_values_as_scratch_vm_does(tmp_path):
    import copy

    from cattorch.projects.project import _Builder
    from cattorch.scratch.dsl import (
        add, append, change_var, clear, costume_number, delete, eq, for_each, gt, if_else,
        index_of, item, join, length, letter, lt, mod, not_, round_, set_var, string_length,
        switch_costume, var,
    )

    builder = _Builder()
    sprite = builder.add_demo_sprite()
    sprite["name"] = "Probe"
    costume = sprite["costumes"][0]
    sprite["costumes"] = [
        dict(copy.deepcopy(costume), name=name) for name in ("a", "3", "Five", "x y", "b")
    ]
    values = builder.global_list("values", SEMANTICS_VALUES)
    small = builder.global_list("small", SEMANTICS_SMALL)
    letters = builder.global_list("letters", ["a", "b", "c", "d", "e"])
    grow = builder.global_list("grow", ["x", "y", "z"])
    names = [
        "number", "join", "length", "letter 1", "letter 2", "letter of", "item", "item num",
        "bool", "not", "mod 3", "mod neg", "round", "eq", "lt", "gt", "costume", "for each",
        "misc",
    ]
    out = {name: builder.global_list(f"out {name}") for name in names}
    v, w, s = item(values, var("i")), item(values, var("j")), item(small, var("i"))
    pair = join(letter("a😀", 2), letter("a😀", 3))
    body = [clear(target) for target in out.values()]
    body += [
        for_each("i", length(values), (
            append(out["number"], add(v, 0)),
            append(out["join"], join("", v)),
            append(out["length"], string_length(v)),
            append(out["letter 1"], letter(v, 1)),
            append(out["letter 2"], letter(v, 2)),
            append(out["letter of"], letter("abcdef", v)),
            append(out["item"], item(letters, v)),
            append(out["item num"], index_of(values, v)),
            if_else(v, (append(out["bool"], "T"),), (append(out["bool"], "F"),)),
            append(out["not"], not_(v)),
            append(out["mod 3"], mod(v, 3)),
            append(out["mod neg"], mod(-5, v)),
            append(out["round"], round_(v)),
        )),
        for_each("i", length(values), (
            for_each("j", length(values), (
                append(out["eq"], eq(v, w)),
                append(out["lt"], lt(v, w)),
                append(out["gt"], gt(v, w)),
            )),
        )),
        for_each("i", length(small), (
            switch_costume("b"),
            switch_costume(s),
            append(out["costume"], costume_number()),
            set_var("count", 0),
            for_each("k", s, (change_var("count", 1),)),
            append(out["for each"], var("count")),
        )),
        # for each reads its count again before every iteration.
        for_each("k", length(grow), (if_else(lt(length(grow), 10), (append(grow, "w"),), ()),)),
        append(out["misc"], length(grow)),
        append(out["misc"], var("k")),
        # Two halves of a surrogate pair join into one character.
        append(out["misc"], pair),
        append(out["misc"], string_length(pair)),
        append(out["misc"], eq(pair, "😀")),
        *(append(out["misc"], item(letters, index))
          for index in ("last", "all", " 2 ", "0x2", "Infinity", 2.9)),
        delete(grow, "all"),
        append(out["misc"], length(grow)),
        append(out["misc"], add("1", "2")),
        append(out["misc"], join(0.1 + 0.2, "")),
        append(out["misc"], join(1e21, "")),
        append(out["misc"], join(-1e-7, "")),
    ]
    builder.script(
        sprite, {"opcode": "event_whenflagclicked", "fields": {}}, tuple(body),
        lists=(values, small, letters, grow, *out.values()),
        variables=("i", "j", "k", "count"),
    )
    path = tmp_path / "semantics.sb3"
    builder.write(path)
    stage = run_vm(SimpleNamespace(path=path), tmp_path)["stage"]
    emulator = ProjectEmulator(path)
    emulator.green_flag()
    differences = []
    for name, list_name in out.items():
        expected, actual = stage[list_name], emulator.stage.lists[list_name]
        assert len(expected) == len(actual), name
        differences += [
            (name, index, wanted, got)
            for index, (wanted, got) in enumerate(zip(expected, actual))
            if not _same_value(wanted, got)
        ]
    assert not differences, differences[:20]
    assert len(stage["out eq"]) == len(SEMANTICS_VALUES) ** 2


def test_tokenizers_match_added_tokens_as_hugging_face_does(tmp_path):
    from cattorch.projects.project import _Builder
    from cattorch.scratch.dsl import (
        append, broadcast_and_wait, clear, for_each, item, join, length, set_var, var,
    )
    from test_tokenizer import (
        added_token_texts, bpe_tokenizer_with_added_tokens, char_tokenizer_with_added_tokens,
    )
    from cattorch import BPETokenizer

    texts = added_token_texts(200, seed=1) + ["dog cat", "the cat<eos>", "x [M]", "<s>  a"]
    builder = _Builder()
    expected = {}
    for name, tokenizer, exporter in (
        ("char", char_tokenizer_with_added_tokens(), CharTokenizer),
        ("bpe", bpe_tokenizer_with_added_tokens(), BPETokenizer),
    ):
        sprite = builder.add_sprite(exporter(tokenizer).save(tmp_path / name).path, visible=False)
        inputs = builder.global_list(f"{name} texts", texts)
        outputs = builder.global_list(f"{name} ids")
        decoded = builder.global_list(f"{name} decoded")
        builder.script(sprite, {"opcode": "event_whenflagclicked", "fields": {}}, (
            clear(outputs),
            clear(decoded),
            for_each("text index", length(inputs), (
                set_var(f"{name} text", item(inputs, var("text index"))),
                broadcast_and_wait(f"{name} tokenize"),
                set_var("joined", ""),
                for_each("id index", length(f"{name} token ids"), (
                    set_var("joined", join(var("joined"), join(
                        item(f"{name} token ids", var("id index")), " ",
                    ))),
                )),
                append(outputs, var("joined")),
                broadcast_and_wait(f"{name} detokenize"),
                append(decoded, var(f"{name} text")),
            )),
        ), lists=(inputs, outputs, decoded, f"{name} token ids"),
            variables=(f"{name} text", "text index", "id index", "joined"))
        ids = [tokenizer.encode(text, add_special_tokens=False) for text in texts]
        expected[outputs] = ["".join(f"{token} " for token in row) for row in ids]
        expected[decoded] = ["".join(tokenizer.convert_ids_to_tokens(row)) for row in ids]
    path = tmp_path / "added.sb3"
    builder.write(path)
    stage = run_vm(SimpleNamespace(path=path), tmp_path)["stage"]
    for name, want in expected.items():
        assert stage[name] == want, name


def test_index_inputs_are_checked_before_and_while_the_block_runs(tmp_path):
    # ``table[ids]`` takes -5 to 4, checked before the block runs;
    # ``table[ids + 1]`` needs ids + 1 in that range, checked as it runs.
    class Rows(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = nn.Parameter(torch.arange(10.0).reshape(5, 2))

        def forward(self, ids):
            return self.table[ids] - self.table[ids + 1]

    model = Rows().eval()
    result = transpile(model, torch.tensor([1, 2]), tmp_path / "rows")
    project = build_project(result, tmp_path / "rows")
    first = [-5, 1]
    expected = model(torch.tensor(first)).detach().flatten()
    for ids, status in (
        ([3, 1], interface.OK), ([4, 1], interface.invalid_item("rows input")),
        ([-6, 1], interface.invalid_item("rows input")),
        ([5, 1], interface.invalid_item("rows input")),
        ([-1, 1], interface.OK),
    ):
        stage = run_vm(project, tmp_path, flag=False, calls=[
            ("rows forward", {"rows input": first}), ("rows forward", {"rows input": ids}),
        ])["stage"]
        assert stage["rows status"] == status, ids
        if status == interface.OK:
            expected_now = model(torch.tensor(ids)).detach().flatten()
            torch.testing.assert_close(values(stage, "rows output"), expected_now)
        else:
            torch.testing.assert_close(values(stage, "rows output"), expected)


class BoolReader(nn.Module):
    """A bool list read as a number, by a condition and by a logical not."""

    def forward(self, flags, value):
        return torch.cat([flags.float(), torch.where(flags, value, -value), (~flags).float()])


def test_bool_items_mean_the_same_to_every_operation(tmp_path):
    from cattorch.projects.project import _Builder
    from cattorch.scratch.dsl import append, broadcast_and_wait, clear, eq, item, var

    model = BoolReader().eval()
    example = (torch.tensor([True, False]), torch.tensor([2.0, 3.0]))
    expected = model(*example).tolist()
    result = transpile(model, example, tmp_path / "flags")
    project = build_project(result, tmp_path / "flags")
    # Scratch's own true and false (as a boolean block leaves them), and the
    # numbers 1 and 0, also as text.
    for flags in ([True, False], [1, 0], ["1", "0"], [True, "0"], ["1.0", 0.0]):
        stage = run_vm(project, tmp_path, flag=False, calls=[
            ("flags forward", {"flags input": flags, "flags input_1": [2, 3]}),
        ])["stage"]
        assert stage["flags status"] == interface.OK, flags
        assert values(stage, "flags output").tolist() == expected, flags
    # Text such as "true" is 0 in arithmetic, but isn't equal to 0.
    for flags in (["true", 0], [1, "false"], ["TRUE", 0], ["yes", 0], [2, 0], ["", 1], [0.5, 1]):
        stage = run_vm(project, tmp_path, flag=False, calls=[
            ("flags forward", {"flags input": flags, "flags input_1": [2, 3]}),
        ])["stage"]
        assert stage["flags status"] == interface.invalid_item("flags input"), flags

    # Items added by boolean blocks, in a script of another sprite.
    builder = _Builder()
    builder.add_sprite(result.path, visible=False)
    sprite = builder.add_demo_sprite()
    heard = builder.global_list("heard")
    builder.script(sprite, {"opcode": "event_whenflagclicked", "fields": {}}, (
        clear("flags input"), append("flags input", eq(1, 1)), append("flags input", eq(1, 0)),
        clear("flags input_1"), append("flags input_1", 2), append("flags input_1", 3),
        broadcast_and_wait("flags forward"),
        append(heard, var("flags status")),
        *(append(heard, item("flags output", position)) for position in range(1, 7)),
    ), lists=("flags input", "flags input_1", "flags output", heard), variables=("flags status",))
    path = tmp_path / "blocks.sb3"
    builder.write(path)
    stage = run_vm(SimpleNamespace(path=path), tmp_path)["stage"]
    assert stage["heard"][0] == interface.OK
    assert [float(value) for value in stage["heard"][1:]] == expected


def test_domain_and_row_guards_in_vm(tmp_path):
    class Guards(nn.Module):
        def forward(self, x):
            y = x.sqrt()
            return (x.rsqrt(), x.log2(), x.asin(), x ** 1.5, y.softmax(-1), y.log_softmax(-1),
                    y.min(), y.argmin(), torch.nn.functional.layer_norm(y, (3,)))

    model = Guards().eval()
    x = torch.tensor([[1., -2., 2.], [1., 2., 3.]])
    result = transpile(model, x, tmp_path / "guards")
    project = build_project(result, tmp_path / "guards", example_inputs=x)
    stage = run_vm(project, tmp_path)["stage"]
    for spec, expected in zip(result.outputs, model(x), strict=True):
        torch.testing.assert_close(values(stage, spec.list_name), expected.float().flatten(), equal_nan=True)


def test_zero_argument_callee_and_signed_zero(tmp_path):
    from cattorch.scratch.dsl import Program, append, argument, call, div, mod, mul
    from cattorch.sprite.procedures import add_warp_procedure

    def build(builder):
        sprite = builder.add_demo_sprite()
        seen = builder.global_list("seen", [])
        builder.procedure(sprite, "inner", (
            append(seen, argument("n")),
            append(seen, div(1, mul(0, -1))),
            append(seen, div(1, mod(-5, 5))),
        ), lists=(seen,))
        add_warp_procedure(sprite, "outer %s", Program("outer", body=(
            call("inner"),
        )), x=0, y=0, arguments=("n",))
        builder.script(sprite, FLAG, (call("outer %s", n="LEAKED"),))

    project = project_file(tmp_path, build=build)
    actual = run_vm(project, tmp_path)["stage"]["seen"]
    emulator = ProjectEmulator(project.path)
    emulator.green_flag()
    assert [float(v) for v in actual] == emulator.stage.lists["seen"] == [0, -math.inf, -math.inf]


def test_project_creates_missing_globals(tmp_path):
    from cattorch.scratch.dsl import append

    def build(builder):
        for i in range(2):
            sprite = builder.add_demo_sprite()
            sprite["name"] = f"probe{i}"
            builder.script(sprite, FLAG, (append("missing", 1),), lists=("missing",))
            sprite["lists"].clear()

    project = project_file(tmp_path, build=build)
    stage = run_vm(project, tmp_path)["stage"]
    emulator = ProjectEmulator(project.path)
    emulator.green_flag()
    assert stage["missing"] == emulator.stage.lists["missing"] == [1, 1]
