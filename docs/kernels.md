# Kernel development

[Documentation home](index.md)

This guide is for contributors adding or optimizing Scratch kernels. For
export options, see [optimization modes](optimization.md).

Scratch runs one block at a time, so kernel speedups come from doing fewer list
operations, less loop bookkeeping, fewer temporary lists, and fewer repeated
calculations. Techniques that rely on threads, SIMD, memory bandwidth, or fast
integer arithmetic don't carry over.

## Production path

Both `exact` and `fast` kernels are written in Python with the
`cattorch.scratch.dsl` module. The DSL describes Scratch expressions,
statements, loops, conditions, variables, and lists, and compiles them to
Scratch JSON. `Program.pseudocode()` prints a readable version for review.

Don't write Scratch JSON by hand. Write new operations in the DSL or with the
small block builders, check them in the Python emulator, and benchmark them in
Scratch.

Where things live:

| Module | Responsibility |
|---|---|
| `cattorch.capture.frontend` | Traces the model with FX and normalizes the graph. |
| `cattorch.capture.decompositions` | Rewrites operations without a kernel into ones that have one. |
| `cattorch.capture.graph` | `_prepare_graph`: constant folding, aliases and validation, around the passes below. |
| `cattorch.capture.normalize` | The rewrites that give later analysis and the kernels one form of each pattern. |
| `cattorch.capture.runtime_axes` | Follows a variable-length input's axis through the graph. |
| `cattorch.capture.fusions` | Recognizes the patterns a fused kernel computes, and checks the fusion plan. |
| `cattorch.kernels.registry` | Operation validation, exact/fast kernel selection, quantization hooks, and internal module adapters. |
| `cattorch.transpiler` | `transpile` itself, and the dispatch to each kind of export. |
| `cattorch.compiler.pipeline` | The two stages of one graph's export: `_compile_sprite` turns graph nodes into instruction programs (`_Compiler`), stores the weights and shards the lists; `_finalize_sprite` adds a standalone sprite's input checks and guards, marks internal names, gives the sprite its global interface and writes the file. |
| `cattorch.compiler.compiler` | `_Compiler`: walks the prepared graph, picks each node's lowering, names the lists it reads and writes, and chains the emitted blocks into the sprite. |
| `cattorch.compiler.lowering` | `_Lowering`: what a lowering uses of the compiler. The lowerings are functions, by kind: `lower_fused` (several nodes run by one kernel), `lower_tensor` (`cat`, slices, split pieces, static index maps) and `lower_general` (an operation's registered kernel, and the static matmul and fast-mode cases around it). |
| `cattorch.compiler.weight_layout` | `_StaticStore`, the lists of stored values a compilation makes, and `_WeightLayout`, which cuts the Linear, paired SwiGLU and static matmul weights into row shards and finds tied tables. |
| `cattorch.compiler.input_checks` | What `cattorch forward` checks in its input lists, and the index inputs a sprite checks as it runs. |
| `cattorch.programs.export` | Exports an `ExportProgram`: one compiled graph per entry point, joined into one sprite with its state lists. |
| `cattorch.capture.autoregressive` | Derives a `GenerationProgram`'s one-token step and caches from the model, and checks it against the model. |
| `cattorch.programs.recurrent_generation` | Exports a `RecurrentGenerationProgram` around the model's step. |
| `cattorch.sprite.assemble` | Wraps a plain export's compiled program in its init and forward procedures, adds input checks and prepare for save, and sizes the lists for sharding. |
| `cattorch.sprite.procedures` | Adds DSL programs to a sprite as custom blocks, and finds and edits them. |
| `cattorch.sprite.guards` | Keeps stopped and overlapping calls of a sprite's blocks from reporting ok wrongly; its docstring compares what each kind of export does. |
| `cattorch.storage.static` | Chooses each static tensor's storage precision, shares identical tensors, and installs the compressed payloads and their decoder. |
| `cattorch.storage.quantization` | Quantizes a model's weights before export (`quantize_model`): observation, the symmetric and GPTQ grids, and the regions overrides select. `computed_weights` handles weights a model computes from its parameters, and `provenance` reports what storage did with each quantized weight. |
| `cattorch.storage.codecs` | The numpy side of storage: quantization grids, Base92 and Huffman coding. `decoders` builds the Scratch programs that decode them when a sprite initializes. |
| `cattorch.config` | The option dataclasses (`codegen`, `fast`, `quantization`, `storage`) and their validation (`export_options`); they import no implementation. |
| `cattorch.sprite.generation_blocks` | Adds the reset, prefill and decode blocks, top-k selection and cache bookkeeping around a generation sprite's one-token step. |
| `cattorch.sprite.layer_sharing` | Replaces a transformer's identical repeated layers with one custom block called once per layer. |
| `cattorch.sprite.hidden_prefill` | Skips, for a prefill token whose output is hidden, the operations only that output needs. |
| `cattorch.tokenizer` | Tokenizer exports: `base` (the interface and base class), `added` (added-token matching), `char_bpe`, `sentencepiece_bpe`, and `transpile` (`transpile_tokenizer`). |
| `cattorch.kernels` | The library's kernels, one module per domain: `linear`, `elementwise`, `normalization`, `tensor`, `convolution`, and `moe` (with `expert_program`, which compiles an expert template for the routed kernels). `generic` holds kernels for operations without a specialized one, and `row_loop` runs a one-row kernel once per row of a variable-length input. |
| `cattorch.scratch` | The DSL (`dsl`), the Python emulator (`emulator`), list sharding (`sharding`), the global interface every finished sprite gets (`globals`: broadcasts that run its blocks, and global lists and variables named after the export), and writing the `.sprite3` archive (`finalize_scratch`, `archive`). |

A change to an operation should come with:

1. Tests against PyTorch covering shapes, edge cases, and broadcasting.
2. Emulator tests of the generated blocks.
3. A benchmark project whose timer starts after `NAME init`.
4. Results from real Scratch, with enough iterations to be well above the
   timer's resolution.

Fast kernels also need tests that measure how far the approximation drifts, and
that the exact kernel is used when the approximation is turned off.

## Context kernels

New kernels are written against the public, experimental interface described
in [custom kernels and operations](custom-kernels.md): a `Kernel` with an
`emit(ctx)` function returning `cattorch.scratch` statements. Rotary
embedding, `topk`, runtime gather and scatter, and generation's cached
attention (`cattorch/kernels/builtin.py`) are written this way, and register
in `_build_default_registry`. New built-in operations are declared with
`cattorch.kernels.custom_ops.op`, as `cattorch/kernels/ops.py` does. Notes that only matter
inside cattorch:

- Lists are declared in request order, after the inputs, and the output is
  placed when `ctx.output` is first read. That order shows up in the sprite,
  so keep it stable when porting an existing kernel.
- `temp_list` and `static_list` names start with `_` and are never merged
  across instructions; `temp_list` records its capacity so it is sharded past
  200,000 items.
- `Kernel(fast_flag="activations")` ties an approximate kernel to a
  `FastConfig` flag.
- `ctx.options` holds facts the compiler decides after the operation is
  known, such as the row stride and base variable of banked generation caches,
  or the variable that lets the final layer skip its attention during hidden
  prefill. It is empty in
  validators. An option that differs between repeated layers prevents layer
  sharing, so pass one only when it is identical for them.
- A tensor input that the compiler binds to a persistent named list, such as a
  generation K/V cache, is read through `TensorInfo.list` like any other input.
  The kernel appends to or reads from it; the generation blocks clear and
  shard it. The `cattorch.cached_attention` and
  `cattorch.sequence_row` kernels in `cattorch/kernels/builtin.py` are written
  this way, and read the current position from the `cattorch cache length`
  variable.
- `register_kernel` merges into the operation's existing rule, keeping its
  quantization observer and the other (exact or fast) kernel. Register on a
  cloned registry, never on `default_registry()`; `transpile(kernels=...)`
  does this per export.

## Operator conformance

`tests/opinfo_conformance.py` runs PyTorch's OpInfo samples through
`transpile` and `verify`: up to four per operator, and up to four more whose
other arguments differ from those. Each sample's tensors are Scratch inputs,
so a sample that only passes with constant indices is reported separately.
A full run uses every core by default (`--workers N` limits it):

```bash
python tests/opinfo_conformance.py --check   # every recorded case still passes
python tests/opinfo_conformance.py --write   # record new passes, regenerate the page
python tests/opinfo_conformance.py sign round   # try a few operators
```

`--write` updates `tests/opinfo_passing.json` and
[`docs/operator-coverage.md`](operator-coverage.md). The test suite runs the
first recorded sample of each operator, and CI runs `--check`, so a case that
passes once has to keep passing. Record new passes with `--write` in the same
change that adds them. The list is tied to one PyTorch minor version, because
OpInfo's samples change between releases; with another version both checks
skip and ask for a refresh.

## Performance evidence

The emulator is the reference for correctness, not speed. The official
Scratch VM gives repeatable local timings, but users run the browser editor,
where browser, OS, hardware, Turbo Mode, and the rest of the project all affect
speed. Record the environment, and only compare candidates within one suite.

Related: [benchmark API reference](api-reference.md#benchmark-api) and the
[repository benchmark guide](../benchmarks/README.md).
