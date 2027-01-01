# Public API reference

[Documentation home](index.md)

Functions, configuration classes, and result types are imported from
`cattorch`. Paths can be strings or `pathlib.Path` objects. Every function
takes its leading arguments (the model, what it's called with, the output
path) by position and everything after them by keyword.

Programs (`ExportProgram`, `EntryPoint`, `Input`, `Output`, `State`,
`StateInput`, `StateUpdate`, `ProgramCall`), markers, and `ModuleAdapter` are
described in [programs and sparse MoE](programs-and-moe.md) and
[markers](markers.md). [Experimental](stability.md) APIs are imported from
`cattorch.experimental`: the explicit MoE classes, `analyze`, and the kernel
interface (`Kernel`, `KernelContext`, `TensorInfo`, `op`, `Operation`,
`check_kernel`, `build_kernel_benchmark`, and `cattorch.scratch`), described
in [custom kernels and operations](custom-kernels.md).

## Model export

### `transpile`

```text
transpile(
    model,
    example_inputs,
    output_path,
    *,
    name=None,
    compression=None,
    storage=None,
    quantization=None,
    calibration=None,
    sig_figs=None,
    codegen=None,
    adapters=(),
    kernels=(),
    example_kwargs=None,
    dynamic=None,
) -> TranspileResult | ProgramResult | GenerationResult
```

Export a `torch.nn.Module` as a Scratch `.sprite3` file.

| Parameter | Meaning |
|---|---|
| `model` | Module to export (anything else raises `TypeError`). Export works on a copy. A model left in training mode with modules that behave differently in it (dropout, batch norm) is exported in evaluation mode, with a warning. |
| `example_inputs` | What the sprite is called with: a tensor or tuple of tensors for `forward`, an `ExportProgram`, a `GenerationProgram`, or a `RecurrentGenerationProgram`. `None` takes it from the model's [markers](markers.md). Anything else, such as a dict (pass keyword arguments with `example_kwargs`), raises `TypeError`. |
| `output_path` | Destination file. `.sprite3` is appended unless the path already ends in it (in any case), and missing parent directories are created. A path that names no file (empty, ending in a separator, only an extension such as `.sprite3`, or an existing directory) raises `ValueError`. The same rule applies to every function that writes a file, with its own suffix. |
| `name` | Scratch sprite display name. Defaults to the destination filename stem. |
| `compression` | A `CompressionConfig` for structured pruning and low-rank factorization. Lossy. |
| `storage` | A `StorageConfig` for weight compression and float precision. |
| `quantization` | A `QuantizationConfig` for symmetric or GPTQ integer weights. |
| `calibration` | GPTQ calibration data, read once, in the form the export is called with: an iterable of tensors or tensor tuples for tensor inputs, of `ProgramCall`s for an `ExportProgram`, and of `[1, length]` token tensors for a generation program. Required with `method="gptq"` and invalid without it. |
| `sig_figs` | Round stored values to this many significant figures. Lossy. |
| `codegen` | A `CodegenConfig` for JSON size target, loop unrolling, IDs, and compaction. |
| `adapters` | `ModuleAdapter`s that replace module types in the export's copy of the model. |
| `kernels` | Experimental `Kernel`s for this export; see [custom kernels](custom-kernels.md). Each replaces the built-in lowering of its operation for this export. |
| `example_kwargs` | Keyword arguments for the model call, as a dict. Tensor values become input lists after the positional ones, in dict order. Other values, such as `use_cache=False`, are fixed for the export. Only for tensor inputs, and not with GPTQ when a value is a tensor. |
| `dynamic` | One variable-length input, as `{input: {dimension: (minimum, maximum)}}`, or `{input: (minimum, maximum)}` for its first dimension; `input` is its position or tensor keyword name. See [variable-length inputs](supported-models.md#variable-length-inputs). Only for tensor inputs: a program's entry points take `Input(dynamic=...)`, in the same form. |

Tensor inputs return a `TranspileResult`, an `ExportProgram` (or
`@entrypoint` markers) a `ProgramResult`, and a `GenerationProgram` or
`RecurrentGenerationProgram` a `GenerationResult`. Every option works with
every kind of export except where the table says otherwise; an option a kind
doesn't take raises `ValueError`.

Errors follow one rule. Invalid arguments raise `TypeError` (the wrong type)
or `ValueError` (an invalid value or combination), before the model runs.
`UnsupportedOperationError` means the traced model uses an operation
cattorch can't convert. `UnsupportedModelError` means the model can't be
exported as it is: something about its structure, a requirement of the
export kind it doesn't meet (such as a `GenerationProgram`'s causal
attention), a marker that doesn't match what it does, or a failure when it
runs on the example inputs. See [troubleshooting](troubleshooting.md).

Every warning an export gives is in its result's `warnings`, and is also
emitted as a `CattorchWarning`.

For GPTQ, use calibration data that routes tokens the way real use does.
Experts that receive too little data fall back to symmetric quantization; see
[GPTQ calibration](storage.md#gptq-calibration).

### `rotary_embedding`

```text
rotary_embedding(value, cosine, sine) -> Tensor
```

Apply rotary position embeddings (RoPE) to adjacent pairs of features. The
last dimension of `value` must be even. `cosine` and `sine` must broadcast to
`value`'s shape without making it larger.

## Markers and programs

Decorators on your own classes and methods. They only attach metadata, so the
model runs unchanged in PyTorch; see [markers](markers.md).

| Name | Use |
|---|---|
| `entrypoint` | On a method: export it as a Scratch block. Buffers it updates become state; `capacity=` for a buffer that grows; `name=`, `input_names=`, `output_names=`, `example_inputs=`, `dynamic=`. |
| `example_inputs` | On a class: example inputs for `forward`, so `transpile(model, None, path)` needs none. |
| `export_forward` | On a method: trace it instead of `forward` for every instance of the class. |
| `moe` | On a class: export it as a sparse mixture of experts with the given `router`, `experts`, `top_k`, `scoring`, `normalize`, `shared`, and `scale`, checked against `forward`. |
| `generate` | On a method: the method a `GenerationProgram` exports when its `method` isn't set. |
| `adapter` | On a function: build a `ModuleAdapter` for a class you don't own. |
| `marked_program` | `marked_program(model)` returns a `MarkedProgram`: the export copy of the model (`model`) and the `ExportProgram` (`program`) its `entrypoint` markers describe. |

Pass `None` as `example_inputs` to `transpile`, `verify` and `analyze` to take
the interface from `entrypoint` or `example_inputs` markers.

The classes markers compile to can also be used directly:

| Name | Use |
|---|---|
| `ExportProgram`, `EntryPoint`, `Input`, `Output`, `State`, `StateInput`, `StateUpdate` | Declare entry points and state by hand; see [programs](programs-and-moe.md#named-entry-points-and-state). |
| `ProgramCall` | One block call: in `verify(..., calls=...)`, and in an `ExportProgram`'s `calibration=`. |
| `ModuleAdapter`, `AdapterContext` | Replace a module type during export; the factory gets the module and an `AdapterContext` with its `module_path` and the program's `state_names`. See [adapters](programs-and-moe.md#scoped-module-adapters). |

`op`, for declaring a new operation, is [experimental](stability.md); see
[custom kernels and operations](custom-kernels.md).

## Tokenizer export

### `transpile_tokenizer`

```text
transpile_tokenizer(
    tokenizer,
    output_path,
    *,
    name=None,
    scratch_casefold=False,
    codegen=None,
) -> TokenizerResult
```

Detect the tokenizer type (character, raw-text Hugging Face BPE, or
SentencePiece BPE) and export it with `CharTokenizer`, `BPETokenizer` or
`SentencePieceBPETokenizer`. Any other type, such as WordPiece, Unigram, or a
SentencePiece Unigram model, raises `ValueError`; see
[tokenizers](tokenizers.md). `scratch_casefold=True` is for a SentencePiece
model trained with case-folding normalization; with any other tokenizer it
raises `ValueError`, and a value other than `True` or `False` raises
`TypeError`. `name` and `codegen` are checked as `transpile` checks them;
`CodegenConfig`'s `layer_sharing` and `unrolling` apply only to models, so
setting them for a tokenizer raises `ValueError`.

### `CharTokenizer`, `BPETokenizer` and `SentencePieceBPETokenizer`

```text
CharTokenizer(tokenizer).save(output_path, *, name=None, codegen=None)
BPETokenizer(tokenizer).save(output_path, *, name=None, codegen=None)
SentencePieceBPETokenizer(tokenizer, *, scratch_casefold=False).save(
    output_path, *, name=None, codegen=None,
)
```

Export a tokenizer as the kind you choose, without detection; each returns a
`TokenizerResult`. `CharTokenizer` and `BPETokenizer` take a Hugging Face
tokenizer, which must have `get_vocab()`; anything else raises `TypeError`.
`BPETokenizer` also needs a fast (Rust-backed) BPE tokenizer so cattorch can
read its merges. `CharTokenizer` checks that the tokenizer's tokens are
single characters and that it encodes text one character at a time, and
raises `ValueError` otherwise. `SentencePieceBPETokenizer` takes a
`SentencePieceProcessor` or an object with one in its `.processor`
attribute; the model must be trained with `model_type="bpe"`. See
[tokenizers](tokenizers.md) for normalization, case, Unicode, and byte
fallback limits.

## Verification

### `verify`

```text
verify(
    model,
    example_inputs,
    sprite,
    *,
    atol=1e-4,
    rtol=1e-5,
    calls=None,
    adapters=(),
    quantization=None,
    storage=None,
    sig_figs=None,
    example_kwargs=None,
) -> VerifyResult | MultiOutputVerifyResult | ProgramVerifyResult
```

Run an exported sprite in cattorch's Python emulator and compare it with
PyTorch. `model` and `example_inputs` are what was passed to `transpile`
(`None` takes them from the markers), and `sprite` is the export's result or
its path, spelled as for `transpile` (`.sprite3` is added unless the path
ends in it). A path that isn't a sprite, such as a project, raises
`ValueError`, and so does a negative or NaN tolerance. A model that raises on
the inputs raises `UnsupportedModelError`, as in `transpile`. `verify`
checks correctness, not speed. It works for every kind of export:

- **Tensor inputs**: the sprite runs `NAME forward` on `example_inputs`.
  A model with one tensor output returns a `VerifyResult`, even if the tensor
  is inside a container; a model with several returns a
  `MultiOutputVerifyResult`, whose `outputs` are in the same order as
  `TranspileResult.outputs`. Pass the same `example_kwargs` used at export.
  A failed forward call fails every output comparison, even for empty
  tensors. Its error metrics are infinite and no values are compared.
  Non-tensor outputs are ignored, as in `transpile`. Outputs that don't match
  the sprite's lists raise `UnsupportedModelError`.
- **Programs** (`ExportProgram` or `@entrypoint` markers): `calls` is a
  sequence of `ProgramCall`s run in order, keeping state between them in both
  PyTorch and Scratch; by default each entry point once with its example
  inputs, then, with several entry points, again in reverse order from a
  fresh sprite and model, so each entry point runs both before and after
  every other one.
- **Generation** (`GenerationProgram` or `RecurrentGenerationProgram`):
  the program must be the one the sprite was exported with (a different
  `max_context` or `top_k` raises `ValueError`). `calls` names the calls `"prefill"`, `"decode"` and `"reset"` with their
  token IDs, such as `ProgramCall("prefill", (torch.tensor([[1, 2, 3]]),))`;
  by default a prefill and a few decodes. Each call's `NAME logits` and
  top-k lists are compared with the model's next-token logits. Both lists
  must contain exactly `top_k` entries when requested. The IDs must be
  distinct integers in range and point to the expected logits in order.
  Tied logits may select different valid IDs. Verification compares the
  `NAME status` with the status its input should give, such as
  `context full` or `too many items: NAME token ids`.

Programs and generation return a `ProgramVerifyResult`.

`adapters`, `quantization`, `storage` and `sig_figs` are the export's
options. Given them, PyTorch runs a copy of the model prepared as the export
prepared its own (adapted, batch norms folded, weights quantized and rounded
as stored), so the comparison isolates the conversion from lossy storage and
can use tight tolerances. Without them, compare a lossy export with a looser
tolerance. Only symmetric quantization can be reproduced; for GPTQ, verify
against the float model with a tolerance such as `atol=0.05`. A model in
training mode is compared as an evaluation-mode copy, with a warning.

## Projects

### `build_project`

```text
build_project(
    model,
    output_path,
    *,
    tokenizer=None,
    example_inputs=(),
    labels=None,
    max_new_tokens=40,
    temperature=0.8,
    eos_token_id=None,
    prompt=None,
) -> ProjectResult
```

Write a runnable `.sb3` around a `transpile` result, adding `.sb3` if it's
missing, as `transpile`'s `output_path` does. The exported sprites keep
their names and global interface, which the project declares on the
stage, so any sprite can run them with `broadcast and wait`; a small Demo
sprite, selected when the project opens, runs the demo. A
`TranspileResult` gets list monitors starting from `example_inputs` (or
zeros) and runs on the green flag or space key; `labels` names a
classifier's outputs and adds `NAME predict`. A `GenerationResult` needs
`tokenizer`, a `TokenizerResult`, and gets a sampler, `NAME sample`, and a
Demo that continues typed prompts. A `ProgramResult` gets list monitors and
a note. Two sprites of one name, or globals or broadcasts Scratch can't
tell apart, raise `ValueError`. See
[projects and the command line](projects-and-cli.md).

Each option applies to one kind of result, and given to another kind raises
`ValueError`: `example_inputs` and `labels` to a `TranspileResult`, and
`tokenizer`, `max_new_tokens`, `temperature`, `eos_token_id` and `prompt` to a
`GenerationResult`. `example_inputs` holds a tensor per input, in order, each
of the input's shape and dtype (inputs without one start at zeros).
`max_new_tokens` is a positive integer, `temperature` a finite number of 0 or
more, `eos_token_id` one of the model's token IDs, and `prompt` a non-empty
string. A tokenizer with more or fewer token IDs than the model's vocabulary
warns, since some IDs of one then mean nothing to the other.

### `add_to_project`

```text
add_to_project(
    project,
    sprites,
    output_path,
    *,
    replace=False,
) -> ProjectResult
```

Add exported sprites to a Scratch project of your own and write it to
`output_path`, adding `.sb3` if it's missing; it may be the project's own
path. `project` is an `.sb3` path or a `ProjectResult`; `sprites` is one
sprite or a sequence of them, each a `TranspileResult`, `ProgramResult`,
`GenerationResult` or `TokenizerResult`, or a `.sprite3` path. The sprites
go after the project's own, hidden, so the project still opens with its
first sprite selected; a project with no sprites gets a blank `Sprite1`
first. Their globals and messages are declared on the stage as uploading
the sprites would, using a global of the same name and kind, and a
broadcast equal ignoring case, that the project already has. The project's
own sprites, scripts and IDs are kept as they are; an added sprite whose IDs
the project already uses gets new ones. `replace=True` replaces the
project's sprite of an added sprite's name, in its place, keeping the
stage's globals. Raises `ValueError` for a sprite name the project already
has (without `replace`), two added sprites of one name, globals or
broadcasts of two added sprites that Scratch can't tell apart, or of an
added sprite and an exported sprite already in the project, a project
global of another kind than an added sprite uses, a global named like one
of a sprite's own variables or lists, and a file that isn't a Scratch
project or sprite. See
[add sprites to your own project](projects-and-cli.md#add-sprites-to-your-own-project).

### `ProjectResult`

| Field | Meaning |
|---|---|
| `path` | Path of the written `.sb3`. |
| `sprites` | Names of the project's sprites, in order: from `build_project` the Demo first, from `add_to_project` every sprite of the project, its own first. |
| `broadcasts` | The public broadcasts: each exported sprite's messages, each followed by its completion broadcast, such as `points forward`, `points forward complete`, the shared `cattorch prepare for save`, and `build_project`'s own, such as `points predict`. |
| `lists`, `variables` | The global lists and variables: from `build_project` the sprites' and the project's own; from `add_to_project` those the added sprites use, including ones the project already had, but not the project's others. |
| `warnings` | Size warnings, and a tokenizer that doesn't match the model's vocabulary; each is also emitted as a `CattorchWarning`. |

All names are Scratch names.

## Configuration objects

Configuration classes are immutable dataclasses. Invalid values raise an
error when the object is created.

### `CompressionConfig`

| Field | Default | Meaning |
|---|---:|---|
| `neuron_pruning` | `0.0` | Fraction in `[0, 1)` of hidden units to remove from Linear → activation → Linear paths and `StackedSwiGLUMoE` experts. Finding the paths needs a model `torch.fx` can trace symbolically; one it can't raises `UnsupportedModelError`. |
| `layers` | `LayerCompressionConfig()` | Weight transforms applied to every eligible layer. |
| `overrides` | `{}` | Per-module `LayerCompressionConfig`s, keyed by module name, that replace `layers` for that module. |

### `LayerCompressionConfig`

| Field | Default | Meaning |
|---|---:|---|
| `block_pruning` | `0.0` | Fraction in `[0, 1)` of weight blocks to remove, smallest magnitude first. |
| `rank` | `None` | Truncated-SVD rank. Can't be combined with `rank_ratio`. |
| `rank_ratio` | `None` | Rank as a fraction in `(0, 1]` of the matrix's full rank. Can't be combined with `rank`. |

A low-rank transform is skipped for a layer, with a warning, when it
wouldn't reduce the number of multiplications or its rank isn't below the
weight's full rank (where it would change nothing). See
[model optimization and compression](optimization.md#weight-transforms).

### `GenerationProgram`

| Field | Default | Meaning |
|---|---:|---|
| `max_context` | required | Maximum number of tokens the cache holds, at least 3. The only positional field; the others are keyword-only. |
| `method` | `None` | Name of the model method that takes token IDs and returns next-token logits for every position. `None` means the method marked `@generate`, or `forward`. |
| `hidden_prefill` | `True` | During prefill, compute logits only for the last prompt token. The final layer's query, attention output and MLP are skipped too. |
| `top_k` | `None` | If set (1 to 64), also write the top-k logits and their token IDs after each prefill or decode. |

See [KV-cached generation](generation.md) for model requirements and the
Scratch blocks.

### `RecurrentGenerationProgram`

| Field | Default | Meaning |
|---|---:|---|
| `states` | `None` | A tuple of replace-mode `State`s with their initial values, in the order the step takes and returns them. The only positional field; the others are keyword-only. `None` exports a Hugging Face Mamba, Mamba-2 or RWKV causal LM through cattorch's own step, states and reference check; `step` and `reference` must then keep their defaults. Any other model needs `states`. |
| `step` | `"step"` | Name of the model method `step(token, *states) -> (logits, *new_states)`. `token` is a `[1, 1]` tensor of one token ID, looked up in an embedding; the logits flatten to one vocabulary row; each new state keeps its shape. |
| `max_context` | `None` | Maximum number of tokens read between resets, as for a `GenerationProgram`. `None` sets no limit, and `cattorch max context` is `Infinity`. |
| `hidden_prefill` | `True` | During prefill, skip the operations that only compute the logits for every prompt token but the last. State updates still run. |
| `top_k` | `None` | If set (1 to 64), also write the top-k logits and their token IDs after each prefill or decode. |
| `reference` | `None` | Name of a stateless model method `reference(tokens) -> logits` (`[1, n, V]` or `[n, V]`). At export, the step runs over up to 32 random tokens from the initial states and each logits row must match it within `1e-4` of the row's largest value. |

For models whose tokens mix through a recurrence rather than attention: GRU
and LSTM language models, Mamba, RWKV. The sprite has the same blocks, lists,
statuses and broadcasts as a `GenerationProgram`'s, with
`cattorch cache length` counting the tokens read; `cattorch reset` and
prefill restore every state's initial value. A decode with a token that
isn't valid, or whose step fails, leaves the states unchanged; a prefill that
fails restores the initial states, as a `GenerationProgram`'s empties its
cache. Every `transpile` option works as for a `GenerationProgram`. See
[recurrent generation](recurrent-generation.md) for the step contract, the
supported Hugging Face models and the Scratch interface.

### `StorageConfig`

| Field | Default | Meaning |
|---|---:|---|
| `compression` | `True` | Compress stored tensors and decode them during initialization. |
| `precision` | `"float32"` | `"float32"` or lossy `"float16"`. |

For integer weights, pass `quantization=QuantizationConfig(bits=...)` to
`transpile`; `StorageConfig` rejects integer precisions.

### `QuantizationConfig`

| Field | Default | Meaning |
|---|---:|---|
| `bits` | required | Integer weight width: `4`, `6`, or `8`. |
| `method` | `"symmetric"` | `"symmetric"` (round to nearest) or `"gptq"` (uses calibration data). |
| `group_size` | `64` | Maximum group size. The actual size is the largest divisor of the matrix input width (for a convolution, its fan-in) that doesn't exceed this. A matrix whose integer storage wouldn't be smaller than float16 stays float16. |
| `scale_precision` | `"float16"` | `"float16"` or `"float32"` scales. |
| `min_quantized_values` | `16384` | Matrices with fewer values stay float16. It applies to each parameter as a whole: smaller slices of a larger one are quantized. |
| `damp_percent` | `0.01` | GPTQ damping added to the Hessian diagonal, as a fraction of its mean. GPTQ only. |
| `block_size` | `128` | Number of columns GPTQ processes at a time. GPTQ only. |
| `min_calibration_rows` | `128` | Minimum calibration rows a matrix needs to use GPTQ; below this it uses symmetric quantization. GPTQ only. |

The three GPTQ-only fields raise `ValueError` when set with `method="symmetric"`.
| `overrides` | `{}` | Other settings for some weights: a module path or parameter name mapped to bits (`4`, `6`, `8`), `None` for float16, or a `QuantizationOverride`. See [per-weight settings](storage.md#per-weight-settings). |
| `head_bits` | `"auto"` | The output head of a generation export: `"auto"` for int8 when `bits` is 4 or 6 and `bits` otherwise, `4`, `6` or `8`, or `None` for float16. An override that selects the head wins. Other exports accept only `"auto"` and raise `ValueError` for any other value. See [the output head](storage.md#the-output-head-of-a-language-model). |

### `QuantizationOverride`

| Field | Default | Meaning |
|---|---:|---|
| `bits` | required | `4`, `6`, `8`, or `None` to keep the selected weights float16. |
| `method` | `None` | `"symmetric"`, `"gptq"` (only within a GPTQ config), or `None` for the config's. |
| `group_size` | `None` | Maximum group size, or `None` for the config's. |

The longest key that matches a parameter's name wins; a weight read under
several names, such as a tied embedding and output head, takes the highest
precision they select. A key that matches no parameter is an error.

GPTQ needs at least one calibration example, passed as `transpile`'s
`calibration`. See [GPTQ calibration](storage.md#gptq-calibration).

### `CodegenConfig`

| Field | Default | Meaning |
|---|---:|---|
| `target_json_bytes` | `4 * 1024 * 1024` | Expanded JSON size that `"auto"` unrolling aims for; a warning is issued above it. `None` turns it off. |
| `unrolling` | `"auto"` | `"auto"`, `"compact"` (smallest code), or `"speed"` (most unrolling). |
| `id_namespace` | `None` | Three characters from `A-Z a-z 0-9 - _` included in block IDs. `None` derives a deterministic namespace from sprite content. `""` gives shorter IDs for a sprite that is the only generated sprite in its project. |
| `compact_internal_names` | `False` | Shorten internal variable, list, and custom block names. |
| `compact_schema` | `None` | Deprecated: redundant `"shadow": false` fields are now always omitted. Setting a boolean emits `DeprecationWarning` and stops working in 2.0. |
| `layer_sharing` | `False` | Share code across matching groups of repeated layers named `blocks.0`, `blocks.1`, ... Layers with the same structure and storage format share a procedure (even when non-contiguous or mixed with other layer types). If nothing can be shared, the model is exported unshared with a warning saying why. |

See [code generation](code-generation.md) before turning on `layer_sharing`.

## Result types

### `TensorSpec`

Describes one input or output list:

| Field | Meaning |
|---|---|
| `list_name` | Name of the global list in Scratch, such as `points input`. |
| `shape` | Tensor shape. |
| `dtype` | PyTorch dtype, as a string. |
| `numel` | Number of values, or `None` if the shape has a runtime extent. |
| `max_numel` | Largest number of values the list can hold. Equal to `numel` for fixed shapes. |

A shape with a runtime extent contains one `BoundedDimension` in its place.

### `BoundedDimension`

The `name`, `minimum`, and `maximum` (both inclusive) of a dimension whose
length can change at runtime. See
[programs](programs-and-moe.md#named-entry-points-and-state).

### `ArtifactResult`

Fields shared by every sprite result:

| Field | Meaning |
|---|---|
| `path` | Path of the written file. |
| `sprite_name` | The export's name, NAME: the sprite's name in Scratch, which its globals and broadcasts start with. |
| `archive_bytes` | Size of the `.sprite3` file. |
| `expanded_json_bytes` | Size of the uncompressed `sprite.json`. |
| `block_count`, `list_count` | Number of generated blocks, and of the sprite's own lists. |
| `sharded_lists` | Names of the global lists (inputs, outputs, states, `NAME logits`, ...) split into [shards](storage.md#list-sharding). Internal lists, such as weights, can be split too and aren't listed. |
| `warnings` | Every warning of the export: size, compatibility, fallbacks, and anything that changed what was exported. Each is also emitted as a `CattorchWarning`. Check these before sharing the sprite. |

### `TranspileResult`

`ArtifactResult` plus:

| Field | Meaning |
|---|---|
| `inputs` | A `TensorSpec` per input list, in argument order. |
| `outputs` | A `TensorSpec` per output list, in output order. The `output` property is `outputs[0]`. |
| `broadcasts` | The messages that run the sprite: `NAME init`, `NAME forward`, `NAME prepare for save`. Each call ends by broadcasting its message followed by ` complete`. |
| `quantization` | A `QuantizationReport`, or `None`. |
| `fallback_operations` | Operations that have no kernel of their own and ran as PyTorch's decomposition into simpler operations, as `(operation, calls)` pairs such as `("aten.mish.default", 2)`. These usually run slower than a dedicated kernel would, and `warnings` names them too. Calls that depend only on weights are computed at export and aren't listed. |
| `size_breakdown` | Categorized expanded JSON byte counts as `(category, bytes)` pairs summing to `expanded_json_bytes`: `weights`, `kernel_blocks`, `runtime_blocks`, `tokenizer_tables`, and `other`. |

### `GenerationResult`

`ArtifactResult` plus, the same for a `GenerationProgram` and a
`RecurrentGenerationProgram`:

| Field | Meaning |
|---|---|
| `inputs` | The `NAME token ids` list: a prompt of 1 to `max_context` tokens for `NAME prefill` (to 200,000 without a limit), or the one token `NAME decode` reads. |
| `outputs` | `NAME logits`, one value per token ID, then, with `top_k`, `NAME top k values` and `NAME top k ids`. |
| `max_context` | The most tokens read between resets; `None` for no limit. |
| `vocabulary_size` | The number of token IDs the sprite accepts. |
| `top_k` | The number of largest logits listed, or `None`. |
| `broadcasts` | `NAME init`, `NAME reset`, `NAME prefill`, `NAME decode` and `NAME prepare for save`. |
| `quantization`, `fallback_operations`, `size_breakdown` | As for `TranspileResult`. |

### `ProgramResult`

`ArtifactResult` plus `entrypoints` (an `EntryPointResult` per entry point),
`states` (a `StateResult` per state), `broadcasts` (the messages that run it: `NAME ENTRY` per entry point, then `NAME init`, `NAME reset` and `NAME prepare for save`), and
`quantization`, `fallback_operations`, and `size_breakdown` as for a
`TranspileResult`, summed over the entry points.

### `EntryPointResult`

| Field | Meaning |
|---|---|
| `name` | The entry point's name. |
| `broadcast` | The message that calls it, `NAME ENTRY`. |
| `completion_broadcast` | The broadcast the call sends when it ends, `NAME ENTRY complete`. |
| `inputs`, `outputs` | A `TensorSpec` per input and output list, in declaration order. |
| `state_inputs`, `state_updates` | The names of the states it reads and writes. |

### `StateResult`

| Field | Meaning |
|---|---|
| `name` | The state's name. |
| `list_name` | Its global list, `NAME state STATE`. |
| `mode` | `"replace"` or `"append"`. |
| `shape`, `dtype` | Its initial tensor's shape and dtype. |
| `capacity` | The most rows an append state holds; `None` for a replace state. |

### `TokenizerResult`

`ArtifactResult` plus `tokenizer_type`, the kind exported (`"char"`,
`"bpe"` or `"sentencepiece-bpe"`), `token_count`, its vocabulary size,
`broadcasts`, the messages that run it: `NAME tokenize` and `NAME detokenize`
(which read and write the global `NAME text` and `NAME token ids`), and
`size_breakdown` as for `TranspileResult`.

### `VerifyResult`

| Field | Meaning |
|---|---|
| `passed` | Whether every value met `atol + rtol * abs(expected)`. |
| `values_compared` | Number of values compared. |
| `expected_shape` | Shape of the PyTorch output. |
| `actual_values` | Number of flattened values returned by the sprite. |
| `max_abs_error` | Largest absolute difference. |
| `max_rel_error` | Largest relative difference. |
| `mean_abs_error` | Mean absolute difference. |
| `worst_index` | Zero-based flattened index of the largest absolute error, or `None` for an empty result. |

If the sprite returns the wrong number of values, `passed` is `False` and the
error fields are infinite; no exception is raised.

### `MultiOutputVerifyResult`

`passed`, true only if every output passes, and `outputs`, a tuple with one
`VerifyResult` per output in export order.

### `ProgramVerifyResult` and `ProgramCallVerifyResult`

A `ProgramVerifyResult` has `passed`, true only if every call passes, and
`calls`, one `ProgramCallVerifyResult` per call, with:

| Field | Meaning |
|---|---|
| `entrypoint` | The block called: an entry point, or `prefill`, `decode` or `reset`. |
| `passed` | Whether `status` is `expected_status` and every comparison passed. |
| `outputs` | A `VerifyResult` per output list, when the call succeeded. For generation: `NAME logits`, then the top-k values, then the logits at the top-k IDs compared with the top-k values (ties may list either ID). |
| `states` | A `VerifyResult` per state list, by state name. |
| `status` | The `NAME status` the call ended with. |
| `expected_status` | The status its input should give: `ok`, or for generation the failure an invalid call reports. A call that fails doesn't change the state used for later calls. |

### `QuantizationReport`

Summary of a quantized export: the requested `method` and `bits`, the
`calibration_batches` and `calibration_rows` used, `quantized_values` stored
in integers in total, how many of those used GPTQ (`gptq_values`) or
symmetric quantization (`symmetric_values`), and a `TensorQuantizationReport`
per tensor in `tensors`. The report says what storage stores, so a value
quantized and then kept in float16 doesn't count as quantized.

### `TensorQuantizationReport`

One weight tensor, or one part of a tensor the model uses as a separate
matrix (`name[offset=...,shape=...]`): `name`, the `method` used, `bits`,
number of `values`, `calibration_rows` seen, `effective_group_size`,
`fallback_reason` if GPTQ wasn't used, `sources`, the parameters a weight
computed from parameters is computed from (empty otherwise), and
`override`, the `QuantizationConfig.overrides` key whose settings it used,
if any, or `"head_bits"` for a generation export's output head whose
settings `QuantizationConfig.head_bits` chose. A weight computed from
parameters is named by its attribute, such as a parametrized `fc.weight`,
or `weight computed from <parameters>`. A `method` of `"float16"` means the
values are stored in float16, and `fallback_reason` says why: the tensor
was smaller than `min_quantized_values`, integer storage wouldn't be
smaller, an override or `head_bits=None` keeps it float16, storage reads it
grouped along a different axis than it was quantized in, or from a list that
also holds values quantized in other groups, or it is a weight
computed from parameters where quantization couldn't compute it from
quantized values instead.
Values of a quantized entry that are also, or only, stored in float16, such
as the copy a second use reads in another layout, are reported in a
`name[float16]` entry. `name[remaining]` holds a parameter's values that no
use reads as a matrix when the rest is quantized for its uses.

## Benchmark API

Each builder writes an `.sb3` project (adding the suffix as `transpile`'s
`output_path` does) and returns
its `Path`. Timing happens when you run the project in Scratch; read the
results with `analyze_benchmark`. Every builder takes `repeats` (the timed
calls per variant), `warmups` (untimed calls first), and the export options
of `transpile`: `compression`, `storage`, `quantization`, `calibration` (a
list, since every variant is exported), `sig_figs`, `codegen`, `adapters` and
`kernels`. A project's public names are its results lists
(`cattorch baseline timings`, `cattorch compressed timings`,
`cattorch benchmark results` and `cattorch storage sizes`) and the stage
variables `cattorch benchmark repeats`, `cattorch benchmark warmups` and
`cattorch benchmark comparison`; everything else is internal. See
[benchmark projects](scratch-interface.md#benchmark-projects) for which
builder writes each.

### `build_paired_benchmark`

```text
build_paired_benchmark(
    model, example_inputs, output_path, *,
    repeats=7, warmups=2, compression=None, storage=None, quantization=None,
    calibration=None, sig_figs=None, codegen=None, adapters=(), kernels=(),
) -> Path
```

Time one model with and without `compression`, alternating, recording each call in
the `cattorch baseline timings` and `cattorch compressed timings` lists.

### `build_benchmark_suite`

```text
build_benchmark_suite(
    cases, output_path, *,
    repeats=100, warmups=0, compression=None, storage=None, quantization=None,
    calibration=None, sig_figs=None, codegen=None, adapters=(), kernels=(),
) -> Path
```

Each case is `(name, model, example_inputs)`, or
`(name, model, example_inputs, compression)` to set a `CompressionConfig` for
that case, comparing `baseline` and `compressed` when any case uses compression
or `forward` otherwise. Names must be unique.

### `build_generation_benchmark_suite`

```text
build_generation_benchmark_suite(
    cases, output_path, *,
    repeats=16, warmups=0, compression=None, storage=None, quantization=None,
    calibration=None, sig_figs=None, codegen=None, adapters=(), kernels=(),
) -> Path
```

Each case is `(name, model, program, prompt)`: `program` a `GenerationProgram`
or `RecurrentGenerationProgram`, and `prompt` a `[1, length]` token tensor.
The `cached` variant prefills the prompt outside the timer, then times
decodes; `max_context` must hold the prompt and every decode. The
`stateless` variant times the model's method (a recurrent program's
`reference`) on the prompt plus one token, the work each token costs without
a cache.

### `build_storage_benchmark_suite`

```text
build_storage_benchmark_suite(
    cases, output_path, *,
    repeats=10, warmups=0, compression=None, sig_figs=None, codegen=None,
    adapters=(), kernels=(),
) -> Path
```

Each case is `(name, model, example_inputs)`. The project times weight
decoding and forward calls for uncompressed float32, compressed float32 and
float16, and symmetric 8-, 6-, and 4-bit quantization, so it takes no
`storage` or `quantization`.

### `analyze_benchmark`

```text
analyze_benchmark(path) -> BenchmarkAnalysis
```

Read the results from a benchmark project saved after running in Scratch.
Raises `ValueError` if the project hasn't run, or ran only part of the way,
or if `path` isn't a benchmark project (a missing file, a sprite, or another
project).
`cattorch analyze-benchmark PROJECT` prints the same as JSON; see
[verification and benchmarking](verification-and-benchmarking.md).

`BenchmarkAnalysis` has `kind` (`"paired"`, `"suite"` or `"storage"`), the
compared variants' names `baseline` and `candidate` (such as `"exact"` and
`"fast"`), `repeats` and `warmups`, `cases`, `storage`, the `raw_results`
list, and the file's `project_bytes` and `project_sha256`. Each
`BenchmarkCase` in `cases` has its `name` (empty for a paired benchmark's one
case, whose builder takes no name), `baseline_seconds` and
`candidate_seconds` (the seconds one call took), `speedup`, each sprite's
`baseline_blocks` and `candidate_blocks`, `baseline_output_values`,
`candidate_output_values`, `output_length_match` and `output_max_abs_error`
comparing their outputs, and, for a paired benchmark, every run's
`baseline_timings` and `candidate_timings` and the bootstrap
`speedup_95_percent_interval`. A storage suite's `storage` holds a
`StorageBenchmarkCase` per case, with its `name` and `variants`: a
`StorageBenchmarkVariant` (`init_seconds`, `forward_seconds`,
`sprite_bytes`) per storage mode.

## Exceptions

| Exception | Also a | Raised when |
|---|---|---|
| `CattorchError` | `Exception` | Base class for the errors below. |
| `UnsupportedModelError` | `ValueError` | The model can't be exported as it is; see [`transpile`](#transpile). |
| `UnsupportedOperationError` | `NotImplementedError` | The model uses an operation cattorch can't convert. The message names the operation and module. |
| `CattorchWarning` | `UserWarning` | Base class of every warning cattorch emits. |
| `CustomMoEWarning` | `CattorchWarning` | A hand-written block was detected and exported as a sparse mixture of experts. Filter it with `warnings` if that's intended. |

Invalid arguments raise ordinary `TypeError` or `ValueError`. See
[troubleshooting](troubleshooting.md).

## Versions

| Name | Value |
|---|---|
| `cattorch.__version__` | The installed package's version, as a string. |
| `INTERFACE_VERSION` | The version of the [Scratch interface](scratch-interface.md) exported sprites implement, `1`. A sprite stores it in its `cattorch interface version` variable. |
