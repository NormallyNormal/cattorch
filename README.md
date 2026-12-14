# cattorch

cattorch exports inference-ready PyTorch neural networks as Scratch 3 sprites.
It lowers a `torch.nn.Module` to ordinary Scratch blocks and lists, so the
result can be imported into a project without a Scratch extension or modified
runtime.

Try the [published TinyStories example](https://scratch.mit.edu/projects/1374224416/)
to see an exported transformer running in vanilla Scratch.

## Quick start

```bash
pip install cattorch
```

cattorch requires Python 3.11 or newer and PyTorch 2.10 or newer. Tokenizer
export also needs `pip install "cattorch[tokenizers]"`.

```python
import torch
from torch import nn

from cattorch import transpile, verify

model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()
example = torch.randn(1, 4)

artifact = transpile(model, example, "build/model")
assert verify(model, example, artifact).passed
print(artifact.path)  # build/model.sprite3
```

Import the file using Scratch's **Upload Sprite** option, then select
another sprite: you never need to open the model's sprite, which is slow to
show in the editor when it's large. Uploading selects the sprite, so for a
large one, add it to your project without the editor instead:
`cattorch.add_to_project("game.sb3", artifact, "game_with_model.sb3")`, or
`cattorch add game.sb3 build/model.sprite3 --output game_with_model.sb3`.
From any sprite, fill the global
`model input` list, `broadcast [model forward] and wait`, and read
`model status` (`ok`) and `model output`. The lists and broadcasts are named
after the export (`model`, from the file name, or `name=`). The first call
decodes the weights automatically.

For a complete project instead, with the inputs and outputs on the stage
and a demo, pass the result to `cattorch.build_project`,
or export from the terminal with `cattorch export my_models.py:Net --project`.
See [projects and the command line](https://github.com/NormallyNormal/cattorch/blob/main/docs/projects-and-cli.md)
and the [examples](https://github.com/NormallyNormal/cattorch/tree/main/examples).

cattorch exports inference only; train your model in PyTorch and call
`model.eval()` before exporting. The [getting-started guide](https://github.com/NormallyNormal/cattorch/blob/main/docs/getting-started.md)
covers input layout, connecting other sprites, and saving after a run.

## What it supports

- MLPs, CNNs, and decoder-style transformers built from
  [supported operations](https://github.com/NormallyNormal/cattorch/blob/main/docs/supported-models.md).
- Exact inference matching PyTorch by default, with optional pruning/low-rank
  compression and smaller weight storage.
- Cached text generation, recurrent generation (GRU and LSTM language models,
  Mamba, Mamba-2, RWKV), and character, BPE, or SentencePiece tokenizer sprites.
- Multi-method models with persistent state, and sparse mixture-of-experts
  models.
- Runnable demo projects, including a prompt-and-continue text generator,
  and a `cattorch` command.
- Numerical verification and benchmark projects that measure speed in Scratch.

## Documentation

- [All guides](https://github.com/NormallyNormal/cattorch/blob/main/docs/index.md)
- [Getting started](https://github.com/NormallyNormal/cattorch/blob/main/docs/getting-started.md)
- [API reference](https://github.com/NormallyNormal/cattorch/blob/main/docs/api-reference.md)
- [Troubleshooting](https://github.com/NormallyNormal/cattorch/blob/main/docs/troubleshooting.md)
- [Migrating from 0.5 to 1.0](https://github.com/NormallyNormal/cattorch/blob/main/docs/migrating-to-1.0.md)

## License

MIT
