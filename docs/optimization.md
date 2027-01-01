# Model optimization and compression

[Documentation home](index.md)

cattorch computes the same results as PyTorch by default, up to Scratch's
floating-point behavior, while automatically combining compatible operations and
removing redundant work. Pass `compression=` (`CompressionConfig`) to trade
accuracy for smaller matrices and fewer multiply-accumulates, then verify the
output and benchmark in your target Scratch client.

Float16 or integer [storage](storage.md) and `sig_figs` also change stored
weights and remain lossy regardless of compression.

```python
from cattorch import transpile

artifact = transpile(model, example, "model")
```

## Weight transforms

Low-rank factorization and structured pruning are off by default, because how
much accuracy they cost depends on the model. Pass `compression=` to enable
them:

```python
from cattorch import CompressionConfig, LayerCompressionConfig, transpile

config = CompressionConfig(
    layers=LayerCompressionConfig(rank_ratio=0.5, block_pruning=0.25),
    neuron_pruning=0.25,
    overrides={
        "head": LayerCompressionConfig(),
        "blocks.0.mlp.up": LayerCompressionConfig(rank=16),
    },
)
transpile(model, example, "model_compressed", compression=config)
```

`rank` sets a truncated-SVD rank, and `rank_ratio` sets it as a fraction of
the matrix's full rank. A matrix is only factored if the two smaller matrices
need fewer multiplications than the original.

`block_pruning` removes the smallest-magnitude weights in whole groups so the
generated loops can skip them: groups of four input weights in linear layers
and `x @ weight` products, and whole input-channel kernels in ungrouped 1D and
2D convolutions. `neuron_pruning` removes
entire hidden units, but only where cattorch can confirm a
`Linear -> activation -> Linear` path, and hidden channels in
`StackedSwiGLUMoE` experts.

An `overrides` entry replaces the whole policy for the named module. A
`x @ weight` product with a stored weight uses the global policy. Products of
two runtime tensors, such as attention scores, stay exact.

A low-rank factorization puts two plain layers in place of the module, so
it applies only where the module does nothing but use its weight: a module
whose class has its own `forward` (a subclass of `nn.Linear` with extra
steps), one with forward hooks, and one inside a `torch.nn` module that may
read its parameters itself, such as `out_proj` of `nn.MultiheadAttention` or
the layers of `nn.TransformerEncoderLayer`, keep their weights, and the
export warns. Block pruning, which keeps the module, still applies to them.
Neuron pruning, which also puts new layers in place, skips a pair of layers
with forward hooks the same way.

A transform only changes the module it applies to. When the model also
reads that module's parameters directly, outside the module, such as
`x @ self.up.weight.T` (in any method a program exports), the module is left
untransformed, so those reads keep the original values, and the export warns
which modules were left. If `torch.fx` can't trace the model, that can't be
checked, and the export warns that a direct read of a block-pruned weight
would read the pruned values.

Transforms are applied to a copy; your model is not modified.

## Measuring the tradeoff

Measure the accuracy change with `verify`, using tolerances that suit your
application. Measure speed with a benchmark project run in Scratch; the Python
emulator's timings don't reflect browser performance. See
[verification and benchmarking](verification-and-benchmarking.md).

Related: [`CompressionConfig` and `LayerCompressionConfig` fields](api-reference.md#compressionconfig).
