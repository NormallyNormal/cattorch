"""Options for ``compression=CompressionConfig(...)``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class LayerCompressionConfig:
    """Compression policy for an eligible static-weight layer.

    ``rank`` is an explicit truncated-SVD rank. ``rank_ratio`` selects a
    fraction of the matrix's full rank. ``block_pruning`` removes that
    fraction of Scratch-friendly weight blocks by magnitude. Module overrides
    replace the global policy rather than merging with it.
    """

    block_pruning: float = 0.0
    rank: int | None = None
    rank_ratio: float | None = None

    def __post_init__(self):
        if (
            isinstance(self.block_pruning, bool)
            or not isinstance(self.block_pruning, (int, float))
            or not 0 <= self.block_pruning < 1
        ):
            raise ValueError("block_pruning must be in [0, 1)")
        if self.rank is not None and (
            isinstance(self.rank, bool)
            or not isinstance(self.rank, int)
            or self.rank < 1
        ):
            raise ValueError("rank must be a positive integer")
        if self.rank_ratio is not None and (
            isinstance(self.rank_ratio, bool)
            or not isinstance(self.rank_ratio, (int, float))
            or not 0 < self.rank_ratio <= 1
        ):
            raise ValueError("rank_ratio must be in (0, 1]")
        if self.rank is not None and self.rank_ratio is not None:
            raise ValueError("rank and rank_ratio are mutually exclusive")

    @property
    def enabled(self) -> bool:
        return self.block_pruning > 0 or self.rank is not None or self.rank_ratio is not None


@dataclass(frozen=True)
class CompressionConfig:
    """Controls export-time structured pruning and low-rank factorization.

    ``neuron_pruning`` removes that fraction of the hidden neurons of each
    Linear, activation, Linear chain and ``StackedSwiGLUMoE`` experts.
    ``layers`` is the weight-transform policy for every eligible Linear and
    convolution layer, and ``overrides`` replaces it for the layers it names
    by module path.
    """

    neuron_pruning: float = 0.0
    layers: LayerCompressionConfig = field(default_factory=LayerCompressionConfig)
    overrides: Mapping[str, LayerCompressionConfig] = field(default_factory=dict)

    def __post_init__(self):
        if (
            isinstance(self.neuron_pruning, bool)
            or not isinstance(self.neuron_pruning, (int, float))
            or not 0 <= self.neuron_pruning < 1
        ):
            raise ValueError("neuron_pruning must be in [0, 1)")
        if not isinstance(self.layers, LayerCompressionConfig):
            raise TypeError("layers must be a LayerCompressionConfig")
        normalized = dict(self.overrides)
        if any(not isinstance(name, str) or not name for name in normalized):
            raise ValueError("compression override names must be non-empty module names")
        if any(not isinstance(policy, LayerCompressionConfig) for policy in normalized.values()):
            raise TypeError("compression overrides must contain LayerCompressionConfig values")
        object.__setattr__(self, "overrides", normalized)

    @property
    def enabled(self) -> bool:
        return (
            self.neuron_pruning > 0
            or self.layers.enabled
            or any(policy.enabled for policy in self.overrides.values())
        )

    def policy_for(self, module_name: str) -> LayerCompressionConfig:
        return self.overrides.get(module_name, self.layers)
