"""What every generation export asks of a model's tokens: its vocabulary, its calibration
sequences, and its outputs row by row. Nothing here analyzes a sequence model."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

from cattorch.capture.frontend import tensor_output_leaves
from cattorch.programs.runtime import MethodModule


def row_mismatch(
    actual: torch.Tensor, expected: torch.Tensor, rtol: float,
) -> tuple[float, float] | None:
    """``(largest error, row scale)`` if a step's row differs from the model's.

    The rows differ when an error exceeds ``rtol`` times the largest finite
    value of ``expected``, or they disagree on which values are finite. Equal
    values, such as -inf for a banned token, match exactly.
    """
    same = actual.double() == expected.double()
    error = torch.where(same, 0.0, (actual.double() - expected.double()).abs())
    largest = float(error.max()) if error.numel() else 0.0
    finite = expected.double()[torch.isfinite(expected)].abs()
    scale = float(finite.max()) if finite.numel() else 0.0
    if not bool(torch.isfinite(actual).all() == torch.isfinite(expected).all()) \
            or largest > rtol * max(scale, 1e-3) or largest != largest:
        return largest, scale
    return None


class EmbeddingLookup(TorchDispatchMode):
    """Record the embedding tables a call looks its token up in.

    A tensor stands for the token when it has one element holding the
    token's value and was computed from the token alone, by whatever
    operation: a view, selection, copy, reshape or dtype change of it.
    """

    def __init__(self, token: torch.Tensor):
        super().__init__()
        self.value = int(token)
        self.token_values = [token]
        # Rows of the first table looked up with the token.
        self.rows: int | None = None
        # Rows of every table looked up with a one-element index.
        self.tables: set[int] = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if func is torch.ops.aten.embedding.default:
            rows = int(args[0].shape[0])
            if args[1].numel() == 1:
                self.tables.add(rows)
            if self.rows is None and self._token(args[1]):
                self.rows = rows
            return result
        inputs = [
            value for value in pytree.tree_leaves((args, kwargs)) if isinstance(value, torch.Tensor)
        ]
        if inputs and all(self._token(value) for value in inputs):
            self.token_values.extend(
                value for value in pytree.tree_leaves(result)
                if isinstance(value, torch.Tensor) and value.numel() == 1
                and value.dtype != torch.bool and not value.is_complex()
                and value.item() == self.value
            )
        return result

    def _token(self, value) -> bool:
        return any(value is token for token in self.token_values)


def lookup_vocabulary(
    run: Callable[[torch.Tensor], object], first: EmbeddingLookup,
) -> int | None:
    """The rows of the table ``run`` looks a ``[1, 1]`` token up in, if any.

    ``first`` watched ``run`` on token 0, which can't tell the token from a
    constant 0 index. So each table size it saw is tried as the vocabulary:
    with its last token, from the largest. A table larger than the token's
    makes the call fail or not look the token up.
    """
    for rows in sorted(first.tables, reverse=True):
        if rows < 2:
            break
        lookup = EmbeddingLookup(torch.full((1, 1), rows - 1, dtype=torch.long))
        try:
            with torch.no_grad(), lookup:
                run(lookup.token_values[0])
        except (IndexError, RuntimeError):
            continue
        if lookup.rows is not None:
            return lookup.rows
    return 1 if first.rows == 1 else None


def probe_vocabulary(run: Callable[[torch.Tensor], object]) -> int | None:
    """The rows of the table ``run`` looks a ``[1, 1]`` token up in, if any,
    found by running it on token 0 and then as ``lookup_vocabulary`` does."""
    token = torch.zeros(1, 1, dtype=torch.long)
    lookup = EmbeddingLookup(token)
    with torch.no_grad(), lookup:
        run(token)
    return lookup_vocabulary(run, lookup)


def check_calibration_tokens(
    sequences: Iterable, vocabulary: int | None, max_context: int | None = None,
) -> list:
    """Generation ``calibration=`` as a list, each item a ``[1, length]``
    token tensor (a batch of rows is accepted too) of at most
    ``max_context`` tokens, and each token checked against ``vocabulary``."""
    checked = list(sequences)
    allowed = (
        f"from 0 to {vocabulary - 1}" if vocabulary is not None else "of 0 or more"
    )
    for index, sequence in enumerate(checked):
        tokens = sequence[0] if isinstance(sequence, tuple) and sequence else sequence
        if not isinstance(tokens, torch.Tensor) or tokens.is_complex():
            continue
        longest = f" of 1 to {max_context} tokens" if max_context is not None else ""
        if tokens.ndim != 2 or tokens.shape[1] < 1 or (
            max_context is not None and tokens.shape[1] > max_context
        ):
            raise ValueError(
                f"calibration[{index}] has shape {tuple(tokens.shape)}; a generation "
                f"export's calibration= takes [1, length] token tensors{longest}"
            )
        flat = tokens.detach().flatten().double()
        wrong = (flat != flat.round()) | (flat < 0)
        if vocabulary is not None:
            wrong |= flat >= vocabulary
        if bool(wrong.any()):
            position = int(wrong.nonzero()[0])
            value = tokens.flatten()[position].item()
            raise ValueError(
                f"calibration[{index}] has token {value} at position {position}; "
                f"token IDs must be whole numbers {allowed}"
            )
    return checked


class MethodLeaves(MethodModule):
    """``MethodModule`` that returns its output's tensor leaves as a tuple.

    The generation pipeline treats a model as ``forward(tokens) -> leaves``;
    this gives a named method (and a Hugging Face output object) that shape.
    """

    def forward(self, *args):
        return tuple(tensor_output_leaves(super().forward(*args), warn=False))


def method_leaves(model: torch.nn.Module, method: str) -> torch.nn.Module:
    """``model`` as ``forward(tokens) -> leaves`` through ``method``: itself for ``forward``."""
    return model if method == "forward" else MethodLeaves(model, method)
