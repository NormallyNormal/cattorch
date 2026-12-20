"""Offline weight quantization used by Scratch static storage."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Literal, cast

import numpy as np
import numpy.typing as npt
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.weak import WeakIdKeyDictionary

from cattorch.config.quantization import (  # noqa: F401  (the 1.0.0 names of this module)
    HEAD_BITS,
    STORED_AS_VECTOR,
    STORED_BELOW_MINIMUM,
    STORED_OFF_GRID,
    QuantizationConfig,
    QuantizationOverride,
    QuantizationReport,
    TensorQuantizationReport,
    effective_group_size,
)
from cattorch.config.quantization import _Region
from cattorch.kernels.registry import OperatorRegistry, default_registry
from cattorch.storage.codecs import _quantize_arrays, group_scales, integer_storage_bytes
from cattorch.storage.computed_weights import (
    _LITERALS, _ComputedWeightCapture, _DerivedWeight, _computed_weight_name, _copy_positions,
    _install_computed_weights, _module_leaves, _parameter_aliases, _plain_tensors, _random_function,
    _storage_numel, _strided_view,
)


Orientation = Literal["linear", "rhs_matmul", "conv", "conv_transpose"]


@dataclass
class _ActivationStats:
    name: str
    weight: torch.Tensor
    orientation: Orientation
    hessian: torch.Tensor
    rows: int = 0


def _matrix_width(weight: torch.Tensor, orientation: str) -> int | None:
    """The input width of ``weight`` used in ``orientation``, if it can be."""
    if orientation in {"linear", "rhs_matmul"}:
        if weight.ndim != 2:
            return None
        return weight.shape[1] if orientation == "linear" else weight.shape[0]
    if weight.ndim < 3:
        return None
    kernel = math.prod(weight.shape[2:])
    return (weight.shape[1] if orientation == "conv" else weight.shape[0]) * kernel


def _logical_matrix(weight: torch.Tensor, orientation: str) -> torch.Tensor:
    """``weight`` as an output-major matrix over its inputs.

    A group of convolution kernels has a row per output channel, over its
    input channels and kernel positions in storage order.
    """
    if orientation == "linear":
        return weight
    if orientation == "rhs_matmul":
        return weight.T
    if orientation == "conv":
        return weight.reshape(weight.shape[0], -1)
    return weight.transpose(0, 1).reshape(weight.shape[1], -1)


def _physical_weight(
    matrix: torch.Tensor, weight: torch.Tensor, orientation: str,
) -> torch.Tensor:
    """Undo ``_logical_matrix`` for a matrix of ``weight``'s values."""
    if orientation == "linear":
        return matrix
    if orientation == "rhs_matmul":
        return matrix.T
    if orientation == "conv":
        return matrix.reshape(weight.shape)
    swapped = (weight.shape[1], weight.shape[0], *weight.shape[2:])
    return matrix.reshape(swapped).transpose(0, 1)


def _storage_group_width(weight: torch.Tensor, orientation: str) -> int | None:
    """The run of a logical row which storage groups together, if not all.

    Storage groups consecutive values of the kernels the compiler stores.
    A 1D or 2D convolution stores its kernels as they are: an output
    channel's fan-in, every input channel and kernel position, is
    consecutive, so groups run over it as a linear layer's do. A 3D
    convolution is lowered to a 2D one per kernel depth, and a transposed
    convolution to a plain one with its kernels flipped, so their groups
    stay within the last two kernel dimensions (the last one, in 1D), which
    every such slice keeps consecutive and a flip only reverses.
    """
    dimensions = weight.ndim - 2
    if orientation == "conv" and dimensions <= 2:
        return None
    if orientation in {"conv", "conv_transpose"}:
        return math.prod(int(size) for size in weight.shape[-min(2, dimensions):])
    return None


def _storage_key(value: torch.Tensor) -> tuple[int, int, tuple[int, ...], tuple[int, ...]]:
    return (
        value.untyped_storage().data_ptr(), int(value.storage_offset()),
        tuple(value.shape), tuple(value.stride()),
    )


class _GPTQCaptureMode(TorchDispatchMode):
    """Collect linear input covariances without depending on module structure."""

    def __init__(
        self,
        parameters: dict[int, str],
        registry: OperatorRegistry,
        *,
        collect_hessian: bool = True,
        static_storages: Iterable[int] = (),
        follow_products: bool = False,
    ):
        super().__init__()
        # Parameters, and weights computed from them (see
        # ``_ComputedWeightCapture``), by storage.
        self.parameters = parameters
        self.registry = registry
        # Symmetric quantization only needs to know how each matrix is used.
        self.collect_hessian = collect_hessian
        self.stats: dict[tuple, _ActivationStats] = {}
        # A storage known before any input arrives -> (a weak reference to
        # it, or None for the model's own tensors, the parameters whose
        # values it holds, whether it holds them unchanged). This covers
        # parameters, buffers, and what operations make from them alone.
        self.static: dict[int, tuple[StorageWeakRef | None, frozenset[int], bool]] = {
            pointer: (None, frozenset({pointer}), True) for pointer in parameters
        }
        for pointer in static_storages:
            self.static.setdefault(pointer, (None, frozenset(), True))
        # Parameters read as they are by an operation that also reads an
        # input, and parameters combined by arithmetic into another tensor
        # known at export, such as ``weight_norm``'s weight.
        self.direct_reads: set[int] = set()
        self.derivations: set[int] = set()
        # What an operation that also reads an input reads of parameters
        # other than as a matrix (see ``__torch_dispatch__``), such as a
        # table it gathers rows of: the views of their storages, by
        # ``_storage_key``, and parameters read through a tensor of its own
        # at positions not known, all of whose elements count as read.
        self.read_views: dict[tuple, torch.Tensor] = {}
        self.read_whole: set[int] = set()
        # Operands of a matrix product other than the matrices it reads.
        self.covered_views: dict[tuple, torch.Tensor] = {}
        # With ``follow_products``: each tensor computed at run time -> the
        # storages of the weights whose matrix products last computed it.
        # A product with a weight replaces its inputs' weights with its own;
        # every other operation passes on all its inputs' weights.
        self.products: WeakIdKeyDictionary | None = (
            WeakIdKeyDictionary() if follow_products else None
        )

    def _static_entry(
        self, tensor: torch.Tensor,
    ) -> tuple[StorageWeakRef | None, frozenset[int], bool] | None:
        pointer = tensor.untyped_storage().data_ptr()
        entry = self.static.get(pointer)
        if entry is not None and entry[0] is not None and entry[0].expired():
            del self.static[pointer]
            return None
        return entry

    def _track_static(self, func, target: str, args, kwargs, result) -> bool:
        """Follow which tensors are known at export, and how parameters are read.

        Export folds every operation whose inputs are all known into a
        constant, so a weight computed from parameters, as ``weight_norm``
        and ``F.linear(x, w * g)`` compute theirs, is stored as computed.
        Views, copies and concatenations keep the values they rearrange;
        any other operation computes new ones. Returns whether every input
        was known.
        """
        inputs = [
            item for item in pytree.tree_leaves((args, kwargs))
            if isinstance(item, torch.Tensor)
        ]
        outputs = [
            item for item in pytree.tree_leaves(result) if isinstance(item, torch.Tensor)
        ]
        if target in _LITERALS:
            # ``torch.tensor(0.5)``: a literal, as constant as a factory's.
            inputs = []
        entries = [self._static_entry(item) for item in inputs]
        input_storages = {item.untyped_storage().data_ptr() for item in inputs}
        mutable = bool(func._schema.is_mutable)
        known = [entry for entry in entries if entry is not None]
        if len(known) == len(entries) and (entries or not _random_function(target)):
            parameters = frozenset().union(*(entry[1] for entry in known))
            aliasing = any(
                item.untyped_storage().data_ptr() in input_storages for item in outputs
            )
            unchanged = (
                bool(known) and (target in _REARRANGEMENTS or aliasing)
                and all(entry[2] for entry in known)
            )
            if not unchanged:
                for entry in known:
                    if entry[2]:
                        self.derivations.update(entry[1])
            for item in outputs:
                pointer = item.untyped_storage().data_ptr()
                if pointer in self.parameters or (pointer in input_storages and not mutable):
                    continue
                self.static[pointer] = (
                    StorageWeakRef(item.untyped_storage()), parameters, unchanged,
                )
            return True
        for entry in known:
            if entry[2]:
                self.direct_reads.update(entry[1])
        if mutable:
            # A known tensor written with input values is no longer known.
            for item in inputs:
                pointer = item.untyped_storage().data_ptr()
                if pointer not in self.parameters:
                    self.static.pop(pointer, None)
        return False

    def _parameter_name(self, weight: torch.Tensor) -> str | None:
        return self.parameters.get(weight.untyped_storage().data_ptr())

    def add_computed(self, tensor: torch.Tensor, name: str, sources: Iterable[int]) -> None:
        """Follow a weight computed from the parameters at ``sources`` as one
        of its own: they are its ingredients, and reading it reads only it."""
        pointer = tensor.untyped_storage().data_ptr()
        self.parameters[pointer] = name
        self.static[pointer] = (
            StorageWeakRef(tensor.untyped_storage()), frozenset({pointer}), True,
        )
        self.derivations.update(sources)

    def remove_computed(self, tensor: torch.Tensor) -> None:
        self.parameters.pop(tensor.untyped_storage().data_ptr(), None)

    def _parameter_view(self, tensor: torch.Tensor) -> torch.Tensor | None:
        """``tensor`` if it is a view of a parameter or computed weight.

        A copy the model makes of a weight before using it, as in
        ``F.linear(x, weight.t().contiguous())``, is a computed weight too.
        """
        return tensor if tensor.untyped_storage().data_ptr() in self.parameters else None

    def _record(self, value: torch.Tensor, weight: torch.Tensor, orientation: str) -> None:
        if not value.is_floating_point() or not weight.is_floating_point():
            return
        name = self._parameter_name(weight)
        width = _matrix_width(weight, orientation)
        if name is None or not width:
            return
        # A Hessian is width x width doubles: past a bound, the matrix
        # falls back to symmetric quantization rather than build it.
        collect = self.collect_hessian and width <= _GPTQ_MAX_WIDTH
        slices: Iterable[torch.Tensor] = ()
        if orientation in {"conv", "conv_transpose"}:
            # Windows ``[batch, *positions, channels, *kernel]``: only GPTQ
            # reads them. They are copied a few rows of positions at a time,
            # so the copies stay far smaller than every window at once.
            trailing = weight.ndim - 1
            if value.ndim <= trailing or math.prod(value.shape[-trailing:]) != width:
                return
            windows = value.detach()
            leading = windows.shape[:-trailing]
            rows_seen = math.prod(leading)
            if collect:
                if len(leading) == 1:
                    windows, leading = windows.unsqueeze(1), (1, *leading)
                per_position = math.prod(leading[2:]) * width
                step = max(1, _WINDOW_CHUNK_VALUES // max(1, per_position))
                slices = (
                    windows[batch, start:start + step].reshape(-1, width)
                    for batch in range(leading[0])
                    for start in range(0, leading[1], step)
                )
        elif value.shape[-1] != width:
            return
        else:
            if collect:
                slices = (value.detach().reshape(-1, width),)
            rows_seen = int(value.numel()) // width
        if rows_seen == 0:
            return
        key = (*_storage_key(weight), orientation)
        stat = self.stats.get(key)
        if stat is None:
            suffix = ""
            if weight.storage_offset() or weight.numel() != weight.untyped_storage().nbytes() // weight.element_size():
                suffix = f"[offset={weight.storage_offset()},shape={tuple(weight.shape)}]"
            stat = _ActivationStats(
                name=f"{name}{suffix}",
                weight=weight.detach(),
                orientation=orientation,  # type: ignore[arg-type]
                hessian=(
                    torch.zeros((width, width), dtype=torch.float64)
                    if collect else torch.empty(0)
                ),
            )
            self.stats[key] = stat
        if collect:
            for rows in slices:
                rows = rows.to(device="cpu", dtype=torch.float64)
                if not bool(torch.isfinite(rows).all()):
                    raise ValueError(
                        f"GPTQ calibration for {name!r} contains nonfinite activations"
                    )
                stat.hessian.addmm_(rows.T, rows)
        stat.rows += rows_seen

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        target = str(func)
        # Observer formulas are eager analysis, not additional model
        # operations. Disable dispatch so semantic observers can reconstruct
        # selected-expert activations without recursively observing themselves.
        with torch._C._DisableTorchDispatch():
            observations = self.registry.observe(target, func, args, kwargs, result)
            inputs = [
                (item, self._static_entry(item)) for item in pytree.tree_leaves((args, kwargs))
                if isinstance(item, torch.Tensor) and item.is_floating_point()
            ]
            # An operation on known tensors alone is folded at export: it
            # computes another weight, and reads no matrix at run time.
            folded = self._track_static(func, target, args, kwargs, result)
            views = [
                (value, self._parameter_view(weight), orientation)
                for value, weight, orientation in observations
                if isinstance(value, torch.Tensor) and isinstance(weight, torch.Tensor)
                and not folded
            ]
            if not folded:
                self._record_reads(inputs, observations)
        for value, view, orientation in views:
            if view is not None:
                self._record(value, view, orientation)
        if self.products is not None:
            self._follow_products(args, kwargs, result, views)
        return result

    def _record_reads(self, inputs, observations) -> None:
        """Record what an operation that also reads an input reads of
        parameters, other than the matrices ``observations`` say it reads.

        Export stores each tensor known before any input arrives that such
        an operation reads, as it is, so a view of a parameter, such as a
        table gathered by token, is stored as that view.
        """
        matrices: dict[int, set[tuple]] = {}
        for _, weight, _ in observations:
            if isinstance(weight, torch.Tensor):
                matrices.setdefault(weight.untyped_storage().data_ptr(), set()).add(
                    _storage_key(weight),
                )
        for item, entry in inputs:
            # Only values the operation reads unchanged: a weight computed
            # from parameters is followed as a weight of its own.
            if entry is None or not entry[2]:
                continue
            pointer = item.untyped_storage().data_ptr()
            if pointer not in self.parameters:
                self.read_whole.update(entry[1])
            elif pointer not in matrices:
                self.read_views.setdefault(_storage_key(item), item.detach())
            elif _storage_key(item) not in matrices[pointer]:
                # An operand some of whose matrices the operation reads, such
                # as an expert bank, which export stores whole.
                self.covered_views.setdefault(_storage_key(item), item.detach())

    def _follow_products(self, args, kwargs, result, views) -> None:
        products = self.products
        assert products is not None
        weights = frozenset(
            view.untyped_storage().data_ptr() for _, view, _ in views if view is not None
        )
        if not weights:
            weights = frozenset().union(*(
                products.get(item, frozenset())
                for item in pytree.tree_leaves((args, kwargs))
                if isinstance(item, torch.Tensor)
            ))
        if not weights:
            return
        for item in pytree.tree_leaves(result):
            if isinstance(item, torch.Tensor):
                products[item] = weights

    def last_products(self, output) -> frozenset[int]:
        """The storages of the weights whose matrix products last computed
        ``output``: of the output head, when ``output`` is the logits."""
        assert self.products is not None
        if not isinstance(output, torch.Tensor):
            return frozenset()
        return self.products.get(output, frozenset())


# Operations, besides views, whose results only rearrange, repeat or convert
# their inputs' values: a parameter read through them is read as it is.
_REARRANGEMENTS = frozenset({
    "aten.clone.default", "aten.contiguous.default", "aten._to_copy.default",
    "aten.to.dtype", "aten.to.dtype_layout", "aten.to.device", "aten.to.other",
    "aten.cat.default", "aten.stack.default", "aten.index_select.default",
    "aten.index.Tensor", "aten.flip.default", "aten.roll.default",
    "aten.repeat.default", "aten.repeat_interleave.self_Tensor",
    "aten.repeat_interleave.self_int", "aten.constant_pad_nd.default",
    "aten.lift_fresh_copy.default", "aten.copy.default", "aten.copy_.default",
    "aten.permute_copy.default", "aten.t_copy.default", "aten.transpose_copy.int",
    "aten.view_copy.default", "aten.slice_copy.Tensor", "aten.select_copy.int",
    "aten.expand_copy.default", "aten.unsqueeze_copy.default",
    "aten.squeeze_copy.dim", "aten.split_with_sizes_copy.default",
    "aten.unbind_copy.int", "aten.alias_copy.default", "aten.narrow_copy.default",
    "aten._unsafe_view.default",
})


def _check_calibration_item(
    batch: tuple[torch.Tensor, ...], example: tuple[torch.Tensor, ...], index: int, name: str,
) -> None:
    """Reject a calibration item the model can't be called with as it is
    called with ``example``: another number of tensors, another number of
    dimensions, or values of another kind."""

    def kind(value: torch.Tensor) -> str:
        return (
            "floating-point" if value.is_floating_point()
            else "complex" if value.is_complex()
            else "boolean" if value.dtype == torch.bool else "integer"
        )

    def shapes(values) -> str:
        return ", ".join(
            f"{tuple(value.shape)} {str(value.dtype).removeprefix('torch.')}" for value in values
        )

    problem = None
    if len(batch) != len(example):
        problem = f"{len(batch)} tensors, not {len(example)}"
    else:
        for position, (value, expected) in enumerate(zip(batch, example)):
            if value.ndim != expected.ndim:
                problem = (
                    f"input {position} has {value.ndim} dimensions, not {expected.ndim}"
                )
            elif kind(value) != kind(expected):
                problem = f"input {position} is {kind(value)}, not {kind(expected)}"
            if problem is not None:
                break
    if problem is not None:
        raise ValueError(
            f"{name}[{index}] (inputs {shapes(batch)}) doesn't match the example inputs "
            f"({shapes(example)}): {problem}"
        )


def _normalize_batch(batch) -> tuple[torch.Tensor, ...]:
    if isinstance(batch, torch.Tensor):
        return (batch,)
    if isinstance(batch, tuple) and batch and all(isinstance(item, torch.Tensor) for item in batch):
        return batch
    raise TypeError(
        "each calibration item must be a Tensor or a nonempty tuple of Tensors"
    )


def _symmetric_matrix(
    matrix: torch.Tensor, config: QuantizationConfig, group_width: int | None = None,
) -> tuple[torch.Tensor, int, np.ndarray]:
    """Quantize an output-major matrix in groups along its rows.

    ``group_width`` is a run of each row that groups must not cross, when
    storage groups less than a whole row together. Returns the
    reconstructed matrix, the group size, and how often each code occurs
    (index 0 is the most negative), which decides what storage would cost.
    """
    width = matrix.shape[1] if group_width is None else group_width
    group = effective_group_size(width, config.group_size)
    source = matrix.detach().cpu()
    # Rows hold whole groups, so a few rows at a time quantize exactly as the
    # whole matrix does, without float64 temporaries the size of a large
    # embedding. Check finiteness first, as one pass over everything would.
    if not bool(torch.isfinite(source).all()):
        raise ValueError("integer weight quantization requires finite values")
    maximum_code = (1 << (config.bits - 1)) - 1
    counts: npt.NDArray[np.int64] = np.zeros(2 * maximum_code + 1, dtype=np.int64)
    reconstructed = torch.empty(source.shape, dtype=matrix.dtype)
    row_values = max(1, source[:1].numel())
    step = max(1, _SYMMETRIC_CHUNK_VALUES // row_values)
    for start in range(0, source.shape[0], step):
        rows = source[start:start + step]
        codes, scales = _quantize_arrays(
            rows.double().reshape(-1).numpy(),
            config.precision,
            group,
            config.scale_precision,
        )
        counts += np.bincount(codes + maximum_code, minlength=counts.size)
        values = torch.from_numpy(codes * np.repeat(scales, group)[:codes.size])
        reconstructed[start:start + step] = values.to(matrix.dtype).reshape(rows.shape)
    return reconstructed.to(device=matrix.device), group, counts


# Why a GPTQ config quantizes a weight symmetrically that no matrix product
# reads with activations GPTQ could calibrate it with.
_NO_STATISTICS = "no compatible linear activation statistics"


@dataclass(frozen=True)
class _Quantized:
    """One matrix region's quantization: ``reconstructed`` is ``None`` when
    it stays float16 (``method`` ``"float16"``), and ``reason`` says why
    GPTQ wasn't used or why integers weren't."""

    reconstructed: torch.Tensor | None
    group: int | None
    method: Literal["gptq", "symmetric", "float16"]
    reason: str | None = None


def _float16_reason(
    config: QuantizationConfig, group: int, values: int, counts: np.ndarray | None = None,
    groups: int | None = None,
) -> str | None:
    """Why storing ``values`` in integers would not be smaller than float16.

    The cost is the storage codec's own (see ``integer_storage_bytes``):
    packed codes and a scale per group, ``groups`` of them if given. For
    int4 the Huffman stream depends on the codes, ``counts``; without them
    a lower bound, one bit per value, is used. ``None`` means integers are
    smaller.
    """
    if not values:
        return None
    if counts is None:
        if config.precision == "int4":
            counts = np.zeros(15, dtype=np.int64)
            counts[7] = values
        else:
            counts = np.array([values])
    stored = integer_storage_bytes(
        counts, config.precision, group, config.scale_precision, groups=groups,
    )
    if stored < 2 * values:
        return None
    scale_bits = 32 if config.scale_precision == "float32" else 16
    return (
        f"int{config.bits} storage would take {stored * 8 / values:.3g} bits per value "
        f"(groups of {group}, each with a {scale_bits}-bit scale), no fewer than float16's 16"
    )


def _quantize_matrix(
    logical: torch.Tensor,
    config: QuantizationConfig,
    group_width: int | None = None,
    stat: _ActivationStats | None = None,
) -> _Quantized:
    """Quantize an output-major matrix, with GPTQ when ``stat`` is given.

    A matrix whose integer storage would not be smaller than float16, such
    as one with a scale for every value, is left as it is.
    """
    width = logical.shape[1]
    group = effective_group_size(width if group_width is None else group_width, config.group_size)
    values = logical.numel()
    reason = _float16_reason(config, group, values)
    if reason is not None:
        return _Quantized(None, group, "float16", reason)
    method: Literal["gptq", "symmetric"] = "symmetric"
    reconstructed = None
    if stat is not None:
        method = "gptq"
        if stat.hessian.numel() == 0:
            method = "symmetric"
            reason = (
                f"input width {width} is above {_GPTQ_MAX_WIDTH}; its GPTQ "
                f"Hessian would take {width * width * 8 / 2**30:.1f} GiB"
            )
        elif stat.rows < config.min_calibration_rows:
            method = "symmetric"
            reason = (
                f"only {stat.rows} calibration rows; "
                f"requires {config.min_calibration_rows}"
            )
        if method == "gptq":
            try:
                reconstructed, group = _gptq_matrix(logical, stat.hessian, config, group_width)
                # GPTQ fixes each group's scale before error feedback
                # changes the group's later columns, so a group can end
                # up without a largest code. Rounding through the
                # storage codec, whose scale rule is a fixed point,
                # puts every group on the grid storage reproduces.
                reconstructed, group, counts = _symmetric_matrix(
                    reconstructed, config, group_width,
                )
            except ValueError as error:
                method = "symmetric"
                reason = str(error)
                reconstructed = None
    if reconstructed is None:
        reconstructed, group, counts = _symmetric_matrix(logical, config, group_width)
    late = _float16_reason(config, group, values, counts)
    if late is not None:
        return _Quantized(None, group, "float16", late)
    return _Quantized(reconstructed, group, method, reason)


# The widest input GPTQ builds a Hessian for: 8192 x 8192 doubles are 512 MiB.
_GPTQ_MAX_WIDTH = 8192
# Values quantized per step by _symmetric_matrix.
_SYMMETRIC_CHUNK_VALUES = 1 << 21
# Convolution window values copied per step by GPTQ calibration.
_WINDOW_CHUNK_VALUES = 1 << 20


def _gptq_matrix(
    matrix: torch.Tensor,
    hessian: torch.Tensor,
    config: QuantizationConfig,
    group_width: int | None = None,
) -> tuple[torch.Tensor, int]:
    """Quantize one output-major matrix with blocked GPTQ error feedback.

    ``group_width`` is as for ``_symmetric_matrix``.
    """
    original_device = matrix.device
    original_dtype = matrix.dtype
    work = matrix.detach().to(device="cpu", dtype=torch.float64).clone()
    if not bool(torch.isfinite(work).all()):
        raise ValueError("GPTQ requires finite matrix weights")
    width = work.shape[1]
    group = effective_group_size(
        width if group_width is None else group_width, config.group_size,
    )
    hessian = hessian.clone()
    diagonal = torch.diag(hessian)
    damp = float(config.damp_percent) * float(diagonal.mean())
    if not math.isfinite(damp) or damp <= 0:
        raise ValueError("GPTQ calibration Hessian has no usable diagonal")
    indices = torch.arange(width)
    hessian[indices, indices] += damp
    # On one thread: torch's thread pool makes these factorizations ten
    # times slower on a busy machine, and gains little on an idle one.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        chol = torch.linalg.cholesky(hessian)
        inverse = torch.cholesky_inverse(chol)
        inverse_factor = torch.linalg.cholesky(inverse, upper=True)
    except torch.linalg.LinAlgError as error:
        raise ValueError("GPTQ calibration Hessian is not positive definite") from error
    finally:
        torch.set_num_threads(threads)

    qmax = (1 << (config.bits - 1)) - 1
    # NumPy rather than torch for the many small per-column steps: torch's
    # thread pool makes each one far slower on a busy machine.
    values = work.numpy()
    factor = inverse_factor.numpy()
    result = np.empty_like(values)
    # Lazy batch updates (GPTQ, Frantar et al. 2022, section 3): error
    # feedback within a block of columns is applied column by column, and
    # to the columns after the block once, as one matrix product. Blocks
    # hold whole groups, so each group's scale is chosen from its columns
    # with every earlier column's feedback applied, as without blocking.
    # Rows are quantized independently, so a few at a time keep each
    # block's working set in cache, as for an output head of 50,000 rows.
    block = max(group, config.block_size - config.block_size % group)
    row_step = max(1, _GPTQ_CHUNK_VALUES // block)
    for row_start in range(0, values.shape[0], row_step):
        rows = slice(row_start, row_start + row_step)
        for block_start in range(0, width, block):
            block_end = min(width, block_start + block)
            count = block_end - block_start
            columns = values[rows, block_start:block_end].copy()
            errors = np.empty_like(columns)
            local = factor[block_start:block_end, block_start:block_end]
            scales = np.ones(columns.shape[0])
            for index in range(count):
                if index % group == 0:
                    # Storage's own scale rule: a group whose largest code
                    # stays the largest after error feedback is stored
                    # exactly as chosen.
                    scales = group_scales(
                        np.abs(columns[:, index:index + group]).max(axis=1), qmax,
                        config.scale_precision,
                    )
                    if not np.isfinite(scales).all():
                        raise ValueError(
                            "GPTQ scale is outside the selected scale precision"
                        )
                column = columns[:, index]
                quantized = np.clip(np.rint(column / scales), -qmax, qmax) * scales
                result[rows, block_start + index] = quantized
                feedback = (column - quantized) / local[index, index]
                errors[:, index] = feedback
                if index + 1 < count:
                    columns[:, index + 1:] -= np.outer(feedback, local[index, index + 1:])
            if block_end < width:
                values[rows, block_end:] -= errors @ factor[block_start:block_end, block_end:]
    return (
        torch.from_numpy(result).to(device=original_device, dtype=original_dtype), group,
    )


# Values of one block GPTQ works on at a time: 2 MiB of doubles.
_GPTQ_CHUNK_VALUES = 1 << 18


def expert_bank_effective_ndims(model: torch.nn.Module) -> dict[int, int]:
    """Map each ExpertFamily bank's storage to the rank of one expert's tensor.

    A bank of expert biases is stored as ``[experts, hidden]`` but is a vector
    per expert, so storage treats it like any other bias.
    """
    effective_ndims: dict[int, int] = {}
    from cattorch.models.experts import ExpertFamily
    for module in model.modules():
        if not isinstance(module, ExpertFamily):
            continue
        template_state = {}
        template_state.update(dict(
            module.template.named_parameters(remove_duplicate=False),
        ))
        template_state.update(dict(
            module.template.named_buffers(remove_duplicate=False),
        ))
        seen_locations = set()
        for name in module._state_order:
            location = module._bank_names[name]
            if location in seen_locations:
                continue
            seen_locations.add(location)
            bank = module._bank(name)
            effective_ndims[bank.untyped_storage().data_ptr()] = template_state[name].ndim
    return effective_ndims


def _is_weight_matrix(value: torch.Tensor, effective_ndim: int) -> bool:
    """Whether a parameter is a matrix, rather than a vector such as a bias.

    A parameter is a matrix when at least two of its dimensions (for an
    expert bank, of one expert's tensor) are larger than one. Biases,
    normalization weights, ``nn.MultiheadAttention``'s ``(1, 1, E)``
    ``bias_k`` and ``(N, 1)`` gains are vectors.
    """
    shape = value.shape[value.ndim - effective_ndim:] if effective_ndim else ()
    return sum(1 for size in shape if size > 1) >= 2


def _canonical_spec(value: torch.Tensor) -> tuple:
    """The storage elements ``value`` reads, as offset, shape and strides."""
    return (
        int(value.storage_offset()), tuple(value.shape),
        tuple(0 if size == 1 else int(stride) for size, stride in zip(value.shape, value.stride())),
    )


def _view_mask(
    numel: int, views: Iterable[tuple[int, tuple[int, ...], tuple[int, ...]]],
) -> torch.Tensor:
    """A storage-sized mask of the elements the ``views`` read."""
    mask = torch.zeros(numel, dtype=torch.bool)
    for offset, shape, stride in views:
        mask.as_strided(shape, stride, offset).fill_(True)
    return mask


def _region_masks(regions: Iterable[_Region]) -> dict[int, torch.Tensor]:
    """Each region's storage mask, by report entry."""
    masks: dict[int, torch.Tensor] = {}
    taken: dict[int, torch.Tensor] = {}
    ordered = sorted(regions, key=lambda region: region.remaining)
    for region in ordered:
        mask = _view_mask(region.numel, region.views)
        if region.remaining:
            mask &= ~taken.get(region.pointer, torch.zeros_like(mask))
        else:
            previous = taken.get(region.pointer)
            taken[region.pointer] = mask.clone() if previous is None else previous | mask
        masks[region.entry] = mask
    return masks


@dataclass
class _Use:
    """One matrix region of a parameter, with every use that reads it so.

    ``observed`` is false for a region only read other than by a matrix
    product, which has no activation statistics.
    """

    stat: _ActivationStats
    logical: torch.Tensor
    group_width: int | None
    mask: torch.Tensor
    observed: bool = True


def _quantize_remaining(
    parameter: torch.Tensor, mask: torch.Tensor, config: QuantizationConfig,
) -> _Quantized:
    """Quantize the masked elements of ``parameter`` along its last dimension.

    Groups run along rows as storage reads a parameter. A group only part of
    which is masked is quantized over its masked elements alone: the rest
    already belong to a region quantized in another layout. Elements whose
    integer storage would not be smaller than float16 are left as they are.
    """
    width = int(parameter.shape[-1])
    group = effective_group_size(width, config.group_size)
    rows = parameter.detach().reshape(-1, width)
    selected = mask.as_strided(
        parameter.shape, parameter.stride(), parameter.storage_offset(),
    ).reshape(-1, width)
    grouped = rows.reshape(-1, group)
    chosen = selected.reshape(-1, group)
    full = chosen.all(dim=1)
    partial = chosen.any(dim=1) & ~full
    if not bool(torch.isfinite(rows[selected]).all()):
        raise ValueError("integer weight quantization requires finite values")
    maximum_code = (1 << (config.bits - 1)) - 1
    counts: npt.NDArray[np.int64] = np.zeros(2 * maximum_code + 1, dtype=np.int64)
    result = grouped.clone()
    if bool(full.any()):
        values = grouped[full]
        codes, scales = _quantize_arrays(
            values.double().reshape(-1).numpy(), config.precision, group,
            config.scale_precision,
        )
        counts += np.bincount(codes + maximum_code, minlength=counts.size)
        result[full] = torch.from_numpy(
            codes * np.repeat(scales, group),
        ).to(parameter.dtype).reshape(values.shape)
    for index in torch.nonzero(partial).flatten().tolist():
        keep = chosen[index]
        values = grouped[index][keep]
        codes, scales = _quantize_arrays(
            values.double().numpy(), config.precision, values.numel(), config.scale_precision,
        )
        counts += np.bincount(codes + maximum_code, minlength=counts.size)
        result[index, keep] = torch.from_numpy(codes * scales[0]).to(parameter.dtype)
    group_count = int(full.sum()) + int(partial.sum())
    reason = _float16_reason(config, group, int(counts.sum()), counts, groups=group_count)
    if reason is not None:
        return _Quantized(None, group, "float16", reason)
    parameter.copy_(result.reshape(parameter.shape))
    return _Quantized(parameter, None if bool(partial.any()) else group, "symmetric")


def _unwrapped(model: torch.nn.Module) -> torch.nn.Module:
    """The caller's model inside an export's method wrapper, for its names."""
    if type(model).__name__ in {"MethodModule", "MethodLeaves"}:
        return getattr(model, "model", model)
    return model


def _resolve_override_keys(
    config: QuantizationConfig,
    all_names: dict[int, list[str]],
    replaced: dict[str, tuple[str, str | None]],
) -> tuple[QuantizationConfig, dict[str, str]]:
    """``config`` with override keys that name the caller's own parameters
    resolved against the transformed model export quantizes, and the
    caller's key of each resolved one.

    ``replaced`` maps each module a transform replaced to how: fast mode's
    low-rank factorization (``("factorized", None)``), whose factors keep
    the module's path and take its overrides, or BatchNorm folding
    (``("folded", layer)``), which merges the BatchNorm into its layer.
    """
    names = {name for found in all_names.values() for name in found}
    overrides = dict(cast(dict, config.overrides))
    user_keys: dict[str, str] = {}
    for key, override in cast(dict, config.overrides).items():
        if any(name == key or name.startswith(f"{key}.") for name in names):
            continue
        for path, (how, layer) in replaced.items():
            if key != path and not key.startswith(f"{path}."):
                continue
            if how == "folded":
                raise ValueError(
                    f"quantization override key {key!r} names a BatchNorm that export "
                    f"folds into the layer before it, {layer!r}; override {layer!r} instead"
                )
            # A factorized parameter's factors: the parameters under the
            # module with its last name, as `a.weight` selects `a.0.weight`
            # and `a.1.weight`.
            attribute = key[len(path) + 1:].rsplit(".", 1)[-1]
            factors = sorted(
                name for name in names
                if name.startswith(f"{path}.") and name.rsplit(".", 1)[-1] == attribute
            )
            if factors:
                del overrides[key]
                for name in factors:
                    overrides.setdefault(name, override)
                    user_keys[name] = key
            break
    if not user_keys:
        return config, {}
    return replace(config, overrides=overrides), user_keys


def _check_override_keys(
    config: QuantizationConfig, all_names: dict[int, list[str]], aliases: Iterable[str] = (),
) -> None:
    """Reject override keys that select no parameter."""
    names = {name for found in all_names.values() for name in found} | set(aliases)
    unknown = sorted(
        key for key in config.overrides
        if not any(name == key or name.startswith(f"{key}.") for name in names)
    )
    if unknown:
        raise ValueError(
            f"unknown quantization override key(s) {', '.join(map(repr, unknown))}: "
            "each must be a module path or parameter name of the model, as "
            "named_parameters() spells it"
        )


def _named(name: str, quantize):
    """Call ``quantize``, naming the parameter in its value errors."""
    try:
        return quantize()
    except ValueError as error:
        raise ValueError(f"{error} (parameter {name!r})") from error


def quantize_model(
    model: torch.nn.Module,
    config: QuantizationConfig,
    calibration_inputs: Iterable | None,
    *,
    orientation_inputs: Iterable | None = None,
    call_kwargs: dict | None = None,
    _registry: OperatorRegistry | None = None,
    _calibration_name: str = "calibration",
    _names_from: torch.nn.Module | None = None,
    _logits_of: Callable[[Any], torch.Tensor] | None = None,
) -> QuantizationReport:
    """Quantize eligible weights in-place and return a structured report.

    This is an internal export step. ``transpile`` deep-copies the model before
    calling it, so caller-owned parameters are never modified.

    Symmetric quantization runs the model once on ``orientation_inputs`` to see
    how each matrix is read: as a linear weight, on the right of a matmul,
    or as convolution kernels. Each region of a parameter that a use reads
    is quantized once, grouped over the inputs of that use, the layout
    Scratch storage uses for it; a matrix read other than by a matrix
    product, such as a gathered table, is read grouped along its rows.
    Elements read only in other ways, such as the experts of a bank read
    whole, are grouped along the parameter's last dimension, and elements
    no observed call reads, which export doesn't store, are left as they
    are and not reported. Without observation, matrices keep their stored
    orientation.
    ``call_kwargs`` are passed to every observed model call.
    ``_calibration_name`` is the caller's name for ``calibration_inputs``,
    for its errors. ``_names_from`` is the module whose parameter names the
    report uses, when ``model`` wraps it.

    A generation export passes ``_logits_of``, which picks the logits from
    the model's output. The weights of the last matrix products that
    compute them on every observed call form the output head, which takes
    ``config.head_bits``.
    """
    effective_ndims = expert_bank_effective_ndims(model)

    def effective_ndim(value: torch.Tensor) -> int:
        return effective_ndims.get(value.untyped_storage().data_ptr(), value.ndim)

    # Every name of every parameter, as the caller's model spells it: tied
    # weights have several, and overrides may select any of them.
    names_module = _names_from if _names_from is not None else _unwrapped(model)
    all_names: dict[int, list[str]] = {}
    for name, parameter in names_module.named_parameters(remove_duplicate=False):
        all_names.setdefault(parameter.untyped_storage().data_ptr(), []).append(name)
    parameters_by_storage: dict[int, str] = {}
    base_parameters: dict[int, tuple[str, torch.Tensor]] = {}
    for name, parameter in model.named_parameters():
        pointer = parameter.untyped_storage().data_ptr()
        names = all_names.setdefault(pointer, [name])
        parameters_by_storage.setdefault(pointer, names[0])
        base_parameters.setdefault(pointer, (names[0], parameter))
    config, user_keys = _resolve_override_keys(
        config, all_names, getattr(names_module, "_cattorch_replaced_modules", {}),
    )
    _check_override_keys(config, all_names, _parameter_aliases(names_module))

    registry = _registry or default_registry()
    observing = config.method == "gptq" or orientation_inputs is not None
    if observing:
        from cattorch.capture.frontend import capture_model
        for family in registry.expert_families.values():
            object.__setattr__(
                family, "_gptq_captured_template",
                capture_model(
                    family.template, (family.example_input,),
                ),
            )
    capture = _GPTQCaptureMode(
        parameters_by_storage, registry,
        collect_hessian=config.method == "gptq",
        static_storages=[
            tensor.untyped_storage().data_ptr()
            for tensor in (*model.buffers(), *(value for _, value in _plain_tensors(model)))
        ],
        follow_products=_logits_of is not None and observing,
    )
    # The storages of the output head's weights.
    head: set[int] = set()
    # Weights computed from parameters, by storage, with their name and the
    # names of the parameters they are computed from.
    computed: dict[int, tuple[_DerivedWeight, str, tuple[str, ...]]] = {}

    def computed_weight(weight: _DerivedWeight) -> None:
        pointer = weight.tensor.untyped_storage().data_ptr()
        sources = tuple(sorted({
            all_names[source][0] for source in weight.sources if source in all_names
        }))
        name = _computed_weight_name(names_module, weight, list(sources))
        # A copy of a parameter is reported as the parameter.
        computed[pointer] = (weight, name, () if name in sources else sources)
        capture.add_computed(weight.tensor, name, weight.sources)

    def written_weight(weight: _DerivedWeight) -> None:
        pointer = weight.tensor.untyped_storage().data_ptr()
        computed.pop(pointer, None)
        capture.remove_computed(weight.tensor)

    computed_capture = _ComputedWeightCapture(
        model, names_module, computed_weight, written_weight,
    )
    batches = 0
    if config.method == "gptq":
        if calibration_inputs is None:
            raise ValueError(f"GPTQ requires nonempty {_calibration_name}")
        observed_inputs = calibration_inputs
    elif calibration_inputs is not None:
        raise ValueError(f"{_calibration_name}= is only used by GPTQ quantization")
    else:
        observed_inputs = orientation_inputs or ()
    if observing:
        from cattorch.models.experts import _expert_family_context
        with (
            torch.inference_mode(), _expert_family_context(registry.expert_families),
            capture, computed_capture,
        ):
            # Each calibration item is checked against the example inputs.
            examples = list(orientation_inputs or ()) if config.method == "gptq" else []
            example = _normalize_batch(examples[0]) if len(examples) == 1 else None
            for raw_batch in observed_inputs:
                batch = _normalize_batch(raw_batch)
                if example is not None:
                    _check_calibration_item(batch, example, batches, _calibration_name)
                try:
                    output = model(*batch, **(call_kwargs or {}))
                except (RuntimeError, IndexError, ValueError, TypeError) as error:
                    if config.method != "gptq":
                        raise
                    shapes = ", ".join(
                        f"{tuple(item.shape)} {str(item.dtype).removeprefix('torch.')}"
                        for item in batch
                    )
                    raise ValueError(
                        f"the model failed on {_calibration_name}[{batches}] "
                        f"(inputs {shapes}): {error}"
                    ) from error
                if capture.products is not None:
                    assert _logits_of is not None
                    head |= capture.last_products(_logits_of(output))
                batches += 1
        if config.method == "gptq" and batches == 0:
            raise ValueError(f"GPTQ requires nonempty {_calibration_name}")
        if config.method == "symmetric":
            batches = 0

    # The lists export stores of what each observed use reads, as the
    # model's tensors hold them (see ``QuantizationReport._reads``).
    stored_reads: list[tuple] = []
    for stat in capture.stats.values():
        if stat.orientation in {"linear", "rhs_matmul"} and stat.weight.ndim == 2:
            stored_reads.append((*_storage_key(stat.weight), stat.orientation == "rhs_matmul"))
    stored_reads.extend((*key, False) for key in capture.read_views)
    reports: list[TensorQuantizationReport] = []
    regions: list[_Region] = []
    gptq = config.method == "gptq"
    total_rows = sum(stat.rows for stat in capture.stats.values()) if gptq else 0
    settings_by_storage = {
        pointer: (config._head_settings if pointer in head else config._settings)(
            all_names[pointer],
        )
        for pointer in base_parameters
    }
    # A copy of one parameter, as ``F.linear(x, w.t().contiguous())`` or
    # ``x @ w.clone()`` reads, is the parameter read in another layout: its
    # uses are uses of the parameter, so the parameter is quantized once for
    # all of them, and the copy then holds the parameter's quantized values.
    leaves = dict(_module_leaves(model))
    copies: dict[int, tuple[_DerivedWeight, int, torch.Tensor]] = {}
    for pointer, (weight, _, _) in list(computed.items()):
        found = _copy_positions(weight, leaves, base_parameters)
        if found is not None:
            copies[pointer] = (weight, *found)
            del computed[pointer]
            if pointer in head and found[0] not in head:
                # The output head read through a copy is the parameter.
                head.add(found[0])
                settings_by_storage[found[0]] = config._head_settings(all_names[found[0]])
    if copies:
        stats: dict[tuple, _ActivationStats] = {}
        for key, stat in capture.stats.items():
            copied = copies.get(stat.weight.untyped_storage().data_ptr())
            view = None if copied is None else _strided_view(copied[2].as_strided(
                stat.weight.shape, stat.weight.stride(), stat.weight.storage_offset(),
            ))
            if copied is not None and view is not None:
                name, parameter = base_parameters[copied[1]]
                offset, shape, strides = view
                weight = parameter.detach().as_strided(shape, strides, offset)
                suffix = ""
                if offset or weight.numel() != _storage_numel(parameter):
                    suffix = f"[offset={offset},shape={shape}]"
                stat = replace(stat, name=f"{name}{suffix}", weight=weight)
                key = (*_storage_key(weight), stat.orientation)
                previous = stats.get(key)
                if previous is not None:
                    if previous.hessian.numel():
                        previous.hessian = previous.hessian + stat.hessian
                    previous.rows += stat.rows
                    continue
            stats[key] = stat
        capture.stats = stats
        # So are its other reads, such as rows gathered from it.
        def parameter_views(views: dict[tuple, torch.Tensor]) -> dict[tuple, torch.Tensor]:
            found_views: dict[tuple, torch.Tensor] = {}
            for key, view in views.items():
                copied = copies.get(view.untyped_storage().data_ptr())
                if copied is None:
                    found_views[key] = view
                    continue
                found = _strided_view(copied[2].as_strided(
                    view.shape, view.stride(), view.storage_offset(),
                ))
                if found is None:
                    capture.read_whole.add(copied[1])
                    continue
                offset, shape, strides = found
                weight = base_parameters[copied[1]][1].detach().as_strided(
                    shape, strides, offset,
                )
                found_views.setdefault(_storage_key(weight), weight)
            return found_views

        capture.read_views = parameter_views(capture.read_views)
        capture.covered_views = parameter_views(capture.covered_views)
    # A computed weight read as a matrix is quantized like a parameter, and
    # takes the settings of the parameters it is computed from.
    read = {stat.weight.untyped_storage().data_ptr() for stat in capture.stats.values()}
    computed = {
        pointer: entry for pointer, entry in computed.items()
        if pointer in read and entry[0].owner is not None
    }
    sources_by_storage: dict[int, tuple[str, ...]] = {}
    for pointer, (weight, name, sources) in computed.items():
        base_parameters[pointer] = (name, weight.tensor)
        sources_by_storage[pointer] = sources
        settings_by_storage[pointer] = (
            config._head_settings if pointer in head else config._settings
        )([
            name, *(alias for source in weight.sources for alias in all_names.get(source, ())),
        ], every_name=False)

    def report(item: TensorQuantizationReport, pointer: int | None = None, views=(), remaining=False):
        if pointer is not None:
            regions.append(_Region(
                entry=len(reports), pointer=pointer,
                numel=_storage_numel(base_parameters[pointer][1]),
                views=tuple(views), remaining=remaining,
            ))
        reports.append(item)

    def kept_float16(name: str, values: int, reason: str, rows: int = 0) -> TensorQuantizationReport:
        return TensorQuantizationReport(
            name=name, method="float16", bits=None, values=values,
            calibration_rows=rows, effective_group_size=None, fallback_reason=reason,
        )

    with torch.no_grad():
        # Every region of a parameter that a use reads as a matrix. Uses that
        # read the same elements the same way share one region; regions that
        # share elements but group them differently can't all be stored in
        # integers, so the largest, then the first used, is quantized. A
        # matrix read other than by a matrix product, such as a table rows
        # are gathered from, is stored as it is read, grouped along its rows
        # as a linear weight is, so it is a use too, without statistics.
        uses_by_storage: dict[int, list[_Use]] = {}
        # Every element of each parameter that some use or other read reads
        # (see ``_GPTQCaptureMode.read_views``): export stores no other.
        read_masks: dict[int, torch.Tensor] = {}

        def mark_read(pointer: int, view: torch.Tensor | None) -> torch.Tensor:
            numel = _storage_numel(base_parameters[pointer][1])
            mask = read_masks.setdefault(pointer, torch.zeros(numel, dtype=torch.bool))
            if view is None:
                mask.fill_(True)
            else:
                mask.as_strided(view.shape, view.stride(), view.storage_offset()).fill_(True)
            return mask

        direct_stats: list[_ActivationStats] = []
        for view in capture.read_views.values():
            pointer = view.untyped_storage().data_ptr()
            if pointer not in base_parameters:
                continue
            mark_read(pointer, view)
            parameter = base_parameters[pointer][1]
            if (
                view.ndim == 2 and _is_weight_matrix(parameter, effective_ndim(parameter))
                and all(stride > 0 for stride in view.stride())
                and int(_view_mask(_storage_numel(parameter), (_canonical_spec(view),)).sum())
                == view.numel()
            ):
                suffix = ""
                if view.storage_offset() or view.numel() != _storage_numel(parameter):
                    suffix = f"[offset={view.storage_offset()},shape={tuple(view.shape)}]"
                direct_stats.append(_ActivationStats(
                    name=f"{base_parameters[pointer][0]}{suffix}", weight=view,
                    orientation="linear", hessian=torch.empty(0),
                ))
        for view in capture.covered_views.values():
            if view.untyped_storage().data_ptr() in base_parameters:
                mark_read(view.untyped_storage().data_ptr(), view)
        for pointer in capture.read_whole:
            if pointer in base_parameters:
                mark_read(pointer, None)
        for stat, direct in (
            *((stat, False) for stat in capture.stats.values()),
            *((stat, True) for stat in direct_stats),
        ):
            pointer = stat.weight.untyped_storage().data_ptr()
            base = base_parameters.get(pointer)
            if base is None:
                continue
            mark_read(pointer, stat.weight)
            if base[1].numel() < config.min_quantized_values:
                continue
            logical = _logical_matrix(stat.weight, stat.orientation)
            group_width = _storage_group_width(stat.weight, stat.orientation)
            numel = _storage_numel(base[1])
            uses = uses_by_storage.setdefault(pointer, [])
            same = next(
                (
                    use for use in uses
                    if use.group_width == group_width
                    and logical.untyped_storage().data_ptr() == pointer
                    and use.logical.untyped_storage().data_ptr() == pointer
                    and _canonical_spec(use.logical) == _canonical_spec(logical)
                ),
                None,
            )
            if same is not None:
                if gptq and same.stat.hessian.numel() and stat.hessian.numel():
                    same.stat.hessian += stat.hessian
                same.stat.rows += stat.rows
                continue
            uses.append(_Use(
                stat=_ActivationStats(
                    name=stat.name, weight=stat.weight, orientation=stat.orientation,
                    hessian=stat.hessian.clone() if gptq else stat.hessian, rows=stat.rows,
                ),
                logical=logical, group_width=group_width,
                mask=_view_mask(numel, (_canonical_spec(stat.weight),)),
                observed=not direct,
            ))

        quantized_storage: set[int] = set()
        unquantized: dict[int, str] = {}
        for pointer, uses in uses_by_storage.items():
            taken = torch.zeros_like(uses[0].mask)
            settings = settings_by_storage[pointer]
            for use in sorted(uses, key=lambda use: -int(use.mask.sum())):
                if bool((taken & use.mask).any()):
                    continue
                taken |= use.mask
                stat = use.stat
                name = base_parameters[pointer][0]
                quantized_storage.add(pointer)
                views = (_canonical_spec(stat.weight),)
                rows = stat.rows if gptq else 0
                sources = sources_by_storage.get(pointer, ())
                if settings.bits is None:
                    report(replace(kept_float16(
                        stat.name, stat.weight.numel(),
                        settings.float16_reason(), rows,
                    ), sources=sources, override=settings.key), pointer, views)
                    continue
                weight_config = settings.config(config)
                outcome = _named(name, lambda: _quantize_matrix(
                    use.logical, weight_config, use.group_width,
                    stat if weight_config.method == "gptq" and use.observed else None,
                ))
                if (
                    weight_config.method == "gptq" and not use.observed
                    and outcome.reconstructed is not None
                ):
                    outcome = replace(outcome, reason=_NO_STATISTICS)
                if outcome.reconstructed is None:
                    report(replace(kept_float16(
                        stat.name, stat.weight.numel(), str(outcome.reason), rows,
                    ), sources=sources, override=settings.key), pointer, views)
                    continue
                stat.weight.copy_(_physical_weight(
                    outcome.reconstructed, stat.weight, stat.orientation,
                ))
                report(TensorQuantizationReport(
                    name=stat.name,
                    method=outcome.method,
                    bits=weight_config.bits,
                    values=stat.weight.numel(),
                    calibration_rows=rows,
                    effective_group_size=outcome.group,
                    fallback_reason=outcome.reason,
                    sources=sources,
                    override=settings.key,
                ), pointer, views)

        # Elements no use reads as a matrix, such as an untied embedding, are
        # grouped along the parameter's last dimension with the documented
        # symmetric fallback. Parameters only combined into other weights,
        # such as ``weight_norm``'s, are left as they are: the weight export
        # computes from them is what storage stores.
        for name, parameter in model.named_parameters():
            pointer = parameter.untyped_storage().data_ptr()
            name = base_parameters[pointer][0]
            if parameter.numel() < config.min_quantized_values:
                continue
            if pointer not in quantized_storage and (
                not _is_weight_matrix(parameter, effective_ndim(parameter))
                or (
                    observing and pointer in capture.derivations
                    and pointer not in capture.direct_reads
                )
            ):
                if _is_weight_matrix(parameter, effective_ndim(parameter)):
                    # Export computes with it before any input arrives. If
                    # storage holds some of its values as they are, such as
                    # the rows of a position table read at constant
                    # positions, the report says so (see
                    # ``_storage_quantization_report``).
                    unquantized[pointer] = name
                continue
            if pointer in quantized_storage and pointer not in uses_by_storage:
                continue
            # Observed, the export stores only elements something reads: a
            # parameter no observed call reads, or the rows of one no use
            # reads, is neither quantized nor reported.
            read_mask = read_masks.get(pointer) if observing else None
            if observing and read_mask is None:
                continue
            quantized_storage.add(pointer)
            settings = settings_by_storage[pointer]
            numel = _storage_numel(parameter)
            taken = _view_mask(numel, (
                view for region in regions
                if region.pointer == pointer and not region.remaining
                for view in region.views
            ))
            if read_mask is not None:
                taken |= ~read_mask
            if bool(taken.all()):
                continue  # every element read belongs to a region of its uses
            matrices = (
                [((), parameter)] if parameter.ndim == 2 else [
                    (index, parameter[index])
                    for index in itertools.product(*map(range, parameter.shape[:-2]))
                ]
            )
            for index, matrix in matrices:
                spec = _canonical_spec(matrix)
                rest = _view_mask(numel, (spec,)) & ~taken
                count = int(rest.sum())
                if not count:
                    continue
                matrix_name = name if not index else (
                    f"{name}[offset={matrix.storage_offset()},shape={tuple(matrix.shape)}]"
                )
                remaining = count != matrix.numel()
                if remaining:
                    # Other elements belong to regions quantized for their uses.
                    matrix_name = f"{matrix_name}[remaining]"
                if settings.bits is None:
                    report(replace(kept_float16(
                        matrix_name, count, settings.float16_reason(),
                    ), override=settings.key), pointer, (spec,), remaining=remaining)
                    continue
                weight_config = settings.config(config)
                if remaining:
                    outcome = _named(
                        name, lambda: _quantize_remaining(matrix, rest, weight_config),
                    )
                else:
                    outcome = _named(name, lambda: _quantize_matrix(matrix, weight_config))
                    if outcome.reconstructed is not None:
                        matrix.copy_(outcome.reconstructed)
                if outcome.method == "float16":
                    report(replace(
                        kept_float16(matrix_name, count, str(outcome.reason)),
                        override=settings.key,
                    ), pointer, (spec,), remaining=remaining)
                    continue
                report(TensorQuantizationReport(
                    name=matrix_name,
                    method="symmetric",
                    bits=weight_config.bits,
                    values=count,
                    calibration_rows=0,
                    effective_group_size=outcome.group,
                    fallback_reason=_NO_STATISTICS if weight_config.method == "gptq" else None,
                    override=settings.key,
                ), pointer, (spec,), remaining=remaining)

        # The model now computes each computed weight as its tensor, quantized
        # where a use reads it, and so does every copy of the model.
        for weight, source, positions in copies.values():
            parameter = base_parameters[source][1]
            flat = parameter.detach().as_strided((_storage_numel(parameter),), (1,), 0)
            copy = weight.tensor
            copy.copy_(flat[positions.as_strided(
                copy.shape, copy.stride(), copy.storage_offset(),
            )])
        _install_computed_weights([
            *(weight for weight, _, _ in computed.values()),
            *(weight for weight, _, _ in copies.values()),
        ])

        reported_names = {item.name.split("[", 1)[0] for item in reports}
        used_storage = {
            stat.weight.untyped_storage().data_ptr() for stat in capture.stats.values()
        }
        for name, parameter in model.named_parameters():
            pointer = parameter.untyped_storage().data_ptr()
            name = base_parameters[pointer][0]
            if (
                parameter.numel() < config.min_quantized_values
                and name not in reported_names
                # Observed, only a matrix the export reads is stored.
                and (not observing or pointer in read_masks)
                and (
                    pointer in used_storage
                    or _is_weight_matrix(parameter, effective_ndim(parameter))
                )
            ):
                reported_names.add(name)
                reports.append(kept_float16(
                    name, parameter.numel(),
                    f"below min_quantized_values={config.min_quantized_values}",
                ))

    formats = list(config._integer_formats())
    for settings in settings_by_storage.values():
        if settings.key == HEAD_BITS and settings.bits is not None:
            item = (f"int{settings.bits}", settings.group_size)
            if item not in formats:
                formats.append(item)
    if user_keys:
        # Entries name the override as the caller wrote it.
        reports = [
            replace(item, override=user_keys.get(item.override, item.override))
            if item.override is not None else item
            for item in reports
        ]
    gptq_values = sum(item.values for item in reports if item.method == "gptq")
    symmetric_values = sum(item.values for item in reports if item.method == "symmetric")
    return QuantizationReport(
        method=config.method,
        bits=config.bits,
        calibration_batches=batches,
        calibration_rows=total_rows,
        quantized_values=gptq_values + symmetric_values,
        gptq_values=gptq_values,
        symmetric_values=symmetric_values,
        tensors=tuple(reports),
        _regions=tuple(regions),
        _unquantized=unquantized,
        _parameters={
            region.pointer: base_parameters[region.pointer][1] for region in regions
            if region.pointer in base_parameters and region.pointer not in computed
        },
        _copies={
            pointer: (base_parameters[source][1], positions)
            for pointer, (_, source, positions) in copies.items()
        },
        _computed={pointer: weight.tensor for pointer, (weight, _, _) in computed.items()},
        _integer_formats=tuple(formats),
        _reads=tuple(dict.fromkeys(stored_reads)),
    )


__all__ = [
    "QuantizationConfig", "QuantizationOverride", "QuantizationReport",
    "TensorQuantizationReport",
]
