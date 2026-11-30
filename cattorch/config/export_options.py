"""Public export-option validation: the checks common to every input interface, and the
options that depend on the kind of export."""

import torch
from torch import nn

from cattorch.config.codegen import CodegenConfig
from cattorch.config.quantization import QuantizationConfig
from cattorch.interface import check_export_name
from cattorch.models.adapters import ModuleAdapter
from cattorch.models.fast import FastConfig
from cattorch.programs.program import (
    ExportProgram, GenerationProgram, ProgramCall, RecurrentGenerationProgram,
)
from cattorch.storage.codecs import StorageConfig
from cattorch.util.validation import is_int


def validate_export_options(
    *,
    name=None,
    optimization="exact",
    fast_config=None,
    storage=None,
    quantization=None,
    codegen=None,
    sig_figs=None,
    adapters=(),
    example_kwargs=None,
    calibration=None,
) -> None:
    if name is not None:
        check_export_name(name)
    if optimization not in {"exact", "fast"}:
        raise ValueError(f"optimization must be 'exact' or 'fast', got {optimization!r}")
    if optimization != "fast" and fast_config is not None:
        raise ValueError("fast_config can only be used with optimization='fast'")
    for label, value, expected in (
        ("fast_config", fast_config, FastConfig),
        ("storage", storage, StorageConfig),
        ("quantization", quantization, QuantizationConfig),
        ("codegen", codegen, CodegenConfig),
    ):
        if value is not None and not isinstance(value, expected):
            raise TypeError(f"{label} must be a {expected.__name__}")
    if sig_figs is not None and (not is_int(sig_figs) or sig_figs < 1):
        raise ValueError("sig_figs must be a positive integer or None")
    if isinstance(adapters, ModuleAdapter) or not isinstance(adapters, (tuple, list)):
        raise TypeError("adapters must be a tuple or list of ModuleAdapter values")
    if any(not isinstance(adapter, ModuleAdapter) for adapter in adapters):
        raise TypeError("adapters must contain ModuleAdapter values")
    if calibration is not None and (
        isinstance(calibration, (str, bytes)) or not hasattr(calibration, "__iter__")
    ):
        raise TypeError("calibration must be an iterable of calibration items, such as a list")
    if example_kwargs is not None and (
        not isinstance(example_kwargs, dict)
        or any(not isinstance(key, str) for key in example_kwargs)
    ):
        raise TypeError("example_kwargs must be a dict with string keys")


def validate_model_and_inputs(model, example_inputs, *, programs: bool = True) -> None:
    """Check ``model`` and the form of ``example_inputs``, before the model runs.

    ``example_inputs`` is a tensor, a tuple or list of tensors, ``None``
    (the model's markers) or, with ``programs``, an ``ExportProgram``,
    ``GenerationProgram`` or ``RecurrentGenerationProgram``. The tensors in
    a tuple are checked where they are used, with messages for each mistake.
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be a torch.nn.Module, not {type(model).__name__}")
    kinds = (ExportProgram, GenerationProgram, RecurrentGenerationProgram)
    if example_inputs is None or isinstance(example_inputs, (torch.Tensor, tuple, list)):
        return
    if isinstance(example_inputs, kinds):
        if programs:
            return
        raise TypeError(
            f"example_inputs must be a tensor or a tuple of tensors here, not a "
            f"{type(example_inputs).__name__}"
        )
    if isinstance(example_inputs, dict):
        raise TypeError(
            "example_inputs can't be a dict: pass forward's positional tensors as a tensor "
            "or a tuple, and its keyword arguments with example_kwargs="
        )
    expected = "a tensor or a tuple of tensors" + (
        ", an ExportProgram, a GenerationProgram or a RecurrentGenerationProgram"
        if programs else ""
    )
    raise TypeError(f"example_inputs must be {expected}, not {type(example_inputs).__name__}")


def _kind(example_inputs) -> str:
    """The export kind's name, for messages."""
    if isinstance(example_inputs, (ExportProgram, GenerationProgram, RecurrentGenerationProgram)):
        return f"a {type(example_inputs).__name__}"
    return "tensor inputs"


def _only_for_tensor_inputs(example_inputs, *, dynamic, example_kwargs) -> None:
    """Reject the options that only a tensor-input export takes."""
    if isinstance(example_inputs, ExportProgram):
        if dynamic is not None:
            raise ValueError(
                "dynamic= applies to tensor inputs; give an entry point's bounds with "
                "Input(..., dynamic=...) or @entrypoint(dynamic=...)"
            )
        if example_kwargs is not None:
            raise ValueError(
                "example_kwargs can't be used with an ExportProgram, whose entry points "
                "take their inputs from Input values"
            )
    elif isinstance(example_inputs, GenerationProgram):
        if dynamic is not None:
            raise ValueError(
                "dynamic= can't be used with a GenerationProgram, whose prompts already "
                "vary up to max_context"
            )
        if example_kwargs is not None:
            raise ValueError(
                "example_kwargs can't be used with a GenerationProgram, whose method "
                "takes only the token IDs"
            )
    elif isinstance(example_inputs, RecurrentGenerationProgram):
        if dynamic is not None:
            raise ValueError(
                "dynamic= can't be used with a RecurrentGenerationProgram, which takes "
                "prompts of any length"
            )
        if example_kwargs is not None:
            raise ValueError(
                "example_kwargs can't be used with a RecurrentGenerationProgram, whose "
                "step takes only a token and the states"
            )


def check_head_bits(example_inputs, quantization) -> None:
    """Reject an explicit ``head_bits`` for an export without an output head."""
    if (
        quantization is not None and quantization.head_bits != "auto"
        and not isinstance(example_inputs, (GenerationProgram, RecurrentGenerationProgram))
    ):
        raise ValueError(
            "QuantizationConfig.head_bits applies to generation exports "
            "(GenerationProgram, RecurrentGenerationProgram), whose logits identify an "
            "output head; for this export, set the last layer's bits in "
            "QuantizationConfig.overrides instead"
        )


def check_calibration(example_inputs, quantization, calibration) -> None:
    """Check ``calibration=`` against the quantization and the export kind.

    The items themselves are checked as they are read, since an iterable
    can be read only once.
    """
    gptq = quantization is not None and quantization.method == "gptq"
    if calibration is not None and not gptq:
        raise ValueError(
            "calibration= is only used by GPTQ, "
            "quantization=QuantizationConfig(..., method='gptq')"
        )
    if gptq and calibration is None:
        form = (
            "ProgramCall values" if isinstance(example_inputs, ExportProgram)
            else "[1, length] token tensors"
            if isinstance(example_inputs, (GenerationProgram, RecurrentGenerationProgram))
            else "input tensors or tuples of them"
        )
        raise ValueError(
            f"GPTQ needs calibration=, an iterable of {form} for {_kind(example_inputs)}"
        )
    if calibration is not None and isinstance(calibration, (torch.Tensor, ProgramCall)):
        raise TypeError(
            "calibration= takes an iterable of calibration items, such as a list; "
            f"wrap one {type(calibration).__name__} in a list"
        )


def _program_calls(calibration):
    """``calibration=`` of an ``ExportProgram``: every item a ``ProgramCall``."""
    calls = tuple(calibration)
    for index, call_value in enumerate(calls):
        if not isinstance(call_value, ProgramCall):
            raise TypeError(
                f"calibration[{index}] is a {type(call_value).__name__}; an ExportProgram's "
                "calibration= takes ProgramCall values"
            )
    return calls


class _CheckedCalibration:
    """``calibration=`` of tensor inputs, each item checked as it is read.

    Iterating reads the caller's iterable again, so a list can be read by
    several attempts at the export and a generator only once, as given.
    """

    def __init__(self, items):
        self.items = items

    def __iter__(self):
        return (_calibration_item(index, item) for index, item in enumerate(self.items))


def _calibration_item(index, item):
    """One ``calibration=`` item of tensor inputs: a tensor or a tuple of tensors."""
    if isinstance(item, torch.Tensor) or (
        isinstance(item, tuple) and item
        and all(isinstance(value, torch.Tensor) for value in item)
    ):
        return item
    raise TypeError(
        f"calibration[{index}] is a {type(item).__name__}; for tensor inputs, each "
        "calibration= item is a tensor or a tuple of tensors, like example_inputs"
    )
