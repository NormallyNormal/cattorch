from importlib import metadata as _metadata

try:
    # The one version number is in pyproject.toml.
    __version__ = _metadata.version("cattorch")
except _metadata.PackageNotFoundError:  # A source tree that isn't installed.
    __version__ = "0+unknown"

from cattorch import _compat

_compat.install()

from cattorch.transpiler import transpile  # noqa: E402
from cattorch.tokenizer import (
    BPETokenizer,
    CharTokenizer,
    SentencePieceBPETokenizer,
    transpile_tokenizer,
)
from cattorch.config.compression import CompressionConfig, LayerCompressionConfig
from cattorch.config.storage import StorageConfig
from cattorch.config.quantization import (
    QuantizationConfig, QuantizationOverride, QuantizationReport, TensorQuantizationReport,
)
from cattorch.config.codegen import CodegenConfig
from cattorch.kernels.ops import rotary_embedding
from cattorch.models.adapters import AdapterContext, ModuleAdapter
from cattorch.models.moe_detection import CustomMoEWarning
from cattorch.models.markers import (
    MarkedProgram, adapter, entrypoint, example_inputs, export_forward, generate, marked_program,
    moe,
)
from cattorch.programs.program import (
    EntryPoint, ExportProgram, GenerationProgram, Input, Output, ProgramCall,
    RecurrentGenerationProgram, State, StateInput, StateUpdate,
)
from cattorch.errors import (
    CattorchError, CattorchWarning, UnsupportedModelError, UnsupportedOperationError,
)
from cattorch.interface import INTERFACE_VERSION
from cattorch.results import (
    ArtifactResult, BoundedDimension, EntryPointResult, GenerationResult,
    ProgramCallVerifyResult, ProgramResult, ProgramVerifyResult, ProjectResult, StateResult,
    TensorSpec, TokenizerResult, TranspileResult, VerifyResult, MultiOutputVerifyResult,
)
from cattorch.verify import verify
from cattorch.projects.add_to_project import add_to_project
from cattorch.projects.project import build_project


# Loaded when first used: the benchmark builders, and the analysis of a benchmark that ran.
_BENCHMARK_EXPORTS = {
    "build_benchmark_suite": "benchmark", "build_generation_benchmark_suite": "benchmark",
    "build_paired_benchmark": "benchmark", "build_storage_benchmark_suite": "benchmark",
    "analyze_benchmark": "benchmark_analysis", "BenchmarkAnalysis": "benchmark_analysis",
    "BenchmarkCase": "benchmark_analysis", "StorageBenchmarkCase": "benchmark_analysis",
    "StorageBenchmarkVariant": "benchmark_analysis",
}


def __getattr__(name):
    if name in _BENCHMARK_EXPORTS:
        import importlib

        module = importlib.import_module(f"cattorch.projects.{_BENCHMARK_EXPORTS[name]}")
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "transpile", "transpile_tokenizer", "CharTokenizer", "BPETokenizer",
    "SentencePieceBPETokenizer",
    "CompressionConfig", "LayerCompressionConfig", "GenerationProgram", "RecurrentGenerationProgram",
    "BoundedDimension",
    "StorageConfig", "QuantizationConfig", "QuantizationOverride", "QuantizationReport",
    "TensorQuantizationReport",
    "CodegenConfig", "rotary_embedding",
    "adapter", "entrypoint", "example_inputs", "export_forward", "generate", "marked_program",
    "MarkedProgram", "moe",
    "EntryPoint", "ExportProgram", "Input", "Output", "ProgramCall", "State", "StateInput",
    "StateUpdate", "AdapterContext", "ModuleAdapter", "CustomMoEWarning",
    "CattorchError", "CattorchWarning", "UnsupportedModelError", "UnsupportedOperationError",
    "INTERFACE_VERSION",
    "ArtifactResult", "EntryPointResult", "ProgramCallVerifyResult",
    "ProgramResult", "ProgramVerifyResult", "StateResult",
    "TensorSpec", "TokenizerResult", "TranspileResult", "GenerationResult",
    "VerifyResult", "MultiOutputVerifyResult", "verify", "build_project",
    "add_to_project", "ProjectResult",
    "build_paired_benchmark", "build_benchmark_suite", "analyze_benchmark",
    "build_generation_benchmark_suite",
    "build_storage_benchmark_suite", "BenchmarkAnalysis", "BenchmarkCase",
    "StorageBenchmarkCase", "StorageBenchmarkVariant",
]
