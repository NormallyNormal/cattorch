"""Old module paths, kept importable until 2.0.

cattorch 1.0.1 moved its internal modules into subpackages. Submodules are
not part of the public API (import from ``cattorch`` or
``cattorch.experimental``), but code that imported one by its 1.0.0 path
keeps working: the import gives the module at its new path, with a
``DeprecationWarning`` naming it.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import warnings

# 1.0.0 path -> 1.0.1 path, both under ``cattorch.``.
MOVED = {
    "adapters": "models.adapters",
    "autoregressive": "capture.autoregressive",
    "benchmark": "projects.benchmark",
    "builtin_kernels": "kernels.builtin",
    "codegen": "config.codegen",
    "custom_ops": "kernels.custom_ops",
    "decompositions": "capture.decompositions",
    "dynamic": "capture.dynamic",
    "experts": "models.experts",
    "export_options": "config.export_options",
    "fast": "models.fast",
    "frontend": "capture.frontend",
    "generation_blocks": "sprite.generation_blocks",
    "graph": "capture.graph",
    "graph_transforms": "models.model_transforms",
    "guards": "sprite.guards",
    "huggingface": "models.huggingface",
    "huggingface_recurrent": "models.huggingface_recurrent",
    "kernel_api": "kernels.api",
    "kernel_testing": "kernels.testing",
    "layer_sharing": "sprite.layer_sharing",
    "markers": "models.markers",
    "moe_detection": "models.moe_detection",
    "operator_registry": "kernels.registry",
    "ops": "kernels.ops",
    "procedures": "sprite.procedures",
    "program": "programs.program",
    "program_export": "programs.export",
    "program_runtime": "programs.runtime",
    "project": "projects.project",
    "quantization": "storage.quantization",
    "recurrent_generation": "programs.recurrent_generation",
    "static_storage": "storage.static",
    "templates.template": "projects.templates",
    "util.argument": "kernels.api",
    "util.instruction.generic": "kernels.generic",
    "util.instruction.optimized_common": "kernels.common",
    "util.instruction.optimized_convolution": "kernels.convolution",
    "util.instruction.optimized_elementwise": "kernels.elementwise",
    "util.instruction.optimized_linear": "kernels.linear",
    "util.instruction.optimized_moe": "kernels.moe",
    "util.instruction.optimized_normalization": "kernels.normalization",
    "util.instruction.optimized_tensor": "kernels.tensor",
    "util.instruction.row_loop": "kernels.row_loop",
    "util.scope": "compiler.scope",
    "util.scratch.archive": "scratch.archive",
    "util.scratch.block_combiner": "scratch.block_combiner",
    "util.scratch.block_manager": "scratch.block_combiner",
    "util.scratch.dataflow": "scratch.dataflow",
    "util.scratch.dsl": "scratch.dsl",
    "util.scratch.emulator": "scratch.emulator",
    "util.scratch.finalize_scratch": "scratch.finalize",
    "util.scratch.globals": "scratch.globals",
    "util.scratch.ids": "scratch.ids",
    "util.scratch.interface": "scratch.symbols",
    "util.scratch.jsmath": "scratch.jsmath",
    "util.scratch.remap": "scratch.remap",
    "util.scratch.sharding": "scratch.sharding",
    "util.scratch.tensor_adder": "scratch.tensor_adder",
    "util.scratch.tensor_replacer": "scratch.tensor_adder",
}
# 1.0.0 packages whose modules all moved.
_EMPTIED = ("util.scratch", "util.instruction", "templates")


def _warn(old: str, new: str) -> None:
    warnings.warn(
        f"{old} moved to {new} in cattorch 1.0.1 and is internal; import public names "
        "from cattorch or cattorch.experimental. The old path stops working in 2.0.",
        DeprecationWarning, stacklevel=3,
    )


class _MovedLoader(importlib.abc.Loader):
    def __init__(self, new: str | None) -> None:
        self.new = new

    def create_module(self, spec):
        if self.new is None:
            return None
        return importlib.import_module(self.new)

    def exec_module(self, module) -> None:
        pass


class _MovedFinder(importlib.abc.MetaPathFinder):
    """Finds a module by its 1.0.0 path: the import gives the module at its new path."""

    def find_spec(self, fullname, path=None, target=None):
        prefix, _, name = fullname.partition(".")
        if prefix != "cattorch":
            return None
        if name in MOVED:
            new = f"cattorch.{MOVED[name]}"
            _warn(fullname, new)
            return importlib.util.spec_from_loader(fullname, _MovedLoader(new))
        if name in _EMPTIED:
            # An empty package, so that its moved modules can be found under it.
            return importlib.util.spec_from_loader(fullname, _MovedLoader(None), is_package=True)
        return None


def install() -> None:
    if not any(isinstance(finder, _MovedFinder) for finder in sys.meta_path):
        sys.meta_path.append(_MovedFinder())


def moved_attribute(package: str, new: str | tuple[str, ...], name: str):
    """A name of the module that was ``package`` in 1.0.0, now a package: found in ``new``,
    the module its names moved to, or in the first of several that has it."""
    if not name.startswith("__"):
        for module_name in (new,) if isinstance(new, str) else new:
            try:
                value = getattr(importlib.import_module(module_name), name)
            except AttributeError:
                continue
            _warn(f"{package}.{name}", f"{module_name}.{name}")
            return value
    raise AttributeError(f"module {package!r} has no attribute {name!r}")
