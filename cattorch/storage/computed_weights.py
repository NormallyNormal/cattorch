"""Weights a model computes from its parameters, quantized as the matrix product reads them.

Export folds every operation on known tensors alone into a constant, so a
weight computed from parameters, such as ``weight_norm``'s or
``F.linear(x, w * g)``'s, reaches the matrix product as a computed tensor.
Quantization quantizes that tensor as the product reads it, and the model
then computes with the quantized tensor in place of the computation: a
torch-function mode on the module that computes it returns the stored
tensor for the operation that made it. Export traces the returned tensor
as a constant, and every PyTorch reference computes with the same values.

Operations are recognised by a recipe: the function and its arguments,
each tensor argument by the parameter or buffer it is, or by its own
recipe. Recipes don't depend on values, so a weight is recognised however
its parameters have been rounded since.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Iterable

import torch
from torch.overrides import TorchFunctionMode
from torch.utils import _pytree as pytree


def _storage_numel(value: torch.Tensor) -> int:
    return value.untyped_storage().nbytes() // value.element_size()


def _argument_recipe(value, recipe_of):
    """A hashable stand-in for one argument, or ``_UNKNOWN``."""
    if isinstance(value, torch.Tensor):
        recipe = recipe_of(value)
        return _UNKNOWN if recipe is None else recipe
    if isinstance(value, (list, tuple)):
        items = tuple(_argument_recipe(item, recipe_of) for item in value)
        return _UNKNOWN if any(item is _UNKNOWN for item in items) else (type(value).__name__, items)
    if isinstance(value, slice):
        return ("slice", value.start, value.stop, value.step)
    if value is None or isinstance(value, (bool, int, float, complex, str, torch.dtype,
                                           torch.device, torch.memory_format, torch.layout)):
        return value
    if value is Ellipsis:
        return "..."
    return ("object", type(value).__qualname__, repr(value))


_UNKNOWN = object()


class _RecipeTracker:
    """Recipes of the tensors known before any input arrives.

    ``leaves`` maps the model's own tensors, by object, to their names.
    Every result of a function whose tensor arguments are all known is known
    too, and so is the result of a function without tensor arguments that
    isn't random (``_random_function``), such as ``torch.ones``. A function that writes to a known tensor with an unknown
    one makes it unknown. A known tensor is computed when some function on
    the way changed values rather than rearranged or copied them.
    """

    def __init__(self, leaves: Iterable[tuple[str, torch.Tensor]]):
        self.recipes: dict[int, tuple[weakref.ref, object, bool]] = {}
        self._leaves = []
        for name, tensor in leaves:
            self._leaves.append(tensor)
            self.recipes.setdefault(id(tensor), (weakref.ref(tensor), ("leaf", name), False))

    def _entry(self, tensor: torch.Tensor):
        entry = self.recipes.get(id(tensor))
        if entry is None or entry[0]() is not tensor:
            return None
        return entry

    def recipe_of(self, tensor: torch.Tensor):
        entry = self._entry(tensor)
        return None if entry is None else entry[1]

    def remember(self, tensor: torch.Tensor, recipe, computed: bool) -> None:
        self.recipes[id(tensor)] = (weakref.ref(tensor), recipe, computed)
        weakref.finalize(tensor, self._forget, id(tensor))

    def _forget(self, identity: int) -> None:
        entry = self.recipes.get(identity)
        if entry is not None and entry[0]() is None:
            del self.recipes[identity]

    def call_recipe(self, func, args, kwargs, result) -> tuple[object, bool] | None:
        """The recipe of ``func(*args, **kwargs)``, and whether it computes
        new values, if all its tensor arguments are known."""
        tensors = [
            item for item in pytree.tree_leaves((args, kwargs)) if isinstance(item, torch.Tensor)
        ]
        entries = [self._entry(item) for item in tensors]
        name = getattr(func, "__name__", "")
        writes = _writes(func, kwargs)
        if not tensors and not writes and not _random_function(name):
            # A factory of constants, such as ``torch.ones`` or ``torch.eye``,
            # is known by its arguments, as export folds it.
            arguments = _argument_recipe(args, self.recipe_of)
            keywords = _argument_recipe(tuple(sorted(kwargs.items())), self.recipe_of)
            if arguments is _UNKNOWN or keywords is _UNKNOWN:
                return None
            return (func, arguments, keywords), True
        if not tensors or any(entry is None for entry in entries):
            if writes:
                # A known tensor written with unknown values is no longer known.
                for item in tensors:
                    self.recipes.pop(id(item), None)
            return None
        if writes:
            return None
        arguments = _argument_recipe(args, self.recipe_of)
        keywords = _argument_recipe(tuple(sorted(kwargs.items())), self.recipe_of)
        if arguments is _UNKNOWN or keywords is _UNKNOWN:
            return None
        outputs = [
            item for item in pytree.tree_leaves(result) if isinstance(item, torch.Tensor)
        ]
        computed = (
            any(entry is not None and entry[2] for entry in entries)
            or name not in _RECIPE_REARRANGEMENTS
            or any(item.dtype not in {tensor.dtype for tensor in tensors} for item in outputs)
        )
        return (func, arguments, keywords), computed

    def remember_result(self, result, recipe, computed: bool) -> None:
        # A function that returns its argument itself, as ``flatten`` of a
        # tensor already flat does, leaves the argument's recipe.
        if isinstance(result, torch.Tensor):
            if self.recipe_of(result) is None:
                self.remember(result, recipe, computed)
        elif isinstance(result, (list, tuple)):
            for index, item in enumerate(result):
                if isinstance(item, torch.Tensor) and self.recipe_of(item) is None:
                    self.remember(item, (recipe, index), computed)


def _writes(func, kwargs) -> bool:
    """Whether a torch function writes to a tensor argument."""
    name = getattr(func, "__name__", "")
    return (
        (name.endswith("_") and not name.endswith("__"))
        or name in _IN_PLACE_OPERATORS or "out" in kwargs
    )


_IN_PLACE_OPERATORS = frozenset({
    "__setitem__", "__iadd__", "__isub__", "__imul__", "__itruediv__", "__ifloordiv__",
    "__imod__", "__ipow__", "__imatmul__", "__iand__", "__ior__", "__ixor__",
    "__ilshift__", "__irshift__",
})


# Functions, by name, that only rearrange, select or copy their arguments'
# values. A weight made by them alone is the parameter read in another
# layout, which quantization follows as such (``_GPTQCaptureMode``).
_RECIPE_REARRANGEMENTS = frozenset({
    "clone", "contiguous", "detach", "t", "T", "mT", "transpose", "swapaxes", "swapdims",
    "permute", "movedim", "moveaxis", "reshape", "reshape_as", "view", "view_as", "flatten",
    "unflatten", "squeeze", "unsqueeze", "expand", "expand_as", "narrow", "select",
    "__getitem__", "chunk", "split", "tensor_split", "unbind", "cat", "concat",
    "concatenate", "stack", "flip", "fliplr", "flipud", "roll", "repeat", "tile",
    "index_select", "as_strided", "to", "type", "float", "double", "half", "bfloat16",
    "__get__",
})


def _recipe_leaves(recipe) -> set[str]:
    """The names of the model's tensors a recipe reads."""
    found: set[str] = set()
    pending = [recipe]
    while pending:
        item = pending.pop()
        if isinstance(item, tuple):
            if len(item) == 2 and item[0] == "leaf" and isinstance(item[1], str):
                found.add(item[1])
            else:
                pending.extend(item)
    return found


def _relative_recipe(recipe, prefix: str):
    """``recipe`` with leaf names relative to the module at ``prefix``."""
    if not prefix:
        return recipe
    if isinstance(recipe, tuple):
        if len(recipe) == 2 and recipe[0] == "leaf" and isinstance(recipe[1], str):
            return ("leaf", recipe[1].removeprefix(f"{prefix}."))
        return tuple(_relative_recipe(item, prefix) for item in recipe)
    return recipe


def _module_leaves(module: torch.nn.Module) -> list[tuple[str, torch.Tensor]]:
    """The tensors a module holds, by name: its parameters, its buffers, and
    tensors held as plain attributes, which export takes as constants too."""
    return [
        *module.named_parameters(remove_duplicate=False),
        *module.named_buffers(remove_duplicate=False),
        *_plain_tensors(module),
    ]


def _plain_tensors(module: torch.nn.Module) -> list[tuple[str, torch.Tensor]]:
    """Tensors held as plain attributes, not as parameters or buffers, such
    as ``self.mask = torch.tril(...)``, by name."""
    found = []
    for path, child in module.named_modules(remove_duplicate=False):
        for attribute, value in vars(child).items():
            if isinstance(value, torch.Tensor) and not isinstance(value, torch.nn.Parameter):
                found.append((f"{path}.{attribute}" if path else attribute, value))
    return found


# Operations that make a tensor of a literal written in the model's code.
_LITERALS = frozenset({"aten.lift_fresh.default", "aten.lift_fresh_copy.default"})


def _random_function(name: str) -> bool:
    """Whether a function of this name (a torch function's or an ATen
    operation's) makes random values: without tensor arguments, every other
    function makes the same tensor each call, which export takes as a
    constant."""
    base = name.removeprefix("aten.").split(".")[0]
    return base.removesuffix("_") in _RANDOM_FUNCTIONS


_RANDOM_FUNCTIONS = frozenset({
    "rand", "randn", "randint", "randperm", "rand_like", "randn_like", "randint_like",
    "normal", "bernoulli", "multinomial", "poisson", "uniform", "exponential",
    "geometric", "log_normal", "cauchy", "random", "empty", "empty_like",
    "empty_strided", "native_dropout", "dropout",
})


@dataclass
class _DerivedWeight:
    """A weight computed from parameters, as the first call computed it."""

    tensor: torch.Tensor
    recipe: object
    owner: torch.nn.Module | None
    owner_path: str
    sources: frozenset[int]
    # Made by rearranging or copying, not computing new values.
    copy: bool = False


class _ComputedWeightCapture(TorchFunctionMode):
    """Give every weight computed from parameters one tensor across calls.

    While quantization observes the model, the first computation of a tensor
    from known tensors alone is kept, and later computations with the same
    recipe return it, so every calibration call reads one tensor, as it
    reads a parameter. The innermost module of ``owners`` computing it that
    holds every tensor it reads is where its quantized value is later put
    back; ``owners`` is the caller's model, not a wrapper export replaces.
    """

    def __init__(self, model: torch.nn.Module, owners: torch.nn.Module, on_new, on_written):
        super().__init__()
        self.tracker = _RecipeTracker(_module_leaves(model))
        self.owners = {id(module) for module in owners.modules()}
        self.paths: dict[int, str] = {}
        for path, module in model.named_modules(remove_duplicate=False):
            self.paths.setdefault(id(module), path)
        self.stack: list[torch.nn.Module] = []
        self.computed: dict[object, _DerivedWeight] = {}
        self.leaf_storages = {
            name: tensor.untyped_storage().data_ptr() for name, tensor in _module_leaves(model)
        }
        self.on_new = on_new
        self.on_written = on_written
        self._hooks: list = []

    def __enter__(self):
        from torch.nn.modules.module import (
            register_module_forward_hook, register_module_forward_pre_hook,
        )
        self._hooks = [
            register_module_forward_pre_hook(lambda module, _args: self.stack.append(module)),
            register_module_forward_hook(
                lambda module, _args, _output: self._leave(module), always_call=True,
            ),
        ]
        return super().__enter__()

    def __exit__(self, *exc):
        for handle in self._hooks:
            handle.remove()
        self._hooks = []
        self.stack.clear()
        return super().__exit__(*exc)

    def _leave(self, module) -> None:
        if self.stack and self.stack[-1] is module:
            self.stack.pop()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self.computed and _writes(func, kwargs):
            # A weight the model writes to is not one value across calls:
            # each call computes its own again, and it isn't quantized.
            written = {
                item.untyped_storage().data_ptr()
                for item in pytree.tree_leaves((args, kwargs)) if isinstance(item, torch.Tensor)
            }
            for recipe, weight in list(self.computed.items()):
                if weight.tensor.untyped_storage().data_ptr() in written:
                    del self.computed[recipe]
                    self.on_written(weight)
        result = func(*args, **kwargs)
        found = self.tracker.call_recipe(func, args, kwargs, result)
        if found is None:
            return result
        recipe, computed_values = found
        if (
            isinstance(result, torch.Tensor) and result.is_floating_point()
            and _recipe_leaves(recipe)
        ):
            computed = self.computed.get(recipe)
            if computed is not None:
                result = computed.tensor
            elif not any(
                result.untyped_storage().data_ptr() == item.untyped_storage().data_ptr()
                for item in pytree.tree_leaves((args, kwargs)) if isinstance(item, torch.Tensor)
            ):
                # A tensor of its own, not a view. Kept outside inference
                # mode, so quantization can write it.
                with torch.inference_mode(False):
                    result = result.clone()
                leaves = _recipe_leaves(recipe)
                owner, path = None, ""
                for module in reversed(self.stack):
                    candidate = self.paths.get(id(module))
                    if id(module) in self.owners and candidate is not None and all(
                        not candidate or leaf.startswith(f"{candidate}.") for leaf in leaves
                    ):
                        owner, path = module, candidate
                        break
                computed = _DerivedWeight(
                    tensor=result, recipe=recipe, owner=owner, owner_path=path,
                    sources=frozenset(
                        self.leaf_storages[leaf] for leaf in leaves if leaf in self.leaf_storages
                    ),
                    copy=not computed_values,
                )
                self.computed[recipe] = computed
                self.on_new(computed)
        self.tracker.remember_result(result, recipe, computed_values)
        return result


class _ComputedWeights(TorchFunctionMode):
    """Compute a module's weights from parameters as the stored tensors."""

    def __init__(self, module: torch.nn.Module, table: dict):
        super().__init__()
        self.table = table
        self.tracker = _RecipeTracker(_module_leaves(module))

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        found = self.tracker.call_recipe(func, args, kwargs, result)
        if found is None:
            return result
        recipe, computed = found
        stored = self.table.get(recipe)
        if stored is not None and isinstance(result, torch.Tensor):
            result = stored
        self.tracker.remember_result(result, recipe, computed)
        return result


class _ComputedWeightHooks:
    """Forward hooks that put a module's stored computed weights in place.

    The table maps each weight's recipe, its tensor names relative to the
    module, to the tensor the module computes with instead. Copies of the
    module copy the hooks and their table.
    """

    def __init__(self, table: dict):
        self.table = table
        self.modes: list[_ComputedWeights] = []

    def enter(self, module, _args) -> None:
        mode = _ComputedWeights(module, self.table)
        mode.__enter__()
        self.modes.append(mode)

    def leave(self, module, _args, _output) -> None:
        if self.modes:
            self.modes.pop().__exit__(None, None, None)


def _install_computed_weights(weights: Iterable[_DerivedWeight]) -> None:
    """Make each weight's module compute it as its tensor."""
    tables: dict[int, tuple[torch.nn.Module, str, dict]] = {}
    for weight in weights:
        if weight.owner is None:
            continue
        entry = tables.setdefault(id(weight.owner), (weight.owner, weight.owner_path, {}))
        entry[2][_relative_recipe(weight.recipe, weight.owner_path)] = weight.tensor
    for module, _, table in tables.values():
        hooks = _ComputedWeightHooks(table)
        module.register_forward_pre_hook(hooks.enter, prepend=True)
        module.register_forward_hook(hooks.leave, always_call=True)


def _computed_weight_name(
    model: torch.nn.Module, weight: _DerivedWeight, source_names: list[str],
) -> str:
    """The name a weight computed from ``source_names`` is reported under.

    A copy of one parameter is named after it; a parametrized attribute, or
    one ``torch.nn.utils.weight_norm`` or ``spectral_norm`` computes, as the
    attribute; any other weight after the parameters it is computed from.
    """
    import re
    if weight.copy and len(source_names) == 1:
        return source_names[0]
    parametrized = {
        match.groups() for match in (
            re.fullmatch(r"(?:(.*)\.)?parametrizations\.([^.]+)\.original\d*", name)
            for name in source_names
        ) if match
    }
    if len(parametrized) == 1 and all("parametrizations." in name for name in source_names):
        prefix, attribute = next(iter(parametrized))
        return f"{prefix}.{attribute}" if prefix else attribute
    for prefix, attribute in _hooked_attributes(model):
        sources = {f"{prefix}{attribute}{suffix}" for suffix in ("_g", "_v", "_orig")}
        if source_names and set(source_names) <= sources:
            return f"{prefix}{attribute}"
    return f"weight computed from {', '.join(sorted(source_names))}"


def _hooked_attributes(model: torch.nn.Module) -> list[tuple[str, str]]:
    """``(module prefix, attribute)`` of each ``weight_norm``/``spectral_norm`` hook."""
    from torch.nn.utils.spectral_norm import SpectralNorm
    from torch.nn.utils.weight_norm import WeightNorm
    found = []
    for path, module in model.named_modules():
        for hook in module._forward_pre_hooks.values():
            if isinstance(hook, (WeightNorm, SpectralNorm)):
                found.append((f"{path}." if path else "", hook.name))
    return found


def _parameter_aliases(model: torch.nn.Module) -> list[str]:
    """Names of computed attributes that overrides may select, as
    ``fc.weight`` for a parametrized or ``weight_norm`` module."""
    from torch.nn.utils import parametrize
    aliases = [
        f"{prefix}{attribute}" for prefix, attribute in _hooked_attributes(model)
    ]
    for path, module in model.named_modules():
        if parametrize.is_parametrized(module):
            prefix = f"{path}." if path else ""
            aliases.extend(f"{prefix}{attribute}" for attribute in module.parametrizations)
    return aliases


# Conversions a copy may make; positions don't convert.
_RECIPE_CONVERSIONS = frozenset({"to", "type", "float", "double", "half", "bfloat16"})


def _replay_recipe(recipe, leaves: dict[str, torch.Tensor]):
    """Evaluate ``recipe`` with ``leaves`` for the model's tensors."""
    if isinstance(recipe, tuple) and len(recipe) == 2 and recipe[0] == "leaf":
        return leaves[recipe[1]]
    if isinstance(recipe, tuple) and len(recipe) == 3 and callable(recipe[0]):
        func, arguments, keywords = recipe
        args = _replay_argument(arguments, leaves)
        kwargs = dict(_replay_argument(keywords, leaves))
        if getattr(func, "__name__", "") in _RECIPE_CONVERSIONS:
            return args[0]
        return func(*args, **kwargs)
    if (
        isinstance(recipe, tuple) and len(recipe) == 2 and isinstance(recipe[0], tuple)
        and isinstance(recipe[1], int)
    ):
        return _replay_recipe(recipe[0], leaves)[recipe[1]]
    raise ValueError("not a recipe")


def _replay_argument(value, leaves: dict[str, torch.Tensor]):
    if isinstance(value, tuple) and value:
        tag = value[0]
        if tag == "leaf" or callable(tag) or (
            len(value) == 2 and isinstance(tag, tuple) and isinstance(value[1], int)
        ):
            return _replay_recipe(value, leaves)
        if tag in {"tuple", "list"} and len(value) == 2 and isinstance(value[1], tuple):
            items = [_replay_argument(item, leaves) for item in value[1]]
            return tuple(items) if tag == "tuple" else items
        if tag == "slice":
            return slice(*value[1:])
        if tag == "object":
            raise ValueError("an argument recipes can't rebuild")
    if isinstance(value, str) and value == "...":
        return Ellipsis
    return value


def _copy_positions(
    weight: _DerivedWeight, leaves: dict[str, torch.Tensor], parameters: dict[int, tuple],
) -> tuple[int, torch.Tensor] | None:
    """``(parameter storage, the parameter element at each storage element
    of the copy)`` of a weight copied from one parameter, as
    ``w.t().contiguous()`` or ``w.clone()`` copies it, or ``None``."""
    if not weight.copy or len(weight.sources) != 1:
        return None
    (source,) = weight.sources
    if source not in parameters:
        return None
    positions: dict[str, torch.Tensor] = {}
    for name in _recipe_leaves(weight.recipe):
        tensor = leaves.get(name)
        if tensor is None or tensor.untyped_storage().data_ptr() != source:
            return None
        base = torch.arange(_storage_numel(tensor), dtype=torch.float64)
        positions[name] = base.as_strided(tensor.shape, tensor.stride(), tensor.storage_offset())
    copy = weight.tensor
    try:
        ids = _replay_recipe(weight.recipe, positions)
        if not isinstance(ids, torch.Tensor) or ids.shape != copy.shape:
            return None
        found = torch.full((_storage_numel(copy),), -1, dtype=torch.long)
        found.as_strided(copy.shape, copy.stride(), copy.storage_offset()).copy_(ids.long())
    except (RuntimeError, TypeError, ValueError, IndexError, KeyError):
        return None
    return source, found


def _strided_view(ids: torch.Tensor) -> tuple[int, tuple[int, ...], tuple[int, ...]] | None:
    """``(offset, shape, strides)`` of the storage view whose elements are
    ``ids``, if one is."""
    if not ids.numel() or bool((ids < 0).any()):
        return None
    flat = ids.reshape(-1)
    offset = int(flat[0])
    strides = []
    for dim, size in enumerate(ids.shape):
        if size > 1:
            index = [0] * ids.ndim
            index[dim] = 1
            strides.append(int(ids[tuple(index)]) - offset)
        else:
            strides.append(0)
    numel = int(ids.max()) + 1
    try:
        rebuilt = torch.arange(numel, dtype=torch.long).as_strided(
            tuple(ids.shape), tuple(strides), offset,
        )
    except RuntimeError:
        return None
    if not torch.equal(rebuilt, ids):
        return None
    return offset, tuple(int(size) for size in ids.shape), tuple(strides)
