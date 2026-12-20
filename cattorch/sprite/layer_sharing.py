"""Share the code of a transformer's repeated layers in one custom block.

When every ``blocks.N`` layer compiles to the same operations,
``_share_repeated_transformer_layers`` keeps layer zero's code as the warp
block ``cattorch shared transformer layer``, concatenates the weights that
differ between layers into banks, and calls the block once per layer with
the bank offsets (and, for banked K/V caches, the cache offset) set before
each call.
"""

from __future__ import annotations

import logging
import math
import uuid

import numpy as np
import torch

from cattorch.capture.op_sets import _layer_path

from cattorch.sprite.procedures import (
    add_definition, chain_tail, detach_root, merge_variables_by_name, root_blocks, suffix_ids,
)
from cattorch.config.storage import StorageConfig
from cattorch.scratch.dsl import (
    Program, call, copy_list, set_var, var,
)
from cattorch.scratch.remap import remap_ids
from cattorch.scratch.tensor_adder import StaticValues
from cattorch.capture.graph import _GraphInfo


log = logging.getLogger(__name__)


# The offset of the current layer's rows in the banked K/V caches, which the
# shared layer's cached attention adds to its cache indices.
_LAYER_CACHE_BASE = "cattorch layer cache base"
# The list a shared layer reads its input from when that input can't be
# overwritten between layers: a public input, or a value still read after
# the layers.
_LAYER_INPUT_COPY = "cattorch shared layer input"
# The custom block holding layer 0's code, which every layer calls.
SHARED_LAYER_PROCEDURE = "cattorch shared transformer layer"

# Why a graph's layers weren't shared, when it has nothing to share. A
# program warns about this only when none of its entry points has layers.
_SHARED_MODULES = (
    "(layer sharing shares submodules named `blocks.0`, `blocks.1`, ..., or "
    "`layers.N` / `layer.N` / `h.N`, such as the items of a repeated layer "
    "`nn.ModuleList`)"
)
NO_REPEATED_LAYERS = f"it has no repeated layers to share {_SHARED_MODULES}"
NO_REPEATED_LAYERS_IN_PROGRAM = (
    f"none of its entry points has repeated layers to share {_SHARED_MODULES}"
)


def layer_sharing_warning(reason: str, entry_point: str | None = None) -> str:
    """The warning that ``layer_sharing=True`` didn't share layers, and why."""
    if entry_point is None:
        return (
            f"layer_sharing=True didn't share the model's layers: {reason}; "
            "it was exported without layer sharing"
        )
    return (
        f"layer_sharing=True didn't share the layers of entry point "
        f"{entry_point!r}: {reason}; that entry point was exported without "
        "layer sharing"
    )


def _graph_layer(node) -> int | None:
    path = _layer_path(node)
    return None if path is None else path[1]


def _offset_index(blocks: dict, identifier: str, offset: list) -> None:
    """Make an ``item of list`` block read ``offset`` items further on."""
    block = blocks[identifier]
    add_id = f"cattorch_layer_bank_index_{uuid.uuid4().hex}"
    old_index = block["inputs"]["INDEX"]
    blocks[add_id] = {
        "opcode": "operator_add", "next": None, "parent": identifier,
        "inputs": {"NUM1": old_index, "NUM2": offset},
        "fields": {}, "shadow": False, "topLevel": False,
    }
    if (
        isinstance(old_index, list) and len(old_index) > 1
        and old_index[0] == 3 and isinstance(old_index[1], str)
        and old_index[1] in blocks
    ):
        blocks[old_index[1]]["parent"] = add_id
    block["inputs"]["INDEX"] = [3, add_id, [4, 0]]


def _weight_label(nodes: dict, list_name: str, layer: int) -> str:
    """The weight a list holds, named after the module of ``layer`` that reads it."""
    node = nodes.get(list_name.removeprefix("W_"))
    for user in () if node is None else node.users:
        stack = tuple(user.meta.get("nn_module_stack", {}).values())
        if stack and stack[-1] and stack[-1][0] and _graph_layer(user) == layer:
            return f"a weight of `{stack[-1][0].lstrip('.')}`"
    return f"a weight of layer `blocks.{layer}`"


def _format_label(found: tuple[str, int]) -> str:
    precision, group_size = found
    return f"{precision} in groups of {group_size}" if precision.startswith("int") else precision


def _chain_until(blocks: dict, start: str, stop: str | None) -> list[str]:
    chain = []
    current = start
    while current is not None and current != stop:
        if current not in blocks or current in chain:
            raise ValueError("malformed generated command chain")
        chain.append(current)
        current = blocks[current].get("next")
    if stop is not None and current != stop:
        raise ValueError("repeated layer roots are not consecutive")
    return chain


def _descendants(
    blocks: dict, commands: set[str], all_commands: set[str],
) -> set[str]:
    """Return nested blocks whose nearest command-chain ancestor is owned."""
    owned = set(commands)
    for identifier, block in blocks.items():
        if identifier in all_commands:
            continue
        parent = block.get("parent")
        visited = set()
        while parent is not None and parent not in all_commands and parent not in visited:
            visited.add(parent)
            parent = blocks.get(parent, {}).get("parent")
        if parent in commands:
            owned.add(identifier)
    return owned


def _program_stack(sprite: dict, program) -> tuple[str, str]:
    """Merge a DSL stack by display name and return its root and tail."""
    data = program.compile()
    data = suffix_ids(data, uuid.uuid4().hex[:8], ("blocks", "variables", "lists"))
    blocks = data["blocks"]
    root = root_blocks(blocks)[0]
    tail = chain_tail(blocks, root)

    mapping = {}
    for section in ("variables", "lists"):
        existing = {entry[0]: identifier for identifier, entry in sprite[section].items()}
        for identifier, entry in data[section].items():
            if entry[0] in existing:
                mapping[identifier] = existing[entry[0]]
            else:
                sprite[section][identifier] = entry
    if mapping:
        blocks = remap_ids(blocks, mapping)
    sprite["blocks"].update(blocks)
    return root, tail


def _share_repeated_transformer_layers(
    sprite: dict, compiler, storage: StorageConfig, *,
    layer_tail: tuple[str, str] | None = None,
    cache_reason: str | None = None,
    recorder=None,
) -> str | None:
    """Factor structurally identical ``blocks.N`` slabs into one warp block.

    Scratch cannot pass lists to custom blocks. The shared slab therefore uses
    the first layer's activation lists, copies only its final hidden state
    between calls, and selects concatenated weight banks through scalar bases.
    ``layer_tail`` is ``(gate, final)``: the gate variable is set to 1 before
    each call, and to the ``final`` variable's value before the last one.

    Returns ``None`` when the layers were shared, and otherwise why not, as
    a clause for a user-facing warning (``NO_REPEATED_LAYERS`` when there is
    nothing to share); the sprite is then unchanged. ``cache_reason`` is why
    a generation step's K/V caches couldn't be banked. ``recorder`` (the
    quantization report's ``_StaticSourceRecorder``) learns which layers'
    weights each bank holds.
    """
    def reject(reason: str) -> str:
        log.info("Shared transformer layer skipped: %s", reason)
        return reason

    nodes = {node.name: node for node in compiler.graph.nodes}
    # Each root's code computes its node, or for a fusion every node the
    # fusion covers; it belongs to their layer, or to none (outside code).
    covered = {
        record.key.name: record.covered for record in compiler.graph.fusion_records
    }
    emitted: list[tuple[str, str, int | None]] = []
    # Why the layers' code can't be cut out of the script, reported after the
    # dataflow checks, whose reasons say more.
    structure: str | None = None
    for name, root_id in compiler.emitted_roots[:compiler.node_roots]:
        if name not in nodes:
            continue
        owners = {
            _graph_layer(node) for node in covered.get(name, (nodes[name],))
            if node.op == "call_function"
        }
        if len(owners) > 1:
            order = {node.name: index for index, node in enumerate(compiler.graph.nodes)}
            spans = [
                order[node.name] for node in compiler.graph.nodes
                if node.op == "call_function" and _graph_layer(node) is not None
            ]
            if any(
                _graph_layer(node) is None and min(spans) < order[node.name] < max(spans)
                for node in covered.get(name, ())
            ):
                structure = structure or "code from outside the `blocks.N` layers runs between them"
            structure = structure or (
                f"an operation of layer `blocks.{max(item for item in owners if item is not None)}` "
                + ("is compiled together with code from outside the layers"
                   if None in owners else "is compiled together with another layer's")
                + ", so the layers' code can't be separated"
            )
            owners = {None}
        emitted.append((name, root_id, owners.pop() if owners else None))
    # Every layer, including one whose operations all run in another's code.
    layers = sorted({
        layer for layer in (
            _graph_layer(node) for node in compiler.graph.nodes if node.op == "call_function"
        ) if layer is not None
    })
    if len(layers) < 2:
        return reject(NO_REPEATED_LAYERS)
    lists = sorted({
        path[0] for path in map(_layer_path, compiler.graph.nodes) if path is not None
    })
    if len(lists) > 1:
        return reject(
            "its layers are in more than one `blocks` list "
            f"({', '.join(f'`{name}`' for name in lists)}), and only one can share"
        )
    if layers != list(range(len(layers))):
        return reject(
            "its `blocks.N` layers aren't numbered consecutively from `blocks.0` "
            f"(found {', '.join(f'`blocks.{layer}`' for layer in layers)})"
        )
    coded = {layer for _, _, layer in emitted}
    for layer in layers:
        if layer not in coded:
            structure = structure or f"layer `blocks.{layer}` has no code of its own to share"
    if structure is None:
        # Each layer's code must run as one stretch, layer after layer, with
        # no code from outside the layers in between.
        sequence = [layer for _, _, layer in emitted]
        first = sequence.index(layers[0])
        last = len(sequence) - 1 - sequence[::-1].index(layers[-1])
        stretch = sequence[first:last + 1]
        if None in stretch:
            structure = "code from outside the `blocks.N` layers runs between them"
        elif stretch != sorted(layer for layer in stretch if layer is not None):
            structure = "the layers' code doesn't run one layer after another"
    if (
        compiler.graph.generation.first_cache is not None
        and not compiler.graph.generation.banked_caches
    ):
        # Cached K/V lists are statically named in Scratch. Until attention is
        # split into thin per-layer cache wrappers, sharing the whole slab
        # would incorrectly direct every call to layer zero's cache.
        return reject(cache_reason or "its layers' K/V caches can't be shared")

    grouped = [
        [(name, root) for name, root, found in emitted if found == layer]
        for layer in layers
    ]
    def literals(value):
        """An argument with tensors blanked out: what the code bakes in."""
        if isinstance(value, torch.fx.Node):
            return None
        if isinstance(value, (list, tuple)):
            return tuple(literals(item) for item in value)
        if isinstance(value, dict):
            return tuple(sorted((key, literals(item)) for key, item in value.items()))
        if isinstance(value, torch.Tensor):
            return tuple(value.shape), str(value.dtype)
        return repr(value)

    # Constants such as an attention window or a scale are compiled into each
    # layer's code, so layers that differ in them can't share it.
    # Fused nodes have no root of their own, so compare every node.
    signatures = [
        [
            (
                str(node.target), literals(node.meta.get("val")),
                literals(node.args), literals(dict(node.kwargs)),
            )
            for node in compiler.graph.nodes
            if node.op == "call_function" and _graph_layer(node) == layer
        ]
        for layer in layers
    ]
    for layer, signature in zip(layers[1:], signatures[1:]):
        if signature != signatures[0]:
            return reject(
                f"layer `blocks.{layer}` doesn't compute the same operations as "
                "`blocks.0` (its shapes, constants or operations differ)"
            )

    # Every call runs layer zero's code on layer zero's lists, and only one
    # tensor is carried from call to call. So each layer must read the
    # previous layer's output (layer zero: its input) and otherwise only
    # tensors from before the layers, in the same places as every other
    # layer, and only its output may be read outside it: by the next layer
    # alone, or, for the last layer, by the rest of the model.
    graph = compiler.graph

    def root(name: str) -> str:
        """The tensor whose list ``name`` is, through no-op aliases."""
        seen = set()
        while name in graph.aliases and name not in seen:
            seen.add(name)
            name = graph.aliases[name]
        return name

    def is_weight(name: str) -> bool:
        return (
            (name in nodes and nodes[name].op == "get_attr")
            or name in graph.generated_weights
            or graph.resolve_weight(name) is not None
        )

    position = {node.name: index for index, node in enumerate(graph.nodes)}
    layer_names = [
        {node.name for node in graph.nodes if _graph_layer(node) == layer}
        for layer in layers
    ]
    # Who reads each tensor; "" is the model's return.
    readers: dict[str, set[str]] = {}
    for node in graph.nodes:
        if node.name in graph.aliases:
            continue
        for argument in node.all_input_nodes:
            readers.setdefault(root(argument.name), set()).add(node.name)
    for name, _, _ in graph.outputs:
        readers.setdefault(root(name), set()).add("")

    layers_end = max(position[name] for name in layer_names[-1])
    output_nodes = []
    for index, members in enumerate(layer_names):
        layer = layers[index]
        last = index + 1 == len(layers)
        passed = sorted(
            (
                name for name in members
                if not is_weight(name) and readers.get(name, set()) - members
            ),
            key=position.__getitem__,
        )
        if not passed:
            return reject(
                f"layer `blocks.{layer}`'s output isn't read by the "
                + ("rest of the model" if last else "next layer")
            )
        if len(passed) > 1:
            return reject(
                f"more than one tensor of layer `blocks.{layer}` is read outside it "
                "(a shared layer passes on only its output)"
            )
        (output,) = passed
        # Who else reads it; the last layer's output is for the rest of the model.
        elsewhere = set() if last else readers[output] - members - layer_names[index + 1]
        if any(
            reader in nodes and _graph_layer(nodes[reader]) is None
            and position[reader] < layers_end
            for reader in elsewhere
        ):
            return reject("code from outside the `blocks.N` layers runs between them")
        if elsewhere:
            return reject(
                f"layer `blocks.{layer}`'s output is read after the next layer, "
                "such as by a skip connection (a shared layer's output is "
                "overwritten by the next call)"
            )
        if output not in compiler.scope.assignments:
            return reject(
                f"layer `blocks.{layer}`'s output is fused into the operation that "
                "reads it, so there is no list to pass between the calls"
            )
        output_nodes.append(output)

    def inputs_read(index: int, carried: str | None) -> list:
        """What each operation of a layer reads, by role."""
        own = {
            node.name: place
            for place, node in enumerate(node for node in graph.nodes
                                          if node.op == "call_function"
                                          and node.name in layer_names[index])
        }
        found: list = []
        for node in graph.nodes:
            if node.op != "call_function" or node.name not in layer_names[index]:
                continue
            for argument in node.all_input_nodes:
                name = root(argument.name)
                if is_weight(argument.name) or is_weight(name):
                    found.append("weight")
                elif name in own:
                    found.append(own[name])
                elif name == carried:
                    found.append("carried")
                else:
                    found.append(("before", name))
        return found

    expected = inputs_read(1, output_nodes[0])
    first_reads = inputs_read(0, None)
    entering = {
        role for role, wanted in zip(first_reads, expected) if wanted == "carried"
    } if len(first_reads) == len(expected) else set()
    first_input = None
    if len(entering) == 1 and isinstance(role := next(iter(entering)), tuple):
        first_input = role[1]
    for index, layer in enumerate(layers):
        carried_in = first_input if index == 0 else output_nodes[index - 1]
        if carried_in is None or inputs_read(index, carried_in) != expected:
            return reject(
                f"layer `blocks.{layer}` reads different tensors from the other "
                "layers (each layer may read only the previous layer's output, "
                "and the same tensors from before the layers)"
            )
    assert first_input is not None

    def list_of(name: str) -> str | None:
        if name in compiler.scope.assignments:
            return f"T{compiler.scope.assignments[name]}"
        return graph.input_names.get(name)

    for name in (first_input, *(role[1] for role in expected if isinstance(role, tuple))):
        if list_of(name) is None and isinstance(nodes[name].meta.get("val"), torch.Tensor):
            return reject(
                "layer `blocks.0` reads a tensor from before the layers that is "
                "fused into its code, so the other layers can't share that code"
            )
    input_list = list_of(first_input)
    if input_list is None:
        return reject("layer `blocks.0`'s input has no list of its own")
    output_lists = [f"T{compiler.scope.assignments[name]}" for name in output_nodes]
    output_list = output_lists[0]
    # The calls copy each layer's output into the first layer's input list.
    # A public input list must keep the caller's values, and a value read
    # again after the layers must survive them: the first layer then reads
    # a private copy instead.
    first_position = min(position[name] for name in layer_names[0])
    copy_input = first_input in graph.input_names or any(
        reader == "" or (reader not in layer_names[0] and position[reader] > first_position)
        for reader in readers.get(first_input, ())
    )
    if structure is not None:
        return reject(structure)
    blocks = sprite["blocks"]
    starts = [group[0][1] for group in grouped]
    emitted_roots = [root for _, root in compiler.emitted_roots]
    last_position = max(emitted_roots.index(root) for _, root in grouped[-1])
    successor = emitted_roots[last_position + 1] if last_position + 1 < len(emitted_roots) else None
    try:
        command_groups = [
            _chain_until(blocks, start, starts[index + 1] if index + 1 < len(starts) else successor)
            for index, start in enumerate(starts)
        ]
    except ValueError:
        return reject("code from outside the `blocks.N` layers runs between them")
    # Every root in a layer's stretch of the script is one of that layer's.
    root_layer = {root: layer for _, root, layer in emitted}
    for layer, commands in zip(layers, command_groups):
        if any(root_layer.get(command, layer) != layer for command in commands):
            return reject("code from outside the `blocks.N` layers runs between them")
    main_root = next(
        identifier for identifier in root_blocks(blocks)
        if blocks[identifier].get("opcode") != "procedures_definition"
    )
    all_commands = set(_chain_until(blocks, main_root, None))
    owned_groups = [
        _descendants(blocks, set(commands), all_commands)
        for commands in command_groups
    ]

    static_names = {f"W_{name}" for name in compiler.statics.lists}
    list_ids = {entry[0]: identifier for identifier, entry in sprite["lists"].items()}
    role_names = []
    for owned in owned_groups:
        read: list[str] = []
        for identifier, block in blocks.items():
            if identifier not in owned:
                continue
            field = block.get("fields", {}).get("LIST")
            if field and field[0] in static_names and field[0] not in read:
                read.append(field[0])
        role_names.append(read)
    if not role_names[0]:
        return reject("its layers have no weights")
    if any(len(names) != len(role_names[0]) for names in role_names):
        log.info("Repeated layer static roles: %s", role_names)
        return reject(
            "its layers don't read the same number of distinct weight tensors "
            "(weights with identical values are stored once, so a layer whose "
            "weights repeat each other or another layer's reads fewer)"
        )

    bank_roles = []
    for role, names in enumerate(zip(*role_names)):
        if len(set(names)) == 1:
            continue
        entries = [sprite["lists"][list_ids[name]] for name in names]
        sizes = [len(entry[1]) for entry in entries]
        if len(set(sizes)) != 1:
            return reject("a weight tensor's stored size differs between layers")
        # Logical layer banks may exceed one physical Scratch list. The
        # ordinary precision-aware sharder runs after this transform and
        # rewrites indexed reads across row-aligned physical shards.
        bank_roles.append((role, names, sizes[0]))
    if not bank_roles:
        return reject("its layers have identical weights, so they have no per-layer weights to bank")
    banked = [name for _, names, _ in bank_roles for name in names]
    if len(set(banked)) != len(banked):
        # A deduplicated tensor read by only some layers, or in a different
        # role per layer, can't become one row of a bank.
        return reject(
            "a weight tensor with the same values is used by some layers but "
            "not others, or in a different place in different layers"
        )
    log.info("Repeated layer bank roles: %s", bank_roles)

    # In the blocks' own order: the edits below add blocks as they go.
    layer_zero_owned = [identifier for identifier in blocks if identifier in owned_groups[0]]

    # Finish every fallible structural check before changing the sprite or the
    # compiler's static tensors.  A rejected candidate must be a true no-op:
    # leaving a half-built bank behind makes later layers silently read layer
    # zero's weights even though no shared procedure was installed.
    for _, names, _ in bank_roles:
        winner_id = list_ids[names[0]]
        for identifier in layer_zero_owned:
            block = blocks.get(identifier)
            field = block.get("fields", {}).get("LIST") if block else None
            if field and field[1] == winner_id and block["opcode"] != "data_itemoflist":
                return reject(
                    "an operation in the layers uses a weight in a way other than "
                    "reading it item by item, so it can't read the weight from a "
                    "per-layer bank"
                )

    # Storage keeps a bank in one format. If the layers' weights in one role
    # are stored differently (another quantization override, group size, or
    # none), no format reproduces them all, and the bank would hold every
    # layer's weights in float16.
    from cattorch.storage.static import _static_storage_group_size, _static_storage_precision

    def stored_as(name: str) -> tuple[str, int]:
        key = name.removeprefix("W_")
        tensor = compiler.statics.lists[key]
        layout = compiler.statics.interleaved_layouts.get(key, ())
        return (
            _static_storage_precision(
                tensor, storage, compiler.statics.effective_ndims.get(key), layout,
                compiler.statics.source_numels.get(key),
            ),
            _static_storage_group_size(tensor, storage, layout),
        )

    for _, names, _ in bank_roles:
        formats = [stored_as(name) for name in names]
        # A large integer table and a floating weight can both use the
        # float32 codec. Mixing them would bypass integer validation.
        dtypes = {compiler.statics.lists[name.removeprefix("W_")].dtype for name in names}
        if len(dtypes) > 1 and not all(dtype.is_floating_point for dtype in dtypes):
            return reject("a non-floating weight has different dtypes across layers")
        for index, stored in enumerate(formats):
            if stored != formats[0]:
                # Either layer's settings may be the odd ones out.
                return reject(
                    f"{_weight_label(nodes, names[0], layers[0])} and "
                    f"{_weight_label(nodes, names[index], layers[index])} are stored "
                    f"in different formats ({_format_label(formats[0])} and "
                    f"{_format_label(stored)}), for example because one of them is "
                    "quantized differently, and one bank of layer weights is stored "
                    "in one format"
                )

    # Code outside the layers that reads a banked weight (a tied output head,
    # or a tensor deduplicated with a layer's weight) keeps reading the same
    # values: item by item from the bank, at that layer's offset, or else
    # from its own list.
    all_owned = set().union(*owned_groups)
    outside_reads: dict[str, list[str]] = {}
    other_uses: set[str] = set()

    def note_reporters(value):
        if isinstance(value, list):
            if len(value) >= 3 and value[0] == 13:
                other_uses.add(value[2])
            for part in value:
                note_reporters(part)

    for identifier, block in blocks.items():
        if identifier in all_owned or not isinstance(block, dict):
            continue
        field = block.get("fields", {}).get("LIST")
        if field and len(field) >= 2:
            if block.get("opcode") == "data_itemoflist":
                outside_reads.setdefault(field[1], []).append(identifier)
            else:
                other_uses.add(field[1])
        for value in block.get("inputs", {}).values():
            note_reporters(value)
    from cattorch.scratch.sharding import SCRATCH_LIST_LIMIT

    standalone: set[str] = set()
    for _, names, _ in bank_roles:
        alignments = [compiler.statics.shard_alignments.get(name, 1) for name in names]
        for name in names:
            segments = compiler.statics.interleaved_layouts.get(name.removeprefix("W_"), ())
            alignments.extend(4 * inner for _, _, inner in segments)
        if math.lcm(*alignments) > SCRATCH_LIST_LIMIT:
            return reject("the common weight bank alignment exceeds the Scratch list limit")
        for index, name in enumerate(names):
            if list_ids[name] not in other_uses:
                continue
            if index == 0:
                return reject(
                    f"code outside the layers uses "
                    f"{_weight_label(nodes, name, layers[0])} in a way other than "
                    "reading it item by item, so it can't read it from a bank"
                )
            standalone.add(name)

    # Without a predecessor the first layer starts the script, and the calls
    # take its place there.
    predecessor = next(
        (identifier for identifier, block in blocks.items() if block.get("next") == starts[0]),
        None,
    )
    if copy_input and input_list not in list_ids:
        return reject("layer `blocks.0`'s input list wasn't found")

    base_variables = []
    for role, names, size in bank_roles:
        winner_id = list_ids[names[0]]
        winner = sprite["lists"][winner_id]
        parts = [sprite["lists"][list_ids[name]][1] for name in names]
        if all(isinstance(part, StaticValues) for part in parts):
            winner[1] = StaticValues(np.concatenate([part.array for part in parts]))
        else:
            winner[1] = [value for part in parts for value in part]
        for name in names[1:]:
            if name not in standalone:
                sprite["lists"].pop(list_ids[name], None)

        def take(table: dict, name: str, key, default=None):
            # A weight that keeps its own list keeps its own storage too.
            return table.get(key, default) if name in standalone else table.pop(key, default)

        tensors = [take(compiler.statics.lists, name, name.removeprefix("W_")) for name in names]
        combined_layouts = []
        layout_offset = 0
        shard_alignments = []
        for name, tensor in zip(names, tensors):
            key = name.removeprefix("W_")
            shard_alignments.append(take(compiler.statics.shard_alignments, name, name, 1))
            for start, rows, inner in take(compiler.statics.interleaved_layouts, name, key, ()):
                combined_layouts.append((layout_offset + start, rows, inner))
            layout_offset += tensor.numel()
        all_matrix = all(isinstance(tensor, torch.Tensor) and tensor.ndim >= 2 for tensor in tensors)
        # Keep integer and boolean banks on the same storage and exactness
        # checks as the individual tensors. Floating lists may have already
        # been rounded to the requested significant figures.
        if not tensors[0].is_floating_point():
            bank_tensor = torch.cat([tensor.detach().reshape(-1) for tensor in tensors])
        elif isinstance(winner[1], StaticValues):
            bank_tensor = torch.tensor(np.asarray(winner[1], dtype=np.float64), dtype=tensors[0].dtype)
        else:
            bank_tensor = torch.tensor(winner[1], dtype=tensors[0].dtype)
        sources = [
            take(compiler.statics.source_numels, name, name.removeprefix("W_"), 0)
            for name in names
        ]
        if all_matrix and max(size, *sources) >= storage.min_quantized_values:
            matrix_shapes = {tuple(tensor.shape) for tensor in tensors}
            if len(matrix_shapes) == 1:
                bank_tensor = bank_tensor.reshape(len(names), *next(iter(matrix_shapes)))
            else:
                bank_tensor = bank_tensor.reshape(len(names), -1)
        compiler.statics.lists[names[0].removeprefix("W_")] = bank_tensor
        if recorder is not None:
            # The report traces the bank to every layer's weight, not layer 0's.
            recorder.banks[names[0].removeprefix("W_")] = tuple(
                (name.removeprefix("W_"), tensor) for name, tensor in zip(names, tensors)
            )
        if any(sources):
            # Row shards of weights: kept like those weights.
            compiler.statics.source_numels[names[0].removeprefix("W_")] = max(
                bank_tensor.numel(), *sources,
            )
        bank_alignment = math.lcm(
            *shard_alignments,
            *(4 * inner for _, _, inner in combined_layouts),
        )
        if bank_alignment > 1:
            compiler.statics.shard_alignments[names[0]] = bank_alignment
        if combined_layouts:
            compiler.statics.interleaved_layouts[
                names[0].removeprefix("W_")
            ] = tuple(combined_layouts)

        base_name = f"cattorch layer weight base {role}"
        base_id = f"cattorch_layer_weight_base_{role}_{uuid.uuid4().hex[:8]}"
        sprite["variables"][base_id] = [base_name, 0]
        base_variables.append((base_name, size))
        for identifier in list(layer_zero_owned):
            block = blocks.get(identifier)
            field = block.get("fields", {}).get("LIST") if block else None
            if not field or field[1] != winner_id:
                continue
            field[0] = winner[0]
            _offset_index(blocks, identifier, [3, [12, base_name, base_id], [10, ""]])
        # Outside reads of a later layer's weight read its rows of the bank.
        for index, name in enumerate(names[1:], 1):
            if name in standalone:
                continue
            for identifier in outside_reads.get(list_ids[name], ()):
                blocks[identifier]["fields"]["LIST"][0:2] = [winner[0], winner_id]
                _offset_index(blocks, identifier, [1, [4, str(index * size)]])

    carried = input_list
    if copy_input:
        carried = _LAYER_INPUT_COPY
        source_id = list_ids[input_list]
        carried_id = f"cattorch_shared_layer_input_{uuid.uuid4().hex[:8]}"
        sprite["lists"][carried_id] = [carried, []]
        input_node = nodes.get(first_input)
        shape = tuple(input_node.meta["val"].shape) if input_node is not None else ()
        capacity = (
            compiler.graph.runtime_capacity(first_input, shape)
            if first_input in compiler.graph.dynamic_axes
            else math.prod(shape)
        )
        compiler.logical_sizes[carried] = max(compiler.logical_sizes.get(carried, 0), capacity)

        def point_at_copy(value):
            if isinstance(value, list):
                if len(value) >= 3 and value[0] == 13 and value[2] == source_id:
                    value[1:3] = [carried, carried_id]
                for part in value:
                    point_at_copy(part)

        for identifier in layer_zero_owned:
            block = blocks.get(identifier)
            if block is None:
                continue
            for field in block.get("fields", {}).values():
                if isinstance(field, list) and len(field) >= 2 and field[1] == source_id:
                    field[0:2] = [carried, carried_id]
            for value in block.get("inputs", {}).values():
                point_at_copy(value)

    log.info(
        "Repeated layer activation path: input=%s carried=%s outputs=%s",
        input_list, carried, output_lists,
    )

    first_end = command_groups[0][-1]
    first_position_xy = {
        key: blocks[starts[0]][key] for key in ("x", "y") if key in blocks[starts[0]]
    }
    blocks[first_end]["next"] = None
    procedure_name = SHARED_LAYER_PROCEDURE
    definition = f"cattorch_shared_layer_definition_{uuid.uuid4().hex[:8]}"
    prototype = f"cattorch_shared_layer_prototype_{uuid.uuid4().hex[:8]}"
    add_definition(blocks, definition, prototype, procedure_name, starts[0], x=640, y=0)
    detach_root(blocks[starts[0]], definition)

    for owned in owned_groups[1:]:
        for identifier in owned:
            blocks.pop(identifier, None)

    body: list = []
    copy_index = "cattorch shared layer copy index"

    if carried != input_list:
        body.extend(copy_list(input_list, carried, copy_index))
    cache_base = _LAYER_CACHE_BASE if compiler.graph.generation.banked_caches else None
    for layer in layers:
        body.extend(set_var(name, layer * size) for name, size in base_variables)
        if layer_tail is not None:
            gate, final = layer_tail
            body.append(set_var(gate, var(final) if layer == layers[-1] else 1))
        if cache_base is not None:
            body.append(set_var(
                cache_base,
                layer * compiler.graph.generation.cache_layer_width,
            ))
        body.append(call(procedure_name))
        if layer != layers[-1] and carried != output_list:
            body.extend(copy_list(output_list, carried, copy_index))
    final_output_list = output_lists[-1]
    if final_output_list != output_list:
        body.extend(copy_list(output_list, final_output_list, copy_index))
    wrapper = Program(
        "shared_layer_calls",
        variables=(
            copy_index,
            *(name for name, _ in base_variables),
            *((cache_base,) if cache_base is not None else ()),
            *(layer_tail or ()),
        ),
        lists=tuple(dict.fromkeys((input_list, carried, output_list, final_output_list))),
        body=tuple(body),
    )
    wrapper_root, wrapper_tail = _program_stack(sprite, wrapper)
    # `_program_stack` may replace its temporary block dictionary while
    # remapping data IDs; refresh the shared reference before splicing.
    blocks = sprite["blocks"]
    if predecessor is None:
        # The calls start the script, where the first layer was.
        blocks[wrapper_root]["parent"] = None
        blocks[wrapper_root]["topLevel"] = True
        blocks[wrapper_root].pop("x", None)
        blocks[wrapper_root].pop("y", None)
        blocks[wrapper_root].update(first_position_xy)
    else:
        blocks[predecessor]["next"] = wrapper_root
        detach_root(blocks[wrapper_root], predecessor)
    blocks[wrapper_tail]["next"] = successor
    if successor in blocks:
        blocks[successor]["parent"] = wrapper_tail

    log.info(
        "Shared wrapper splice root=%s parent=%s top=%s",
        wrapper_root,
        sprite["blocks"][wrapper_root].get("parent"),
        sprite["blocks"][wrapper_root].get("topLevel"),
    )
    if cache_base is not None:
        merge_variables_by_name(sprite, {cache_base})
    if layer_tail is not None:
        merge_variables_by_name(sprite, set(layer_tail))
    return None


def _bank_generation_caches(graph: _GraphInfo) -> bool:
    """Interleave layer caches so one shared layer body can address them.

    Rows are appended token-major and layer-minor. A shared transformer
    procedure selects its layer with ``_LAYER_CACHE_BASE``; cached attention
    advances between tokens by the complete per-token bank width.
    """
    generation = graph.generation
    score_entries = list(generation.score_caches.items())
    value_entries = list(generation.value_caches.items())
    if len(score_entries) < 2 or len(score_entries) != len(value_entries):
        return False
    widths = [generation.cache_widths[cache] for _, cache in (*score_entries, *value_entries)]
    if len(set(widths)) != 1:
        log.info("Banked generation caches skipped: per-layer widths differ")
        return False

    layer_width = widths[0]
    layers = len(score_entries)
    bank_width = layers * layer_width
    key_bank = "cattorch K cache"
    value_bank = "cattorch V cache"
    generation.score_caches = {name: key_bank for name, _ in score_entries}
    generation.value_caches = {name: value_bank for name, _ in value_entries}
    generation.cache_widths = {key_bank: bank_width, value_bank: bank_width}
    generation.first_cache = (key_bank, bank_width)
    generation.banked_caches = True
    generation.cache_layers = layers
    generation.cache_layer_width = layer_width
    return True


def _layers_can_share_caches(graph: _GraphInfo) -> bool:
    """Whether each automatic attention block sits in its own ``blocks.N`` layer."""
    by_name = {node.name: node for node in graph.nodes}
    layers = [_graph_layer(by_name[name]) for name in graph.generation.score_caches]
    return None not in layers and layers == list(range(len(layers)))
