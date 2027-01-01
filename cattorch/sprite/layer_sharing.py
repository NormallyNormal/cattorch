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
from cattorch.interface import shard_name as physical_shard_name
from cattorch.scratch import sharding as _sharding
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
# The custom block holding a shared layer's code (or prefix when multiple
# equivalence classes are shared as ``<SHARED_LAYER_PROCEDURE> 0``, ...).
SHARED_LAYER_PROCEDURE = "cattorch shared transformer layer"


def is_shared_layer_procedure(proccode: str) -> bool:
    """Whether ``proccode`` is a procedure created by layer sharing."""
    return (
        proccode == SHARED_LAYER_PROCEDURE
        or proccode.startswith(f"{SHARED_LAYER_PROCEDURE} ")
    )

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
    """Factor structurally identical ``blocks.N`` layers into shared warp blocks.

    Layers are partitioned into equivalence classes by their operation graph
    (targets, shapes, baked-in constants), dataflow roles, and per-weight
    storage/quantization formats. Each equivalence class of size >= 2 becomes
    its own warp procedure whose weight banks hold only that class's members
    (which need not be contiguous); singleton layers stay in place in the main
    script.

    Scratch cannot pass lists to custom blocks. Each shared procedure uses its
    representative layer's activation lists, copies only its final hidden state
    between calls, and selects concatenated weight banks through scalar bases.
    ``layer_tail`` is ``(gate, final)``: the gate variable is set to 1 before
    each call, and to the ``final`` variable's value before the last layer.

    When every layer falls into a single equivalence class, the generated
    procedure and helper names are unchanged (``SHARED_LAYER_PROCEDURE``,
    ``_LAYER_INPUT_COPY``, ``cattorch layer weight base {role}``).

    Returns ``None`` when at least one equivalence class was shared, and
    otherwise why not, as a clause for a user-facing warning
    (``NO_REPEATED_LAYERS`` when there is nothing to share); the sprite is
    then unchanged. ``cache_reason`` is why a generation step's K/V caches
    couldn't be banked. ``recorder`` (the quantization report's
    ``_StaticSourceRecorder``) learns which layers' weights each bank holds.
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
    # layer's code, so only layers with identical signatures share a procedure.
    # For expert-family ops, replace the per-layer registry handle with the
    # family's structural signature so identical MoE layers across different
    # indices can share a procedure.
    expert_ops = {"cattorch.routed_experts.default", "cattorch.expert_family_moe.default"}
    family_sig_cache: dict[int, tuple] = {}

    def expert_family_signature(handle: int) -> tuple:
        if handle not in family_sig_cache:
            from cattorch.models.experts import _expert_graph_signature

            family = compiler.graph.registry.expert_family(handle)
            family_sig_cache[handle] = (
                family._expert_count,
                family._state_order,
                tuple(family._bank_names.items()),
                tuple((str(bank.dtype), tuple(bank.shape)) for bank in family.unique_banks()),
                _expert_graph_signature(family.template, family._example_input),
            )
        return family_sig_cache[handle]

    def node_args_signature(node) -> tuple:
        target = str(node.target)
        if target in expert_ops and len(node.args) > 4:
            return tuple(
                expert_family_signature(int(item)) if index == 4 else literals(item)
                for index, item in enumerate(node.args)
            )
        return literals(node.args)

    # Fused nodes have no root of their own, so compare every node.
    signatures = [
        tuple(
            (
                str(node.target), literals(node.meta.get("val")),
                node_args_signature(node), literals(dict(node.kwargs)),
            )
            for node in compiler.graph.nodes
            if node.op == "call_function" and _graph_layer(node) == layer
        )
        for layer in layers
    ]

    # Global inter-layer dataflow: every layer passes exactly one carried
    # tensor to the next layer (or to the rest of the model for the last
    # layer), with no skip connections past the next layer.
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

    def inputs_read(index: int, carried: str | None) -> tuple:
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
        return tuple(found)

    def list_of(name: str) -> str | None:
        if name in compiler.scope.assignments:
            return f"T{compiler.scope.assignments[name]}"
        return graph.input_names.get(name)

    # First group by operation signature and dataflow reads so dataflow
    # rejections (such as a tensor from before the layers being fused into a
    # layer's code) are reported ahead of generic structure errors.
    op_groups: dict[tuple, list[int]] = {}
    for layer in layers:
        op_groups.setdefault(signatures[layer], []).append(layer)

    flow_candidates: list[tuple[tuple, list[int]]] = []
    first_reason: str | None = None

    def note_reason(reason: str) -> None:
        nonlocal first_reason
        if first_reason is None:
            first_reason = reason

    for op_members in op_groups.values():
        if len(op_members) < 2:
            continue
        # Partition by dataflow reads (for layers > 0, carried_in is known).
        # Layer 0 joins the first group whose non-"carried" reads match and
        # whose "carried" slots all point to one tensor from before the layers.
        by_flow: dict[tuple, list[int]] = {}
        for layer in op_members:
            if layer == 0:
                continue
            flow = inputs_read(layer, output_nodes[layer - 1])
            by_flow.setdefault(flow, []).append(layer)
        flow_groups = list(by_flow.items())

        if 0 in op_members:
            first_reads = inputs_read(0, None)
            matched_group = None
            for idx, (expected, _group_members) in enumerate(flow_groups):
                if len(first_reads) != len(expected):
                    continue
                entering = {
                    role for role, wanted in zip(first_reads, expected) if wanted == "carried"
                }
                if len(entering) != 1:
                    continue
                entry_role = next(iter(entering))
                if not isinstance(entry_role, tuple):
                    continue
                if all(
                    (wanted == "carried" and role == entry_role)
                    or (wanted != "carried" and role == wanted and role != entry_role)
                    for role, wanted in zip(first_reads, expected)
                ):
                    matched_group = idx
                    break
            if matched_group is not None:
                flow_groups[matched_group][1].insert(0, 0)
            else:
                note_reason(
                    f"layer `blocks.{op_members[0]}` reads different tensors from the other "
                    "layers (each layer may read only the previous layer's output, "
                    "and the same tensors from before the layers)"
                )

        for expected, flow_members in flow_groups:
            if len(flow_members) < 2:
                continue
            rep_flow = flow_members[0]
            if rep_flow == 0:
                first_reads = inputs_read(0, None)
                entering = {
                    role for role, wanted in zip(first_reads, expected) if wanted == "carried"
                }
                rep_in_name = next(iter(entering))[1]
            else:
                rep_in_name = output_nodes[rep_flow - 1]
            missing_before = any(
                list_of(name) is None and isinstance(nodes[name].meta.get("val"), torch.Tensor)
                for name in (rep_in_name, *(role[1] for role in expected if isinstance(role, tuple)))
            )
            if missing_before:
                note_reason(
                    f"layer `blocks.{rep_flow}` reads a tensor from before the layers that is "
                    "fused into its code, so the other layers can't share that code"
                )
                continue
            if list_of(rep_in_name) is None:
                note_reason(f"layer `blocks.{rep_flow}`'s input has no list of its own")
                continue
            flow_candidates.append((expected, flow_members))

    if structure is not None:
        if first_reason is not None and not flow_candidates:
            return reject(first_reason)
        return reject(structure)
    blocks = sprite["blocks"]
    starts = [group[0][1] for group in grouped]
    emitted_roots = [root_id for _, root_id in compiler.emitted_roots]
    last_position = max(emitted_roots.index(root_id) for _, root_id in grouped[-1])
    successor = emitted_roots[last_position + 1] if last_position + 1 < len(emitted_roots) else None
    try:
        command_groups = [
            _chain_until(blocks, start, starts[index + 1] if index + 1 < len(starts) else successor)
            for index, start in enumerate(starts)
        ]
    except ValueError:
        return reject("code from outside the `blocks.N` layers runs between them")
    # Every root in a layer's stretch of the script is one of that layer's.
    root_layer = {root_id: layer for _, root_id, layer in emitted}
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
    role_names: list[list[str]] = []
    for owned in owned_groups:
        read: list[str] = []
        for identifier, block in blocks.items():
            if identifier not in owned:
                continue
            field = block.get("fields", {}).get("LIST")
            if field and field[0] in static_names and field[0] not in read:
                read.append(field[0])
        role_names.append(read)

    # Storage keeps a bank in one format. Including each weight role's size,
    # dtype class, and storage/quantization format in the equivalence-class
    # signature puts differently-quantized layers into separate classes
    # automatically.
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

    def role_format_sig(names: list[str]) -> tuple:
        items = []
        for name in names:
            key = name.removeprefix("W_")
            dtype = compiler.statics.lists[key].dtype
            dtype_key = "float" if dtype.is_floating_point else str(dtype)
            size = len(sprite["lists"][list_ids[name]][1])
            items.append((size, dtype_key, stored_as(name)))
        return tuple(items)

    candidate_classes: list[list[int]] = []
    for expected, flow_members in flow_candidates:
        # Now split by weight role count & per-role storage format/size/dtype.
        by_weights: dict[int, list[int]] = {}
        size_mismatch = False
        format_diff_note: str | None = None
        dtype_mismatch = False
        for layer in flow_members:
            layer_role_names = role_names[layer]
            if not layer_role_names:
                note_reason("its layers have no weights")
                continue
            count_key = len(layer_role_names)
            by_weights.setdefault(count_key, []).append(layer)
        if len(by_weights) > 1:
            log.info("Repeated layer static roles: %s", [role_names[l] for l in flow_members])
            note_reason(
                "its layers don't read the same number of distinct weight tensors "
                "(weights with identical values are stored once, so a layer whose "
                "weights repeat each other or another layer's reads fewer)"
            )
        for count_members in by_weights.values():
            if len(count_members) < 2:
                continue
            by_fmt: dict[tuple, list[int]] = {}
            for layer in count_members:
                by_fmt.setdefault(role_format_sig(role_names[layer]), []).append(layer)
            if len(by_fmt) > 1:
                # Record a descriptive reason in case no group survives.
                base_layer = count_members[0]
                base_names = role_names[base_layer]
                base_sig = role_format_sig(base_names)
                for other_layer in count_members[1:]:
                    other_names = role_names[other_layer]
                    other_sig = role_format_sig(other_names)
                    if other_sig == base_sig:
                        continue
                    for role_i, (bs, os) in enumerate(zip(base_sig, other_sig)):
                        if bs == os:
                            continue
                        if bs[0] != os[0]:
                            size_mismatch = True
                        elif bs[1] != os[1]:
                            dtype_mismatch = True
                        elif bs[2] != os[2] and format_diff_note is None:
                            format_diff_note = (
                                f"{_weight_label(nodes, base_names[role_i], base_layer)} and "
                                f"{_weight_label(nodes, other_names[role_i], other_layer)} are stored "
                                f"in different formats ({_format_label(bs[2])} and "
                                f"{_format_label(os[2])}), for example because one of them is "
                                "quantized differently, and one bank of layer weights is stored "
                                "in one format"
                            )
                        break
                    break
                if size_mismatch:
                    note_reason("a weight tensor's stored size differs between layers")
                elif dtype_mismatch:
                    note_reason("a non-floating weight has different dtypes across layers")
                elif format_diff_note is not None:
                    note_reason(format_diff_note)
            for fmt_members in by_fmt.values():
                if len(fmt_members) >= 2:
                    candidate_classes.append(sorted(fmt_members))

    if not candidate_classes:
        if first_reason is not None:
            return reject(first_reason)
        if len(op_groups) > 1:
            odd = next(layer for layer in layers[1:] if signatures[layer] != signatures[0])
            return reject(
                f"layer `blocks.{odd}` doesn't compute the same operations as "
                "`blocks.0` (its shapes, constants or operations differ)"
            )
        return reject(NO_REPEATED_LAYERS)

    # Sort classes by their representative (earliest) layer index for stable output.
    candidate_classes.sort(key=lambda members: members[0])

    def note_reporters(value, target: set[str]):
        if isinstance(value, list):
            if len(value) >= 3 and value[0] == 13:
                target.add(value[2])
            for part in value:
                note_reporters(part, target)

    from cattorch.scratch.sharding import SCRATCH_LIST_LIMIT

    # Collect all "before" tensor lists referenced by any layer or post-layers
    # code so a class representative's private copy check stays safe under
    # ScopeManager list reuse across non-contiguous layers.
    all_before_lists: set[str] = set()
    for layer in layers:
        carried_in = None if layer == 0 else output_nodes[layer - 1]
        for role in inputs_read(layer, carried_in):
            if isinstance(role, tuple):
                lname = list_of(role[1])
                if lname is not None:
                    all_before_lists.add(lname)

    # Validate each candidate class completely before mutating the sprite or
    # compiler.statics. A rejected class falls back to singletons; if every
    # candidate fails, return the first reason with the sprite untouched.
    output_lists = [f"T{compiler.scope.assignments[name]}" for name in output_nodes]
    accepted: list[dict] = []
    claimed_banked: set[str] = set()

    for class_members in candidate_classes:
        rep = class_members[0]
        class_role_names = [role_names[layer] for layer in class_members]
        bank_roles = []
        for role, names in enumerate(zip(*class_role_names)):
            if len(set(names)) == 1:
                continue
            sizes = [len(sprite["lists"][list_ids[name]][1]) for name in names]
            bank_roles.append((role, names, sizes[0]))
        if not bank_roles:
            note_reason(
                "its layers have identical weights, so they have no per-layer weights to bank"
            )
            continue
        banked = [name for _, names, _ in bank_roles for name in names]
        if len(set(banked)) != len(banked) or (claimed_banked & set(banked)):
            note_reason(
                "a weight tensor with the same values is used by some layers but "
                "not others, or in a different place in different layers"
            )
            continue

        rep_owned = [identifier for identifier in blocks if identifier in owned_groups[rep]]
        class_owned = set().union(*(owned_groups[layer] for layer in class_members))
        bad_rep_use = False
        for _, names, _ in bank_roles:
            winner_id = list_ids[names[0]]
            for identifier in rep_owned:
                block = blocks.get(identifier)
                field = block.get("fields", {}).get("LIST") if block else None
                if field and field[1] == winner_id and block["opcode"] != "data_itemoflist":
                    bad_rep_use = True
                    break
            if bad_rep_use:
                break
        if bad_rep_use:
            note_reason(
                "an operation in the layers uses a weight in a way other than "
                "reading it item by item, so it can't read the weight from a "
                "per-layer bank"
            )
            continue

        outside_reads: dict[str, list[str]] = {}
        other_uses: set[str] = set()
        for identifier, block in blocks.items():
            if identifier in class_owned or not isinstance(block, dict):
                continue
            field = block.get("fields", {}).get("LIST")
            if field and len(field) >= 2:
                if block.get("opcode") == "data_itemoflist":
                    outside_reads.setdefault(field[1], []).append(identifier)
                else:
                    other_uses.add(field[1])
            for value in block.get("inputs", {}).values():
                note_reporters(value, other_uses)

        standalone: set[str] = set()
        bad_alignment = False
        bad_outside: str | None = None
        for _, names, _ in bank_roles:
            alignments = [compiler.statics.shard_alignments.get(name, 1) for name in names]
            for name in names:
                layout_segments = compiler.statics.interleaved_layouts.get(name.removeprefix("W_"), ())
                alignments.extend(4 * inner for _, _, inner in layout_segments)
            if math.lcm(*alignments) > SCRATCH_LIST_LIMIT:
                bad_alignment = True
                break
            for index, name in enumerate(names):
                if list_ids[name] not in other_uses:
                    continue
                if index == 0:
                    bad_outside = (
                        f"code outside the layers uses "
                        f"{_weight_label(nodes, name, class_members[0])} in a way other than "
                        "reading it item by item, so it can't read it from a bank"
                    )
                    break
                standalone.add(name)
            if bad_outside is not None:
                break
        if bad_alignment:
            note_reason("the common weight bank alignment exceeds the Scratch list limit")
            continue
        if bad_outside is not None:
            note_reason(bad_outside)
            continue

        # Identify the representative's input tensor and list.
        if rep == 0:
            flow = inputs_read(class_members[1], output_nodes[class_members[1] - 1])
            first_reads = inputs_read(0, None)
            entering = {
                role for role, wanted in zip(first_reads, flow) if wanted == "carried"
            }
            rep_input_node = next(iter(entering))[1]
        else:
            rep_input_node = output_nodes[rep - 1]
        input_list = list_of(rep_input_node)
        if input_list is None:
            note_reason(f"layer `blocks.{rep}`'s input has no list of its own")
            continue
        first_position = min(position[name] for name in layer_names[rep])
        copy_input = (
            rep_input_node in graph.input_names
            or input_list in set(graph.input_names.values())
            or any(
                reader == "" or (reader not in layer_names[rep] and position[reader] > first_position)
                for reader in readers.get(rep_input_node, ())
            )
            or (rep > 0 and input_list in all_before_lists)
        )
        if copy_input and input_list not in list_ids:
            note_reason(f"layer `blocks.{rep}`'s input list wasn't found")
            continue

        claimed_banked.update(banked)
        accepted.append({
            "members": class_members,
            "rep": rep,
            "rep_input_node": rep_input_node,
            "input_list": input_list,
            "output_list": output_lists[rep],
            "copy_input": copy_input,
            "bank_roles": bank_roles,
            "standalone": standalone,
            "outside_reads": outside_reads,
            "rep_owned": rep_owned,
        })

    if not accepted:
        return reject(first_reason or NO_REPEATED_LAYERS)

    # Map each layer index to its accepted class info (None for singletons).
    layer_class: dict[int, dict] = {}
    multi_class = len(accepted) > 1
    for cls_idx, info in enumerate(accepted):
        info["cls_idx"] = cls_idx
        info["procedure_name"] = (
            f"{SHARED_LAYER_PROCEDURE} {cls_idx}" if multi_class else SHARED_LAYER_PROCEDURE
        )
        info["copy_name"] = (
            f"{_LAYER_INPUT_COPY} {cls_idx}" if multi_class else _LAYER_INPUT_COPY
        )
        info["base_prefix"] = (
            f"cattorch layer weight base {cls_idx} "
            if multi_class else "cattorch layer weight base "
        )
        log.info(
            "Repeated layer class %d (members=%s) bank roles: %s",
            cls_idx, info["members"], info["bank_roles"],
        )
        for layer in info["members"]:
            layer_class[layer] = info

    # Pre-check predecessor before mutating blocks.
    predecessor = next(
        (identifier for identifier, block in blocks.items() if block.get("next") == starts[0]),
        None,
    )
    first_position_xy = {
        key: blocks[starts[0]][key] for key in ("x", "y") if key in blocks[starts[0]]
    }

    # Build weight banks and rewrite each shared class representative into a
    # warp procedure.
    for info in accepted:
        cls_idx = info["cls_idx"]
        members = info["members"]
        rep = info["rep"]
        bank_roles = info["bank_roles"]
        standalone = info["standalone"]
        outside_reads = info["outside_reads"]
        rep_owned = info["rep_owned"]
        base_prefix = info["base_prefix"]
        base_variables: list[tuple[str, int]] = []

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
                # The report traces the bank to every layer's weight, not just the rep's.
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

            base_name = f"{base_prefix}{role}"
            base_id = f"cattorch_layer_weight_base_{cls_idx}_{role}_{uuid.uuid4().hex[:8]}"
            sprite["variables"][base_id] = [base_name, 0]
            base_variables.append((base_name, size))
            for identifier in list(rep_owned):
                block = blocks.get(identifier)
                field = block.get("fields", {}).get("LIST") if block else None
                if not field or field[1] != winner_id:
                    continue
                field[0] = winner[0]
                _offset_index(blocks, identifier, [3, [12, base_name, base_id], [10, ""]])
            # Outside reads of a later layer's weight read its rows of the bank.
            for slot, name in enumerate(names[1:], 1):
                if name in standalone:
                    continue
                for identifier in outside_reads.get(list_ids[name], ()):
                    blocks[identifier]["fields"]["LIST"][0:2] = [winner[0], winner_id]
                    _offset_index(blocks, identifier, [1, [4, str(slot * size)]])

        info["base_variables"] = base_variables

        input_list = info["input_list"]
        carried = input_list
        if info["copy_input"]:
            carried = info["copy_name"]
            source_id = list_ids[input_list]
            carried_id = f"cattorch_shared_layer_input_{cls_idx}_{uuid.uuid4().hex[:8]}"
            sprite["lists"][carried_id] = [carried, []]
            input_node = nodes.get(info["rep_input_node"])
            shape = tuple(input_node.meta["val"].shape) if input_node is not None else ()
            capacity = (
                compiler.graph.runtime_capacity(info["rep_input_node"], shape)
                if info["rep_input_node"] in compiler.graph.dynamic_axes
                else math.prod(shape)
            )
            compiler.logical_sizes[carried] = max(compiler.logical_sizes.get(carried, 0), capacity)

            def point_at_copy(value):
                if isinstance(value, list):
                    if len(value) >= 3 and value[0] == 13 and value[2] == source_id:
                        value[1:3] = [carried, carried_id]
                    for part in value:
                        point_at_copy(part)

            for identifier in rep_owned:
                block = blocks.get(identifier)
                if block is None:
                    continue
                for field in block.get("fields", {}).values():
                    if isinstance(field, list) and len(field) >= 2 and field[1] == source_id:
                        field[0:2] = [carried, carried_id]
                for value in block.get("inputs", {}).values():
                    point_at_copy(value)
            if info["output_list"] == input_list:
                info["output_list"] = carried
        info["carried"] = carried
        info["slot_of"] = {layer: slot for slot, layer in enumerate(members)}

        log.info(
            "Repeated layer class %d activation path: input=%s carried=%s output=%s",
            cls_idx, input_list, carried, info["output_list"],
        )

        rep_end = command_groups[rep][-1]
        blocks[rep_end]["next"] = None
        definition = f"cattorch_shared_layer_definition_{cls_idx}_{uuid.uuid4().hex[:8]}"
        prototype = f"cattorch_shared_layer_prototype_{cls_idx}_{uuid.uuid4().hex[:8]}"
        add_definition(
            blocks, definition, prototype, info["procedure_name"], starts[rep],
            x=640 + cls_idx * 320, y=0,
        )
        detach_root(blocks[starts[rep]], definition)

        for layer in members[1:]:
            for identifier in owned_groups[layer]:
                blocks.pop(identifier, None)

    # Point hidden prefill's layer-tail guard at the representative of the last
    # layer (which stays in sprite["blocks"] even when the last layer itself was
    # absorbed into an earlier member's procedure).
    if (
        compiler.graph.generation.banked_caches
        and compiler.graph.generation.hidden_prefill_attention is not None
    ):
        last_layer = layers[-1]
        last_rep = layer_class[last_layer]["rep"] if last_layer in layer_class else last_layer
        by_name = {node.name: node for node in graph.nodes}
        compiler.graph.generation.hidden_prefill_attention = next(
            name for name in compiler.graph.generation.score_caches
            if _graph_layer(by_name[name]) == last_rep
        )

    # Splice the main script as alternating segments: DSL call wrappers for
    # shared-class layers and the untouched original command chains for
    # singleton layers.
    cache_base = _LAYER_CACHE_BASE if compiler.graph.generation.banked_caches else None
    copy_index = "cattorch shared layer copy index"
    single_full_class = (
        len(accepted) == 1 and len(accepted[0]["members"]) == len(layers)
    )
    segments: list[tuple[str, str]] = []
    pending_body: list = []
    pending_vars: list[str] = []
    pending_lists: list[str] = []
    current_list: str | None = None

    def flush_pending() -> None:
        if not pending_body:
            return
        wrapper = Program(
            "shared_layer_calls",
            variables=tuple(dict.fromkeys(pending_vars)),
            lists=tuple(dict.fromkeys(pending_lists)),
            body=tuple(pending_body),
        )
        segments.append(_program_stack(sprite, wrapper))
        pending_body.clear()
        pending_vars.clear()
        pending_lists.clear()

    def add_copy(src: str, dst: str) -> None:
        if src == dst:
            return
        pending_vars.append(copy_index)
        pending_lists.extend((src, dst))
        pending_body.extend(copy_list(src, dst, copy_index))

    for layer in layers:
        class_info = layer_class.get(layer)
        if class_info is not None:
            if layer == 0:
                current_list = class_info["input_list"]
            assert current_list is not None
            add_copy(current_list, class_info["carried"])
            pending_lists.append(class_info["carried"])
            slot = class_info["slot_of"][layer]
            for name, size in class_info["base_variables"]:
                pending_vars.append(name)
                pending_body.append(set_var(name, slot * size))
            if layer_tail is not None:
                gate, final = layer_tail
                pending_vars.extend((gate, final))
                pending_body.append(set_var(gate, var(final) if layer == layers[-1] else 1))
            if cache_base is not None:
                pending_vars.append(cache_base)
                pending_body.append(set_var(
                    cache_base,
                    layer * compiler.graph.generation.cache_layer_width,
                ))
            pending_body.append(call(class_info["procedure_name"]))
            pending_lists.append(class_info["output_list"])
            current_list = class_info["output_list"]
        else:
            # Singleton layer stays in place; copy into its expected input list
            # and set banked cache/tail variables before it runs.
            if layer > 0:
                expected_in = output_lists[layer - 1]
                assert current_list is not None
                add_copy(current_list, expected_in)
            if layer_tail is not None:
                gate, final = layer_tail
                pending_vars.extend((gate, final))
                pending_body.append(set_var(gate, var(final) if layer == layers[-1] else 1))
            if cache_base is not None:
                pending_vars.append(cache_base)
                pending_body.append(set_var(
                    cache_base,
                    layer * compiler.graph.generation.cache_layer_width,
                ))
            flush_pending()
            segments.append((starts[layer], command_groups[layer][-1]))
            current_list = output_lists[layer]

    final_output_list = output_lists[-1]
    assert current_list is not None
    if current_list != final_output_list:
        add_copy(current_list, final_output_list)
    if single_full_class:
        # Preserve exact variable/list order for single-class exports.
        info = accepted[0]
        pending_vars[:] = [
            copy_index,
            *(name for name, _ in info["base_variables"]),
            *((cache_base,) if cache_base is not None else ()),
            *(layer_tail or ()),
        ]
        pending_lists[:] = [
            info["input_list"], info["carried"], info["output_list"], final_output_list,
        ]
    flush_pending()

    # `_program_stack` may replace its temporary block dictionary while
    # remapping data IDs; refresh the shared reference before splicing.
    blocks = sprite["blocks"]
    first_root = segments[0][0]
    if predecessor is None:
        blocks[first_root]["parent"] = None
        blocks[first_root]["topLevel"] = True
        blocks[first_root].pop("x", None)
        blocks[first_root].pop("y", None)
        blocks[first_root].update(first_position_xy)
    else:
        blocks[predecessor]["next"] = first_root
        detach_root(blocks[first_root], predecessor)
    for (_, tail), (nxt, _) in zip(segments, segments[1:]):
        blocks[tail]["next"] = nxt
        detach_root(blocks[nxt], tail)
    last_tail = segments[-1][1]
    blocks[last_tail]["next"] = successor
    if successor in blocks:
        blocks[successor]["parent"] = last_tail

    log.info(
        "Shared wrapper splice root=%s parent=%s top=%s segments=%d classes=%d",
        first_root,
        sprite["blocks"][first_root].get("parent"),
        sprite["blocks"][first_root].get("topLevel"),
        len(segments),
        len(accepted),
    )
    to_merge = {copy_index} if len(segments) > 1 else set()
    if cache_base is not None:
        to_merge.add(cache_base)
    if layer_tail is not None:
        to_merge.update(layer_tail)
    if to_merge:
        merge_variables_by_name(sprite, to_merge)
    return None


def _bank_generation_caches(graph: _GraphInfo, *, max_context: int = 0) -> bool:
    """Interleave layer caches so one shared layer body can address them.

    Rows are appended token-major and layer-minor. A shared transformer
    procedure selects its layer with ``_LAYER_CACHE_BASE``; cached attention
    advances between tokens by the complete per-token bank width. When the
    banked cache exceeds Scratch's list limit, it is partitioned into
    whole-token shards so cached attention loops run directly over each shard.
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
    limit = _sharding.SCRATCH_LIST_LIMIT
    tokens_per_shard = limit // bank_width if bank_width > 0 else 0
    if max_context > 0 and bank_width * max_context > limit and tokens_per_shard >= 1:
        shard_count = (max_context + tokens_per_shard - 1) // tokens_per_shard
        generation.cache_tokens_per_shard = tokens_per_shard
        generation.cache_shard_names = {
            key_bank: tuple(physical_shard_name(key_bank, i) for i in range(shard_count)),
            value_bank: tuple(physical_shard_name(value_bank, i) for i in range(shard_count)),
        }
    return True


def _layers_can_share_caches(graph: _GraphInfo) -> bool:
    """Whether each automatic attention block sits in its own ``blocks.N`` layer."""
    by_name = {node.name: node for node in graph.nodes}
    layers = [_graph_layer(by_name[name]) for name in graph.generation.score_caches]
    return None not in layers and layers == list(range(len(layers)))
