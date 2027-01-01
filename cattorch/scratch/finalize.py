"""Finish a compiled sprite and write it as a ``.sprite3``.

``finalize_sprite`` takes a completed sprite dict, adds Scratch's metadata
and the costume (named by a unique asset ID, to avoid conflicts), and writes
the archive::

    from cattorch.scratch.finalize import finalize_sprite
    finalize_sprite(data, "my_model.sprite3")
"""

import copy
import hashlib
import json
import logging
import re
import uuid
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from cattorch import interface
from cattorch.config.codegen import CodegenConfig
from cattorch.errors import warn
from cattorch.storage.codecs import BASE92_ALPHABET
from cattorch.projects.templates import costume_file
from cattorch.scratch.archive import dumps, write_archive, write_archive_bytes
from cattorch.scratch.dataflow import check_list_dataflow
from cattorch.scratch.globals import globalize
from cattorch.scratch.ids import compact_sprite_ids
from cattorch.scratch.sharding import SCRATCH_LIST_LIMIT
from cattorch.scratch.symbols import refresh_data_display_names, rename_procedures
from cattorch.sprite.procedures import procedure_codes

log = logging.getLogger(__name__)

SCRATCH_ONLINE_JSON_LIMIT = 5_000_000
SCRATCH_ONLINE_JSON_WARN_SIZE = 4_000_000


@dataclass(frozen=True)
class FinalizedSprite:
    path: Path
    archive_bytes: int
    expanded_json_bytes: int
    asset_id: str
    warnings: tuple[str, ...]
    size_breakdown: tuple[tuple[str, int], ...] = ()
    sprite: dict | None = None
    assets: dict[str, bytes] | None = None


_CAPTURE_SINK: ContextVar[tuple[list[FinalizedSprite], bool] | None] = ContextVar(
    "cattorch_capture_sprite_sink", default=None,
)


def is_capturing_sprite_in_memory() -> bool:
    """Whether finalized sprites are currently being captured in memory."""
    return _CAPTURE_SINK.get() is not None


def last_captured_sprite(sprite_name: str | None = None) -> dict | None:
    """Return the most recently captured in-memory sprite dict, if any."""
    sink = _CAPTURE_SINK.get()
    if sink is None or not sink[0]:
        return None
    for item in reversed(sink[0]):
        if item.sprite is not None and (sprite_name is None or item.sprite.get("name") == sprite_name):
            return item.sprite
    return None


@contextmanager
def capture_sprite_in_memory(*, measure_archive: bool = False):
    """Capture finalized sprites in memory instead of writing ``.sprite3`` files.

    When ``measure_archive`` is true, computes exact compressed zip byte size
    in memory (for storage benchmarks) without touching disk.
    """
    captured: list[FinalizedSprite] = []
    token = _CAPTURE_SINK.set((captured, measure_archive))
    try:
        yield captured
    finally:
        _CAPTURE_SINK.reset(token)


def _compact_json_bytes(value) -> int:
    return len(json.dumps(value, separators=(",", ":"), allow_nan=True).encode("utf-8"))


def _is_weight_variable(name: str) -> bool:
    plain = name.lstrip("_")
    if not plain.startswith("cattorch "):
        return False
    return (
        plain.endswith((" payload", " table", " scales"))
        or plain.startswith("cattorch storage ")
    )


def _is_weight_list(name: str) -> bool:
    plain = name.lstrip("_")
    return (
        plain.startswith("W_")
        or plain in {"cattorch f32 powers", "cattorch f16 powers", "cattorch huffman table"}
    )


_TOKENIZER_LIST_EXACT = frozenset({
    "cattorch tokens", "character ids", "white space", "splitlist",
    "sp character ids", "sp decoded tokens", "sp split", "sp tokens",
    "merge keys", "merge ranks", "merge results",
    "vocab", "merges", "pieces", "token_table", "byte_tokens",
    "special", "alphabet",
})


def _is_tokenizer_list(name: str) -> bool:
    plain = name.lstrip("_").lower()
    if plain.startswith(("w_", "cattorch f32 ", "cattorch f16 ", "cattorch huffman ")):
        return False
    return plain in _TOKENIZER_LIST_EXACT or plain.startswith((
        "added ", "sp ", "merge ", "tokenizer ",
    ))


def _is_runtime_proccode(proccode: str) -> bool:
    plain = proccode.lstrip("_")
    # Shared layer bodies hold model/kernel blocks, not runtime overhead.
    if plain.startswith("cattorch shared transformer layer"):
        return False
    return plain.startswith((
        "cattorch decode",
        "cattorch unpack",
        "cattorch interleave",
        "cattorch init",
        "cattorch reset",
        "cattorch prefill",
        "cattorch prepare for save",
        "cattorch check",
        "cattorch epoch",
        "cattorch select top k",
        "cattorch tokenize",
        "cattorch detokenize",
    )) or "input check" in plain or "shard check" in plain or "guard" in plain


def _classify_sprite_entries(sprite: dict) -> tuple[set[str], set[str], set[str], set[str]]:
    """Classify variable, list, and block IDs while display names & broadcasts are intact."""
    weight_var_ids: set[str] = set()
    weight_list_ids: set[str] = set()
    tokenizer_list_ids: set[str] = set()
    blocks = sprite.get("blocks", {})
    is_tokenizer_sprite = any(
        isinstance(message, str) and message.lstrip("_").endswith(("tokenize", "detokenize"))
        for message in sprite.get("broadcasts", {}).values()
    ) or any(
        isinstance(block, dict)
        and block.get("opcode") == "event_whenbroadcastreceived"
        and isinstance(block.get("fields", {}).get("BROADCAST_OPTION"), list)
        and block["fields"]["BROADCAST_OPTION"]
        and isinstance(block["fields"]["BROADCAST_OPTION"][0], str)
        and block["fields"]["BROADCAST_OPTION"][0].lstrip("_").endswith(("tokenize", "detokenize"))
        for block in blocks.values()
    )
    for var_id, entry in sprite.get("variables", {}).items():
        if isinstance(entry, list) and entry and isinstance(entry[0], str) and _is_weight_variable(entry[0]):
            weight_var_ids.add(var_id)
    for list_id, entry in sprite.get("lists", {}).items():
        if not (isinstance(entry, list) and len(entry) >= 2 and isinstance(entry[0], str)):
            continue
        name = entry[0]
        if _is_weight_list(name):
            weight_list_ids.add(list_id)
        elif _is_tokenizer_list(name) or (is_tokenizer_sprite and entry[1]):
            tokenizer_list_ids.add(list_id)

    runtime_ids: set[str] = set()
    children: dict[str, list[str]] = {}
    for bid, block in blocks.items():
        if isinstance(block, dict):
            parent = block.get("parent")
            if isinstance(parent, str):
                children.setdefault(parent, []).append(bid)
    stack: list[str] = []
    for bid, block in blocks.items():
        if not isinstance(block, dict):
            continue
        opcode = block.get("opcode")
        if opcode in {"event_whenflagclicked", "event_whenbroadcastreceived"}:
            stack.append(bid)
            continue
        if (
            is_tokenizer_sprite
            and opcode == "event_broadcastandwait"
            and block.get("topLevel")
        ):
            stack.append(bid)
            continue
        if opcode == "procedures_definition":
            proto_ref = block.get("inputs", {}).get("custom_block")
            proto = blocks.get(proto_ref[1]) if isinstance(proto_ref, list) and len(proto_ref) >= 2 else None
            proccode = proto.get("mutation", {}).get("proccode", "") if isinstance(proto, dict) else ""
            if _is_runtime_proccode(proccode):
                stack.append(bid)
    while stack:
        current = stack.pop()
        if current in runtime_ids or current not in blocks:
            continue
        runtime_ids.add(current)
        block = blocks[current]
        if isinstance(block, dict):
            nxt = block.get("next")
            if isinstance(nxt, str):
                stack.append(nxt)
            stack.extend(children.get(current, ()))
    return weight_var_ids, weight_list_ids, tokenizer_list_ids, runtime_ids


def json_size_breakdown(
    sprite: dict,
    *,
    total_bytes: int | None = None,
    _classification: tuple[set[str], set[str], set[str], set[str]] | None = None,
) -> tuple[tuple[str, int], ...]:
    """Categorize a sprite's expanded JSON bytes.

    Categories sum to ``total_bytes`` (the serialized sprite JSON size):
    ``weights``, ``kernel_blocks``, ``runtime_blocks``, ``tokenizer_tables``,
    and ``other`` (costumes, sounds, metadata, remaining data, and JSON
    punctuation).
    """
    if total_bytes is None:
        total_bytes = _compact_json_bytes(sprite)

    weight_var_ids, weight_list_ids, tokenizer_list_ids, runtime_ids = (
        _classification if _classification is not None else _classify_sprite_entries(sprite)
    )
    weights = sum(
        _compact_json_bytes({var_id: entry})
        for var_id, entry in sprite.get("variables", {}).items()
        if var_id in weight_var_ids
    ) + sum(
        _compact_json_bytes({list_id: entry})
        for list_id, entry in sprite.get("lists", {}).items()
        if list_id in weight_list_ids
    )
    tokenizer_tables = sum(
        _compact_json_bytes({list_id: entry})
        for list_id, entry in sprite.get("lists", {}).items()
        if list_id in tokenizer_list_ids
    )
    blocks = sprite.get("blocks", {})
    runtime_blocks = 0
    kernel_blocks = 0
    for bid, block in blocks.items():
        size = _compact_json_bytes({bid: block})
        if bid in runtime_ids:
            runtime_blocks += size
        else:
            kernel_blocks += size

    other = max(0, total_bytes - weights - kernel_blocks - runtime_blocks - tokenizer_tables)
    return (
        ("weights", weights),
        ("kernel_blocks", kernel_blocks),
        ("runtime_blocks", runtime_blocks),
        ("tokenizer_tables", tokenizer_tables),
        ("other", other),
    )


def format_size_breakdown(breakdown: tuple[tuple[str, int], ...]) -> str:
    """Format a categorized size breakdown compactly in MB for warnings."""
    labels = {
        "weights": "weights",
        "kernel_blocks": "kernel blocks",
        "runtime_blocks": "runtime",
        "tokenizer_tables": "tokenizer tables",
        "other": "other",
    }
    parts = [
        f"{labels.get(key, key)}: {size / 1_000_000:.2f} MB"
        for key, size in breakdown
        if size > 0
    ]
    return ", ".join(parts)


def online_json_size_warning(byte_count: int, subject: str) -> str | None:
    """Describe risk on Scratch's ordinary expanded-JSON save/upload path.

    Scratch does not have a universal 5 MB cap on compressed ``.sb3`` or
    ``.sprite3`` archives. The commonly encountered limit applies to the
    expanded project JSON sent by the ordinary online editor. Other import and
    legacy archive-upload paths can behave differently.
    """
    size_mb = byte_count / 1_000_000
    if byte_count > SCRATCH_ONLINE_JSON_LIMIT:
        return (
            f"{subject} is {size_mb:.1f} MB, above the conservative 5 MB "
            "project.json limit used by Scratch's ordinary online save/upload "
            "path. Local import or an archive-based path may still work."
        )
    if byte_count > SCRATCH_ONLINE_JSON_WARN_SIZE:
        return (
            f"{subject} is {size_mb:.1f} MB, approaching the conservative 5 MB "
            "project.json limit used by Scratch's ordinary online save/upload path."
        )
    return None


def _make_asset_id(sprite_name: str) -> str:
    """
    Derive a stable asset ID from the sprite name so the same model always
    produces the same ID, but different models don't conflict.
    Returns a 32-char hex string matching Scratch's md5 asset ID format.
    """
    return hashlib.md5(sprite_name.encode()).hexdigest()


def _rename_display_names(sprite: dict, data_names: dict[str, str], procedures: dict[str, str]) -> None:
    """Rename variables and lists (by ID) and procedures (by proccode) everywhere."""
    for section in ("variables", "lists"):
        for identifier, entry in sprite.get(section, {}).items():
            if identifier in data_names:
                entry[0] = data_names[identifier]
    refresh_data_display_names(sprite.get("blocks", {}), data_names)
    rename_procedures(sprite, procedures)


def _mark_internal_names(
    sprite: dict, *, public_data_names: frozenset[str], public_procedures: frozenset[str],
) -> None:
    """Prefix every internal name with ``_`` and record the interface version.

    A name is public by ``cattorch.interface.is_public_data`` (or, for a
    block, ``is_public_procedure``); every other list, variable and block is
    internal, and gets the ``_`` prefix so that nothing internal looks public
    in Scratch.
    """
    data_names = {
        identifier: interface.internal_name(entry[0])
        for section in ("variables", "lists")
        for identifier, entry in sprite.get(section, {}).items()
        if not entry[0].startswith(interface.INTERNAL_PREFIX)
        and not interface.is_public_data(
            entry[0], public_data_names, is_list=section == "lists",
        )
    }
    procedures = {
        proccode: interface.internal_name(proccode)
        for proccode in procedure_codes(sprite)
        if not proccode.startswith(interface.INTERNAL_PREFIX)
        and not interface.is_public_procedure(proccode, public_procedures)
    }
    _check_distinct_names(sprite, data_names)
    _rename_display_names(sprite, data_names, procedures)
    variables = sprite.setdefault("variables", {})
    # What a sprite holds before any block has run.
    for entry in variables.values():
        if entry[0] == interface.STATUS_VARIABLE:
            entry[1] = interface.INITIAL_STATUS
        elif entry[0] == interface.INITIALIZED_VARIABLE:
            entry[1] = 0
    for entry in variables.values():
        if entry[0] == interface.VERSION_VARIABLE:
            entry[1] = interface.INTERFACE_VERSION
            break
    else:
        variables["cattorch_interface_version"] = [
            interface.VERSION_VARIABLE, interface.INTERFACE_VERSION,
        ]


def _check_distinct_names(sprite: dict, renames: dict[str, str]) -> None:
    """Fail if renaming would give two lists, or two variables, the same name."""
    for section in ("variables", "lists"):
        names = [
            renames.get(identifier, entry[0])
            for identifier, entry in sprite.get(section, {}).items()
        ]
        renamed = {renames[identifier] for identifier in sprite.get(section, {}) if identifier in renames}
        clashes = {name for name in renamed if names.count(name) > 1}
        if clashes:
            raise ValueError(f"internal {section} would share a name: {sorted(clashes)}")


def _compact_internal_display_names(
    sprite: dict,
    *,
    public_data_names: frozenset[str] = frozenset(),
    public_procedures: frozenset[str] = frozenset(),
) -> None:
    """Shorten internal names (to ``_v0``, ``_l0``, ``_p0``) and keep public ones."""
    data_names: dict[str, str] = {}
    counters = {"variables": 0, "lists": 0}
    prefixes = {"variables": "_v", "lists": "_l"}
    for section in ("variables", "lists"):
        for identifier, entry in sprite.get(section, {}).items():
            if interface.is_public_data(entry[0], public_data_names, is_list=section == "lists"):
                continue
            data_names[identifier] = f"{prefixes[section]}{counters[section]}"
            counters[section] += 1
    procedure_names = {
        # Keep each argument's slot, which calls and the editor read.
        proccode: f"_p{position}" + "".join(f" {slot}" for slot in re.findall(r"%[snb]", proccode))
        for position, proccode in enumerate(sorted(
            proccode for proccode in procedure_codes(sprite)
            if not interface.is_public_procedure(proccode, public_procedures)
        ))
    }
    _rename_display_names(sprite, data_names, procedure_names)


def _trim_safe_schema_defaults(sprite: dict) -> None:
    """Drop defaults accepted and preserved across save by the official Scratch VM."""
    for block in sprite.get("blocks", {}).values():
        if not isinstance(block, dict):
            continue
        # scratch-vm's serializeBlock re-adds inputs, fields, and topLevel=false,
        # whereas omitting shadow=false persists through vm.toJSON() on save.
        if (
            block.get("shadow") is False
            and block.get("opcode") != "procedures_prototype"
        ):
            block.pop("shadow", None)


def finalize_sprite(
    data: dict,
    output_path: str | Path,
    sprite_name: str = "cattorch",
    *,
    codegen: CodegenConfig | None = None,
    public_data_names: frozenset[str] = frozenset(),
    public_procedures: frozenset[str] = frozenset(),
    costume_names: Sequence[str] | None = None,
) -> FinalizedSprite:
    """
    Finalize a sprite dict and write it as a .sprite3 zip file.

    Parameters
    ----------
    data : dict
        The completed sprite dict (blocks, variables, lists already set).
    output_path : str
        Path for the output .sprite3 file, e.g. "my_model.sprite3".
    sprite_name : str
        Name for the sprite inside Scratch. Also used to derive the asset ID.
    costume_names : sequence of str, optional
        The costumes' names, all sharing the one SVG. Scratch's ``switch
        costume to`` matches names exactly, so a sprite can name costumes after
        characters to tell ``A`` from ``a``. Defaults to the Base92 codec
        alphabet when the sprite switches costumes, else one costume.

    Returns
    -------
    Metadata for the written .sprite3 file.
    """
    output_path = Path(output_path)
    sink = _CAPTURE_SINK.get()
    if sink is None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    codegen = codegen or CodegenConfig()
    if not isinstance(codegen, CodegenConfig):
        raise TypeError("codegen must be a CodegenConfig")
    # Before any renaming, while public lists still have their own names.
    check_list_dataflow(data, public_data_names, export=sprite_name)
    sprite = copy.deepcopy(data)
    _ensure_costume_menu_shadows(sprite)
    sprite = compact_sprite_ids(sprite, namespace=codegen.id_namespace)
    # Classify IDs before display-name compaction and globalize() clear broadcasts.
    breakdown_classification = _classify_sprite_entries(sprite)
    _mark_internal_names(
        sprite, public_data_names=public_data_names, public_procedures=public_procedures,
    )
    if codegen.compact_internal_names:
        _compact_internal_display_names(
            sprite,
            public_data_names=public_data_names,
            public_procedures=public_procedures,
        )
    # Last, so that compaction keeps the global names.
    globalize(
        sprite, sprite_name, public_data_names=public_data_names,
        public_procedures=public_procedures,
    )
    if codegen.compact_schema is not False:
        _trim_safe_schema_defaults(sprite)

    # Derive a unique asset ID for this sprite's costume
    asset_id = _make_asset_id(sprite_name)
    md5ext = f"{asset_id}.svg"

    source_svg = costume_file()

    costume = {
        "bitmapResolution": 1,
        "dataFormat": "svg",
        "assetId": asset_id,
        "md5ext": md5ext,
        "rotationCenterX": 48,
        "rotationCenterY": 50,
    }
    uses_costume_codec = any(
        block.get("opcode") == "looks_switchcostumeto"
        for block in sprite.get("blocks", {}).values()
    )
    if costume_names is None:
        costume_names = BASE92_ALPHABET if uses_costume_codec else ("cat",)

    # Codec costumes share one physical SVG, adding only their JSON metadata.
    codec_costume = {
        "dataFormat": "svg",
        "assetId": asset_id,
        "md5ext": md5ext,
    }
    sprite.update({
        "name": sprite_name,
        "comments": {},
        "currentCostume": 0,
        "costumes": [
            {**(costume if index == 0 or not uses_costume_codec else codec_costume), "name": name}
            for index, name in enumerate(costume_names)
        ],
        "sounds": [],
        "volume": 100,
        "visible": True,
        "x": 0,
        "y": 0,
        "size": 100,
        "direction": 90,
        "draggable": False,
        "rotationStyle": "all around",
    })

    # Check list sizes before writing
    for sid, entry in sprite.get("lists", {}).items():
        name, contents = entry[0], entry[1]
        if len(contents) > SCRATCH_LIST_LIMIT:
            raise ValueError(
                f"list \"{name}\" has {len(contents):,} items, "
                f"which exceeds Scratch's limit of {SCRATCH_LIST_LIMIT:,}"
            )

    assets = {md5ext: source_svg.read_bytes()}
    if sink is not None:
        captured, measure_archive = sink
        if measure_archive:
            text, archive_data = write_archive_bytes(sprite, assets)
            file_size = len(archive_data)
        else:
            text = dumps(sprite, separators=(",", ":"))
            file_size = 0
    else:
        text = write_archive(output_path, sprite, assets)
        file_size = output_path.stat().st_size
    raw_json_size = len(text.encode())
    breakdown = json_size_breakdown(
        sprite, total_bytes=raw_json_size, _classification=breakdown_classification,
    )
    breakdown_text = format_size_breakdown(breakdown)

    warning_messages = []
    json_warning = online_json_size_warning(raw_json_size, "Raw sprite JSON")
    if json_warning is not None:
        warning_messages.append(
            f"{json_warning} Breakdown: {breakdown_text}." if breakdown_text else json_warning
        )
    if (
        codegen.target_json_bytes is not None
        and raw_json_size > codegen.target_json_bytes
    ):
        target_mib = codegen.target_json_bytes / 1024 / 1024
        message = (
            f"Raw sprite JSON exceeds the configured {target_mib:.1f} MiB "
            "code-generation target. Use unrolling='compact' to minimize "
            "generated blocks, or raise the target for archive-based use."
        )
        warning_messages.append(
            f"{message} Breakdown: {breakdown_text}." if breakdown_text else message
        )

    for message in warning_messages:
        warn(message)
    if sink is None:
        log.info("Written: %s (asset_id: %s, %s)", output_path, asset_id, breakdown_text)
    finalized = FinalizedSprite(
        path=output_path,
        archive_bytes=file_size,
        expanded_json_bytes=raw_json_size,
        asset_id=asset_id,
        warnings=tuple(warning_messages),
        size_breakdown=breakdown,
        sprite=sprite if sink is not None else None,
        assets=assets if sink is not None else None,
    )
    if sink is not None:
        sink[0].append(finalized)
    return finalized


def _ensure_costume_menu_shadows(sprite: dict) -> None:
    """Give every dynamic costume input the shadow required by scratch-blocks.

    The Scratch VM accepts primitive string/number shadows for
    ``looks_switchcostumeto``, but the vanilla editor's dynamic costume menu
    assumes that the shadow is a real ``looks_costume`` block. Loading a
    sprite with the generic form otherwise crashes toolbox rendering.
    """
    blocks = sprite.get("blocks", {})
    reserved = set(blocks)
    for section in ("variables", "lists", "broadcasts", "comments"):
        reserved.update(sprite.get(section, {}))

    for block_id, block in list(blocks.items()):
        if block.get("opcode") != "looks_switchcostumeto":
            continue
        costume_input = block.get("inputs", {}).get("COSTUME")
        if not isinstance(costume_input, list) or len(costume_input) < 2:
            continue
        if (
            len(costume_input) >= 3
            and isinstance(costume_input[2], str)
            and blocks.get(costume_input[2], {}).get("opcode") == "looks_costume"
        ):
            continue
        if (
            len(costume_input) == 2
            and isinstance(costume_input[1], str)
            and blocks.get(costume_input[1], {}).get("opcode") == "looks_costume"
        ):
            continue

        default = "!"
        primary = costume_input[1]
        if (
            len(costume_input) == 2
            and isinstance(primary, list)
            and len(primary) >= 2
        ):
            default = str(primary[1])

        shadow_id = uuid.uuid4().hex
        while shadow_id in reserved:
            shadow_id = uuid.uuid4().hex
        reserved.add(shadow_id)
        blocks[shadow_id] = {
            "opcode": "looks_costume",
            "next": None,
            "parent": block_id,
            "inputs": {},
            "fields": {"COSTUME": [default, None]},
            "shadow": True,
            "topLevel": False,
        }
        block["inputs"]["COSTUME"] = (
            [1, shadow_id]
            if len(costume_input) == 2
            else [3, primary, shadow_id]
        )
