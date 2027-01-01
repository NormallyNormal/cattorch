"""Lower logical Scratch tensor lists to capped physical list shards."""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass
from cattorch.interface import shard_name as physical_shard_name, shard_variables
from cattorch.scratch.tensor_adder import StaticValues


SCRATCH_LIST_LIMIT = 200_000


@dataclass(frozen=True)
class ListShard:
    name: str
    identifier: str
    capacity: int


@dataclass(frozen=True)
class ListLayout:
    name: str
    logical_size: int
    shards: tuple[ListShard, ...]


class _BlockSharder:
    def __init__(self, sprite: dict, layouts: dict[str, ListLayout]):
        self.sprite = sprite
        self.blocks = sprite["blocks"]
        self.by_id = {
            layout.shards[0].identifier: layout
            for layout in layouts.values() if len(layout.shards) > 1
        }
        self.counter = itertools.count(1)
        self.text_tables = {
            key for key, layout in self.by_id.items()
            if any(
                isinstance(sprite["lists"][part.identifier][1], list)
                and sprite["lists"][part.identifier][1]
                for part in layout.shards
            )
            and all(
                isinstance(sprite["lists"][part.identifier][1], list)
                and all(isinstance(value, str) for value in sprite["lists"][part.identifier][1])
                for part in layout.shards
            )
        }

    @staticmethod
    def _offsets(layout: ListLayout):
        offset = 0
        for shard in layout.shards:
            yield offset
            offset += shard.capacity

    def new_id(self, label: str) -> str:
        # A program shards its interface lists in a second pass over blocks
        # the first pass already created.
        while True:
            identifier = f"cattorch_shard_{label}_{next(self.counter)}"
            if identifier not in self.blocks:
                return identifier

    @staticmethod
    def _literal(value):
        return [1, [4, value]]

    @staticmethod
    def _reporter(identifier):
        return [3, identifier, [4, 0]]

    def _is_reporter(self, spec) -> bool:
        return (
            isinstance(spec, list) and len(spec) > 1 and spec[0] == 3
            and isinstance(spec[1], str) and spec[1] in self.blocks
        )

    def _set_parent(self, spec, parent):
        if self._is_reporter(spec):
            self.blocks[spec[1]]["parent"] = parent

    def _clone_input(self, spec, parent):
        result = copy.deepcopy(spec)
        if self._is_reporter(spec):
            result[1] = self._clone_reporter(spec[1], parent)
        return result

    def _clone_reporter(self, identifier, parent):
        # A read of a list with hundreds of shards is a sum that deep, so walk
        # the tree with a stack, in the order a recursive copy would.
        root = None
        pending = [(identifier, parent, None, None)]
        while pending:
            source, clone_parent, holder, name = pending.pop()
            clone_id = self.new_id("reporter")
            clone = copy.deepcopy(self.blocks[source])
            clone["parent"] = clone_parent
            clone["next"] = None
            self.blocks[clone_id] = clone
            if holder is None:
                root = clone_id
            else:
                holder["inputs"][name][1] = clone_id
            children = []
            for input_name, spec in list(clone.get("inputs", {}).items()):
                clone["inputs"][input_name] = copy.deepcopy(spec)
                if self._is_reporter(spec):
                    children.append((spec[1], clone_id, clone, input_name))
            pending.extend(reversed(children))
        return root

    def _shift_index(self, spec, offset, parent, *, clone):
        value = self._clone_input(spec, parent) if clone else spec
        if offset == 0:
            self._set_parent(value, parent)
            return value
        subtract_id = self.new_id("index")
        self.blocks[subtract_id] = {
            "opcode": "operator_subtract", "next": None, "parent": parent,
            "inputs": {"NUM1": value, "NUM2": self._literal(offset)},
            "fields": {}, "shadow": False, "topLevel": False,
        }
        self._set_parent(value, subtract_id)
        return self._reporter(subtract_id)

    def _read_reporter(self, shard, index, parent, offset, *, clone):
        identifier = self.new_id("read")
        self.blocks[identifier] = {
            "opcode": "data_itemoflist", "next": None, "parent": parent,
            "inputs": {
                "INDEX": self._shift_index(index, offset, identifier, clone=clone),
            },
            "fields": {"LIST": [shard.name, shard.identifier]},
            "shadow": False, "topLevel": False,
        }
        return identifier

    def _length_reporter(self, shard, parent):
        identifier = self.new_id("length")
        self.blocks[identifier] = {
            "opcode": "data_lengthoflist", "next": None, "parent": parent,
            "inputs": {}, "fields": {"LIST": [shard.name, shard.identifier]},
            "shadow": False, "topLevel": False,
        }
        return identifier

    def _sum_reporters(self, root_id, reporter_ids, *, text=False, boolean=False):
        """Replace ``root_id`` with ``a + (b + (c + ...))`` of the reporters."""
        # Exactly one read contributes. Missing reads return empty text.
        operation, a, b = ("operator_join", "STRING1", "STRING2") if text else (
            "operator_add", "NUM1", "NUM2",
        )
        if boolean:
            operation, a, b = "operator_or", "OPERAND1", "OPERAND2"
        original_parent = self.blocks[root_id].get("parent")
        last = len(reporter_ids) - 2
        identifiers = [root_id, *(self.new_id("sum") for _ in range(last))]
        # Innermost sum first, so each left operand still has its old parent.
        for position in range(last, -1, -1):
            identifier = identifiers[position]
            left = reporter_ids[position]
            right = reporter_ids[-1] if position == last else identifiers[position + 1]
            self.blocks[identifier] = {
                "opcode": operation, "next": None,
                "parent": self.blocks[left]["parent"],
                "inputs": {
                    a: [2, left] if boolean else self._reporter(left),
                    b: [2, right] if boolean else self._reporter(right),
                },
                "fields": {}, "shadow": False, "topLevel": False,
            }
            self.blocks[left]["parent"] = identifier
            self.blocks[right]["parent"] = identifier
        self.blocks[root_id]["parent"] = original_parent

    def _rewrite_read(self, identifier, block, layout):
        index = block["inputs"]["INDEX"]
        reads = [
            self._read_reporter(
                shard, index, identifier, offset,
                clone=position > 0,
            )
            for position, (shard, offset) in enumerate(
                zip(layout.shards, self._offsets(layout))
            )
        ]
        self._sum_reporters(identifier, reads, text=layout.shards[0].identifier in self.text_tables)

    def _rewrite_length(self, identifier, block, layout):
        lengths = [self._length_reporter(shard, identifier) for shard in layout.shards]
        self._sum_reporters(identifier, lengths)

    def _chain_commands(self, identifier, blocks):
        original = self.blocks[identifier]
        old_next = original.get("next")
        old_parent = original.get("parent")
        previous_id = None
        for index, replacement in enumerate(blocks):
            current_id = identifier if index == 0 else self.new_id("command")
            replacement["parent"] = old_parent if index == 0 else previous_id
            replacement["next"] = None
            self.blocks[current_id] = replacement
            if index:
                self.blocks[previous_id]["next"] = current_id
            previous_id = current_id
        assert previous_id is not None
        self.blocks[previous_id]["next"] = old_next
        if old_next in self.blocks:
            self.blocks[old_next]["parent"] = previous_id

    def _rewrite_clear(self, identifier, block, layout):
        self._chain_commands(identifier, [
            {
                "opcode": "data_deletealloflist", "inputs": {},
                "fields": {"LIST": [shard.name, shard.identifier]},
                "shadow": False, "topLevel": False,
            }
            for shard in layout.shards
        ])

    def _rewrite_replace(self, identifier, block, layout):
        index = block["inputs"]["INDEX"]
        item = block["inputs"]["ITEM"]
        replacements = []
        for position, (shard, offset) in enumerate(
            zip(layout.shards, self._offsets(layout))
        ):
            command_id = identifier if position == 0 else "unused"
            replacements.append({
                "opcode": "data_replaceitemoflist",
                "inputs": {
                    "INDEX": self._shift_index(
                        index, offset, command_id,
                        clone=position > 0,
                    ),
                    "ITEM": item if position == 0 else self._clone_input(item, command_id),
                },
                "fields": {"LIST": [shard.name, shard.identifier]},
                "shadow": False, "topLevel": False,
            })
        self._chain_commands(identifier, replacements)
        # Repair reporter parents after command IDs have been assigned.
        current = identifier
        for _ in replacements:
            for spec in self.blocks[current]["inputs"].values():
                self._set_parent(spec, current)
            current = self.blocks[current].get("next")

    def _rewrite_delete(self, identifier, block, layout):
        index = block["inputs"]["INDEX"]
        replacements = []
        for position, (shard, offset) in enumerate(
            zip(layout.shards, self._offsets(layout))
        ):
            command_id = identifier if position == 0 else "unused"
            replacements.append({
                "opcode": "data_deleteoflist",
                "inputs": {
                    "INDEX": self._shift_index(
                        index, offset, command_id,
                        clone=position > 0,
                    ),
                },
                "fields": {"LIST": [shard.name, shard.identifier]},
                "shadow": False, "topLevel": False,
            })
        self._chain_commands(identifier, replacements)
        current = identifier
        for _ in replacements:
            for spec in self.blocks[current]["inputs"].values():
                self._set_parent(spec, current)
            current = self.blocks[current].get("next")

    def _append_block(self, shard, item, parent, *, identifier=None):
        identifier = identifier or self.new_id("append")
        self.blocks[identifier] = {
            "opcode": "data_addtolist", "next": None, "parent": parent,
            "inputs": {"ITEM": item},
            "fields": {"LIST": [shard.name, shard.identifier]},
            "shadow": False, "topLevel": False,
        }
        self._set_parent(item, identifier)
        return identifier

    def _rewrite_append(self, identifier, block, layout):
        item = block["inputs"]["ITEM"]
        old_parent = block.get("parent")
        old_next = block.get("next")

        def build(condition_id, position, parent):
            shard = layout.shards[position]
            if position == len(layout.shards) - 1:
                return self._append_block(
                    shard, self._clone_input(item, condition_id), parent,
                    identifier=condition_id,
                )
            length_id = self._length_reporter(shard, condition_id)
            comparison_id = self.new_id("capacity")
            self.blocks[comparison_id] = {
                "opcode": "operator_lt", "next": None, "parent": condition_id,
                "inputs": {
                    "OPERAND1": self._reporter(length_id),
                    "OPERAND2": self._literal(shard.capacity),
                },
                "fields": {}, "shadow": False, "topLevel": False,
            }
            self.blocks[length_id]["parent"] = comparison_id
            then_id = self._append_block(
                shard,
                item if position == 0 else self._clone_input(item, condition_id),
                condition_id,
            )
            else_id = self.new_id("append_route")
            self.blocks[condition_id] = {
                "opcode": "control_if_else", "next": None, "parent": parent,
                "inputs": {
                    "CONDITION": self._reporter(comparison_id),
                    "SUBSTACK": [2, then_id], "SUBSTACK2": [2, else_id],
                },
                "fields": {}, "shadow": False, "topLevel": False,
            }
            self.blocks[comparison_id]["parent"] = condition_id
            build(else_id, position + 1, condition_id)
            return condition_id

        build(identifier, 0, old_parent)
        self.blocks[identifier]["next"] = old_next
        if old_next in self.blocks:
            self.blocks[old_next]["parent"] = identifier

    def _prepare_index(self, identifier, block, layout):
        """Require replayable indices before cloning reporters across shards."""
        inputs = block.get("inputs", {})
        index = inputs.get("INDEX")
        if not index:
            return
        literal = index[1][1] if index[0] == 1 and isinstance(index[1], list) else None
        if literal == "last":
            root = self._length_reporter(layout.shards[0], identifier)
            self._rewrite_length(root, self.blocks[root], layout)
            inputs["INDEX"] = self._reporter(root)
            return
        if literal in ("any", "random"):
            raise NotImplementedError("sharded tensor list needs a stable index")
        if block["opcode"] == "data_deleteoflist":
            reporter = self.blocks[index[1]] if self._is_reporter(index) else {}
            if (reporter.get("opcode") != "data_lengthoflist"
                    or reporter["fields"]["LIST"][1] != layout.shards[0].identifier):
                raise NotImplementedError("sharded tensor lists only support tail deletion")
        stack = [index]
        while stack:
            spec = stack.pop()
            if self._is_reporter(spec):
                reporter = self.blocks[spec[1]]
                if reporter["opcode"] in {"operator_random", "sensing_timer", "sensing_dayssince2000"}:
                    raise NotImplementedError("sharded tensor list needs a stable index")
                stack.extend(reporter.get("inputs", {}).values())

    def apply(self):
        pending = []
        priorities = {"data_lengthoflist": 0, "data_itemoflist": 1}

        def depth(identifier):
            count, parent = 0, self.blocks[identifier].get("parent")
            while parent is not None and parent in self.blocks:
                count, parent = count + 1, self.blocks[parent].get("parent")
            return count

        for order, (identifier, block) in enumerate(tuple(self.blocks.items())):
            field = block.get("fields", {}).get("LIST")
            if field and field[1] in self.by_id:
                self._prepare_index(identifier, block, self.by_id[field[1]])
                # A read's index may hold another read, which rewriting the
                # outer one copies per shard; rewrite the inner one first.
                nesting = -depth(identifier) if block["opcode"] == "data_itemoflist" else 0
                pending.append((
                    priorities.get(block["opcode"], 2), nesting, order,
                    identifier, block, self.by_id[field[1]],
                ))
        # Reporter subtrees must be lowered before command rewriters clone
        # them. In particular, `delete (length of logical list)` needs the
        # summed physical length inside every routed delete command.
        for _priority, _nesting, _order, identifier, block, layout in sorted(
            pending, key=lambda entry: entry[:3],
        ):
            opcode = block["opcode"]
            if opcode == "data_itemoflist":
                self._rewrite_read(identifier, block, layout)
            elif opcode == "data_listcontainsitem":
                # Only a literal search can safely run independently per shard.
                item_input = block["inputs"]["ITEM"]
                if item_input[0] != 1 or not isinstance(item_input[1], list):
                    raise NotImplementedError("sharded membership needs a literal search value")
                parts = []
                for shard in layout.shards:
                    part = self.new_id("contains")
                    self.blocks[part] = copy.deepcopy(block)
                    self.blocks[part]["fields"]["LIST"] = [shard.name, shard.identifier]
                    parts.append(part)
                self._sum_reporters(identifier, parts, boolean=True)
            elif opcode == "data_lengthoflist":
                self._rewrite_length(identifier, block, layout)
            elif opcode == "data_deletealloflist":
                self._rewrite_clear(identifier, block, layout)
            elif opcode == "data_replaceitemoflist":
                self._rewrite_replace(identifier, block, layout)
            elif opcode == "data_deleteoflist":
                self._rewrite_delete(identifier, block, layout)
            elif opcode == "data_addtolist":
                self._rewrite_append(identifier, block, layout)
            else:
                raise NotImplementedError(
                    f"sharded tensor list does not support Scratch opcode {opcode}"
                )
            if block.get("topLevel"):
                for key in ("topLevel", "x", "y"):
                    if key in block:
                        self.blocks[identifier][key] = block[key]


def _piece(contents, start: int, stop: int):
    """A shard's own copy of ``contents[start:stop]``; static values stay arrays."""
    if isinstance(contents, StaticValues):
        return contents[start:stop]
    return list(contents[start:stop])


def shard_sprite_lists(
    sprite: dict,
    logical_sizes: dict[str, int],
    *,
    limit: int | None = None,
    alignments: dict[str, int] | None = None,
    limits: dict[str, int] | None = None,
    deferred_names: frozenset[str] = frozenset(),
) -> dict[str, ListLayout]:
    """Split oversized logical lists and rewrite every supported list access."""
    # Read at call time, so tests can lower the limit for every module at once.
    if limit is None:
        limit = SCRATCH_LIST_LIMIT
    if limit != SCRATCH_LIST_LIMIT:
        raise ValueError("Scratch physical shard size is fixed at 200,000")
    layouts = {}
    alignments = alignments or {}
    limits = limits or {}
    lists = sprite.setdefault("lists", {})
    for identifier, entry in list(lists.items()):
        name, contents = entry
        logical_size = max(logical_sizes.get(name, 0), len(contents))
        if name in deferred_names:
            # Program boundaries are renamed and wrapped before the final
            # shared sharding pass. Internal tensors can be lowered now.
            layouts[name] = ListLayout(
                name, logical_size, (ListShard(name, identifier, logical_size),),
            )
            continue
        alignment = alignments.get(name, 1)
        list_limit = limits.get(name, limit)
        if list_limit < 1 or list_limit > limit:
            raise ValueError(f"invalid physical shard limit {list_limit} for {name}")
        if alignment < 1 or alignment > list_limit:
            raise ValueError(f"invalid shard alignment {alignment} for {name}")
        shard_limit = list_limit - (list_limit % alignment)
        count = max(1, (logical_size + shard_limit - 1) // shard_limit)
        shards = []
        for position in range(count):
            shard_name = physical_shard_name(name, position)
            shard_id = identifier if position == 0 else f"{identifier}__shard_{position + 1}"
            start = position * shard_limit
            capacity = min(shard_limit, max(0, logical_size - start))
            if position:
                lists[shard_id] = [
                    shard_name,
                    _piece(contents, start, start + shard_limit),
                ]
            else:
                entry[1] = _piece(contents, 0, shard_limit)
            shards.append(ListShard(shard_name, shard_id, capacity))
        layouts[name] = ListLayout(name, logical_size, tuple(shards))

    _BlockSharder(sprite, layouts).apply()

    variables = sprite.setdefault("variables", {})
    for name, layout in layouts.items():
        if len(layout.shards) < 2 or name.startswith("_"):
            continue
        safe = "".join(char if char.isalnum() else "_" for char in name)
        count, logical_length = shard_variables(name)
        variables[f"cattorch_{safe}_shard_count"] = [count, len(layout.shards)]
        variables[f"cattorch_{safe}_logical_length"] = [logical_length, layout.logical_size]
    return layouts
