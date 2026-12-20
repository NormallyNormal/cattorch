"""
block_combiner.py
-----------------
Chains two prepared+remapped Scratch sprite dicts together:
  1. Finds the last block in the first sprite's chain
  2. Sets the topmost block of the second sprite as its `next`
  3. Clears `topLevel` on that block and sets its `parent` to the last block
  4. Merges variables — same display name => single slot (first one wins)
  5. Merges lists — same display name => single slot (first one wins)
  6. Merges blocks — all blocks go into one combined dict

Usage
-----
    combined = combine(sprite_a, sprite_b)
"""

import uuid

from cattorch.scratch.remap import remap_ids
from cattorch.sprite.procedures import chain_tail, detach_root, root_blocks


def _find_top_level_root(blocks: dict) -> str:
    """
    Return the ID of the single topLevel=true block that is the entry
    point of the main script chain (parent=null, topLevel=true).
    Raises if none or more than one is found.
    """
    roots = root_blocks(blocks)
    if not roots:
        raise ValueError("no topLevel root block found")
    if len(roots) > 1:
        raise ValueError(
            f"multiple topLevel root blocks found: {roots}; "
            "the fragment must have a single entry point"
        )
    return roots[0]


LOCAL_PREFIX = "_"


def local_base(name: str) -> str:
    """A numbered local's name without its number: ``_index_map_2`` → ``_index_map``."""
    for index in range(len(name) - 1, 0, -1):
        if name[index] == "_" and name[index + 1:].isdigit():
            return name[:index]
    return name


def _merge_slots(primary: dict, secondary: dict) -> tuple[dict, dict[str, str]]:
    """
    Merge two variable or list dicts.
    - If a display name appears in both, the primary slot wins (its ID is kept).
    - Slots whose display name starts with LOCAL_PREFIX ("_") are never merged;
      each instruction keeps its own copy. If the ID collides, the secondary
      slot is given a unique ID and a remap entry is added.
    - Returns a new dict and a remapping {secondary_id: new_id} for any
      slots that were collapsed or renamed.
    """
    import uuid

    # Build display_name -> (id, entry) for the primary
    by_name: dict[str, tuple[str, list]] = {
        entry[0]: (sid, entry) for sid, entry in primary.items()
    }

    merged = dict(primary)
    remap: dict[str, str] = {}  # secondary_id -> winning/new_id

    # Count existing local display names so we can number new ones
    local_counts: dict[str, int] = {}
    for entry in primary.values():
        name = entry[0]
        if name.startswith(LOCAL_PREFIX):
            base = local_base(name)
            local_counts[base] = local_counts.get(base, 0) + 1

    used = set(by_name)
    for sid, entry in secondary.items():
        display_name = entry[0]
        is_local = display_name.startswith(LOCAL_PREFIX)

        # Distinct IDs can be intentionally coalesced by name later (for
        # example the initialized flags of a multi-entry program).
        if is_local and sid in merged:
            count = local_counts.get(display_name, 1) + 1
            while f"{display_name}_{count}" in used:
                count += 1
            local_counts[display_name] = count
            display_name = f"{display_name}_{count}"
            entry = [display_name, entry[1]]
        used.add(display_name)

        if not is_local and display_name in by_name:
            # Shared slot: collapse secondary into primary
            winning_id = by_name[display_name][0]
            remap[sid] = winning_id
        elif sid in merged:
            # ID collision — assign a new unique ID
            new_id = f"{sid}_{uuid.uuid4().hex[:8]}"
            merged[new_id] = entry
            remap[sid] = new_id
            if not is_local:
                by_name[display_name] = (new_id, entry)
        else:
            # New slot, no collision
            merged[sid] = entry
            if not is_local:
                by_name[display_name] = (sid, entry)

    return merged, remap


def combine(sprite_a: dict, sprite_b: dict, *, in_place: bool = False) -> dict:
    """
    Chain sprite_b's block chain onto the end of sprite_a's, merging
    variables and lists by display name.

    Parameters
    ----------
    sprite_a : dict  — the leading sprite (modified copy is returned)
    sprite_b : dict  — the trailing sprite (its chain is appended)
    in_place : bool  — reuse both sprites' contents instead of copying them,
        for a caller that owns them and discards them, such as the compiler
        appending one instruction at a time. Copying would make that
        quadratic in the number of instructions.

    Returns
    -------
    A new sprite dict with combined blocks, variables, and lists.
    """
    import copy
    a = sprite_a if in_place else copy.deepcopy(sprite_a)
    b = sprite_b if in_place else copy.deepcopy(sprite_b)

    blocks_a = a["blocks"]
    blocks_b = b["blocks"]

    # 1. Find the join points
    root_a = _find_top_level_root(blocks_a)
    last_a = chain_tail(blocks_a, root_a)

    root_b = _find_top_level_root(blocks_b)

    # 2. Merge variables and lists, getting ID remaps for collapsed slots
    merged_vars, var_remap = _merge_slots(
        a.get("variables", {}), b.get("variables", {})
    )
    merged_lists, list_remap = _merge_slots(
        a.get("lists", {}), b.get("lists", {})
    )

    # 3. Apply remaps to b's blocks so collapsed IDs point to the winning slots
    blocks_b = remap_ids(blocks_b, {**var_remap, **list_remap})

    # 4. Wire the chain: last block of a -> root of b
    blocks_a[last_a]["next"] = root_b
    detach_root(blocks_b[root_b], last_a)

    # 5. Merge blocks
    combined_blocks = {**blocks_a, **blocks_b}

    return {
        **a,
        "variables": merged_vars,
        "lists": merged_lists,
        "blocks": combined_blocks,
    }


class BlockManager:
    """Keeps block IDs unique when generated fragments are strung together.

    Each ``new_context()`` starts a fresh namespace: the next fragment's block
    IDs get a suffix of their own, so they never collide with an earlier
    fragment's.
    """

    def __init__(self):
        self._suffix: str = ""

    def new_context(self) -> None:
        """Start a new fragment context with a fresh UUID suffix."""
        self._suffix = uuid.uuid4().hex[:8]

    def apply_to_blocks(self, blocks: dict) -> dict:
        """Remap all block IDs in a fragment to globally unique IDs."""
        if not self._suffix:
            raise RuntimeError("call new_context() before apply_to_blocks()")
        mapping = {bid: f"{bid}_{self._suffix}" for bid in blocks}
        return remap_ids(blocks, mapping)
