"""Hidden prefill: gating what a prefill token whose output is hidden never reads."""

import logging

from cattorch import interface
from cattorch.capture.graph import _GraphInfo
from cattorch.interface import PROJECT_OUTPUT
from cattorch.sprite.assemble import _gate_chain
from cattorch.sprite.layer_sharing import _graph_layer
from cattorch.sprite.procedures import find_procedure_definition

log = logging.getLogger(__name__)


# 1 when a shared layer computes past its K/V append: always, except in the
# final layer for a hidden prefill token.
_LAYER_TAIL = "cattorch layer tail"


def _query_only_nodes(graph: _GraphInfo, attention: str) -> set[str]:
    """Nodes whose values reach nothing but ``attention``'s query argument."""
    nodes = {node.name: node for node in graph.nodes}
    target = nodes[attention]
    query_only: set[str] = set()
    for node in reversed(graph.nodes):
        if node.op != "call_function" or node is target or not node.users:
            continue
        if all(
            user.name in query_only
            or (user is target and node is target.args[0] and node not in target.args[1:])
            for user in node.users
        ):
            query_only.add(node.name)
    return query_only


def _shared_layer_attention(graph: _GraphInfo) -> str:
    """The cached attention of layer zero, whose code the shared layer runs."""
    by_name = {node.name: node for node in graph.nodes}
    return next(name for name in graph.generation.score_caches if _graph_layer(by_name[name]) == 0)


def _guard_hidden_layer_tail(
    sprite: dict, graph: _GraphInfo, emitted_roots: list, attention: str, *,
    stop: str | None = None,
) -> None:
    """Skip what a hidden prefill token never reads in ``attention``'s layer.

    That is the query, which only feeds the attention output, and everything
    after the attention. Its K/V append still runs. In a shared layer, the
    work stops at the end of the layer's code and the gate is the layer tail;
    otherwise it runs to the end of the step (or ``stop``).
    """
    gate = _LAYER_TAIL if graph.generation.banked_caches else PROJECT_OUTPUT
    root_entries = emitted_roots
    root_names = [name for name, _ in root_entries]
    attention_position = root_names.index(attention)
    if attention_position + 1 < len(root_entries):
        following = root_entries[attention_position + 1][1]
        # In a shared layer, a following root of another layer was removed.
        if following in sprite["blocks"] and following != stop:
            _gate_chain(sprite, following, gate, stop=stop)
    query_only = _query_only_nodes(graph, attention)
    position = 0
    while position < attention_position:
        if root_names[position] not in query_only:
            position += 1
            continue
        end = position
        while end < attention_position and root_names[end] in query_only:
            end += 1
        _gate_chain(sprite, root_entries[position][1], gate, stop=root_entries[end][1])
        position = end


def _gate_hidden_outputs(
    sprite: dict, graph: _GraphInfo, emitted_roots: list, node_roots: int, hidden: frozenset[int],
) -> None:
    """Run the operations only the ``hidden`` outputs need only while projecting.

    They run while ``cattorch project output`` is 1, so a hidden prefill token
    skips them; everything another output reads still runs. If the compiled
    chain no longer holds every node's root in order, as after layer sharing,
    nothing is gated.
    """
    hidden_names = {name for index, (name, _, _) in enumerate(graph.outputs) if index in hidden}
    kept_names = {name for index, (name, _, _) in enumerate(graph.outputs) if index not in hidden}
    only_hidden: set[str] = set()
    for node in reversed(graph.nodes):
        if node.op != "call_function" or not node.users or node.name in kept_names:
            continue
        if all(
            user.name in only_hidden or (user.op == "output" and node.name in hidden_names)
            for user in node.users
        ):
            only_hidden.add(node.name)
    roots = emitted_roots
    blocks = sprite["blocks"]
    definition = find_procedure_definition(sprite, interface.FORWARD)
    chain = []
    current = blocks[blocks[definition]["next"]]["next"]
    while current is not None:
        chain.append(current)
        current = blocks[current].get("next")
    chain_set = set(chain)
    present = [
        (position, name, block)
        for position, (name, block) in enumerate(roots)
        if block in chain_set
    ]
    present_set = {block for _, _, block in present}
    if [block for block in chain if block in present_set] != [b for _, _, b in present]:
        log.info("Hidden prefill computes every output: the compiled roots were rearranged")
        return
    gated = [
        position < node_roots and name in only_hidden
        for position, name, _ in present
    ]
    if not any(gated):
        return
    position = 0
    while position < len(present):
        if not gated[position]:
            position += 1
            continue
        end = position
        while end < len(present) and gated[end]:
            end += 1
        _gate_chain(
            sprite,
            present[position][2],
            PROJECT_OUTPUT,
            stop=present[end][2] if end < len(present) else None,
        )
        position = end
