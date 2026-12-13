"""An exported sprite's interface on a project's stage: its globals and its messages."""

from __future__ import annotations

from cattorch import interface
from cattorch.interface import STATUS_VARIABLE, completion, global_name
from cattorch.scratch.globals import global_references, install


def _claim(
    sprite: dict, global_owners: list[tuple[str, str]], message_owners: list[tuple[str, str]],
) -> dict[str, dict[str, str]]:
    """Note the globals and messages an exported ``sprite`` uses, refusing a clash.

    The two lists hold who uses each global and who sends each message so
    far; the sprite's are added, and a name or message two sprites would
    share raises. Returns the sprite's ``global_references``.
    """
    owner = f"sprite {sprite['name']!r}"
    references = global_references(sprite)
    global_owners.extend(
        (owner, used) for section in ("variables", "lists")
        for used in references[section].values()
    )
    message_owners.extend(
        (owner, text) for text in sorted(set(references["broadcasts"].values()))
    )
    interface.check_global_names(global_owners)
    interface.check_messages(
        (owner, text) for owner, text in message_owners
        if text not in interface.SHARED_MESSAGES
    )
    return references


def _install(stage: dict, sprite: dict, values=None) -> dict[str, list[str]]:
    """``install`` an exported sprite: its status and a tokenizer's text start empty.

    ``values`` are the values its other globals start with, by name.
    """
    name = sprite["name"]
    return install(stage, sprite, {
        global_name(name, STATUS_VARIABLE): interface.INITIAL_STATUS,
        global_name(name, interface.TEXT): "",
        **(values or {}),
    })


def _list_messages(messages: list[str], sent) -> None:
    """Add a sprite's public messages to ``messages``, given every message it sends.

    Each call it answers, in order, followed by its completion broadcast;
    then the prepare for save all sprites share, unless it is there already.
    """
    sent = set(sent)
    for text in sorted(
        text for text in sent
        if text not in interface.SHARED_MESSAGES and not text.endswith(" complete")
    ):
        messages += [text, completion(text)]
    if interface.SHARED_PREPARE_FOR_SAVE in sent and (
        interface.SHARED_PREPARE_FOR_SAVE not in messages
    ):
        messages.append(interface.SHARED_PREPARE_FOR_SAVE)
