"""Character-level and raw-text BPE tokenizers."""

import itertools
from typing import Sequence

from cattorch.scratch.dsl import (
    Program, Statement, add, append, change_var, clear, delete, eq, gt, if_, if_else, index_of,
    item, join, length, letter, lt, mul, repeat, repeat_until, replace, set_var, string_length, sub,
    var,
)
from cattorch.sprite.procedures import add_warp_procedure
# _sprite_matching is looked up in its module when called: a test replaces it there.
from cattorch.tokenizer import added as added_tokens
from cattorch.tokenizer.added import (
    _ADDED_LISTS, _ADDED_VARIABLES, _UNICODE_WHITE_SPACE, _Matching, _added_token_encode,
    _added_token_split, _added_token_tables, _added_token_texts, _check_added_tokens,
    _reference_ids,
)
from cattorch.tokenizer.base import (
    _TOKENIZED, _CharacterLookup, _TokenizerBase, _add_top_level_call, _backend, _backend_settings,
    _encode_ids, _reject_non_bmp, _special_tokens,
)


def _post_processor_wrap(processor: dict | None, exporter: str) -> tuple[list[int], list[int]]:
    """The token IDs a ``tokenizers`` post-processor adds before and after
    one sequence's, from its settings.

    ``TemplateProcessing`` (with one ``$A`` in its single template),
    ``BertProcessing`` and ``RobertaProcessing`` add fixed tokens;
    ``ByteLevel`` only moves offsets; a ``Sequence`` applies each in turn.
    Others raise ``ValueError``.
    """
    if processor is None:
        return [], []
    kind = processor.get("type")
    if kind == "ByteLevel":
        return [], []
    if kind in ("BertProcessing", "RobertaProcessing"):
        return [int(processor["cls"][1])], [int(processor["sep"][1])]
    if kind == "Sequence":
        prefix: list[int] = []
        suffix: list[int] = []
        for step in processor.get("processors", []):
            step_prefix, step_suffix = _post_processor_wrap(step, exporter)
            prefix, suffix = step_prefix + prefix, suffix + step_suffix
        return prefix, suffix
    if kind == "TemplateProcessing":
        pieces = processor.get("single", [])
        sequences = [index for index, piece in enumerate(pieces) if "Sequence" in piece]
        if len(sequences) == 1:
            special = processor.get("special_tokens", {})
            before: list[int] = []
            after: list[int] = []
            for index, piece in enumerate(pieces):
                if "SpecialToken" in piece:
                    ids = special[piece["SpecialToken"]["id"]]["ids"]
                    (before if index < sequences[0] else after).extend(map(int, ids))
            return before, after
    raise ValueError(
        f"{exporter} can't reproduce this tokenizer's {kind or 'unknown'} post-processor, "
        "which changes the token IDs encode gives; it reproduces TemplateProcessing with one "
        "sequence, BertProcessing, RobertaProcessing and ByteLevel"
    )


def _special_token_wrap(
    tokenizer, exporter: str, tokens: Sequence[str], texts: Sequence[str],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The token IDs ``encode(text)`` adds before and after the text's.

    A post-processor such as ``TemplateProcessing("<s> $A")`` adds them when
    encoding with its default ``add_special_tokens=True``, and the sprite
    writes them too. They are read from the post-processor's settings, or,
    without a ``tokenizers`` backend, from what ``encode`` adds to a probe;
    either way the export checks them against ``encode`` on ``texts``.
    """
    if not callable(getattr(tokenizer, "encode", None)):
        return (), ()
    backend = _backend(tokenizer)
    if backend is not None:
        prefix, suffix = _post_processor_wrap(
            _backend_settings(backend).get("post_processor"), exporter,
        )
    else:
        probe = "a"
        bare = _encode_ids(tokenizer, probe)
        full = _encode_ids(tokenizer, probe, special_tokens=True)
        at = next(
            (start for start in range(len(full) - len(bare) + 1)
             if full[start:start + len(bare)] == bare), None,
        )
        if at is None:
            raise ValueError(
                f"{exporter} can't reproduce the special tokens this tokenizer adds: "
                f"encode({probe!r}) gives {full}, which doesn't contain the text's {bare}"
            )
        prefix, suffix = full[:at], full[at + len(bare):]
    for token_id in (*prefix, *suffix):
        if not 0 <= token_id < len(tokens):
            raise ValueError(
                f"{exporter}: the tokenizer's post-processor adds token ID {token_id}, which "
                f"isn't in its vocabulary of {len(tokens)}"
            )
    for text in ("", "a", *texts[:64]):
        bare = _encode_ids(tokenizer, text)
        full = _encode_ids(tokenizer, text, special_tokens=True)
        if full != [*prefix, *bare, *suffix]:
            raise ValueError(
                f"{exporter} can't reproduce the special tokens this tokenizer adds: "
                f"encode({text!r}) gives {full}, but the sprite would give "
                f"{[*prefix, *bare, *suffix]}"
            )
    return tuple(prefix), tuple(suffix)


def _check_encodes_characters(
    tokenizer, matching: "_Matching", unknown_id: int,
) -> None:
    """Check that ``tokenizer`` maps each character to its own token.

    A word-level or WordPiece tokenizer whose vocabulary happens to be single
    characters, or one with a pre-tokenizer or a normalizer, encodes text
    differently from a character table. Encode a probe of every character in
    the sprite's table, their other cases and unknown characters, and compare
    with what the sprite does.
    """
    if not callable(getattr(tokenizer, "encode", None)):
        return
    ids = dict.fromkeys(matching.characters)
    # A character outside the vocabulary; any character not in it will do,
    # so the search ends within len(ids) + 1 code points.
    unknown = next(
        character for character in map(chr, itertools.count(0x2603)) if character not in ids
    )
    other_cases = [
        swapped for character in ids
        for swapped in (character.swapcase(),)
        if len(swapped) == 1 and swapped not in ids
    ]
    probe = "".join(ids) + unknown * 2 + "".join(other_cases) + "".join(ids)[:1]
    actual = _encode_ids(tokenizer, probe)
    expected = _reference_ids(probe, matching, unknown_id, None)
    if actual != expected:
        at = next(
            (index for index, pair in enumerate(zip(actual, expected)) if pair[0] != pair[1]),
            min(len(actual), len(expected)),
        )
        window = slice(max(0, at - 2), at + 3)
        raise ValueError(
            "CharTokenizer needs a tokenizer that encodes text one character at a "
            f"time, but this one doesn't: {probe[window]!r} gives token IDs "
            f"{actual[window]} rather than {expected[window]}. A pre-tokenizer, "
            "normalizer, or word-level model makes the difference"
        )


class CharTokenizer(_TokenizerBase):
    """Transpile a character-level tokenizer into a Scratch sprite.

    Each character in the input is mapped to a token ID via a vocab lookup.
    No merging is performed. The tokenizer's tokens must be single characters
    (special tokens aside), and it must encode text one character at a time,
    which is checked by encoding the vocabulary when it has ``encode``.

    Example
    -------
    ::

        from cattorch import CharTokenizer

        CharTokenizer(tokenizer).save("my_char_tok")
    """

    kind = "char"
    def _build_sprite(self, tokens: list[str]) -> dict:
        unknown_id = self._unknown_id()
        if unknown_id is None:
            raise ValueError(
                "CharTokenizer requires a tokenizer with a valid unknown-token ID"
            )
        added, skipped = _added_token_split(self.tokenizer, "CharTokenizer")
        # The unknown token is never read from text, whatever its length, and
        # added tokens are matched whole before the characters are looked up.
        special = (
            _special_tokens(self.tokenizer) | {tokens[unknown_id]}
            | {token.content for token in (*added, *skipped)}
        )
        words = [token for token in tokens if len(token) > 1 and token not in special]
        if words:
            raise ValueError(
                "CharTokenizer needs a tokenizer whose tokens are single characters, "
                f"but this vocabulary has multi-character tokens such as {words[0]!r}"
            )
        backend = _backend(self.tokenizer)
        if backend is not None:
            normalizer = _backend_settings(backend).get("normalizer")
            if normalizer is not None:
                raise ValueError(
                    "CharTokenizer doesn't support a normalizer "
                    f"({normalizer.get('type', 'unknown')}); the sprite looks up the "
                    "raw text, so tokens would differ"
                )
        matching = added_tokens._sprite_matching(
            self.tokenizer, "CharTokenizer", tokens, unknown_id,
        )
        _check_encodes_characters(self.tokenizer, matching, unknown_id)
        _check_added_tokens(self.tokenizer, "CharTokenizer", matching, unknown_id, None)
        self._wrap = _special_token_wrap(
            self.tokenizer, "CharTokenizer", tokens, _added_token_texts(matching),
        )
        sprite, self._costume_names = _build_character_tokenizer_sprite(
            tokens, bpe=False, unknown_id=unknown_id, matching=matching,
        )
        return sprite


class BPETokenizer(_TokenizerBase):
    """Transpile a BPE tokenizer into a Scratch sprite.

    The encoder splits the input into individual characters, then
    iteratively merges the highest-priority adjacent pair until no more
    merges are possible.  The tokenizer should be trained without a
    pre-tokenizer (or with character-level splitting) so that BPE
    operates on the full input string including spaces.

    Example
    -------
    ::

        from cattorch import BPETokenizer

        BPETokenizer(tokenizer).save("my_bpe_tok")
    """

    kind = "bpe"

    def _build_sprite(self, tokens: list[str]) -> dict:
        # Merges combine token IDs, so tokens are never compared as text and
        # may differ only in case.
        _reject_non_bmp(tokens)
        backend = _backend(self.tokenizer)
        if backend is None:
            raise TypeError(
                "BPETokenizer requires a Hugging Face fast tokenizer backend "
                "whose canonical merge order can be exported"
            )
        settings = _backend_settings(backend)
        model = settings["model"]
        if model.get("type") != "BPE":
            raise TypeError(
                f"BPETokenizer requires a BPE model, not {model.get('type', 'unknown')}"
            )
        if model.get("dropout") is not None:
            raise ValueError("BPE dropout is nondeterministic and can't be exported")
        if model.get("continuing_subword_prefix") or model.get("end_of_word_suffix"):
            raise ValueError(
                "raw-text BPETokenizer does not support subword prefixes or suffixes"
            )
        for stage in ("normalizer", "pre_tokenizer"):
            if settings.get(stage) is not None:
                kind = settings[stage].get("type", "unknown")
                raise ValueError(
                    f"BPETokenizer doesn't support a {stage.replace('_', '-')} ({kind}); "
                    "the sprite merges the raw text, so tokens would differ"
                )
        for option in ("fuse_unk", "byte_fallback"):
            if model.get(option):
                raise ValueError(f"BPETokenizer doesn't support {option}=True")
        if model.get("ignore_merges") not in (None, False, True):
            raise ValueError(f"unexpected ignore_merges {model.get('ignore_merges')!r}")

        vocab = self.tokenizer.get_vocab()
        merges: list[tuple[int, int, int]] = []
        for raw_pair in model.get("merges", []):
            if isinstance(raw_pair, list) and len(raw_pair) == 2:
                left, right = raw_pair
            elif isinstance(raw_pair, str):
                parts = raw_pair.split(" ", 1)
                if len(parts) != 2:
                    raise ValueError(f"malformed BPE merge entry: {raw_pair!r}")
                left, right = parts
            else:
                raise ValueError(f"malformed BPE merge entry: {raw_pair!r}")
            merged = f"{left}{right}"
            if left not in vocab or right not in vocab or merged not in vocab:
                raise ValueError(
                    f"BPE merge {left!r} + {right!r} has no matching vocabulary entry"
                )
            merges.append((int(vocab[left]), int(vocab[right]), int(vocab[merged])))
        unknown_id = self._unknown_id()
        matching = added_tokens._sprite_matching(
            self.tokenizer, "BPETokenizer", tokens, unknown_id, merges,
        )
        if model.get("ignore_merges"):
            _check_merges_build_vocabulary(model, matching, unknown_id, merges)
        _check_added_tokens(self.tokenizer, "BPETokenizer", matching, unknown_id, merges)
        self._wrap = _special_token_wrap(
            self.tokenizer, "BPETokenizer", tokens, _added_token_texts(matching),
        )
        sprite, self._costume_names = _build_character_tokenizer_sprite(
            tokens,
            bpe=True,
            unknown_id=unknown_id,
            merges=merges,
            matching=matching,
        )
        return sprite


def _check_merges_build_vocabulary(
    model: dict, matching: _Matching, unknown_id: int | None,
    merges: Sequence[tuple[int, int, int]],
) -> None:
    """Accept ``ignore_merges=True`` only where it changes nothing.

    With it, the model gives a text that is itself a vocabulary entry that
    entry's ID without merging. The sprite always merges, which gives the
    same ID exactly when the merges build every entry from its characters.
    """
    vocab = model.get("vocab")
    if not isinstance(vocab, dict):
        raise ValueError("BPETokenizer can't read the vocabulary of an ignore_merges model")
    bare = _Matching(matching.characters, matching.character_ids, (), ())
    # The sprite matches its added tokens before merging.
    matched = {token.content for token in matching.added}
    for entry, token_id in vocab.items():
        if len(entry) > 1 and entry not in matched and (
            _reference_ids(entry, bare, unknown_id, merges) != [token_id]
        ):
            raise ValueError(
                "BPETokenizer doesn't support ignore_merges=True when the merges don't "
                f"build every vocabulary entry: the model gives the text {entry!r} its "
                "entry's ID, where merging, as the sprite does, gives "
                f"{_reference_ids(entry, bare, unknown_id, merges)}"
            )


def _build_character_tokenizer_sprite(
    tokens: list[str],
    *,
    bpe: bool,
    unknown_id: int | None,
    merges: Sequence[tuple[int, int, int]] = (),
    matching: _Matching,
) -> tuple[dict, tuple[str, ...] | None]:
    """Build the character/raw-BPE contract with the typed DSL.

    ``matching`` gives the character table and the added tokens, matched in
    the text before the model runs. Returns the sprite and, when it looks
    characters up by costume, the costume names.
    """
    variables = (
        (
            "input", "output", "idx", "lookup", "candidate",
            "best_rank", "best_idx", "merging",
        )
        if bpe else ("input", "output", "idx", "lookup")
    )
    # Look characters up among single-character tokens only. Scratch's
    # item # of compares numbers by value, so searching every token would let
    # "1" match an earlier " 1" or "01". The added-token tables extend these.
    characters = list(matching.characters)
    character_ids = list(matching.character_ids)
    added = list(matching.added)
    added_tables = _added_token_tables(added, characters, character_ids) if added else {}
    lookup = _CharacterLookup(characters)
    lists = (
        ("tokens", "token_ids", _TOKENIZED, *lookup.lists("_characters"), "_character ids")
        + (("splitlist", "_pair_ranks", "merge_keys", "merge_ids") if bpe else ())
    )
    values: dict[str, Sequence[int | float | str]] = {
        "tokens": tokens, "token_ids": [], _TOKENIZED: [],
        "_characters": characters, "_character ids": character_ids,
    }
    if lookup.exact:
        del values["_characters"]
    if bpe:
        values["splitlist"] = []
        values["_pair_ranks"] = []
        vocab_size = len(tokens)
        values["merge_keys"] = [left * vocab_size + right for left, right, _ in merges]
        values["merge_ids"] = [merged for _, _, merged in merges]

    def append_lookup(destination: str) -> tuple[Statement, ...]:
        missing = () if unknown_id is None else (append(destination, unknown_id),)
        return (
            *lookup.find("_characters", letter(var("input"), var("idx")), "lookup"),
            if_else(
                lookup.missing("lookup"),
                missing,
                (append(destination, item("_character ids", var("lookup"))),),
            ),
        )

    split_input = (
        clear("splitlist"),
        set_var("idx", 0),
        repeat(
            string_length(var("input")),
            (
                change_var("idx", 1),
                *append_lookup("splitlist"),
            ),
        ),
    )
    merge_body: tuple[Statement, ...] = ()
    if bpe:
        no_merge = len(merges) + 1
        vocab_size = len(tokens)

        def pair_rank(pos_expr):
            return index_of(
                "merge_keys",
                add(
                    item("splitlist", add(pos_expr, 1)),
                    mul(item("splitlist", pos_expr), vocab_size),
                ),
            )

        def store_rank(pos_expr, *, append_mode: bool):
            target_update = (
                (lambda val: append("_pair_ranks", val))
                if append_mode
                else (lambda val: replace("_pair_ranks", pos_expr, val))
            )
            return (
                set_var("candidate", pair_rank(pos_expr)),
                if_else(
                    gt(var("candidate"), 0),
                    (target_update(var("candidate")),),
                    (target_update(no_merge),),
                ),
            )

        init_ranks = (
            clear("_pair_ranks"),
            set_var("idx", 0),
            repeat(
                sub(length("splitlist"), 1),
                (
                    change_var("idx", 1),
                    *store_rank(var("idx"), append_mode=True),
                ),
            ),
        )
        scan = (
            change_var("idx", 1),
            set_var("candidate", item("_pair_ranks", var("idx"))),
            if_(
                lt(var("candidate"), var("best_rank")),
                (
                    set_var("best_rank", var("candidate")),
                    set_var("best_idx", var("idx")),
                ),
            ),
        )
        merge_once = (
            set_var("best_rank", no_merge),
            set_var("best_idx", 0),
            set_var("idx", 0),
            repeat(length("_pair_ranks"), scan),
            if_else(
                eq(var("best_idx"), 0),
                (set_var("merging", 0),),
                (
                    replace(
                        "splitlist",
                        var("best_idx"),
                        item("merge_ids", var("best_rank")),
                    ),
                    delete("splitlist", add(var("best_idx"), 1)),
                    delete("_pair_ranks", var("best_idx")),
                    # Only the two pairs adjacent to the merged token changed.
                    if_(
                        gt(var("best_idx"), 1),
                        store_rank(sub(var("best_idx"), 1), append_mode=False),
                    ),
                    if_(
                        lt(var("best_idx"), length("splitlist")),
                        store_rank(var("best_idx"), append_mode=False),
                    ),
                ),
            ),
        )
        merge_body = (
            *init_ranks,
            set_var("merging", 1),
            repeat_until(eq(var("merging"), 0), merge_once),
        )

    encode_lists: tuple[str, ...] = lists
    encode_variables: tuple[str, ...] = variables
    encode_values = values
    if added:
        encode_lists = (*lists, *added_tables, *_ADDED_LISTS)
        encode_variables = (*variables, *_ADDED_VARIABLES)
        encode_values = {
            **values, **added_tables, "_white space": list(_UNICODE_WHITE_SPACE),
            **{name: [] for name in _ADDED_LISTS if name != "_white space"},
        }
        encode_body: tuple[Statement, ...] = (
            *_added_token_encode(lookup, added, unknown_id, merge_body, bpe=bpe),
        )
    elif bpe:
        encode_body = (
            *split_input,
            *merge_body,
            set_var("idx", 0),
            repeat(
                length("splitlist"),
                (
                    change_var("idx", 1),
                    append(_TOKENIZED, item("splitlist", var("idx"))),
                ),
            ),
            *lookup.finish(),
        )
    else:
        encode_body = (
            set_var("idx", 0),
            repeat(
                string_length(var("input")),
                (
                    change_var("idx", 1),
                    *append_lookup(_TOKENIZED),
                ),
            ),
            *lookup.finish(),
        )
    tokenize = Program(
        "BPE encode" if bpe else "character encode",
        variables=encode_variables,
        lists=encode_lists,
        list_values=encode_values,
        body=(
            clear(_TOKENIZED),
            *encode_body,
        ),
    )
    detokenize = Program(
        "BPE decode" if bpe else "character decode",
        variables=variables,
        lists=lists,
        list_values=values,
        body=(
            set_var("output", ""),
            set_var("idx", 0),
            repeat(
                length("token_ids"),
                (
                    change_var("idx", 1),
                    set_var(
                        "output",
                        join(
                            var("output"),
                            item("tokens", add(item("token_ids", var("idx")), 1)),
                        ),
                    ),
                ),
            ),
        ),
    )
    sprite: dict = {
        "isStage": False,
        "name": "BPE tokenizer" if bpe else "character tokenizer",
        "variables": {}, "lists": {}, "broadcasts": {}, "blocks": {},
    }
    add_warp_procedure(sprite, "cattorch tokenize", tokenize, x=320, y=0)
    add_warp_procedure(sprite, "cattorch detokenize", detokenize, x=320, y=320)
    _add_top_level_call(sprite, "cattorch tokenize", x=0, y=0)
    _add_top_level_call(sprite, "cattorch detokenize", x=0, y=100)
    return sprite, lookup.costume_names
