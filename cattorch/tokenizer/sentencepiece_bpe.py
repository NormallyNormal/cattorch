"""SentencePiece BPE tokenizers."""

import dataclasses
from pathlib import Path

from cattorch.config.codegen import CodegenConfig
from cattorch.results import TokenizerResult
from cattorch.scratch.dsl import (
    Program, add, append, change_var, clear, delete, eq, gt, if_, if_else, index_of, item, join,
    length, letter, lt, mul, repeat, repeat_until, replace, set_var, string_length, sub, var,
)
from cattorch.sprite.procedures import add_warp_procedure
from cattorch.tokenizer.base import (
    _SENTENCEPIECE_METHODS, _TOKENIZED, _CharacterLookup, _TokenizerBase, _add_top_level_call,
    _check_scratch_casefold,
)


# ``TrainerSpec.ModelType`` in sentencepiece_model.proto.
_SENTENCEPIECE_MODEL_TYPES = {1: "unigram", 2: "bpe", 3: "word", 4: "char"}
# SentencePiece's ``kDefaultUnknownSymbol``: what it decodes the unknown token to.
_SENTENCEPIECE_UNKNOWN_SURFACE = " \u2047 "
# ``SentencePiece.Type``.
_SENTENCEPIECE_USER_DEFINED = 4


def _protobuf_fields(data: bytes):
    """Yield ``(field number, value)`` for each field of a protobuf message.

    Enough of the wire format to read a SentencePiece model's type without
    depending on protobuf, which sentencepiece doesn't require.
    """
    position = 0

    def varint() -> int:
        nonlocal position
        result = shift = 0
        while True:
            if position >= len(data):
                raise ValueError("truncated protobuf message")
            byte = data[position]
            position += 1
            result |= (byte & 0x7F) << shift
            if byte < 0x80:
                return result
            shift += 7

    while position < len(data):
        key = varint()
        field, wire_type = key >> 3, key & 7
        value: int | bytes
        if wire_type == 0:
            value = varint()
        elif wire_type == 1:
            value, position = data[position:position + 8], position + 8
        elif wire_type == 2:
            size = varint()
            value, position = data[position:position + size], position + size
        elif wire_type == 5:
            value, position = data[position:position + 4], position + 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")
        if position > len(data):
            raise ValueError("truncated protobuf message")
        yield field, value


def _sentencepiece_model_summary(serialized: bytes) -> tuple[str, list[str]]:
    """The model's type and its user-defined pieces."""
    model_type = 1  # The proto2 default for TrainerSpec.model_type.
    user_defined: list[str] = []
    for field, value in _protobuf_fields(serialized):
        if field == 1 and isinstance(value, bytes):  # ModelProto.pieces
            piece, piece_type = "", 1
            for piece_field, piece_value in _protobuf_fields(value):
                if piece_field == 1 and isinstance(piece_value, bytes):
                    piece = piece_value.decode("utf-8", "replace")
                elif piece_field == 3 and isinstance(piece_value, int):
                    piece_type = piece_value
            if piece_type == _SENTENCEPIECE_USER_DEFINED:
                user_defined.append(piece)
        elif field == 2 and isinstance(value, bytes):  # ModelProto.trainer_spec
            for spec_field, spec_value in _protobuf_fields(value):
                if spec_field == 3 and isinstance(spec_value, int):
                    model_type = spec_value
    return _SENTENCEPIECE_MODEL_TYPES.get(model_type, f"type {model_type}"), user_defined


class SentencePieceBPETokenizer(_TokenizerBase):
    """Export a SentencePiece BPE tokenizer with Scratch-native procedures.

    The generated sprite exposes ``cattorch tokenize`` and
    ``cattorch detokenize`` as run-without-screen-refresh custom blocks, as
    well as one clickable stack for each procedure. SentencePiece's whitespace
    marker and control tokens are handled by the sprite.

    Characters are told apart by case, as SentencePiece does, using one
    costume per character (see ``_CharacterLookup``). Scratch's own string
    comparisons are case-insensitive, so ``scratch_casefold=True`` supports
    models trained with an NFKC case-folding normalizer for ASCII input
    without a separate lowercase pass or the costumes. Byte fallback works
    for ASCII; arbitrary out-of-vocabulary Unicode byte fallback cannot be
    reproduced by vanilla Scratch, which has no character-code reporter, so
    such characters encode as the unknown token.

    Parameters
    ----------
    tokenizer:
        A ``SentencePieceProcessor`` or an object exposing one as
        ``.processor``.
    scratch_casefold:
        Whether the model was trained with case-folding normalization.
    """

    kind = "sentencepiece-bpe"
    # A SentencePiece processor has pieces, not ``get_vocab``.
    _requires_vocabulary = False

    def __init__(self, tokenizer, *, scratch_casefold: bool = False):
        super().__init__(tokenizer)
        self.processor = getattr(tokenizer, "processor", tokenizer)
        missing = [
            name for name in _SENTENCEPIECE_METHODS if not hasattr(self.processor, name)
        ]
        if missing:
            raise TypeError(
                "SentencePieceBPETokenizer requires a SentencePiece processor; "
                f"missing: {', '.join(missing)}"
            )
        _check_scratch_casefold(scratch_casefold)
        self.scratch_casefold = scratch_casefold
        self._validate_processor_configuration()
        self._special_ids = {
            token_id
            for token_id in range(self.processor.get_piece_size())
            if self.processor.is_control(token_id)
        }
        unknown_id = int(self.processor.unk_id())
        if unknown_id < 0:
            raise ValueError("SentencePiece model must define an unknown token")
        self.unknown_id = unknown_id
        self._special_ids.add(unknown_id)
        self._decode_has_non_ascii_bytes = False

    def _validate_processor_configuration(self) -> None:
        """Reject SentencePiece preprocessing Scratch can't reproduce."""
        serialized = getattr(self.processor, "serialized_model_proto", None)
        if callable(serialized):
            try:
                model_type, user_defined = _sentencepiece_model_summary(serialized())
            except ValueError as exc:
                raise ValueError("unable to inspect the SentencePiece model") from exc
            if model_type != "bpe":
                raise ValueError(
                    f"this SentencePiece model is a {model_type} model, which "
                    "SentencePieceBPETokenizer can't reproduce; cattorch exports "
                    "SentencePiece models trained with model_type='bpe'"
                )
            if user_defined:
                raise ValueError(
                    "SentencePiece user-defined symbols such as "
                    f"{user_defined[0]!r} are matched before BPE, which the Scratch "
                    "tokenizer doesn't reproduce; train the model without "
                    "user_defined_symbols"
                )
            try:
                from sentencepiece import sentencepiece_model_pb2
            except ImportError:
                sentencepiece_model_pb2 = None
            if sentencepiece_model_pb2 is not None:
                model = sentencepiece_model_pb2.ModelProto()
                try:
                    model.ParseFromString(serialized())
                except Exception as exc:
                    raise ValueError("unable to inspect the SentencePiece model") from exc
                normalizer = model.normalizer_spec
                if normalizer.add_dummy_prefix:
                    raise ValueError(
                        "SentencePiece models with add_dummy_prefix=True can't be "
                        "reproduced by the Scratch tokenizer"
                    )
                if normalizer.remove_extra_whitespaces:
                    raise ValueError(
                        "SentencePiece models with remove_extra_whitespaces=True can't "
                        "be reproduced by the Scratch tokenizer"
                    )
                if normalizer.name not in {"identity", "nfkc_cf"}:
                    raise ValueError(
                        "SentencePiece normalization must be 'identity' or 'nfkc_cf' "
                        "for Scratch export"
                    )

        # sentencepiece does not depend on protobuf, so retain a behavioral
        # check when its generated ModelProto helper is unavailable.
        normalize = getattr(self.processor, "normalize", None)
        if callable(normalize):
            if str(normalize("cattorch")).startswith("▁"):
                raise ValueError(
                    "SentencePiece models with add_dummy_prefix=True can't be "
                    "reproduced by the Scratch tokenizer"
                )
            whitespace_probe = "  a  b "
            normalized_probe = str(normalize(whitespace_probe)).replace("▁", " ")
            if normalized_probe != whitespace_probe:
                raise ValueError(
                    "SentencePiece normalization removes or changes whitespace "
                    "which the Scratch tokenizer preserves"
                )
            expected_case = "a" if self.scratch_casefold else "A"
            normalized_case = str(normalize("A")).replace("▁", " ")
            if normalized_case != expected_case:
                raise ValueError(
                    "scratch_casefold does not match the SentencePiece normalizer"
                )

    def _bos_and_eos(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The IDs ``processor.encode`` adds around the text's, as a processor
        made with ``add_bos=True`` or ``add_eos=True`` does."""
        processor = self.processor
        for option in ("reverse", "enable_sampling"):
            if getattr(processor, f"_{option}", False):
                raise ValueError(
                    f"SentencePieceBPETokenizer can't reproduce a processor made with "
                    f"{option}=True"
                )
        prefix = (int(processor.bos_id()),) if getattr(processor, "_add_bos", False) else ()
        suffix = (int(processor.eos_id()),) if getattr(processor, "_add_eos", False) else ()
        if any(token_id < 0 for token_id in (*prefix, *suffix)):
            raise ValueError(
                "this SentencePiece processor adds a beginning or end token its model "
                "doesn't define"
            )
        encode = getattr(processor, "encode", None)
        if callable(encode):
            for text in ("", "a"):
                try:
                    bare = list(encode(text, add_bos=False, add_eos=False))
                except TypeError:
                    break
                full = list(encode(text))
                if full != [*prefix, *bare, *suffix]:
                    raise ValueError(
                        "SentencePieceBPETokenizer can't reproduce the tokens this "
                        f"processor adds: encode({text!r}) gives {full}, but the sprite "
                        f"would give {[*prefix, *bare, *suffix]}"
                    )
        return prefix, suffix

    def _build_tokens_list(self) -> list[str]:
        raw_pieces = [
            self.processor.id_to_piece(token_id)
            for token_id in range(self.processor.get_piece_size())
        ]
        # A case-folding model is looked up case-insensitively, as Scratch
        # compares; any other model's characters are told apart exactly.
        fold = str.lower if self.scratch_casefold else str
        normal_pieces = {
            fold(piece.replace("▁", " "))
            for token_id, piece in enumerate(raw_pieces)
            if not self.processor.is_byte(token_id)
            and not self.processor.is_control(token_id)
        }

        pieces: list[str] = []
        for token_id, raw_piece in enumerate(raw_pieces):
            if any(ord(character) > 0xFFFF for character in raw_piece):
                raise ValueError(
                    "SentencePiece vocabulary contains a non-BMP character which "
                    "vanilla Scratch splits into UTF-16 surrogate halves"
                )
            piece = raw_piece.replace("▁", " ")
            if self.processor.is_byte(token_id):
                try:
                    byte_value = int(raw_piece[3:5], 16)
                except (ValueError, IndexError) as exc:
                    raise ValueError(
                        f"malformed SentencePiece byte token: {raw_piece!r}"
                    ) from exc
                literal = chr(byte_value)
                # A byte stands for its ASCII character when no normal
                # token does (under Scratch's case-insensitive comparison,
                # for a case-folding model).
                if byte_value < 128 and fold(literal) not in normal_pieces:
                    piece = literal
            pieces.append(piece)
        return pieces

    def _tables(
        self,
        pieces: list[str],
    ) -> tuple[list[str], list[int], list[str], list[int], list[int]]:
        characters: list[str] = []
        character_ids: list[int] = []
        seen_characters: set[str] = set()
        decode_pieces: list[str] = []

        for token_id, piece in enumerate(pieces):
            if token_id == self.unknown_id:
                # What SentencePiece decodes the unknown token to: its
                # unk_surface, " \u2047 " by default.
                decode = getattr(self.processor, "decode", None)
                decoded = (
                    decode([token_id]) if callable(decode) else _SENTENCEPIECE_UNKNOWN_SURFACE
                )
            elif token_id in self._special_ids:
                decoded = ""
            elif self.processor.is_byte(token_id):
                raw_piece = self.processor.id_to_piece(token_id)
                byte_value = int(raw_piece[3:5], 16)
                if byte_value < 128:
                    decoded = chr(byte_value)
                else:
                    decoded = raw_piece
                    self._decode_has_non_ascii_bytes = True
            else:
                decoded = piece
            decode_pieces.append(decoded)

            if len(piece) != 1 or token_id in self._special_ids:
                continue
            if not self.scratch_casefold:
                # ``_CharacterLookup`` tells characters of different case apart.
                characters.append(piece)
                character_ids.append(token_id)
                continue
            comparison_key = piece.lower()
            if comparison_key in seen_characters:
                if piece == comparison_key:
                    # The model case-folds its input, so the folded form,
                    # such as the byte for "q" rather than "Q", is the match.
                    earlier = [character.lower() for character in characters].index(
                        comparison_key,
                    )
                    characters[earlier], character_ids[earlier] = piece, token_id
                continue
            seen_characters.add(comparison_key)
            characters.append(piece)
            character_ids.append(token_id)

        # SentencePiece BPE chooses the highest-scoring token available for an
        # adjacent pair. Encode a pair of token IDs as one exact Scratch number
        # so the hot scan uses numeric lookup instead of joining strings and
        # searching the entire piece vocabulary.
        # A case-folding model's pieces are matched as Scratch compares them.
        # Otherwise they match exactly, and byte tokens, which SentencePiece
        # only emits for characters outside the vocabulary, never merge.
        fold = str.lower if self.scratch_casefold else str
        piece_ids: dict[str, int] = {}
        for token_id, piece in enumerate(pieces):
            if self.scratch_casefold or not self.processor.is_byte(token_id):
                piece_ids.setdefault(fold(piece), token_id)
        if self.scratch_casefold:
            # Use the very IDs the character scanner emits, even for byte pieces.
            piece_ids.update((fold(char), token) for char, token in zip(characters, character_ids))
        vocab_size = len(pieces)
        merge_entries: list[tuple[float, int, int]] = []
        for merged_id, piece in enumerate(pieces):
            if merged_id in self._special_ids or self.processor.is_byte(merged_id):
                continue
            for split_at in range(1, len(piece)):
                left_id = piece_ids.get(fold(piece[:split_at]))
                right_id = piece_ids.get(fold(piece[split_at:]))
                if left_id is None or right_id is None:
                    continue
                if left_id in self._special_ids or right_id in self._special_ids:
                    continue
                pair_key = left_id * vocab_size + right_id
                merge_entries.append(
                    (float(self.processor.get_score(merged_id)), pair_key, merged_id)
                )
        merge_entries.sort(key=lambda entry: (-entry[0], entry[2], entry[1]))
        merge_keys = [entry[1] for entry in merge_entries]
        merge_ids = [entry[2] for entry in merge_entries]
        if len(merge_keys) != len(set(merge_keys)):
            raise ValueError("SentencePiece model gives one token pair multiple merges")

        return characters, character_ids, decode_pieces, merge_keys, merge_ids

    def _build_sprite(self, pieces: list[str]) -> dict:
        (
            characters,
            character_ids,
            decode_pieces,
            merge_keys,
            merge_ids,
        ) = self._tables(pieces)
        lookup = _CharacterLookup(characters, case_insensitive=self.scratch_casefold)
        self._costume_names = lookup.costume_names
        self._wrap = self._bos_and_eos()
        variables = (
            "input",
            "output",
            "_sp i",
            "_sp lookup",
            "_sp candidate",
            "_sp best rank",
            "_sp best index",
            "_sp merging",
            "_sp token id",
        )
        lists = (
            "token_ids",
            _TOKENIZED,
            "_sp split",
            *lookup.lists("_sp characters"),
            "_sp character ids",
            "_sp decoded tokens",
            "_sp merge keys",
            "_sp merge ids",
        )
        list_values = {
            "token_ids": [],
            _TOKENIZED: [],
            "_sp split": [],
            "_sp characters": characters,
            "_sp character ids": character_ids,
            "_sp decoded tokens": decode_pieces,
            "_sp merge keys": merge_keys,
            "_sp merge ids": merge_ids,
        }
        if lookup.exact:
            del list_values["_sp characters"]

        scan_pair = (
            change_var("_sp i", 1),
            set_var(
                "_sp candidate",
                index_of(
                    "_sp merge keys",
                    add(
                        item("_sp split", add(var("_sp i"), 1)),
                        # Numeric pair encoding stays below 2^53 for any
                        # Scratch-sized tokenizer vocabulary.
                        mul(
                            item("_sp split", var("_sp i")),
                            len(pieces),
                        ),
                    ),
                ),
            ),
            if_(
                gt(var("_sp candidate"), 0),
                (
                    if_(
                        lt(var("_sp candidate"), var("_sp best rank")),
                        (
                            set_var("_sp best rank", var("_sp candidate")),
                            set_var("_sp best index", var("_sp i")),
                        ),
                    ),
                ),
            ),
        )
        merge_once = (
            # A SentencePiece token can have several valid left/right
            # decompositions, so the merge table can be longer than the
            # vocabulary. Use the table length as the sentinel; otherwise
            # valid lower-priority merges past ``len(pieces)`` are ignored.
            set_var("_sp best rank", len(merge_keys) + 1),
            set_var("_sp best index", 0),
            set_var("_sp i", 0),
            repeat(sub(length("_sp split"), 1), scan_pair),
            if_else(
                eq(var("_sp best index"), 0),
                (set_var("_sp merging", 0),),
                (
                    replace(
                        "_sp split",
                        var("_sp best index"),
                        item("_sp merge ids", var("_sp best rank")),
                    ),
                    delete("_sp split", add(var("_sp best index"), 1)),
                ),
            ),
        )
        tokenize = Program(
            "SentencePiece BPE encode",
            variables=variables,
            lists=lists,
            list_values=list_values,
            body=(
                clear(_TOKENIZED),
                clear("_sp split"),
                set_var("_sp i", 0),
                repeat(
                    string_length(var("input")),
                    (
                        change_var("_sp i", 1),
                        *lookup.find(
                            "_sp characters",
                            letter(var("input"), var("_sp i")),
                            "_sp lookup",
                        ),
                        if_else(
                            lookup.missing("_sp lookup"),
                            # SentencePiece reads a run of unknown characters
                            # as one unknown token.
                            (
                                if_else(
                                    eq(item("_sp split", length("_sp split")), self.unknown_id),
                                    (),
                                    (append("_sp split", self.unknown_id),),
                                ),
                            ),
                            (
                                set_var(
                                    "_sp token id",
                                    item("_sp character ids", var("_sp lookup")),
                                ),
                                append(
                                    "_sp split",
                                    var("_sp token id"),
                                ),
                            ),
                        ),
                    ),
                ),
                set_var("_sp merging", 1),
                repeat_until(eq(var("_sp merging"), 0), merge_once),
                set_var("_sp i", 0),
                repeat(
                    length("_sp split"),
                    (
                        change_var("_sp i", 1),
                        append(
                            _TOKENIZED,
                            item("_sp split", var("_sp i")),
                        ),
                    ),
                ),
                *lookup.finish(),
            ),
        )
        detokenize = Program(
            "SentencePiece BPE decode",
            variables=variables,
            lists=lists,
            list_values=list_values,
            body=(
                set_var("output", ""),
                set_var("_sp i", 0),
                repeat(
                    length("token_ids"),
                    (
                        change_var("_sp i", 1),
                        set_var(
                            "_sp token id",
                            item("token_ids", var("_sp i")),
                        ),
                        set_var(
                            "output",
                            join(
                                var("output"),
                                item(
                                    "_sp decoded tokens",
                                    add(var("_sp token id"), 1),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )

        sprite = {
            "isStage": False,
            "name": "SentencePiece tokenizer",
            "variables": {},
            "lists": {},
            "broadcasts": {},
            "blocks": {},
        }
        add_warp_procedure(sprite, "cattorch tokenize", tokenize, x=320, y=0)
        add_warp_procedure(sprite, "cattorch detokenize", detokenize, x=320, y=360)
        _add_top_level_call(sprite, "cattorch tokenize", x=0, y=0)
        _add_top_level_call(sprite, "cattorch detokenize", x=0, y=100)
        return sprite

    def _save(
        self, output_path: str | Path, *, name: str | None, codegen: CodegenConfig | None,
    ) -> TokenizerResult:
        result = super()._save(output_path, name=name, codegen=codegen)
        if not self._decode_has_non_ascii_bytes:
            return result
        warning = (
            "Vanilla Scratch can't convert between characters and arbitrary "
            "UTF-8 byte-fallback sequences. ASCII bytes encode and decode "
            "exactly; a non-ASCII character outside the vocabulary encodes as "
            "the unknown token rather than its UTF-8 bytes, and sampled "
            "non-ASCII byte tokens remain visible as <0xNN> markers.",
        )
        return dataclasses.replace(result, warnings=result.warnings + warning)
