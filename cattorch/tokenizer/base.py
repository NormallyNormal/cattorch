"""What every tokenizer export shares: the interface, the backend lookups and the base class."""

import json
from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

from cattorch import interface
from cattorch.config.codegen import CodegenConfig
from cattorch.errors import collect_warnings, with_warnings
from cattorch.results import TokenizerResult
from cattorch.scratch.dsl import (
    Expr, Program, Statement, append, call, clear, copy_list, costume_number, eq, if_, index_of, lt,
    not_, set_var, sub, switch_costume, var,
)
from cattorch.scratch.finalize import finalize_sprite
from cattorch.scratch.ids import uniquify_data_ids
from cattorch.scratch.symbols import rename_lists, rename_procedure, rename_variables
from cattorch.sprite.guards import _EPOCH, _add_epoch_procedure, _epoch_current, _overtaken
from cattorch.sprite.procedures import (
    merge_variables_by_name, procedure_mutation, retarget_canvas_calls,
)
from cattorch.util.paths import output_file
from cattorch.util.validation import is_int
from cattorch.config.export_options import validate_export_options


# The Scratch interface; see ``docs/scratch-interface.md``.
TEXT_VARIABLE = interface.TEXT
TOKEN_IDS_LIST = interface.TOKEN_IDS
# What tokenize and detokenize write, before they copy it to the public names.
_TOKENIZED = "_cattorch tokenized"
_DETOKENIZED = "_cattorch detokenized"

_SENTENCEPIECE_METHODS = (
    "get_piece_size",
    "id_to_piece",
    "is_byte",
    "is_control",
    "get_score",
    "unk_id",
)
# The costume shown between lookups; never the name of a single character.
_LOOKUP_COSTUME = "cat"


class _CharacterLookup:
    """Find each input character in a table of single characters.

    Scratch's ``item # of`` compares text case-insensitively, so it can look
    characters up only when none of them has another case (or when, as for a
    case-folding SentencePiece model, that is the intended meaning).
    Otherwise the sprite gets a costume named after each character and
    switches to the character: ``switch costume to`` matches costume names
    exactly, so ``A`` and ``a`` stay apart, and the costume number gives the
    character's position. A character with no costume leaves the lookup
    costume on, which marks it unknown. Every digit has a costume, since
    Scratch reads an unmatched digit as a costume number.
    """

    def __init__(self, characters: Sequence[str], *, case_insensitive: bool = False):
        self.characters = list(characters)
        self.exact = not case_insensitive and any(
            _scratch_cased(character) for character in self.characters
        )
        present = set(self.characters)
        unknown_digits = [digit for digit in "0123456789" if digit not in present]
        self.offset = 1 + len(unknown_digits)
        self.costume_names: tuple[str, ...] | None = (
            (_LOOKUP_COSTUME, *unknown_digits, *self.characters) if self.exact else None
        )

    def lists(self, characters_list: str) -> tuple[str, ...]:
        """The character list ``find`` searches, if any."""
        return () if self.exact else (characters_list,)

    def find(self, characters_list: str, character: Expr, result: str) -> tuple[Statement, ...]:
        """Set ``result`` to the character's 1-based position in the table."""
        if not self.exact:
            return (set_var(result, index_of(characters_list, character)),)
        return (
            switch_costume(_LOOKUP_COSTUME),
            switch_costume(character),
            set_var(result, sub(costume_number(), self.offset)),
        )

    def missing(self, result: str) -> Expr:
        """Whether ``find`` found no character."""
        return lt(var(result), 1) if self.exact else eq(var(result), 0)

    def finish(self) -> tuple[Statement, ...]:
        """Show the lookup costume again after encoding."""
        return (switch_costume(_LOOKUP_COSTUME),) if self.exact else ()


_LOWERCASE_TARGETS: frozenset[str] | None = None


def _scratch_cased(character: str) -> bool:
    """Whether Scratch's case-insensitive comparison equates ``character`` with another."""
    global _LOWERCASE_TARGETS
    if character.lower() != character.upper():
        return True
    if _LOWERCASE_TARGETS is None:
        # Characters such as the Kelvin sign lower-case to another one.
        _LOWERCASE_TARGETS = frozenset(
            lowered
            for character in map(chr, range(0x10000))
            for lowered in (character.lower(),)
            if lowered != character and len(lowered) == 1
        )
    return character in _LOWERCASE_TARGETS


_HUGGING_FACE_TYPES = (
    "a Hugging Face tokenizer (transformers' PreTrainedTokenizerFast or "
    "PreTrainedTokenizer, or a tokenizers.Tokenizer)"
)
_SUPPORTED_TYPES = f"{_HUGGING_FACE_TYPES} or a sentencepiece.SentencePieceProcessor"


def _require_vocabulary(tokenizer, exporter: str) -> None:
    """``tokenizer`` must be one ``exporter`` takes: any supported kind for
    ``transpile_tokenizer``, a Hugging Face tokenizer for the others."""
    if callable(getattr(tokenizer, "get_vocab", None)):
        return
    if exporter == "transpile_tokenizer":
        raise TypeError(f"{exporter} needs {_SUPPORTED_TYPES}, not {type(tokenizer).__name__}")
    hint = (
        "; export a SentencePiece model with SentencePieceBPETokenizer"
        if _is_sentencepiece(getattr(tokenizer, "processor", tokenizer)) else ""
    )
    raise TypeError(
        f"{exporter} needs {_HUGGING_FACE_TYPES}, not {type(tokenizer).__name__}{hint}"
    )


def _check_scratch_casefold(value) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"scratch_casefold must be True or False, not {value!r}")


def _check_codegen(name, codegen) -> None:
    """Check a tokenizer export's ``name`` and ``codegen`` as ``transpile`` does.

    A tokenizer has no layers or loops to generate, so ``CodegenConfig``'s
    ``layer_sharing`` and ``unrolling`` can't apply and raise when set.
    """

    validate_export_options(name=name, codegen=codegen)
    if codegen is not None:
        for field, default in (("layer_sharing", False), ("unrolling", "auto")):
            if getattr(codegen, field) != default:
                raise ValueError(
                    f"CodegenConfig.{field} applies to model exports; a tokenizer has no "
                    "layers or loops for it to change"
                )


def _is_sentencepiece(processor) -> bool:
    return all(hasattr(processor, method) for method in _SENTENCEPIECE_METHODS)


def _backend(tokenizer):
    """The ``tokenizers.Tokenizer`` behind a Hugging Face tokenizer, if any.

    A ``tokenizers.Tokenizer`` is its own backend.
    """
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None and hasattr(tokenizer, "model"):
        backend = tokenizer
    if backend is None or not callable(getattr(backend, "to_str", None)):
        return None
    return backend


def _backend_settings(backend) -> dict:
    try:
        settings = json.loads(backend.to_str())
    except (TypeError, ValueError) as exc:
        raise TypeError("unable to read the Hugging Face tokenizer's settings") from exc
    if not isinstance(settings, dict) or not isinstance(settings.get("model"), dict):
        raise TypeError("unable to read the Hugging Face tokenizer's model")
    return settings


def _special_tokens(tokenizer) -> set[str]:
    """Tokens the tokenizer never produces from ordinary text."""
    special = getattr(tokenizer, "all_special_tokens", None)
    if special is not None:
        return set(special)
    added = getattr(tokenizer, "get_added_tokens_decoder", None)
    if callable(added):
        # A tokenizers.Tokenizer marks its special added tokens.
        return {
            token.content for token in added().values() if getattr(token, "special", False)
        }
    return set()


class _TokenizerBase(ABC):
    """Base class for tokenizer transpilers.

    Subclasses construct their Scratch program with the typed DSL. ``kind``
    is the ``TokenizerResult.tokenizer_type`` of the sprites they write.
    """

    kind: str
    # Whether the tokenizer must be a Hugging Face one with ``get_vocab``.
    _requires_vocabulary = True

    def __init__(self, tokenizer) -> None:
        """
        Parameters
        ----------
        tokenizer : PreTrainedTokenizerBase
            A HuggingFace tokenizer. Must expose a ``.get_vocab()`` method.
        """
        if self._requires_vocabulary:
            _require_vocabulary(tokenizer, type(self).__name__)
        self.tokenizer = tokenizer
        # Set by ``_build_sprite`` when the sprite looks characters up by costume.
        self._costume_names: tuple[str, ...] | None = None
        # Set by ``_build_sprite``: the token IDs encode puts before and
        # after the text's, as the tokenizer's post-processor does.
        self._wrap: tuple[tuple[int, ...], tuple[int, ...]] = ((), ())

    def _build_tokens_list(self) -> list[str]:
        vocab = self.tokenizer.get_vocab()
        max_id = max(vocab.values())
        tokens = [""] * (max_id + 1)
        for token_str, token_id in vocab.items():
            tokens[token_id] = token_str
        return tokens

    def _unknown_id(self) -> int | None:
        """Return the tokenizer's valid unknown ID, when it defines one."""
        value = getattr(self.tokenizer, "unk_token_id", None)
        if is_int(value) and value >= 0:
            return value

        unknown = getattr(self.tokenizer, "unk_token", None)
        vocab = self.tokenizer.get_vocab()
        if isinstance(unknown, str) and unknown in vocab:
            return int(vocab[unknown])

        backend = _backend(self.tokenizer)
        if backend is not None:
            try:
                model = json.loads(backend.to_str()).get("model", {})
            except (TypeError, ValueError, json.JSONDecodeError):
                model = {}
            unknown = model.get("unk_token")
            if isinstance(unknown, str) and unknown in vocab:
                return int(vocab[unknown])
        return None

    @abstractmethod
    def _build_sprite(self, tokens: list[str]) -> dict:
        """Build the tokenizer sprite before common finalization."""

    def save(
        self,
        output_path: str | Path,
        *,
        name: str | None = None,
        codegen: CodegenConfig | None = None,
    ) -> TokenizerResult:
        """Write the tokenizer as a Scratch .sprite3 file.

        The generated sprite has two top-level block stacks:

        - **Encode**: ``cattorch tokenize`` reads the ``cattorch text``
          variable (a string) and writes token IDs to the
          ``cattorch token ids`` list.
        - **Decode**: ``cattorch detokenize`` reads ``cattorch token ids``
          and writes the decoded string to ``cattorch text``.

        Token IDs are 0-based, matching PyTorch embedding conventions.

        Parameters
        ----------
        output_path : str or Path
            Destination path. ``.sprite3`` is appended when absent.
        name : str, optional
            Display name inside Scratch. Defaults to the output path stem.
        codegen : CodegenConfig, optional
            JSON-size and compact-ID controls; ``layer_sharing`` and
            ``unrolling`` apply only to models, and raise ``ValueError``.

        Its warnings are also emitted as ``CattorchWarning``.
        """
        _check_codegen(name, codegen)
        with collect_warnings() as collected, _unchanged(self.tokenizer):
            result = self._save(output_path, name=name, codegen=codegen)
        return with_warnings(result, collected)

    def _save(
        self, output_path: str | Path, *, name: str | None, codegen: CodegenConfig | None,
    ) -> TokenizerResult:
        tokens = self._build_tokens_list()

        sprite = self._build_sprite(tokens)
        # The public interface: one text variable for both directions.
        rename_variables(sprite, {"input": TEXT_VARIABLE, "output": _DETOKENIZED})
        rename_lists(sprite, {"token_ids": TOKEN_IDS_LIST, "tokens": "_cattorch tokens"})
        sprite = _add_tokenizer_interface(sprite, len(tokens), *self._wrap)
        # The text starts empty, so tokenize before any text is set reads
        # no text rather than "0".
        for entry in sprite["variables"].values():
            if entry[0] in (TEXT_VARIABLE, _DETOKENIZED):
                entry[1] = ""

        uniquify_data_ids(sprite)
        output_path = output_file(output_path, ".sprite3")
        sprite_name = interface.check_export(
            output_path.stem if name is None else name, (interface.TOKENIZE, interface.DETOKENIZE),
        )
        finalized = finalize_sprite(
            sprite, output_path, sprite_name=sprite_name, codegen=codegen,
            costume_names=self._costume_names,
        )
        return TokenizerResult(
            path=finalized.path,
            sprite_name=sprite_name,
            archive_bytes=finalized.archive_bytes,
            expanded_json_bytes=finalized.expanded_json_bytes,
            block_count=len(sprite.get("blocks", {})),
            list_count=len(sprite.get("lists", {})),
            sharded_lists=(),
            warnings=finalized.warnings,
            tokenizer_type=self.kind,
            token_count=len(tokens),
            broadcasts=tuple(
                interface.message(sprite_name, block)
                for block in (interface.TOKENIZE, interface.DETOKENIZE)
            ),
            size_breakdown=finalized.size_breakdown,
        )


def _add_tokenizer_interface(
    sprite: dict, vocabulary: int, prefix: Sequence[int] = (), suffix: Sequence[int] = (),
) -> dict:
    """Give the tokenize and detokenize blocks the interface every sprite's blocks have.

    Each sets ``cattorch status`` and sends its completion broadcast when it
    ends. Detokenize first checks that every token ID is a whole number in
    the vocabulary. Each writes into an internal list or variable, and
    copies it to the public one at its end only if it succeeded and no
    other call started meanwhile, so a call that fails writes nothing.
    Tokenize writes ``prefix`` and ``suffix`` around the text's token IDs.
    """
    status, ok = interface.STATUS_VARIABLE, interface.OK
    current = _epoch_current()
    copy = "_cattorch commit index"
    for public, inner in (
        (interface.TOKENIZE, "_cattorch tokenize text"),
        (interface.DETOKENIZE, "_cattorch detokenize ids"),
    ):
        rename_procedure(sprite, public, inner)
        retarget_canvas_calls(sprite, inner, public)
    # A call it resumed during may have read what it wrote meanwhile, and
    # fails too.
    overtaken = (if_(not_(current), _overtaken()),)
    tokenize = Program(
        "tokenize_in_epoch",
        variables=(status, _EPOCH, copy),
        lists=(_TOKENIZED, TOKEN_IDS_LIST),
        body=(
            set_var(status, ok),
            call("_cattorch tokenize text"),
            if_(current, (
                clear(TOKEN_IDS_LIST),
                *(append(TOKEN_IDS_LIST, token_id) for token_id in prefix),
                *copy_list(_TOKENIZED, TOKEN_IDS_LIST, copy, clear_first=False),
                *(append(TOKEN_IDS_LIST, token_id) for token_id in suffix),
            )),
            *overtaken,
        ),
    )
    detokenize = Program(
        "detokenize_in_epoch",
        variables=(status, _EPOCH, _DETOKENIZED, TEXT_VARIABLE, "_cattorch check index", "_cattorch check value", "_cattorch check count"),
        lists=(TOKEN_IDS_LIST,),
        body=(
            set_var(status, ok),
            *interface.item_checks(TOKEN_IDS_LIST, interface.WHOLE_NUMBERS, vocabulary),
            if_(eq(var(status), ok), (
                call("_cattorch detokenize ids"),
                if_(current, (set_var(TEXT_VARIABLE, var(_DETOKENIZED)),)),
            )),
            *overtaken,
        ),
    )
    blocks = ((interface.TOKENIZE, tokenize), (interface.DETOKENIZE, detokenize))
    for y, (public, body) in enumerate(blocks):
        sprite = _add_epoch_procedure(
            sprite, public, body, x=640, y=360 * y, variables=(status,),
            completion=interface.completion(public),
        )
    merge_variables_by_name(sprite, {TEXT_VARIABLE, status})
    return sprite


@contextmanager
def _unchanged(tokenizer) -> Iterator[None]:
    """Leave a Hugging Face tokenizer's backend settings as they were.

    transformers' ``encode``, which the export's checks call, sets the
    backend's ``encode_special_tokens`` and turns off its truncation and
    padding.
    """
    backend = _backend(tokenizer)
    if backend is None:
        yield
        return
    saved: dict = {}
    for setting in ("encode_special_tokens", "truncation", "padding"):
        try:
            saved[setting] = getattr(backend, setting)
        except Exception:  # noqa: BLE001 - a backend without the setting
            pass
    try:
        yield
    finally:
        if "encode_special_tokens" in saved:
            backend.encode_special_tokens = saved["encode_special_tokens"]
        if "truncation" in saved:
            if saved["truncation"] is None:
                backend.no_truncation()
            else:
                backend.enable_truncation(**saved["truncation"])
        if "padding" in saved:
            if saved["padding"] is None:
                backend.no_padding()
            else:
                backend.enable_padding(**saved["padding"])


def _reject_non_bmp(tokens: Sequence[str]) -> None:
    """Reject vocab entries vanilla Scratch can't read one character at a time.

    Characters which Scratch compares as equal, such as ``a`` and ``A``, are
    told apart by ``_CharacterLookup``.
    """
    for token in tokens:
        if any(ord(character) > 0xFFFF for character in token):
            raise ValueError(
                f"tokenizer vocabulary contains a non-BMP character, in {token!r}, which "
                "vanilla Scratch splits into UTF-16 surrogate halves"
            )


def _encode_ids(tokenizer, text: str, *, special_tokens: bool = False) -> list[int]:
    """The token IDs ``tokenizer`` gives ``text``, with or without the special
    tokens its post-processor adds."""
    encode = tokenizer.encode
    try:
        encoded = encode(text, add_special_tokens=special_tokens)
    except TypeError:
        encoded = encode(text)
    return [int(value) for value in getattr(encoded, "ids", encoded)]


def _add_top_level_call(sprite: dict, procedure: str, *, x: int, y: int) -> None:
    """Add a clickable invocation stack for a tokenizer custom block."""
    block_id = f"cattorch_tokenizer_call_{len(sprite['blocks'])}"
    sprite["blocks"][block_id] = {
        "opcode": "procedures_call",
        "next": None,
        "parent": None,
        "inputs": {},
        "fields": {},
        "shadow": False,
        "topLevel": True,
        "x": x,
        "y": y,
        "mutation": procedure_mutation(procedure),
    }
