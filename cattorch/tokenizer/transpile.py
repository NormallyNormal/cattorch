"""``transpile_tokenizer``: export a tokenizer as the kind it is."""

from pathlib import Path

from cattorch.config.codegen import CodegenConfig
from cattorch.results import TokenizerResult
from cattorch.tokenizer.added import _added_token_split
from cattorch.tokenizer.base import (
    _backend, _backend_settings, _check_codegen, _check_scratch_casefold, _is_sentencepiece,
    _require_vocabulary, _special_tokens,
)
from cattorch.tokenizer.char_bpe import BPETokenizer, CharTokenizer
from cattorch.tokenizer.sentencepiece_bpe import SentencePieceBPETokenizer


def transpile_tokenizer(
    tokenizer,
    output_path: str | Path,
    *,
    name: str | None = None,
    scratch_casefold: bool = False,
    codegen: CodegenConfig | None = None,
) -> TokenizerResult:
    """Transpile a tokenizer into a Scratch .sprite3 file.

    Detects a SentencePiece BPE model, a Hugging Face BPE tokenizer, or a
    character-level tokenizer, and exports it with ``SentencePieceBPETokenizer``,
    ``BPETokenizer`` or ``CharTokenizer``; use one of those to choose the
    kind yourself. Every other kind, such as WordPiece, Unigram, or a
    SentencePiece Unigram model, raises ``ValueError``.

    Parameters
    ----------
    tokenizer : PreTrainedTokenizerBase
        A HuggingFace tokenizer.
    output_path : str or Path
        Destination path. ``.sprite3`` is appended when absent.
    name : str, optional
        Display name inside Scratch. Defaults to the output path stem.
    scratch_casefold : bool, optional
        Set for a SentencePiece model trained with case-folding normalization,
        as ``SentencePieceBPETokenizer(scratch_casefold=True)``. Other kinds
        of tokenizer raise ``ValueError`` when it is set.
    codegen : CodegenConfig, optional
        JSON-size and compact-ID controls; ``layer_sharing`` and
        ``unrolling`` apply only to models, and raise ``ValueError``.

    Returns
    -------
    TokenizerResult
        Its ``tokenizer_type`` says which kind was exported.
    """
    _check_scratch_casefold(scratch_casefold)
    _check_codegen(name, codegen)
    processor = getattr(tokenizer, "processor", tokenizer)
    if scratch_casefold and not _is_sentencepiece(processor):
        raise ValueError(
            "scratch_casefold applies to a SentencePiece model trained with case "
            "folding, and this tokenizer isn't a SentencePiece model"
        )
    if _is_sentencepiece(processor):
        # The constructor rejects SentencePiece models other than BPE.
        return SentencePieceBPETokenizer(
            tokenizer,
            scratch_casefold=scratch_casefold,
        ).save(output_path, name=name, codegen=codegen)

    _require_vocabulary(tokenizer, "transpile_tokenizer")
    backend = _backend(tokenizer)
    if backend is not None:
        model_type = _backend_settings(backend)["model"].get("type", "unknown")
        if model_type == "BPE":
            return BPETokenizer(tokenizer).save(output_path, name=name, codegen=codegen)
    else:
        model_type = type(tokenizer).__name__
    # Anything else must be a character tokenizer: a WordPiece, WordLevel or
    # Unigram vocabulary of words would be encoded one character at a time.
    # CharTokenizer also checks that the tokenizer encodes characters alone.
    special = _special_tokens(tokenizer)
    unknown = getattr(tokenizer, "unk_token", None)
    if isinstance(unknown, str):
        special.add(unknown)
    if backend is not None:
        backend_unknown = _backend_settings(backend)["model"].get("unk_token")
        if isinstance(backend_unknown, str):
            special.add(backend_unknown)
    added, skipped = _added_token_split(tokenizer, "transpile_tokenizer")
    special |= {token.content for token in (*added, *skipped)}
    if any(len(token) > 1 for token in tokenizer.get_vocab() if token not in special):
        raise ValueError(
            f"{model_type} tokenizers with multi-character tokens can't be exported; "
            "transpile_tokenizer supports BPE, SentencePiece BPE, and tokenizers "
            "whose tokens are single characters"
        )
    return CharTokenizer(tokenizer).save(output_path, name=name, codegen=codegen)
