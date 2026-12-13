"""Transpile a HuggingFace tokenizer into a Scratch sprite.

Supports character-level, raw-text BPE, and SentencePiece BPE tokenizers.
Every other kind (WordPiece, Unigram, word-level, and SentencePiece Unigram,
word and char models) is rejected with an error rather than exported wrong.

Usage
-----
    from transformers import AutoTokenizer
    from cattorch import CharTokenizer, BPETokenizer

    tokenizer = AutoTokenizer.from_pretrained("my-model")
    BPETokenizer(tokenizer).save("my_tokenizer")
"""

from cattorch.tokenizer.base import TEXT_VARIABLE, TOKEN_IDS_LIST
from cattorch.tokenizer.char_bpe import BPETokenizer, CharTokenizer
from cattorch.tokenizer.sentencepiece_bpe import SentencePieceBPETokenizer
from cattorch.tokenizer.transpile import transpile_tokenizer

__all__ = [
    "BPETokenizer", "CharTokenizer", "SentencePieceBPETokenizer", "TEXT_VARIABLE",
    "TOKEN_IDS_LIST", "transpile_tokenizer",
]

# cattorch.tokenizer was a module in 1.0.0; its other names are in these modules.
_MODULES_OF_1_0_0_NAMES = (
    "cattorch.tokenizer.base", "cattorch.tokenizer.added", "cattorch.tokenizer.char_bpe",
    "cattorch.tokenizer.sentencepiece_bpe",
)


def __getattr__(name: str):
    from cattorch._compat import moved_attribute

    return moved_attribute(__name__, _MODULES_OF_1_0_0_NAMES, name)
