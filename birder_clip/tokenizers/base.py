import html
import string
from collections.abc import Callable
from collections.abc import Iterable
from typing import Optional
from typing import Protocol

import ftfy
import torch


class Tokenizer(Protocol):
    context_length: int
    num_special_tokens: int
    pad_token_id: int

    @property
    def bos_token_id(self) -> Optional[int]: ...

    @property
    def eos_token_id(self) -> Optional[int]: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: Iterable[int] | torch.Tensor) -> str:
        """
        Decode a single token sequence to its caption text, without special tokens and stopping at the first EOS
        """

    def __call__(self, texts: str | list[str], context_length: Optional[int] = None) -> torch.LongTensor: ...


def caption_token_ids(
    token_ids: Iterable[int] | torch.Tensor, *, bos_token_id: Optional[int], eos_token_id: Optional[int]
) -> list[int]:
    """
    Return the caption body of a token sequence: drop a leading BOS and everything from the first EOS onward

    The leading BOS is dropped before searching for EOS, so tokenizers that share the BOS and EOS ids work.
    """

    if isinstance(token_ids, torch.Tensor):
        token_ids = token_ids.cpu().tolist()

    token_ids = list(token_ids)
    if len(token_ids) > 0 and bos_token_id is not None and token_ids[0] == bos_token_id:
        token_ids = token_ids[1:]

    if eos_token_id is not None and eos_token_id in token_ids:
        token_ids = token_ids[: token_ids.index(eos_token_id)]

    return token_ids


def basic_clean(text: str) -> str:
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text: str) -> str:
    return " ".join(text.split()).strip()


def canonicalize_text(text: str) -> str:
    text = text.replace("_", " ")
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = text.lower()
    return whitespace_clean(text)


def _clean_lower(text: str) -> str:
    return whitespace_clean(basic_clean(text)).lower()


def _clean_whitespace(text: str) -> str:
    return whitespace_clean(basic_clean(text))


def _clean_canonicalize(text: str) -> str:
    return canonicalize_text(basic_clean(text))


def get_clean_fn(clean: str) -> Callable[[str], str]:
    if clean == "lower":
        return _clean_lower
    if clean == "whitespace":
        return _clean_whitespace
    if clean == "canonicalize":
        return _clean_canonicalize

    raise ValueError(f"Unknown clean function: {clean}")
