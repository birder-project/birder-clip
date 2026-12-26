import html
import string
from collections.abc import Callable
from collections.abc import Iterable
from typing import Literal
from typing import Optional
from typing import Protocol

import ftfy
import torch

TextMaskModeType = Literal["pad", "eos"]


class Tokenizer(Protocol):
    context_length: int
    num_special_tokens: int
    pad_token_id: int
    text_mask_mode: TextMaskModeType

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


def text_valid_mask(
    text: torch.Tensor,
    *,
    mode: TextMaskModeType,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
) -> torch.Tensor:
    """
    Return a boolean mask with the same shape as the input text (batch_size, sequence_length)

    In "pad" mode, positions whose token id differs from the pad id are True. This is ambiguous when a real
    token shares the pad id (e.g., SimpleTokenizer uses id 0 for both "!" and padding).

    In "eos" mode, positions through the first EOS are True. Rows without EOS (e.g., unfinished generation
    prefixes) are valid in full. This mode assumes right-padded, EOS-terminated sequences with distinct BOS and EOS ids.
    """

    if mode == "pad":
        if pad_token_id is None:
            raise ValueError("Text mask mode 'pad' requires pad_token_id")

        return text.ne(pad_token_id)

    if mode == "eos":
        if eos_token_id is None:
            raise ValueError("Text mask mode 'eos' requires eos_token_id")

        positions = torch.arange(text.size(1), device=text.device)
        first_eos = torch.where(text == eos_token_id, positions, text.size(1)).amin(dim=1, keepdim=True)

        return positions <= first_eos

    raise ValueError(f"Unknown text mask mode '{mode}'")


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


def _clean_none(text: str) -> str:
    return text


def _clean_lower(text: str) -> str:
    return whitespace_clean(basic_clean(text)).lower()


def _clean_whitespace(text: str) -> str:
    return whitespace_clean(basic_clean(text))


def _clean_canonicalize(text: str) -> str:
    return canonicalize_text(basic_clean(text))


def get_clean_fn(clean: str) -> Callable[[str], str]:
    if clean == "none":
        return _clean_none
    if clean == "lower":
        return _clean_lower
    if clean == "whitespace":
        return _clean_whitespace
    if clean == "canonicalize":
        return _clean_canonicalize

    raise ValueError(f"Unknown clean function: {clean}")
