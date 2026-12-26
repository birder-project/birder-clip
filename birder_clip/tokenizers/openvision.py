from collections.abc import Iterable
from typing import Any
from typing import Optional

import torch

from birder_clip.tokenizers.base import TextMaskModeType
from birder_clip.tokenizers.base import get_clean_fn
from birder_clip.tokenizers.hf import load_hf_tokenizer
from birder_clip.tokenizers.registry import register_tokenizer


class OpenVisionTokenizer:
    def __init__(
        self,
        source: str,
        *,
        context_length: int = 80,
        clean: str = "whitespace",
        vocab_size: int = 32000,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        cls_token_id: int = 101,
        pad_token_id: int = 0,
        **kwargs: Any,
    ) -> None:
        self.context_length = context_length
        self.clean_fn = get_clean_fn(clean)
        self.vocab_size = vocab_size
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.cls_token_id = cls_token_id
        self.pad_token_id = pad_token_id
        self.text_mask_mode: TextMaskModeType = "eos"  # Excludes the trailing CLS token
        self.num_special_tokens = 3
        self.tokenizer = load_hf_tokenizer(source, **kwargs)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(  # type: ignore[no-any-return]
            self.clean_fn(text),
            add_special_tokens=False,
            truncation=False,
            padding=False,
        ).input_ids

    def decode(self, token_ids: Iterable[int] | torch.Tensor) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.cpu().tolist()

        body_token_ids = []
        for token_id in token_ids:
            if token_id in (self.pad_token_id, self.bos_token_id, self.cls_token_id):
                continue
            if token_id == self.eos_token_id:
                break

            body_token_ids.append(token_id)

        return self.tokenizer.decode(  # type: ignore[union-attr]
            body_token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
        ).strip()

    def __call__(self, texts: str | list[str], context_length: Optional[int] = None) -> torch.LongTensor:
        if isinstance(texts, str):
            texts = [texts]

        context_length = context_length or self.context_length
        max_body_length = context_length - self.num_special_tokens
        input_ids = torch.full((len(texts), context_length), self.pad_token_id, dtype=torch.long)
        for idx, text in enumerate(texts):
            body_token_ids = self.encode(text)[:max_body_length]
            token_ids = [self.bos_token_id] + body_token_ids + [self.eos_token_id]
            input_ids[idx, : len(token_ids)] = torch.tensor(token_ids, dtype=torch.long)
            input_ids[idx, -1] = self.cls_token_id

        return input_ids


register_tokenizer(
    "openvision_v1", OpenVisionTokenizer, source="bert-base-uncased", context_length=80, vocab_size=32000
)
register_tokenizer(
    "openvision_v2", OpenVisionTokenizer, source="bert-base-uncased", context_length=128, vocab_size=32000
)
