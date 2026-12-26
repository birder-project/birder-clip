import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from typing import Optional

import torch
from transformers import AutoTokenizer
from transformers import SentencePieceBackend
from transformers import TokenizersBackend

from birder_clip.conf import settings
from birder_clip.tokenizers.base import TextMaskModeType
from birder_clip.tokenizers.base import caption_token_ids
from birder_clip.tokenizers.base import get_clean_fn
from birder_clip.tokenizers.registry import exists as tokenizer_exists
from birder_clip.tokenizers.registry import get_tokenizer_info
from birder_clip.tokenizers.registry import register_tokenizer
from birder_clip.tokenizers.registry import register_tokenizer_prefix

logger = logging.getLogger(__name__)


def hf_tokenizer_path(source: str) -> Path:
    return settings.TOKENIZERS_DIR.joinpath(source)


def download_hf_tokenizer(source: str) -> None:
    path = hf_tokenizer_path(source)
    if path.exists() is True:
        logger.debug(f"Tokenizer already exists at {path}, skipping download...")
        return

    tokenizer = AutoTokenizer.from_pretrained(source)  # nosec B615
    if settings.TOKENIZERS_DIR.exists() is False:
        logger.info(f"Creating {settings.TOKENIZERS_DIR} directory...")
        settings.TOKENIZERS_DIR.mkdir(parents=True)

    path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving tokenizer at {path}...")
    tokenizer.save_pretrained(path)


def load_hf_tokenizer(source: str, **kwargs: Any) -> TokenizersBackend | SentencePieceBackend:
    path = hf_tokenizer_path(source)
    if path.exists() is False:
        raise RuntimeError(
            f"Tokenizer not found at {path}, download it using "
            f"'python -m birder_clip.tools download-tokenizer --tokenizer hf:{source}'"
        )

    return AutoTokenizer.from_pretrained(str(path), local_files_only=True, **kwargs)  # nosec B615


def get_hf_tokenizer_source(name: str) -> Optional[str]:
    if tokenizer_exists(name) is False:
        return None

    factory, factory_kwargs = get_tokenizer_info(name)
    if factory is not HFTokenizer:
        return None
    if "source" not in factory_kwargs:
        return None

    return factory_kwargs["source"]  # type: ignore[no-any-return]


class HFTokenizer:
    def __init__(
        self,
        source: str,
        *,
        context_length: int = 77,
        clean: str = "whitespace",
        text_mask_mode: TextMaskModeType = "pad",
        **kwargs: Any,
    ) -> None:
        self.context_length = context_length
        self.clean_fn = get_clean_fn(clean)
        self.tokenizer = load_hf_tokenizer(source, **kwargs)
        if text_mask_mode == "eos":
            if self.tokenizer.padding_side != "right":
                raise ValueError("Text mask mode 'eos' requires right padding")
            if self.eos_token_id is None:
                raise ValueError("Text mask mode 'eos' requires eos_token_id")
            if self.bos_token_id == self.eos_token_id:
                raise ValueError("Text mask mode 'eos' requires distinct BOS and EOS token ids")

        self.num_special_tokens = self.tokenizer.num_special_tokens_to_add(pair=False)
        self.pad_token_id = self.tokenizer.pad_token_id
        self.text_mask_mode = text_mask_mode

    @property
    def bos_token_id(self) -> Optional[int]:
        return self.tokenizer.bos_token_id  # type: ignore[no-any-return]

    @property
    def eos_token_id(self) -> Optional[int]:
        return self.tokenizer.eos_token_id  # type: ignore[no-any-return]

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(  # type: ignore[no-any-return]
            self.clean_fn(text),
            add_special_tokens=False,
            truncation=False,
            padding=False,
        ).input_ids

    def decode(self, token_ids: Iterable[int] | torch.Tensor) -> str:
        token_ids = caption_token_ids(token_ids, bos_token_id=self.bos_token_id, eos_token_id=self.eos_token_id)
        return self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()  # type: ignore[union-attr]

    def __call__(self, texts: str | list[str], context_length: Optional[int] = None) -> torch.LongTensor:
        if isinstance(texts, str):
            texts = [texts]

        return self.tokenizer(
            [self.clean_fn(text) for text in texts],
            return_tensors="pt",
            max_length=context_length or self.context_length,
            padding="max_length",
            truncation=True,
        ).input_ids


register_tokenizer_prefix("hf:", HFTokenizer)

register_tokenizer(
    "siglip_t5",
    HFTokenizer,
    source="timm/ViT-B-16-SigLIP",
    context_length=64,
    clean="canonicalize",
    text_mask_mode="eos",
)
register_tokenizer(
    "siglip2_gemma",
    HFTokenizer,
    source="timm/ViT-SO400M-14-SigLIP2",
    context_length=64,
    clean="canonicalize",
    text_mask_mode="eos",
)
register_tokenizer(
    "metaclip_v1_bpe", HFTokenizer, source="facebook/metaclip-b16-fullcc2.5b", context_length=77, text_mask_mode="eos"
)
register_tokenizer(
    "metaclip2_worldwide_bpe",
    HFTokenizer,
    source="facebook/metaclip-2-worldwide-b16-384",
    context_length=77,
    text_mask_mode="eos",
)
register_tokenizer(
    "gpt2_bpe",
    HFTokenizer,
    source="openai-community/gpt2",
    context_length=80,
    clean="none",
    bos_token="<|bos|>",  # nosec B106
    eos_token="<|eos|>",
    pad_token="<|pad|>",
    add_bos_token=True,
    add_eos_token=True,
    split_special_tokens=True,
)
