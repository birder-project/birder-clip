import logging
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from functools import partial
from typing import Any
from typing import Optional

import torch
import webdataset as wds
from birder.conf import settings
from birder.data.datasets import webdataset as birder_wds

from birder_clip.common.lib import select_caption
from birder_clip.tokenizers import Tokenizer

logger = logging.getLogger(__name__)


def decode_caption(caption: Any, caption_fields: Sequence[str] = ("caption",), random_caption: bool = False) -> str:
    if isinstance(caption, dict):
        return select_caption([caption.get(field) for field in caption_fields], random_caption=random_caption)

    return select_caption([caption], random_caption=random_caption)


def tokenize_caption(caption: str, tokenizer: Tokenizer) -> torch.Tensor:
    return tokenizer([caption])[0]


def _wds_workersplitter(shuffle: bool) -> Callable[[Iterable[dict[str, Any]]], Iterator[dict[str, Any]]]:
    if shuffle is True:
        return birder_wds.ShuffledWorkerSplitter()

    return wds.split_by_worker  # type: ignore[no-any-return]


def make_wds_dataset(
    wds_path: str | list[str],
    dataset_size: int,
    shuffle: bool,
    samples_names: bool,
    transform: Optional[Callable[..., torch.Tensor]],
    image_decoder: birder_wds.WDSImageDecoderSpec = "tv",
    channels: int = settings.DEFAULT_NUM_CHANNELS,
    tokenizer: Optional[Tokenizer] = None,
    *,
    caption_key: str = "json;txt",  # WebDataset picks the first present key, so json takes precedence over txt
    caption_fields: Sequence[str] = ("caption",),
    random_caption: bool = False,
    cache_dir: Optional[str] = None,
    shuffle_buffer_size: Optional[int] = None,
    shuffle_initial_size: Optional[int] = None,
) -> torch.utils.data.IterableDataset:
    dataset = birder_wds.SizedWebDataset(
        wds_path,
        shardshuffle=False,
        nodesplitter=birder_wds.NodeSplitter(),
        workersplitter=_wds_workersplitter(shuffle),
        cache_dir=cache_dir,
        empty_check=False,
    )
    if shuffle is True:
        if shuffle_buffer_size is None:
            shuffle_buffer_size = birder_wds.WDS_SHUFFLE_SIZE
        if shuffle_initial_size is None:
            shuffle_initial_size = birder_wds.WDS_INITIAL_SIZE

        logger.debug(f"Using buffer size of {shuffle_buffer_size} for shuffle with {shuffle_initial_size} initial size")
        dataset = dataset.compose(birder_wds.SeededShuffle(shuffle_buffer_size, initial=shuffle_initial_size))

    return_keys = ["jpeg;jpg;png;webp"]
    return_keys = return_keys + [caption_key]
    if samples_names is True:
        return_keys = ["__url__", "__key__"] + return_keys

    if isinstance(image_decoder, str):
        decoder = birder_wds.get_wds_image_decoder(image_decoder, channels)
    else:
        decoder = image_decoder

    dataset = dataset.with_length(dataset_size, silent=True).decode(decoder).to_tuple(*return_keys)

    caption_decoder = partial(decode_caption, caption_fields=caption_fields, random_caption=random_caption)
    if samples_names is True:
        dataset = dataset.map(birder_wds.decode_sample_name)
        dataset = dataset.map_tuple(birder_wds.identity, transform, caption_decoder)
    else:
        dataset = dataset.map_tuple(transform, caption_decoder)

    if tokenizer is not None:
        text_transform = partial(tokenize_caption, tokenizer=tokenizer)
        if samples_names is True:
            dataset = dataset.map_tuple(birder_wds.identity, birder_wds.identity, text_transform)
        else:
            dataset = dataset.map_tuple(birder_wds.identity, text_transform)

    return dataset


def wds_size(wds_path: str, device: torch.device, select_suffix: str | tuple[str, ...] = ("txt", "json")) -> int:
    return birder_wds.wds_size(wds_path, device, select_suffix=select_suffix)


def prepare_wds_args(
    data_path: str, size: Optional[int], device: torch.device, select_suffix: str | tuple[str, ...] = ("txt", "json")
) -> tuple[str, int]:
    return birder_wds.prepare_wds_args(data_path, size, device, select_suffix=select_suffix)
