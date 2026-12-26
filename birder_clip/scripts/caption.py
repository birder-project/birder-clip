import argparse
import logging
import time
from pathlib import Path
from typing import Any
from typing import get_args

import polars as pl
import torch
from birder.common import cli
from birder.common import lib as birder_lib
from birder.common import training_utils
from birder.conf import settings as birder_settings
from birder.data.collators.naflex import NaFlexPathCollator
from birder.data.datasets.directory import ImageLoaderName
from birder.data.datasets.directory import get_image_loader
from birder.data.datasets.directory import make_image_dataset
from birder.data.transforms.classification import inference_preset
from birder.data.transforms.naflex import inference_preset as naflex_inference_preset
from birder.scripts.predict import _save_dataframe
from torch.utils.data import DataLoader

from birder_clip.common import fs_ops
from birder_clip.common import lib
from birder_clip.data.datasets.csv import CAPTION_COLUMN
from birder_clip.data.datasets.csv import IMAGE_PATH_COLUMN
from birder_clip.inference.caption import infer_dataloader_iter
from birder_clip.model_registry import Task
from birder_clip.model_registry import registry
from birder_clip.net.base import CaptionGeneratorMixin
from birder_clip.tokenizers import get_tokenizer

logger = logging.getLogger(__name__)


def save_captions(path: Path, sample_paths: list[str], captions: list[str], append: bool) -> None:
    # Use absolute paths because training resolves relative paths against the CSV directory
    captions_df = pl.DataFrame(
        {
            IMAGE_PATH_COLUMN: [str(Path(sample_path).absolute()) for sample_path in sample_paths],
            CAPTION_COLUMN: captions,
        }
    )
    captions_df = captions_df.sort(IMAGE_PATH_COLUMN, descending=False)
    _save_dataframe(path, captions_df, append, data_type="captions")


def caption(args: argparse.Namespace) -> None:
    if args.gpu is True:
        device = torch.device("cuda")
    elif args.mps is True:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if args.gpu_id is not None:
        torch.cuda.set_device(args.gpu_id)

    logger.info(f"Using device {device}")

    if args.seed is not None:
        training_utils.set_random_seeds(args.seed)

    model_dtype: torch.dtype = getattr(torch, args.model_dtype)
    if args.amp_dtype is None:
        amp_dtype = torch.get_autocast_dtype(device.type)
        logger.debug(f"AMP: {args.amp}, AMP dtype: {amp_dtype}")
    else:
        amp_dtype = getattr(torch, args.amp_dtype)

    network_name = lib.get_image_text_network_name(
        args.network,
        tag=args.tag,
        image_encoder=args.image_encoder,
        text_encoder=args.text_encoder,
        text_decoder=args.text_decoder,
        embed_dim=args.embed_dim,
        tokenizer=args.tokenizer,
    )
    net, model_info = fs_ops.load_model(
        device,
        args.network,
        config=args.model_config,
        tag=args.tag,
        image_encoder=args.image_encoder,
        text_encoder=args.text_encoder,
        text_decoder=args.text_decoder,
        embed_dim=args.embed_dim,
        tokenizer=args.tokenizer,
        image_encoder_config=args.image_encoder_config,
        text_encoder_config=args.text_encoder_config,
        text_decoder_config=args.text_decoder_config,
        epoch=args.epoch,
        new_size=None if args.naflex is True else args.size,  # NaFlex uses the inference size as a token budget
        inference=True,
        st=args.st,
        dtype=model_dtype,
    )
    logger.debug(f"Model loaded with signature: {model_info.signature}")
    logger.debug(f"RGB stats: {model_info.rgb_stats}")
    if isinstance(net, CaptionGeneratorMixin) is False:
        raise TypeError(f"{net.__class__.__name__} does not support caption generation")

    if args.size is None:
        args.size = lib.get_size_from_signature(model_info.signature)
        logger.debug(f"Using size={args.size}")

    if args.naflex is True:
        patch_size = net.image_encoder.stem_stride
        max_seq_len = (args.size[0] // patch_size) * (args.size[1] // patch_size)
        inference_transform = naflex_inference_preset(patch_size, max_seq_len, model_info.rgb_stats, args.center_crop)
        inference_collate_fn = NaFlexPathCollator(patch_size)
    else:
        inference_transform = inference_preset(args.size, model_info.rgb_stats, args.center_crop, args.simple_crop)
        inference_collate_fn = None

    context_length = lib.get_context_length_from_signature(model_info.signature)
    tokenizer = get_tokenizer(net.tokenizer_name, context_length=context_length)
    logger.debug(f"Using tokenizer: {net.tokenizer_name}, context length={context_length}")

    if args.fast_matmul is True or args.amp is True:
        torch.set_float32_matmul_precision("high")

    if args.compile is True:
        raise NotImplementedError("Compilation is not supported for caption generation yet")

    input_channels = lib.get_channels_from_signature(model_info.signature)
    loader = get_image_loader(args.img_loader, input_channels)
    dataset = make_image_dataset(
        args.data_path,
        {},
        transforms=inference_transform,
        loader=loader,
    )
    num_samples = len(dataset)
    inference_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=args.shuffle,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        collate_fn=inference_collate_fn,
    )

    # Sort out output file names
    epoch_str = ""
    if args.epoch is not None:
        epoch_str = f"_e{args.epoch}"

    if args.naflex is True:
        size_str = f"na_{args.size[0]}px"
        if args.center_crop != 1.0:
            size_str = f"{size_str}_crop{args.center_crop}"
    else:
        size_str = f"{args.size[0]}px_crop{args.center_crop}"

    base_output_path = f"{network_name}{epoch_str}_{size_str}_{num_samples}"
    if args.simple_crop is True:
        base_output_path = f"{base_output_path}_sc"
    if args.num_beams > 1:
        base_output_path = f"{base_output_path}_beam{args.num_beams}"
    if args.min_new_tokens is not None:
        base_output_path = f"{base_output_path}_min{args.min_new_tokens}"
    if args.max_new_tokens is not None:
        base_output_path = f"{base_output_path}_max{args.max_new_tokens}"
    if args.repetition_penalty is not None:
        base_output_path = f"{base_output_path}_rep{args.repetition_penalty}"
    if args.temperature is not None:
        base_output_path = f"{base_output_path}_temp{args.temperature}"
    if args.top_k is not None:
        base_output_path = f"{base_output_path}_topk{args.top_k}"
    if args.top_p is not None:
        base_output_path = f"{base_output_path}_topp{args.top_p}"
    if args.seed is not None:
        base_output_path = f"{base_output_path}_seed{args.seed}"
    if args.model_dtype != "float32":
        base_output_path = f"{base_output_path}_{args.model_dtype}"
    if args.prefix is not None:
        base_output_path = f"{args.prefix}_{base_output_path}"
    if args.suffix is not None:
        base_output_path = f"{base_output_path}_{args.suffix}"

    captions_path = birder_settings.RESULTS_DIR.joinpath(f"{base_output_path}_captions.csv")

    # Optional generation settings, passed only when set (otherwise the transformers defaults apply)
    generation_kwargs: dict[str, Any] = {}
    if args.repetition_penalty is not None:
        generation_kwargs["repetition_penalty"] = args.repetition_penalty
    if args.temperature is not None or args.top_k is not None or args.top_p is not None:
        generation_kwargs["do_sample"] = True  # Any sampling setting enables sampling
    if args.temperature is not None:
        generation_kwargs["temperature"] = args.temperature
    if args.top_k is not None:
        generation_kwargs["top_k"] = args.top_k
    if args.top_p is not None:
        generation_kwargs["top_p"] = args.top_p

    # Inference
    tic = time.time()
    infer_iter = infer_dataloader_iter(
        device,
        net,
        tokenizer,
        inference_loader,
        min_new_tokens=args.min_new_tokens,
        max_new_tokens=args.max_new_tokens,
        num_beams=args.num_beams,
        model_dtype=model_dtype,
        amp=args.amp,
        amp_dtype=amp_dtype,
        num_samples=num_samples,
        chunk_size=args.chunk_size,
        generation_kwargs=generation_kwargs,
    )
    append = False  # Append mode for captions, only False for the first chunk
    num_empty = 0
    with torch.inference_mode():
        for sample_paths, captions in infer_iter:
            if args.print_captions is True:
                for path, text in zip(sample_paths, captions, strict=True):
                    logger.info(f"{path}: {text}")

            if args.dry_run is False:
                # Empty captions are not valid training samples
                samples = [
                    (path, text) for path, text in zip(sample_paths, captions, strict=True) if len(text.strip()) > 0
                ]
                num_empty += len(captions) - len(samples)
                save_captions(
                    captions_path, [path for path, _ in samples], [text for _, text in samples], append=append
                )
                append = True

    if num_empty > 0:
        logger.warning(f"Skipped {num_empty:,} empty captions")

    toc = time.time()
    rate = num_samples / (toc - tic)
    logger.info(f"{birder_lib.format_duration(toc-tic)} to caption {num_samples:,} samples ({rate:.2f} samples/sec)")


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Generate image captions",
        epilog=(
            "Usage example:\n"
            "python -m birder_clip.scripts.caption --network openvision_v2_vit_l14 --gpu --max-new-tokens 64 "
            "data/validation_eu-common_packed\n"
            "python -m birder_clip.scripts.caption -n laion_mammut_vit_l14_openclip_legacy --gpu --amp "
            "--amp-dtype bfloat16 --num-beams 3 --suffix raw_data data/raw_data\n"
            "python -m birder_clip.scripts.caption -n laion_coca_vit_l14_openclip_legacy --gpu --num-beams 6 "
            "--min-new-tokens 4 --max-new-tokens 29 --repetition-penalty 1.2 data/flickr30k\n"
        ),
        formatter_class=cli.ArgumentHelpFormatter,
    )
    parser.add_argument("-n", "--network", type=str, help="the image-text network to use")
    parser.add_argument("--image-encoder", type=str, help="the image encoder to use")
    parser.add_argument("--text-encoder", type=str, help="the text encoder to use")
    parser.add_argument("--text-decoder", type=str, help="the text decoder to use")
    parser.add_argument("--embed-dim", type=int, metavar="N", help="shared image-text embedding dimension")
    parser.add_argument("--tokenizer", type=str, help="the tokenizer to use")
    parser.add_argument(
        "--model-config",
        action=cli.FlexibleDictAction,
        help="override the model default configuration, accepts key-value pairs or JSON",
    )
    parser.add_argument(
        "--image-encoder-config",
        action=cli.FlexibleDictAction,
        help="override the image encoder configuration, accepts key-value pairs or JSON",
    )
    parser.add_argument(
        "--text-encoder-config",
        action=cli.FlexibleDictAction,
        help="override the text encoder configuration, accepts key-value pairs or JSON",
    )
    parser.add_argument(
        "--text-decoder-config",
        action=cli.FlexibleDictAction,
        help="override the text decoder configuration, accepts key-value pairs or JSON",
    )
    parser.add_argument("-e", "--epoch", type=int, metavar="N", help="model checkpoint to load")
    parser.add_argument("-t", "--tag", type=str, help="model tag")
    parser.add_argument("--st", "--safetensors", default=False, action="store_true", help="load Safetensors weights")
    parser.add_argument("--compile", default=False, action="store_true", help="enable compilation")
    parser.add_argument("--compile-fullgraph", default=False, action="store_true", help="compile using fullgraph=True")
    parser.add_argument(
        "--compile-mode", type=str, choices=list(torch._inductor.list_mode_options().keys()), help="torch.compile mode"
    )
    parser.add_argument(
        "--model-dtype",
        type=str,
        choices=["float32", "float16", "bfloat16"],
        default="float32",
        help="model dtype to use",
    )
    parser.add_argument(
        "--amp", default=False, action="store_true", help="use torch.amp.autocast for mixed precision inference"
    )
    parser.add_argument(
        "--amp-dtype",
        type=str,
        choices=["float16", "bfloat16"],
        help="whether to use float16 or bfloat16 for mixed precision",
    )
    parser.add_argument(
        "--fast-matmul", default=False, action="store_true", help="use fast matrix multiplication (affects precision)"
    )
    parser.add_argument(
        "--size", type=int, nargs="+", metavar=("H", "W"), help="image size for inference (defaults to model signature)"
    )
    parser.add_argument("--naflex", default=False, action="store_true", help="use native aspect-ratio inference")
    parser.add_argument(
        "--min-new-tokens", type=int, metavar="N", help="minimum number of generated tokens per caption"
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        metavar="N",
        help="maximum number of generated tokens per caption (defaults to filling the decoder context)",
    )
    parser.add_argument(
        "--num-beams", type=int, default=1, metavar="N", help="number of beams for beam search, 1 for greedy decoding"
    )
    parser.add_argument("--repetition-penalty", type=float, help="repetition penalty, 1.0 for no penalty")
    parser.add_argument(
        "--temperature",
        type=float,
        help="sample with this temperature instead of greedy decoding (samples within beam search if --num-beams > 1)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        metavar="N",
        help="sample from the N most likely tokens, 0 to disable (defaults to 50 when sampling)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        help="sample from the smallest token set whose cumulative probability reaches this value (nucleus sampling)",
    )
    parser.add_argument("--seed", type=int, help="random seed (affects --shuffle and sampling)")
    parser.add_argument("--batch-size", type=int, default=32, metavar="N", help="the batch size")
    parser.add_argument(
        "--img-loader",
        type=str,
        choices=get_args(ImageLoaderName),
        default="tv",
        help="backend to load and decode images",
    )
    parser.add_argument("-j", "--num-workers", type=int, default=8, metavar="N", help="number of preprocessing workers")
    parser.add_argument(
        "--prefetch-factor", type=int, metavar="N", help="number of batches loaded in advance by each worker"
    )
    parser.add_argument(
        "--chunk-size", type=int, metavar="N", help="process in chunks of N samples to reduce memory usage"
    )
    parser.add_argument("--center-crop", type=float, default=1.0, help="center crop ratio to use during inference")
    parser.add_argument(
        "--simple-crop",
        default=False,
        action="store_true",
        help="use a simple crop that preserves aspect ratio but may trim parts of the image",
    )
    parser.add_argument("--shuffle", default=False, action="store_true", help="caption samples in random order")
    parser.add_argument("--prefix", type=str, help="add prefix to output file")
    parser.add_argument("--suffix", type=str, help="add suffix to output file")
    parser.add_argument("--print-captions", default=False, action="store_true", help="log each generated caption")
    parser.add_argument("--dry-run", default=False, action="store_true", help="skip saving captions to file")
    parser.add_argument("--gpu", default=False, action="store_true", help="use gpu")
    parser.add_argument("--gpu-id", type=int, metavar="ID", help="gpu id to use")
    parser.add_argument("--mps", default=False, action="store_true", help="use mps (Metal Performance Shaders) device")
    parser.add_argument("data_path", nargs="*", help="data files path (directories and files)")

    return parser


def validate_args(args: argparse.Namespace) -> None:
    args.size = cli.parse_size(args.size)

    if args.network is None:
        raise cli.ValidationError("--network is required")
    if registry.exists(args.network, task=Task.IMAGE_TEXT) is False:
        raise cli.ValidationError(f"--network {args.network} not supported, see list-models tool for available options")
    if registry.all_nets[args.network.lower()].has_text_encoder is False:
        if args.text_encoder is not None:
            raise cli.ValidationError("--text-encoder cannot be used with this network, it has no text encoder")
        if args.text_encoder_config is not None:
            raise cli.ValidationError("--text-encoder-config cannot be used with this network, it has no text encoder")
    if args.center_crop > 1 or args.center_crop <= 0.0:
        raise cli.ValidationError(f"--center-crop must be in range of (0, 1.0], got {args.center_crop}")
    if args.min_new_tokens is not None and args.min_new_tokens <= 0:
        raise cli.ValidationError("--min-new-tokens must be positive")
    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        raise cli.ValidationError("--max-new-tokens must be positive")
    if args.num_beams <= 0:
        raise cli.ValidationError("--num-beams must be positive")
    if args.repetition_penalty is not None and args.repetition_penalty <= 0.0:
        raise cli.ValidationError("--repetition-penalty must be positive")
    if args.temperature is not None and args.temperature <= 0.0:
        raise cli.ValidationError("--temperature must be positive")
    if args.top_k is not None and args.top_k < 0:
        raise cli.ValidationError("--top-k cannot be negative")
    if args.top_p is not None and (args.top_p > 1 or args.top_p <= 0.0):
        raise cli.ValidationError(f"--top-p must be in range of (0, 1.0], got {args.top_p}")

    reserved_model_config_keys = lib.get_reserved_model_config_keys(args.model_config)
    if len(reserved_model_config_keys) > 0:
        raise cli.ValidationError(
            "--model-config cannot contain keys with dedicated CLI flags: " f"{', '.join(reserved_model_config_keys)}"
        )
    if args.image_encoder_config is not None and "size" in args.image_encoder_config:
        raise cli.ValidationError("--image-encoder-config cannot contain size, use --size")
    if args.text_encoder_config is not None and "context_length" in args.text_encoder_config:
        raise cli.ValidationError("--text-encoder-config cannot contain context_length")
    if args.text_decoder_config is not None and "context_length" in args.text_decoder_config:
        raise cli.ValidationError("--text-decoder-config cannot contain context_length")

    if args.compile_fullgraph is True and args.compile is False:
        raise cli.ValidationError("--compile-fullgraph requires --compile")
    if args.compile_mode is not None and args.compile is False:
        raise cli.ValidationError("--compile-mode requires --compile")
    if args.naflex is True and args.simple_crop is True:
        raise cli.ValidationError("--naflex cannot be used with --simple-crop")
    if args.amp is True and args.model_dtype != "float32":
        raise cli.ValidationError("--amp can only be used with --model-dtype float32")
    if len(args.data_path) == 0:
        raise cli.ValidationError("Must provide at least one data source")


def args_from_dict(**kwargs: Any) -> argparse.Namespace:
    parser = get_args_parser()
    parser.set_defaults(**kwargs)
    args = parser.parse_args([])
    validate_args(args)

    return args


def main() -> None:
    parser = get_args_parser()
    args = parser.parse_args()
    validate_args(args)

    if args.dry_run is False and birder_settings.RESULTS_DIR.exists() is False:
        logger.info(f"Creating {birder_settings.RESULTS_DIR} directory...")
        birder_settings.RESULTS_DIR.mkdir(parents=True)

    caption(args)


if __name__ == "__main__":
    logger = logging.getLogger(getattr(__spec__, "name", __name__))
    main()
