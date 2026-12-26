"""
Image-text training, adapted from
https://github.com/mlfoundations/open_clip/blob/main/src/open_clip_train/main.py
and
https://github.com/google-research/big_vision/blob/main/big_vision/trainers/proj/image_text/_deprecated_contrastive.py

Paper "Learning Transferable Visual Models From Natural Language Supervision",
https://arxiv.org/abs/2103.00020
and
Paper "LiT: Zero-Shot Transfer with Locked-image text Tuning",
https://arxiv.org/abs/2111.07991

When --grad-accum-cache-negatives is used with --grad-accum-steps > 1,
microbatch features are first cached without gradients.
At each accumulation boundary the microbatches are replayed with gradients one at a time,
replacing the current microbatch's cached features with fresh features and using the
remaining cached features as additional contrastive negatives.
"""

# Reference license: MIT and Apache-2.0

import argparse
import logging
import math
import sys
import time
from collections.abc import Callable
from collections.abc import Iterator
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.amp
import torchinfo
from birder.common import cli
from birder.common import fs_ops as birder_fs_ops
from birder.common import fsdp_utils
from birder.common import training_utils
from birder.common.lib import format_duration
from birder.conf import settings
from birder.data.collators.naflex import NaFlexBatchProcessor
from birder.data.collators.naflex import NaFlexPathCollator
from birder.data.collators.naflex import resolve_naflex_batch_specs
from birder.data.dataloader.webdataset import make_wds_loader
from birder.data.datasets.directory import get_image_loader
from birder.data.datasets.naflex import NaFlexMultiScaleDataset
from birder.data.datasets.webdataset import get_wds_num_shards
from birder.data.datasets.webdataset import wds_args_from_info
from birder.data.transforms.classification import get_rgb_stats
from birder.data.transforms.classification import inference_preset
from birder.data.transforms.naflex import inference_preset as naflex_inference_preset
from birder.net.base import get_moe_spec
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from birder_clip.common import fs_ops
from birder_clip.common import lib
from birder_clip.common import training_cli
from birder_clip.common import training_utils as clip_training_utils
from birder_clip.data.datasets.csv import ImageTextCsvDataset
from birder_clip.data.datasets.fake import FakeImageTextData
from birder_clip.data.datasets.webdataset import make_wds_dataset
from birder_clip.data.datasets.webdataset import prepare_wds_args
from birder_clip.loss import CaptionLoss
from birder_clip.loss import CLIPLoss
from birder_clip.loss import CoCaLoss
from birder_clip.loss import SigLIPLoss
from birder_clip.model_registry import Task
from birder_clip.model_registry import registry
from birder_clip.net import CLIP
from birder_clip.net import CoCa
from birder_clip.net import MaMMUT
from birder_clip.net.base import CaptionGeneratorMixin
from birder_clip.net.base import get_image_text_signature
from birder_clip.net.text import HFTextEncoder
from birder_clip.net.text import TransformerEncoder
from birder_clip.tokenizers import Tokenizer
from birder_clip.tokenizers import get_tokenizer

logger = logging.getLogger(__name__)


def _encoder_fsdp_wrap_modules(
    encoder: torch.nn.Module, args: argparse.Namespace, *, encoder_name: str
) -> list[torch.nn.Module]:
    if args.fsdp_wrap_policy == "min-num-params":
        min_num_params = int(args.fsdp_wrap_min_num_params * 1_000_000)
        matched_modules = fsdp_utils.modules_from_min_num_params(encoder, min_num_params=min_num_params)
        if len(matched_modules) == 0:
            logger.warning(
                f"FSDP min-num-params policy with threshold {args.fsdp_wrap_min_num_params:g}M "
                f"did not match any module on {encoder_name}"
            )

        return matched_modules

    block_group_regex = getattr(encoder, "block_group_regex", None)
    if block_group_regex is None:
        logger.warning(f"No block_group_regex on {encoder_name}, using root-only FSDP for this encoder")
        return []

    matched_modules = fsdp_utils.modules_from_block_group_regex(encoder, block_group_regex)
    if len(matched_modules) == 0:
        logger.warning(f"FSDP wrap regex '{block_group_regex}' did not match any module on {encoder_name}")

    return matched_modules


def _image_text_fsdp_wrap_modules(net: torch.nn.Module, args: argparse.Namespace) -> list[torch.nn.Module]:
    image_wrap_modules = _encoder_fsdp_wrap_modules(net.image_encoder, args, encoder_name="image_encoder")
    text_wrap_modules = []
    if net.text_encoder is not None:
        text_wrap_modules = _encoder_fsdp_wrap_modules(net.text_encoder, args, encoder_name="text_encoder")
    decoder_wrap_modules = []
    if net.text_decoder is not None:
        decoder_wrap_modules = _encoder_fsdp_wrap_modules(net.text_decoder, args, encoder_name="text_decoder")

    wrap_modules = [*image_wrap_modules, *text_wrap_modules, *decoder_wrap_modules]
    logger.info(
        f"FSDP wrap modules resolved: {len(wrap_modules)} "
        f"(image_encoder={len(image_wrap_modules)}, text_encoder={len(text_wrap_modules)}, "
        f"text_decoder={len(decoder_wrap_modules)})"
    )

    return wrap_modules


def _check_text_mask(name: str, module: torch.nn.Module, tokenizer: Tokenizer) -> None:
    if module.pad_token_id is not None and module.text_mask_mode == "eos":
        if tokenizer.text_mask_mode != "eos":
            raise ValueError(f"The {name} uses text_mask_mode='eos', but the tokenizer is not EOS terminated")
        if module.eos_token_id != tokenizer.eos_token_id:
            raise ValueError(
                f"Tokenizer eos token id ({tokenizer.eos_token_id}) does not match {name} "
                f"eos_token_id ({module.eos_token_id})"
            )

    elif tokenizer.pad_token_id != module.pad_token_id:
        logger.warning(
            f"Tokenizer pad token id ({tokenizer.pad_token_id}) does not match {name} "
            f"pad_token_id ({module.pad_token_id})"
        )


def train(args: argparse.Namespace) -> None:
    #
    # Initialize
    #
    device, device_id, disable_tqdm = training_utils.init_training(args, logger)
    fsdp_mode = fsdp_utils.is_fsdp_mode(args)

    if args.size is None:
        args.size = registry.get_default_size(args.network, image_encoder=args.image_encoder)

    logger.info(f"Using size={args.size}")

    #
    # Tokenizer
    #
    rgb_stats = get_rgb_stats(args.rgb_mode, args.rgb_mean, args.rgb_std)
    logger.debug(f"Using RGB stats: {rgb_stats}")

    if args.tokenizer is None:
        args.tokenizer = lib.get_default_tokenizer(args.network)

    if args.context_length is None:
        args.context_length = registry.get_default_context_length(args.network, tokenizer=args.tokenizer)

    logger.info(f"Using context length={args.context_length}")
    tokenizer = get_tokenizer(args.tokenizer, context_length=args.context_length)

    batch_size: int = args.batch_size
    grad_accum_steps: int = args.grad_accum_steps
    grad_accum_cache_negatives: bool = args.grad_accum_cache_negatives
    model_ema_steps: int = args.model_ema_steps
    logger.debug(f"Effective batch size = {batch_size * grad_accum_steps * args.world_size}")

    #
    # Initialize network
    #
    model_dtype: torch.dtype = getattr(torch, args.model_dtype)
    sample_shape = (batch_size, args.channels, *args.size)  # B, C, H, W
    text_shape = (batch_size, tokenizer.context_length)
    if args.openvision_v2_keep_ratio is not None:
        if args.model_config is None:
            args.model_config = {}

        args.model_config["keep_ratio"] = args.openvision_v2_keep_ratio

    network_name = lib.get_image_text_network_name(
        args.network,
        tag=args.tag,
        image_encoder=args.image_encoder,
        text_encoder=args.text_encoder,
        text_decoder=args.text_decoder,
        embed_dim=args.embed_dim,
        tokenizer=args.tokenizer,
    )

    begin_epoch = 1

    registered_config = registry.all_nets[args.network.lower()].config  # type: ignore[misc]
    model_config = lib.get_image_text_model_config(
        registered_config,
        args.model_config,
        image_encoder=args.image_encoder,
        text_encoder=args.text_encoder,
        text_decoder=args.text_decoder,
        embed_dim=args.embed_dim,
        tokenizer=args.tokenizer,
        image_encoder_config=args.image_encoder_config,
        text_encoder_config=args.text_encoder_config,
        text_decoder_config=args.text_decoder_config,
        input_channels=args.channels,
        image_size=args.size,
        context_length=tokenizer.context_length,
    )

    if args.resume_epoch is not None:
        begin_epoch = args.resume_epoch + 1
        net, checkpoint_rgb_stats, training_states = fs_ops.load_checkpoint(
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
            epoch=args.resume_epoch,
            new_size=args.size,
            new_context_length=args.context_length,
            strict=not args.non_strict_weights,
        )
        if checkpoint_rgb_stats != rgb_stats:
            logger.warning(
                f"Resuming training with RGB stats {rgb_stats}, "
                f"but checkpoint was saved with {checkpoint_rgb_stats}"
            )

    elif args.pretrained is True:
        fs_ops.download_model_by_weights(network_name, progress_bar=training_utils.is_local_primary(args))
        net, checkpoint_rgb_stats, training_states = fs_ops.load_checkpoint(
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
            epoch=None,
            new_size=args.size,
            new_context_length=args.context_length,
            strict=not args.non_strict_weights,
            load_states=False,
        )
        if checkpoint_rgb_stats != rgb_stats:
            logger.warning(
                f"Training with RGB stats {rgb_stats}, "
                f"but pretrained checkpoint was saved with {checkpoint_rgb_stats}"
            )

    else:
        net = registry.net_factory(args.network, config=model_config)
        training_states = fs_ops.TrainingStates.empty()
        if args.image_encoder_pretrained is not None:
            pretrained_image_encoder, pretrained_image_info = birder_fs_ops.load_model(
                device,
                args.image_encoder,
                path=args.image_encoder_pretrained,
                config=args.image_encoder_config,
                new_size=args.size,
                inference=False,
            )

            if pretrained_image_info.rgb_stats != rgb_stats:
                logger.warning(
                    f"Training with RGB stats {rgb_stats}, "
                    f"but pretrained image encoder checkpoint was saved with {pretrained_image_info.rgb_stats}"
                )

            if isinstance(net, CaptionGeneratorMixin):
                pretrained_image_encoder.strip_for_forward_features()
            else:
                pretrained_image_encoder.reset_classifier(net.embedding_size)

            net.image_encoder = pretrained_image_encoder

        if args.text_encoder_pretrained is True:
            if not isinstance(net.text_encoder, HFTextEncoder):
                raise cli.ValidationError("--text-encoder-pretrained requires a Hugging Face text encoder")

            logger.info(f"Loading pretrained text encoder from {net.text_encoder.source}")
            net.text_encoder.load_pretrained()

    if args.loss in ("clip", "siglip"):
        assert isinstance(net, CLIP)
    elif args.loss == "coca":
        assert isinstance(net, (CoCa, MaMMUT))
    elif args.loss == "caption":
        assert isinstance(net, CaptionGeneratorMixin)

    if args.loss == "siglip" and net.logit_bias is None:
        raise ValueError(
            "--loss siglip requires a network with a logit bias, use --network siglip or set init_logit_bias "
            "in --model-config"
        )

    # Check the text masking against the tokenizer layout where padding can affect text features
    if isinstance(net.text_encoder, TransformerEncoder):
        if (
            net.text_encoder.causal_mask is False
            or net.text_encoder.class_token is not None
            or net.text_encoder.pool_type in ("avg", "ap")
        ):
            _check_text_mask("text encoder", net.text_encoder, tokenizer)

    # A pad_token_id of None disables contrastive text masking (OpenCLIP legacy semantics)
    if isinstance(net, MaMMUT) and getattr(net.text_decoder, "pad_token_id", None) is not None:
        _check_text_mask("text decoder", net.text_decoder, tokenizer)

    if args.naflex is True:
        patch_size = net.image_encoder.stem_stride
        if args.naflex_patch_sizes is not None:
            net.image_encoder.set_naflex_patch_resampling()

        validation_max_seq_len = resolve_naflex_batch_specs(args.size, patch_size)[0].max_seq_len

    net.to(device, dtype=model_dtype)
    if args.freeze_image_encoder is True:
        net.image_encoder.freeze(freeze_classifier=False)
        net.image_encoder.eval()

    # Contrastive-only parameters receive no gradients when the contrastive loss is disabled
    if args.loss == "coca" and args.coca_contrastive_loss_weight == 0.0:
        assert isinstance(net, (CoCa, MaMMUT))
        net.freeze_contrastive()

    # A logit bias cancels out of the softmax contrastive loss, only rounding noise would reach the optimizer
    if args.loss in ("clip", "coca") and net.logit_bias is not None:
        logger.warning("Freezing the logit bias, it cancels out of the softmax contrastive loss")
        net.logit_bias.requires_grad_(False)

    if args.freeze_bn is True:
        net = training_utils.freeze_batchnorm2d(net)
    elif args.sync_bn is True and args.distributed is True:
        net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(net)

    if args.fast_matmul is True or args.amp is True:
        torch.set_float32_matmul_precision("high")

    if args.grad_checkpointing is True:
        net.set_grad_checkpointing(
            segments=args.grad_checkpointing_segments,
            preserve_rng_state=args.grad_checkpointing_preserve_rng_state,
        )

    if fsdp_mode is True:
        fsdp_wrap_modules = _image_text_fsdp_wrap_modules(net, args)
        net = fsdp_utils.setup_fsdp(net, args, device, wrap_modules=fsdp_wrap_modules)

    # Compile network
    if args.compile is True:
        if grad_accum_cache_negatives is True:
            # The cached-negative replay restores the RNG state of the caching pass, compiled random ops must
            # draw like eager mode to reproduce the cached features (set globally, options conflict with mode)
            torch._inductor.config.fallback_random = True
            logger.info("Using eager random number generation in compiled graphs for cached-negative replay")

        net = torch.compile(net, fullgraph=args.compile_fullgraph, mode=args.compile_mode)

    #
    # Data
    #
    logger.info(f"Using caption fields={args.caption_fields}")
    collate_fn: Optional[Callable[[Any], Any]] = None
    validation_collate_fn: Optional[Callable[[Any], Any]] = None
    naflex_batch_processor: Optional[NaFlexBatchProcessor] = None
    wds_num_shards: Optional[int] = None
    if args.naflex is True:
        naflex_specs = resolve_naflex_batch_specs(args.size, patch_size, args.naflex_sizes, args.naflex_patch_sizes)
    else:
        naflex_specs = ()

    if len(set(naflex_specs)) > 1:
        naflex_transforms = {spec: training_utils.get_naflex_training_transform(args, spec) for spec in naflex_specs}
        logger.debug(f"Using NaFlex batch specifications: {list(naflex_specs)}")

        training_transform = None
        naflex_batch_processor = NaFlexBatchProcessor(
            NaFlexPathCollator(), naflex_specs, naflex_transforms, seed=args.seed or 0
        )

    elif args.naflex is True:
        spec = naflex_specs[0]
        training_transform = training_utils.get_naflex_training_transform(args, spec)
    else:
        training_transform = training_utils.get_training_transform(args)

    if args.naflex is True:
        val_transform = naflex_inference_preset(patch_size, validation_max_seq_len, rgb_stats, args.center_crop)
    else:
        val_transform = inference_preset(args.size, rgb_stats, args.center_crop, args.simple_crop)

    if args.naflex is True:
        validation_collate_fn = NaFlexPathCollator(patch_size)
        if naflex_batch_processor is None:
            spec = naflex_specs[0]
            collate_fn = NaFlexPathCollator(spec.patch_size)

    else:
        collate_fn = None
        validation_collate_fn = None

    if args.use_fake_data is True:
        logger.warning("Using fake data")
        training_dataset = FakeImageTextData(
            10000, (args.channels, *args.size), num_classes=10, transform=training_transform, tokenizer=tokenizer
        )
        validation_dataset = FakeImageTextData(
            1000,
            (args.channels, *args.size),
            num_classes=10,
            transform=val_transform,
            random_offset=10000,
            tokenizer=tokenizer,
        )

    elif args.wds is True:
        training_wds_path: str | list[str]
        val_wds_path: str | list[str]
        if args.wds_info is not None:
            training_wds_path, training_size = wds_args_from_info(args.wds_info, args.wds_training_split)
            val_wds_path, val_size = wds_args_from_info(args.wds_info, args.wds_val_split)
            if args.wds_train_size is not None:
                training_size = args.wds_train_size
            if args.wds_val_size is not None:
                val_size = args.wds_val_size
        else:
            training_wds_path, training_size = prepare_wds_args(args.data_path[0], args.wds_train_size, device)
            if args.val_path is not None:
                val_wds_path, val_size = prepare_wds_args(args.val_path[0], args.wds_val_size, device)

        training_dataset = make_wds_dataset(
            training_wds_path,
            dataset_size=training_size,
            shuffle=True,
            samples_names=True,
            transform=training_transform,
            image_decoder=args.img_loader,
            channels=args.channels,
            tokenizer=tokenizer,
            caption_fields=args.caption_fields,
            random_caption=True,
            cache_dir=args.wds_cache_dir,
        )
        if args.wds_info is not None or args.val_path is not None:
            validation_dataset = make_wds_dataset(
                val_wds_path,
                dataset_size=val_size,  # pylint: disable=possibly-used-before-assignment
                shuffle=False,
                samples_names=True,
                transform=val_transform,
                image_decoder=args.img_loader,
                channels=args.channels,
                tokenizer=tokenizer,
                caption_fields=args.caption_fields,
                cache_dir=args.wds_cache_dir,
            )
        else:
            validation_dataset = None

        if naflex_batch_processor is not None:
            wds_num_shards = get_wds_num_shards(training_dataset)

    else:
        image_loader = get_image_loader(args.img_loader, args.channels)
        training_dataset = ImageTextCsvDataset(
            args.data_path,
            transforms=training_transform,
            tokenizer=tokenizer,
            loader=image_loader,
            caption_fields=args.caption_fields,
            random_caption=True,
        )
        if args.val_path is not None:
            validation_dataset = ImageTextCsvDataset(
                args.val_path,
                transforms=val_transform,
                tokenizer=tokenizer,
                loader=image_loader,
                caption_fields=args.caption_fields,
            )
        else:
            validation_dataset = None

    if args.wds is False and naflex_batch_processor is not None:
        training_dataset = NaFlexMultiScaleDataset(training_dataset, naflex_batch_processor)
        collate_fn = naflex_batch_processor.base_collator

    logger.info(f"Using device {device}:{device_id}")
    logger.info(f"Training dataset has {len(training_dataset):,} samples")
    if validation_dataset is not None:
        logger.info(f"Validation dataset has {len(validation_dataset):,} samples")

    # Data loaders and samplers
    virtual_epoch_mode = args.steps_per_epoch is not None
    train_sampler, validation_sampler = training_utils.get_samplers(
        args, training_dataset, validation_dataset, device=device, infinite=virtual_epoch_mode
    )

    if args.wds is True:
        wds_batcher: Optional[Callable[..., Iterator[tuple[Any, ...]]]] = None
        if naflex_batch_processor is not None:
            wds_batcher = partial(
                naflex_batch_processor.iter_batches,
                batch_size=batch_size,
                drop_last=args.drop_last,
            )

        training_loader = make_wds_loader(
            training_dataset,
            batch_size,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            collate_fn=None if naflex_batch_processor is not None else collate_fn,
            world_size=args.world_size,
            pin_memory=args.pin_memory,
            drop_last=args.drop_last,
            persistent_workers=args.persistent_workers,
            shuffle=args.wds_extra_shuffle,
            infinite=virtual_epoch_mode,
            batcher=wds_batcher,
            num_shards=wds_num_shards,
        )
        if validation_dataset is not None:
            validation_loader = make_wds_loader(
                validation_dataset,
                batch_size,
                num_workers=args.num_workers,
                prefetch_factor=args.prefetch_factor,
                collate_fn=validation_collate_fn,
                world_size=args.world_size,
                pin_memory=args.pin_memory,
                persistent_workers=args.persistent_workers,
            )
        else:
            validation_loader = None

    else:
        training_loader = DataLoader(
            training_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            collate_fn=collate_fn,
            pin_memory=args.pin_memory,
            drop_last=args.drop_last,
            persistent_workers=args.persistent_workers,
        )
        if validation_dataset is not None:
            validation_loader = DataLoader(
                validation_dataset,
                batch_size=batch_size,
                sampler=validation_sampler,
                num_workers=args.num_workers,
                prefetch_factor=args.prefetch_factor,
                collate_fn=validation_collate_fn,
                pin_memory=args.pin_memory,
                persistent_workers=args.persistent_workers,
            )
        else:
            validation_loader = None

    if virtual_epoch_mode is True:
        optimizer_steps_per_epoch = args.steps_per_epoch
        epoch_num_batches = args.steps_per_epoch * grad_accum_steps
        epoch_samples = epoch_num_batches * batch_size * args.world_size
        logger.debug(f"Virtual epoch has {epoch_samples:,} samples")
    else:
        optimizer_steps_per_epoch = math.ceil(len(training_loader) / grad_accum_steps)
        epoch_num_batches = len(training_loader)
        epoch_samples = len(training_dataset)

    assert args.model_ema is False or model_ema_steps <= optimizer_steps_per_epoch

    last_batch_idx = epoch_num_batches - 1
    last_accum_steps = epoch_num_batches % grad_accum_steps
    if last_accum_steps == 0:
        last_accum_steps = grad_accum_steps

    last_accum_start_idx = epoch_num_batches - last_accum_steps
    epochs = args.epochs + 1
    args.stop_epoch = training_utils.normalize_stop_epoch(epochs, args.stop_epoch)

    logger.debug(
        f"Epoch has {epoch_num_batches} iterations ({optimizer_steps_per_epoch} steps), "
        f"virtual mode={virtual_epoch_mode}"
    )
    training_epochs = max(0, args.stop_epoch - begin_epoch)

    # Approximate total: does not account for --drop-last or sampler padding
    logger.info(f"Training will process {epoch_samples * training_epochs:,} samples over {training_epochs} epochs")

    #
    # Loss criteria, optimizer, learning rate scheduler and training parameter groups
    #

    # Learning rate scaling
    lr = training_utils.scale_lr(args)

    # Training parameter groups
    custom_keys_weight_decay = training_utils.get_wd_custom_keys(args)

    # Exclude the contrastive logit scale and bias from weight decay
    custom_keys_weight_decay.extend([("logit_scale", 0.0), ("logit_bias", 0.0)])

    custom_layer_weight_decay = args.custom_layer_wd
    if args.transformer_embedding_decay is not None:
        custom_layer_weight_decay = {"token_embedding": args.transformer_embedding_decay}
        if args.custom_layer_wd is not None:
            custom_layer_weight_decay.update(args.custom_layer_wd)

    parameters = training_utils.optimizer_parameter_groups(
        net,
        args.wd,
        base_lr=lr,
        norm_weight_decay=args.norm_wd,
        custom_keys_weight_decay=custom_keys_weight_decay,
        custom_layer_weight_decay=custom_layer_weight_decay,
        bias_lr=training_utils.scale_optional_lr(args, args.bias_lr),
    )

    # Loss criteria
    if args.loss == "clip":
        criterion = CLIPLoss()
    elif args.loss == "siglip":
        criterion = SigLIPLoss()
    elif args.loss == "coca":
        criterion = CoCaLoss(
            caption_loss_weight=args.coca_caption_loss_weight,
            clip_loss_weight=args.coca_contrastive_loss_weight,
            text_mask_mode=tokenizer.text_mask_mode,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            label_smoothing=args.caption_smoothing_alpha,
            z_loss_weight=args.caption_z_loss_weight,
        )
        caption_target_mask = criterion.caption_target_mask
    elif args.loss == "caption":
        criterion = CaptionLoss(
            text_mask_mode=tokenizer.text_mask_mode,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            label_smoothing=args.caption_smoothing_alpha,
            z_loss_weight=args.caption_z_loss_weight,
        )
        caption_target_mask = criterion.caption_target_mask
    else:
        raise ValueError("Unsupported loss")

    if args.lr_scheduler_update == "epoch":
        step_update = False
        scheduler_steps_per_epoch = 1
    elif args.lr_scheduler_update == "step":
        step_update = True
        scheduler_steps_per_epoch = optimizer_steps_per_epoch
    else:
        raise ValueError("Unsupported lr_scheduler_update")

    # Optimizer and learning rate scheduler
    optimizer = training_utils.get_optimizer(parameters, lr, args)
    scheduler = training_utils.get_scheduler(optimizer, scheduler_steps_per_epoch, args)
    if args.compile_opt is True:
        optimizer.step = torch.compile(optimizer.step, fullgraph=False)

    # Gradient scaler and AMP related tasks
    scaler, amp_dtype = training_utils.get_amp_scaler(device, args.amp, args.amp_dtype)

    # Load states
    if args.load_states is True:
        if fsdp_mode is True:
            fsdp_utils.load_full_optimizer_state_dict(
                net, optimizer, training_states.optimizer_state  # type: ignore[arg-type]
            )
        else:
            optimizer.load_state_dict(training_states.optimizer_state)

        training_utils.reset_optimizer_states(optimizer, net, training_states.resized_param_names)

        scheduler.load_state_dict(training_states.scheduler_state)
        if scaler is not None:
            scaler.load_state_dict(training_states.scaler_state)

    elif args.load_scheduler is True:
        scheduler.load_state_dict(training_states.scheduler_state)
        last_lrs = scheduler.get_last_lr()
        for g, last_lr in zip(optimizer.param_groups, last_lrs):
            g["lr"] = last_lr

    last_lr = float(max(scheduler.get_last_lr()))
    if args.plot_lr is True:
        logger.info("Fast forwarding scheduler...")
        optimizer.step()
        lrs = []
        for _ in range(begin_epoch, epochs):
            for _ in range(scheduler_steps_per_epoch):
                lrs.append(float(max(scheduler.get_last_lr())))
                scheduler.step()

        plt.plot(
            np.linspace(begin_epoch, epochs, scheduler_steps_per_epoch * (epochs - begin_epoch), endpoint=False),
            lrs,
        )
        plt.show()
        raise SystemExit(0)

    #
    # Distributed (DDP) and Model EMA
    #
    if args.model_ema_warmup is not None:
        ema_warmup_steps = args.model_ema_warmup * optimizer_steps_per_epoch
    elif args.warmup_epochs is not None:
        ema_warmup_steps = args.warmup_epochs * optimizer_steps_per_epoch
    elif args.warmup_steps is not None:
        ema_warmup_steps = args.warmup_steps
    else:
        ema_warmup_steps = 0

    if args.model_ema is True:
        logger.debug(f"EMA warmup steps = {ema_warmup_steps}")

    net_without_ddp = net
    no_sync_cm = nullcontext
    if args.distributed is True and fsdp_mode is False:
        net = torch.nn.parallel.DistributedDataParallel(
            net,
            device_ids=training_utils.get_ddp_device_ids(device, device_id),
            find_unused_parameters=args.find_unused_parameters,
            broadcast_buffers=not args.no_broadcast_buffers,
        )
        training_utils.register_ddp_comm_hook(net, args.ddp_comm_dtype)
        no_sync_cm = net.no_sync
        net_without_ddp = net.module

    if args.model_ema is True:
        model_base = net_without_ddp  # Original model without DDP wrapper, will be saved as training state
        model_ema = training_utils.ema_model(args, net_without_ddp, device=device)
        if (args.load_states is True or args.load_ema is True) and training_states.ema_model_state is not None:
            logger.info("Setting model EMA state...")
            if args.compile is True and hasattr(model_ema.module, "_orig_mod") is True:
                model_ema.module._orig_mod.load_state_dict(
                    training_states.ema_model_state, strict=not args.non_strict_weights
                )
            else:
                model_ema.module.load_state_dict(training_states.ema_model_state, strict=not args.non_strict_weights)

            assert training_states.extra_states is not None
            model_ema.n_averaged.copy_(training_states.extra_states["ema_state"]["n_averaged"])

        model_ema.eval()
        model_to_save = model_ema.module  # Save EMA model weights as default weights
        eval_model = model_ema  # Use EMA for evaluation

    else:
        model_base = None
        model_to_save = net_without_ddp
        eval_model = net

    if args.compile is True and hasattr(model_to_save, "_orig_mod") is True:
        model_to_save = model_to_save._orig_mod
    if args.compile is True and hasattr(model_base, "_orig_mod") is True:
        model_base = model_base._orig_mod  # type: ignore[union-attr]

    #
    # Misc
    #

    # Print network summary
    net_for_info = net_without_ddp
    if args.compile is True and hasattr(net_without_ddp, "_orig_mod") is True:
        net_for_info = net_without_ddp._orig_mod

    if args.no_summary is False:
        summary = torchinfo.summary(
            net_for_info,
            device=device,
            input_data=[
                torch.rand(sample_shape, device=device, dtype=model_dtype),
                torch.zeros(text_shape, device=device, dtype=torch.long),
            ],
            col_names=["input_size", "output_size", "kernel_size", "num_params"],
            depth=4,
            verbose=0,
        )
        if training_utils.is_global_primary(args) is True:
            # Write to stderr, same as all the logs
            print(summary, file=sys.stderr)

    # Training logs
    training_log_path = training_utils.training_log_path(network_name, device, args.experiment)
    logger.info(f"Logging training run at {training_log_path}")
    summary_writer = SummaryWriter(training_log_path)

    signature = get_image_text_signature(
        sample_shape, tokenizer.context_length, output_shape=net_for_info.get_signature_output_shape()
    )
    file_handler: logging.Handler = logging.NullHandler()
    if training_utils.is_global_primary(args) is True:
        summary_writer.flush()
        fs_ops.write_config(network_name, net_for_info, signature=signature, rgb_stats=rgb_stats)
        file_handler = clip_training_utils.setup_file_logging(training_log_path.joinpath("training.log"))
        clip_training_utils.write_training_args_json(training_log_path, args)
        training_utils.write_training_data_json(
            training_log_path,
            {
                "training_samples": len(training_dataset),
                "validation_samples": len(validation_dataset) if validation_dataset is not None else None,
            },
        )

    moe_spec = None
    moe_expert_load_accumulator: Optional[training_utils.MoEExpertLoadAccumulator] = None
    if args.moe_training is True:
        moe_model = training_utils.unwrap_compiled_module(net_without_ddp).image_encoder
        moe_spec = get_moe_spec(moe_model)
        if moe_spec is None:
            raise cli.ValidationError("--moe-training requires an image encoder with MoE support")

        if moe_spec.requires_expert_bias_update is True:
            moe_expert_load_accumulator = training_utils.MoEExpertLoadAccumulator()
            moe_expert_bias_updater = moe_model.update_moe_expert_biases

    return_moe_training_output = moe_spec is not None and moe_spec.requires_training_output is True

    #
    # Training loop
    #
    optimizer_step = (begin_epoch - 1) * optimizer_steps_per_epoch
    if virtual_epoch_mode is True:
        # Virtual epochs share one continuous loader iterator, so initialize the NaFlex schedule before creating it
        if naflex_batch_processor is not None:
            naflex_batch_processor.set_epoch(begin_epoch)

        # Continue the sampler stream from where the previous run stopped (per rank)
        train_sampler.set_start_sample((begin_epoch - 1) * epoch_num_batches * batch_size)
        train_iter = iter(training_loader)

    running_loss = training_utils.SmoothedValue(window_size=64)
    running_moe_aux_loss: Optional[training_utils.SmoothedValue] = None
    if moe_spec is not None and moe_spec.has_auxiliary_loss is True:
        running_moe_aux_loss = training_utils.SmoothedValue(window_size=64)

    val_loss_names = {
        "clip": ["contrastive_loss"],
        "siglip": ["contrastive_loss"],
        "coca": ["contrastive_loss", "caption_loss"],
        "caption": ["caption_loss"],
    }[args.loss]
    if args.loss in ("coca", "caption") and args.caption_z_loss_weight > 0.0:
        val_loss_names.append("caption_z_loss")

    running_val_losses = {name: training_utils.SmoothedValue(window_size=1) for name in val_loss_names}

    if grad_accum_cache_negatives is True:
        logger.info("Using cached negatives for gradient accumulation")

    logger.info(f"Starting training with learning rate of {last_lr}")
    epoch = begin_epoch - 1
    for epoch in range(begin_epoch, args.stop_epoch):
        tic = time.time()
        net.train()
        if args.freeze_image_encoder is True:
            training_utils.unwrap_compiled_module(net_without_ddp).image_encoder.eval()

        if naflex_batch_processor is not None and virtual_epoch_mode is False:
            naflex_batch_processor.set_epoch(epoch)

        # Clear metrics
        running_loss.clear()
        if running_moe_aux_loss is not None:
            running_moe_aux_loss.clear()

        for meter in running_val_losses.values():
            meter.clear()

        if virtual_epoch_mode is False:
            train_sampler.set_epoch(epoch)

        progress = tqdm(
            desc=f"Epoch {epoch}/{epochs-1}",
            total=epoch_samples,
            leave=False,
            disable=disable_tqdm,
            unit="samples",
            initial=0,
        )

        # Zero the parameter gradients
        optimizer.zero_grad()

        epoch_start = time.time()
        start_time = epoch_start
        last_idx = -1
        batch_iter: Iterator[tuple[int, Any]]
        if virtual_epoch_mode is True:
            batch_iter = ((i, next(train_iter)) for i in range(epoch_num_batches))
        else:
            batch_iter = enumerate(training_loader)

        accum_batches: list[tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]] = []
        accum_features: dict[str, list[torch.Tensor]] = {"image_features": [], "text_features": []}
        accum_rng_states: list[clip_training_utils.RNGState] = []
        for i, (_, images, texts) in batch_iter:
            batch_kwargs: dict[str, torch.Tensor] = {}
            if args.naflex is True:
                images, grid_sizes, valid_mask = images
                batch_kwargs = {
                    "grid_sizes": grid_sizes.to(device, non_blocking=True),
                    "valid_mask": valid_mask.to(device, non_blocking=True),
                }

            images = images.to(device, dtype=model_dtype, non_blocking=True)
            texts = texts.to(device, non_blocking=True)

            optimizer_update = (i == last_batch_idx) or ((i + 1) % grad_accum_steps == 0)
            if i >= last_accum_start_idx:
                effective_accum_steps = last_accum_steps
            else:
                effective_accum_steps = grad_accum_steps

            if grad_accum_cache_negatives is True:
                if fsdp_mode is True and args.no_broadcast_buffers is False:
                    fsdp_utils.broadcast_module_buffers(net)

                accum_rng_states.append(clip_training_utils.get_rng_state(device))
                with torch.no_grad():
                    with torch.amp.autocast(device.type, enabled=args.amp, dtype=amp_dtype):
                        model_out = net(images, texts, return_features=True, **batch_kwargs)
                        accum_features["image_features"].append(model_out["image_features"])
                        accum_features["text_features"].append(model_out["text_features"])

                accum_batches.append((images, texts, batch_kwargs))
                if optimizer_update is False:
                    progress.update(n=batch_size * args.world_size)
                    continue

                optimizer.zero_grad()
                replay_losses: list[torch.Tensor] = []
                replay_moe_aux_losses: list[torch.Tensor] = []
                for j, (accum_images, accum_texts, accum_kwargs) in enumerate(accum_batches):
                    replay_requires_gradient_sync = j == len(accum_batches) - 1
                    sync_context = no_sync_cm if replay_requires_gradient_sync is False else nullcontext
                    if fsdp_mode is True:
                        net.set_requires_gradient_sync(requires_gradient_sync=replay_requires_gradient_sync)
                    if fsdp_mode is True and args.no_broadcast_buffers is False:
                        fsdp_utils.broadcast_module_buffers(net)

                    with sync_context():
                        with torch.amp.autocast(device.type, enabled=args.amp, dtype=amp_dtype):
                            # Replay with the RNG state of the caching pass, so random draws
                            # (e.g., stochastic depth and MoE router noise) reproduce the cached features
                            with clip_training_utils.replay_rng_state(accum_rng_states[j], device):
                                if return_moe_training_output is True:
                                    model_out, moe_training_output = net(
                                        accum_images,
                                        accum_texts,
                                        return_features=True,
                                        return_moe_training_output=True,
                                        **accum_kwargs,
                                    )
                                    if moe_expert_load_accumulator is not None:
                                        moe_expert_load_accumulator.add(moe_training_output["expert_loads"])
                                else:
                                    model_out = net(accum_images, accum_texts, return_features=True, **accum_kwargs)

                            image_features = torch.concat(
                                accum_features["image_features"][:j]
                                + [model_out["image_features"]]
                                + accum_features["image_features"][j + 1 :]
                            )
                            text_features = torch.concat(
                                accum_features["text_features"][:j]
                                + [model_out["text_features"]]
                                + accum_features["text_features"][j + 1 :]
                            )
                            logit_scale = model_out["logit_scale"]
                            logit_bias = model_out["logit_bias"]

                            # The towers receive gradients on every replay, scalar loss parameters only once.
                            if replay_requires_gradient_sync is False:
                                logit_scale = logit_scale.detach()
                                if logit_bias is not None:
                                    logit_bias = logit_bias.detach()

                            losses = criterion(
                                image_features=image_features,
                                text_features=text_features,
                                logit_scale=logit_scale,
                                logit_bias=logit_bias,
                            )
                            replay_raw_loss = sum(losses.values())
                            replay_losses.append(replay_raw_loss.detach())
                            if moe_spec is not None and moe_spec.has_auxiliary_loss is True:
                                # The auxiliary loss is computed over the current microbatch only
                                replay_moe_aux_loss = moe_training_output["auxiliary_loss"]
                                replay_moe_aux_losses.append(replay_moe_aux_loss.detach())
                                replay_raw_loss = replay_raw_loss + replay_moe_aux_loss / effective_accum_steps

                        if scaler is not None:
                            scaler.scale(replay_raw_loss).backward()
                        else:
                            replay_raw_loss.backward()

                # Each replay loss is computed over all the accumulated microbatches
                loss_samples = sum(accum_texts.size(0) for _, accum_texts, _ in accum_batches)
                accum_batches.clear()
                accum_rng_states.clear()
                for features in accum_features.values():
                    features.clear()

                task_loss = torch.stack(replay_losses).mean()
                if len(replay_moe_aux_losses) > 0:
                    moe_aux_loss = torch.stack(replay_moe_aux_losses).mean()

            else:
                loss_samples = texts.size(0)
                sync_context = no_sync_cm if optimizer_update is False else nullcontext
                if fsdp_mode is True and grad_accum_steps > 1:
                    net.set_requires_gradient_sync(requires_gradient_sync=optimizer_update)
                if fsdp_mode is True and args.no_broadcast_buffers is False:
                    fsdp_utils.broadcast_module_buffers(net)

                # Forward and backward
                with sync_context():
                    with torch.amp.autocast(device.type, enabled=args.amp, dtype=amp_dtype):
                        if return_moe_training_output is True:
                            model_out, moe_training_output = net(
                                images, texts, return_features=True, return_moe_training_output=True, **batch_kwargs
                            )
                            if moe_expert_load_accumulator is not None:
                                moe_expert_load_accumulator.add(moe_training_output["expert_loads"])
                        else:
                            model_out = net(images, texts, return_features=True, **batch_kwargs)

                        if args.loss == "coca":
                            losses = criterion(
                                image_features=model_out["image_features"],
                                text_features=model_out["text_features"],
                                logits=model_out["logits"],
                                texts=texts,
                                logit_scale=model_out["logit_scale"],
                                logit_bias=model_out["logit_bias"],
                            )
                        elif args.loss == "caption":
                            losses = criterion(logits=model_out["logits"], texts=texts)
                        else:
                            losses = criterion(
                                image_features=model_out["image_features"],
                                text_features=model_out["text_features"],
                                logit_scale=model_out["logit_scale"],
                                logit_bias=model_out["logit_bias"],
                            )

                        task_loss = sum(losses.values())
                        raw_loss = task_loss
                        if moe_spec is not None and moe_spec.has_auxiliary_loss is True:
                            moe_aux_loss = moe_training_output["auxiliary_loss"]
                            raw_loss = task_loss + moe_aux_loss

                    # Gradient accumulation and DDP weight microbatches equally regardless of caption target count
                    loss = raw_loss / effective_accum_steps
                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

            if optimizer_update is True:
                if scaler is not None:
                    if args.clip_grad_norm is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip_grad_norm)

                    scaler.step(optimizer)
                    scaler.update()

                else:
                    if args.clip_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip_grad_norm)

                    optimizer.step()

                if moe_expert_load_accumulator is not None:
                    moe_expert_load_accumulator.flush(
                        moe_expert_bias_updater  # pylint: disable=possibly-used-before-assignment
                    )

                optimizer.zero_grad()
                if hasattr(training_utils.unwrap_compiled_module(net_without_ddp), "logit_scale") is True:
                    with torch.no_grad():
                        # Clamp as done at OpenCLIP
                        training_utils.unwrap_compiled_module(net_without_ddp).logit_scale.clamp_(0, math.log(100.0))

                if step_update is True:
                    scheduler.step()

            if optimizer_update is True:
                optimizer_step += 1

            # Exponential moving average
            if args.model_ema is True and optimizer_update is True and optimizer_step % model_ema_steps == 0:
                model_ema.update_parameters(net)
                if ema_warmup_steps > 0 and optimizer_step <= ema_warmup_steps:
                    # Reset ema buffer to keep copying weights during warmup period
                    model_ema.n_averaged.fill_(0)

            # Statistics
            running_loss.update(task_loss.detach(), n=loss_samples)
            if running_moe_aux_loss is not None:
                running_moe_aux_loss.update(moe_aux_loss.detach(), n=loss_samples)

            # Write statistics, cached-negative accumulation reaches this block only on optimizer-update boundaries
            if (i + 1) // args.log_interval > (last_idx + 1) // args.log_interval or i == last_batch_idx:
                time_now = time.time()
                time_cost = time_now - start_time
                iters_processed_in_interval = i - last_idx
                rate = iters_processed_in_interval * (batch_size * args.world_size) / time_cost

                avg_time_per_iter = time_cost / iters_processed_in_interval
                remaining_iters_in_epoch = last_batch_idx - i
                estimated_time_to_finish_epoch = remaining_iters_in_epoch * avg_time_per_iter

                start_time = time_now
                last_idx = i
                cur_lr = float(max(scheduler.get_last_lr()))

                running_loss.synchronize_between_processes(device)
                if running_moe_aux_loss is not None:
                    running_moe_aux_loss.synchronize_between_processes(device)

                with training_utils.single_handler_logging(logger, file_handler, enabled=not disable_tqdm) as log:
                    log.info(
                        f"[Trn] Epoch {epoch}/{epochs-1}, iter {i+1}/{last_batch_idx+1}  "
                        f"Loss: {running_loss.avg:.4f}  "
                        f"Elapsed: {format_duration(time_now-epoch_start)}  "
                        f"ETA: {format_duration(estimated_time_to_finish_epoch)}  "
                        f"T: {time_cost:.1f}s  "
                        f"R: {rate:.1f} samples/s  "
                        f"LR: {cur_lr:.4e}"
                    )
                    if running_moe_aux_loss is not None:
                        log.info(
                            f"[Trn] Epoch {epoch}/{epochs-1}, iter {i+1}/{last_batch_idx+1}  "
                            f"MoE auxiliary loss: {running_moe_aux_loss.avg:.4f}"
                        )

                if training_utils.is_global_primary(args) is True:
                    summary_writer.add_scalars(
                        "loss",
                        {"training": running_loss.avg},
                        ((epoch - 1) * epoch_samples) + ((i + 1) * batch_size * args.world_size),
                    )
                    if running_moe_aux_loss is not None:
                        summary_writer.add_scalars(
                            "loss",
                            {"moe_auxiliary": running_moe_aux_loss.avg},
                            ((epoch - 1) * epoch_samples) + ((i + 1) * batch_size * args.world_size),
                        )

            # Update progress bar
            progress.update(n=batch_size * args.world_size)

        progress.close()

        # Epoch training metrics
        running_loss.synchronize_between_processes(device)
        logger.info(f"[Trn] Epoch {epoch}/{epochs-1} training_loss: {running_loss.global_avg:.4f}")
        if running_moe_aux_loss is not None:
            logger.info(
                f"[Trn] Epoch {epoch}/{epochs-1} training_moe_auxiliary_loss: {running_moe_aux_loss.global_avg:.4f}"
            )

        # Validation
        epoch_val_loss = None
        if validation_loader is not None and validation_dataset is not None:
            eval_model.eval()
            progress = tqdm(
                desc=f"Epoch {epoch}/{epochs-1}",
                total=len(validation_dataset),
                leave=False,
                disable=disable_tqdm,
                unit="samples",
                initial=0,
            )
            with training_utils.single_handler_logging(logger, file_handler, enabled=not disable_tqdm) as log:
                log.info(f"[Val] Starting validation for epoch {epoch}/{epochs-1}...")

            epoch_start = time.time()
            with torch.inference_mode():
                for _, images, texts in validation_loader:
                    batch_kwargs = {}
                    if args.naflex is True:
                        images, grid_sizes, valid_mask = images
                        batch_kwargs = {
                            "grid_sizes": grid_sizes.to(device, non_blocking=True),
                            "valid_mask": valid_mask.to(device, non_blocking=True),
                        }

                    # Count caption targets on the CPU tensor, before the transfer, to avoid a device sync
                    num_caption_targets = 0
                    if args.loss in ("caption", "coca"):
                        target_mask = caption_target_mask(texts)  # pylint: disable=possibly-used-before-assignment
                        num_caption_targets = int(target_mask.sum().item())

                    images = images.to(device, dtype=model_dtype, non_blocking=True)
                    texts = texts.to(device, non_blocking=True)

                    with torch.amp.autocast(device.type, enabled=args.amp, dtype=amp_dtype):
                        model_out = eval_model(images, texts, return_features=True, **batch_kwargs)
                        if args.loss == "coca":
                            losses = criterion(
                                image_features=model_out["image_features"],
                                text_features=model_out["text_features"],
                                logits=model_out["logits"],
                                texts=texts,
                                logit_scale=model_out["logit_scale"],
                                logit_bias=model_out["logit_bias"],
                            )
                        elif args.loss == "caption":
                            losses = criterion(logits=model_out["logits"], texts=texts)
                        else:
                            losses = criterion(
                                image_features=model_out["image_features"],
                                text_features=model_out["text_features"],
                                logit_scale=model_out["logit_scale"],
                                logit_bias=model_out["logit_bias"],
                            )

                    # Statistics
                    for name, value in losses.items():
                        n = num_caption_targets if name in ("caption_loss", "caption_z_loss") else texts.size(0)
                        running_val_losses[name].update(value.detach(), n=n)

                    # Update progress bar
                    progress.update(n=texts.size(0) * args.world_size)

            time_now = time.time()
            rate = len(validation_dataset) / (time_now - epoch_start)
            with training_utils.single_handler_logging(logger, file_handler, enabled=not disable_tqdm) as log:
                log.info(
                    f"[Val] Epoch {epoch}/{epochs-1} "
                    f"Elapsed: {format_duration(time_now-epoch_start)}  "
                    f"R: {rate:.1f} samples/s"
                )

            progress.close()

            val_loss_parts: dict[str, float] = {}
            for name, meter in running_val_losses.items():
                meter.synchronize_between_processes(device)
                # No valid targets (e.g., all-padding captions) counts as zero, like CaptionLoss does per batch
                val_loss_parts[name] = meter.global_avg if meter.count > 0 else 0.0

            epoch_val_loss = sum(val_loss_parts.values())

            # Write statistics
            if training_utils.is_global_primary(args) is True:
                val_scalars = {"validation": epoch_val_loss}
                if len(val_loss_parts) > 1:
                    val_scalars.update({f"validation_{name}": value for name, value in val_loss_parts.items()})

                summary_writer.add_scalars("loss", val_scalars, epoch * epoch_samples)

            # Epoch validation metrics
            logger.info(f"[Val] Epoch {epoch}/{epochs-1} validation_loss: {epoch_val_loss:.4f}")
            if len(val_loss_parts) > 1:
                for name, value in val_loss_parts.items():
                    logger.info(f"[Val] Epoch {epoch}/{epochs-1} validation_{name}: {value:.4f}")

        # Learning rate scheduler update
        if step_update is False:
            scheduler.step()
        if last_lr != float(max(scheduler.get_last_lr())):
            last_lr = float(max(scheduler.get_last_lr()))
            logger.info(f"Updated learning rate to: {last_lr}")

        # Checkpoint model
        if epoch % args.save_frequency == 0:
            extra_states = {}
            if args.model_ema is True:
                extra_states["ema_state"] = {"n_averaged": model_ema.n_averaged}

            clip_training_utils.save_training_checkpoint(
                args,
                network_name,
                epoch,
                model_to_save,
                signature,
                rgb_stats,
                optimizer,
                scheduler,
                scaler,
                model_base,
                fsdp_mode=fsdp_mode,
                **extra_states,
            )
            if args.keep_last is not None and training_utils.is_global_primary(args) is True:
                fs_ops.clean_checkpoints(network_name, args.keep_last)

        # Epoch timing
        toc = time.time()
        logger.info(f"Total time: {format_duration(toc - tic)}")
        logger.info("---")

    summary_writer.close()

    # Checkpoint model
    if epoch >= begin_epoch:
        extra_states = {}
        if args.model_ema is True:
            extra_states["ema_state"] = {"n_averaged": model_ema.n_averaged}

        clip_training_utils.save_training_checkpoint(
            args,
            network_name,
            epoch,
            model_to_save,
            signature,
            rgb_stats,
            optimizer,
            scheduler,
            scaler,
            model_base,
            fsdp_mode=fsdp_mode,
            **extra_states,
        )

    training_utils.shutdown_distributed_mode(args)


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Train image-text model",
        epilog=(
            "Usage examples\n"
            "==============\n"
            "Training from an image-text dataset:\n"
            "python -m birder_clip.scripts.train \\\n"
            "    --network clip \\\n"
            "    --image-encoder vit_b16 \\\n"
            "    --text-encoder transformer_encoder \\\n"
            "    --embed-dim 512 \\\n"
            "    --tokenizer openai_clip_bpe \\\n"
            "    --loss clip \\\n"
            "    --batch-size 128 \\\n"
            "    --opt adamw --opt-fused \\\n"
            "    --lr 0.0005 \\\n"
            "    --lr-scheduler cosine \\\n"
            "    --epochs 200 --warmup-epochs 20 \\\n"
            "    --use-grayscale --resize-min-scale 0.4 \\\n"
            "    --rgb-mode clip \\\n"
            "    --amp --amp-dtype bfloat16 \\\n"
            "    --compile \\\n"
            "    --data-path data/training.csv \\\n"
            "    --val-path data/validation.csv\n"
            "\n"
            "python -m birder_clip.scripts.train \\\n"
            "    --network clip \\\n"
            "    --image-encoder vit_b16_avg \\\n"
            "    --text-encoder transformer_encoder \\\n"
            "    --embed-dim 512 \\\n"
            "    --loss clip \\\n"
            "    --batch-size 384 \\\n"
            "    --opt adamw --opt-fused \\\n"
            "    --lr 0.0005 \\\n"
            "    --lr-scheduler cosine \\\n"
            "    --epochs 100 --warmup-epochs 4 \\\n"
            "    --size 192 --context-length 32 \\\n"
            "    --use-grayscale --resize-min-scale 0.4 \\\n"
            "    --rgb-mode clip \\\n"
            "    --amp --amp-dtype bfloat16 \\\n"
            "    --compile \\\n"
            "    --wds \\\n"
            "    --wds-info https://huggingface.co/datasets/pixparse/cc12m-wds/resolve/main/_info.json \\\n"
            "    --wds-training-split train\n"
            "\n"
            "torchrun --nproc_per_node=8 -m birder_clip.scripts.train \\\n"
            "    --network coca \\\n"
            "    --image-encoder vit_b16_pn \\\n"
            "    --text-encoder transformer_encoder \\\n"
            "    --embed-dim 512 \\\n"
            '    --model-config \'{"visual_pool": {"num_heads": 16}}\' \\\n'
            "    --text-encoder-config '{\"pad_token_id\": 0}' \\\n"
            "    --loss coca \\\n"
            "    --coca-caption-loss-weight 2.0 \\\n"
            "    --batch-size 384 \\\n"
            "    --opt adamw --opt-fused \\\n"
            "    --opt-eps 1e-6 --opt-betas 0.9 0.98 \\\n"
            "    --lr 0.001 \\\n"
            "    --lr-scheduler cosine \\\n"
            "    --epochs 200 --warmup-epochs 5 \\\n"
            "    --size 192 --context-length 64 \\\n"
            "    --aug-type clip \\\n"
            "    --clip-gray-prob 0.2 \\\n"
            "    --rgb-mode clip \\\n"
            "    --amp --amp-dtype bfloat16 \\\n"
            "    --compile \\\n"
            "    --wds \\\n"
            "    --wds-info data/bio_packed/_info.json \n"
        ),
        formatter_class=cli.ArgumentHelpFormatter,
    )
    training_cli.add_model_args(parser)
    training_cli.add_loss_args(parser)
    training_cli.add_freeze_args(parser)
    training_cli.add_optimization_args(parser)
    training_cli.add_lr_wd_args(parser)
    training_cli.add_lr_scheduler_args(parser)
    training_cli.add_training_schedule_args(parser)
    training_cli.add_ema_args(parser)
    training_cli.add_batch_norm_args(parser)
    training_cli.add_input_args(parser)
    training_cli.add_data_aug_args(parser)
    training_cli.add_dataloader_args(parser)
    training_cli.add_precision_args(parser)
    training_cli.add_grad_checkpointing_args(parser)
    training_cli.add_compile_args(parser)
    training_cli.add_checkpoint_args(parser, load_ema=True)
    training_cli.add_distributed_args(parser)
    training_cli.add_logging_and_debug_args(parser)
    training_cli.add_training_data_args(parser)

    return parser


def validate_args(args: argparse.Namespace) -> None:
    args.size = cli.parse_size(args.size)

    # This will capture the common argument mistakes
    training_cli.common_args_validation(args)

    # Script specific checks
    if registry.exists(args.network, task=Task.IMAGE_TEXT) is False:
        raise cli.ValidationError(f"--network {args.network} not supported, see list-models tool for available options")
    if registry.all_nets[args.network.lower()].has_text_encoder is False:
        if args.text_encoder is not None:
            raise cli.ValidationError("--text-encoder cannot be used with this network, it has no text encoder")
        if args.text_encoder_pretrained is True:
            raise cli.ValidationError("--text-encoder-pretrained requires a network with a text encoder")
        if args.text_encoder_config is not None:
            raise cli.ValidationError("--text-encoder-config cannot be used with this network, it has no text encoder")

    if args.image_encoder_pretrained is not None and args.resume_epoch is not None:
        raise cli.ValidationError("--image-encoder-pretrained cannot be used with --resume-epoch")
    if args.pretrained is True and args.image_encoder_pretrained is not None:
        raise cli.ValidationError("--image-encoder-pretrained cannot be used with --pretrained")
    if args.text_encoder_pretrained is True and args.resume_epoch is not None:
        raise cli.ValidationError("--text-encoder-pretrained cannot be used with --resume-epoch")
    if args.pretrained is True and args.text_encoder_pretrained is True:
        raise cli.ValidationError("--text-encoder-pretrained cannot be used with --pretrained")

    if args.embed_dim is not None and args.embed_dim <= 0:
        raise cli.ValidationError("--embed-dim must be positive")
    if args.context_length is not None and args.context_length <= 0:
        raise cli.ValidationError("--context-length must be positive")

    if args.grad_accum_cache_negatives is True and args.grad_accum_steps == 1:
        raise cli.ValidationError("--grad-accum-cache-negatives requires --grad-accum-steps greater than 1")
    if args.grad_accum_cache_negatives is True and args.loss not in ("clip", "siglip"):
        raise cli.ValidationError("--grad-accum-cache-negatives is only supported with --loss clip or --loss siglip")

    if args.coca_caption_loss_weight <= 0.0:
        raise cli.ValidationError("--coca-caption-loss-weight must be greater than 0")
    if args.coca_contrastive_loss_weight < 0.0:
        raise cli.ValidationError("--coca-contrastive-loss-weight must be non-negative")
    if args.caption_smoothing_alpha < 0 or args.caption_smoothing_alpha >= 0.5:
        raise cli.ValidationError(
            f"--caption-smoothing-alpha must be in range of [0, 0.5), got {args.caption_smoothing_alpha}"
        )
    if args.caption_z_loss_weight < 0.0:
        raise cli.ValidationError("--caption-z-loss-weight must be non-negative")

    if args.moe_training is True:
        if args.batch_size % 8 != 0:
            raise cli.ValidationError("--moe-training requires local --batch-size to be divisible by 8")
        if args.drop_last is False:
            raise cli.ValidationError("--moe-training cannot be used with --no-drop-last")
        if args.freeze_image_encoder is True:
            raise cli.ValidationError("--moe-training cannot be used with --freeze-image-encoder")

    if args.openvision_v2_keep_ratio is not None:
        if args.openvision_v2_keep_ratio <= 0.0 or args.openvision_v2_keep_ratio > 1.0:
            raise cli.ValidationError("--openvision-v2-keep-ratio must be in range of (0, 1]")

    # NOTE: Top-level model options are controlled by dedicated CLI arguments, not by --model-config
    reserved_model_config_keys = lib.get_reserved_model_config_keys(args.model_config)
    if len(reserved_model_config_keys) > 0:
        raise cli.ValidationError(
            "--model-config cannot contain keys with dedicated CLI flags: " f"{', '.join(reserved_model_config_keys)}"
        )
    if args.image_encoder_config is not None and "size" in args.image_encoder_config:
        raise cli.ValidationError("--image-encoder-config cannot contain size, use --size")
    if args.image_encoder_config is not None and "input_channels" in args.image_encoder_config:
        raise cli.ValidationError("--image-encoder-config cannot contain input_channels, use --channels")
    if args.text_encoder_config is not None and "context_length" in args.text_encoder_config:
        raise cli.ValidationError("--text-encoder-config cannot contain context_length, use --context-length")
    if args.text_decoder_config is not None and "context_length" in args.text_decoder_config:
        raise cli.ValidationError("--text-decoder-config cannot contain context_length, use --context-length")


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

    if settings.MODELS_DIR.exists() is False:
        logger.info(f"Creating {settings.MODELS_DIR} directory...")
        settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if args.wds_cache_dir is not None and Path(args.wds_cache_dir).exists() is False:
        logger.info(f"Creating {args.wds_cache_dir} directory...")
        Path(args.wds_cache_dir).mkdir(parents=True, exist_ok=True)

    train(args)


if __name__ == "__main__":
    logger = logging.getLogger(getattr(__spec__, "name", __name__))
    main()
