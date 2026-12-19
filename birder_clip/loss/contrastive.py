"""
CLIP and SigLIP losses, adapted from
https://github.com/mlfoundations/open_clip/blob/main/src/open_clip/loss.py

Paper "Learning Transferable Visual Models From Natural Language Supervision",
https://arxiv.org/abs/2103.00020
and
Paper "Sigmoid Loss for Language Image Pre-Training",
https://arxiv.org/abs/2303.15343
"""

# Reference license: MIT

from typing import Optional

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn.functional as F
from birder.common import training_utils


def gather_features(features: torch.Tensor) -> torch.Tensor:
    if training_utils.is_dist_available_and_initialized() is False:
        return features

    return funcol.all_gather_single_autograd(features.contiguous(), gather_dim=0, group=dist.group.WORLD)


def contrastive_logits(
    queries: torch.Tensor,
    candidates: torch.Tensor,
    logit_scale: torch.Tensor,
    logit_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # Similarities keep the feature dtype, while scaling and the loss reduction run in fp32 to avoid overflow
    logits = (queries @ candidates.T).float() * logit_scale
    if logit_bias is not None:
        logits = logits + logit_bias

    return logits


class CLIPLoss(torch.nn.Module):
    """
    CLIP symmetric contrastive loss

    Implements the bidirectional InfoNCE objective from CLIP: image features classify their matching
    text features, and text features classify their matching image features, using the batch as
    negatives. Each process scores its local queries against the gathered candidates of all processes
    and returns its local mean, so averaging across processes matches the loss of the global batch.
    The labels of each process are located by its rank, which assumes equal local batch sizes across
    processes.
    """

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        logit_scale: torch.Tensor,
        logit_bias: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        if image_features.size(0) != text_features.size(0):
            raise ValueError("CLIP loss expects paired image and text batches")

        batch_size = image_features.size(0)
        offset = 0
        if training_utils.is_dist_available_and_initialized() is True:
            offset = dist.get_rank() * batch_size
            all_image_features = gather_features(image_features)
            all_text_features = gather_features(text_features)
            logits_per_image = contrastive_logits(image_features, all_text_features, logit_scale, logit_bias=logit_bias)
            logits_per_text = contrastive_logits(text_features, all_image_features, logit_scale, logit_bias=logit_bias)
        else:
            logits_per_image = contrastive_logits(image_features, text_features, logit_scale, logit_bias=logit_bias)
            logits_per_text = logits_per_image.T

        labels = torch.arange(offset, offset + batch_size, device=image_features.device, dtype=torch.long)
        contrastive_loss = (F.cross_entropy(logits_per_image, labels) + F.cross_entropy(logits_per_text, labels)) / 2

        return {"contrastive_loss": contrastive_loss}


class SigLIPLoss(torch.nn.Module):
    """
    SigLIP pairwise sigmoid loss

    Implements the sigmoid objective from SigLIP: every image-text pair is an independent binary
    classification, positive for matching pairs and negative otherwise. Each process scores its local
    images against the gathered texts of all processes and normalizes by its local batch size, so
    averaging the gradients across processes matches the loss of the global batch. The positive pairs
    of each process are located by its rank, which assumes equal local batch sizes across processes.
    """

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        logit_scale: torch.Tensor,
        logit_bias: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        if image_features.size(0) != text_features.size(0):
            raise ValueError("SigLIP loss expects paired image and text batches")

        batch_size = image_features.size(0)
        offset = 0
        if training_utils.is_dist_available_and_initialized() is True:
            offset = dist.get_rank() * batch_size

        text_features = gather_features(text_features)

        logits = contrastive_logits(image_features, text_features, logit_scale, logit_bias=logit_bias)

        # Negative pairs contribute softplus(logits) and positive pairs softplus(-logits)
        logits.diagonal(offset=offset).neg_()
        contrastive_loss = F.softplus(logits).sum() / batch_size

        return {"contrastive_loss": contrastive_loss}
