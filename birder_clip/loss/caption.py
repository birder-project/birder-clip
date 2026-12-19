from collections.abc import Sequence
from typing import Optional

import torch
import torch.nn.functional as F

from birder_clip.tokenizers.base import TextMaskModeType
from birder_clip.tokenizers.base import text_valid_mask

IGNORE_INDEX = -100


class CaptionLoss(torch.nn.Module):
    """
    Autoregressive captioning cross entropy over decoder logits

    The loss consumes unshifted tokenized captions and supports two decoder output conventions:
    - logits length equals text length: the final logit is ignored.
    - logits length equals text length - 1: logits are used as-is.

    Targets are the valid text positions (see text_valid_mask), excluding any explicitly ignored token ids.
    Losses are averaged over the targets in the batch.

    An optional z-loss (mean squared logsumexp of the logits over the targets) is returned as a separate
    caption_z_loss term, weighted independently of the caption loss weight.
    """

    def __init__(
        self,
        caption_loss_weight: float = 1.0,
        text_mask_mode: TextMaskModeType = "pad",
        pad_token_id: Optional[int] = 0,
        eos_token_id: Optional[int] = None,
        ignore_token_ids: Optional[Sequence[int]] = None,
        label_smoothing: float = 0.0,
        z_loss_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.caption_loss_weight = caption_loss_weight
        self.text_mask_mode = text_mask_mode
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.ignore_token_ids = tuple(ignore_token_ids) if ignore_token_ids is not None else ()
        self.label_smoothing = label_smoothing
        self.z_loss_weight = z_loss_weight

    def _align_logits_and_targets(self, logits: torch.Tensor, texts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if logits.size(1) == texts.size(1):
            return logits[:, :-1], texts[:, 1:]
        if logits.size(1) == texts.size(1) - 1:
            return logits, texts[:, 1:]

        raise ValueError(
            "Expected logits sequence length to equal text sequence length or text sequence length - 1, "
            f"got logits={logits.size(1)}, texts={texts.size(1)}"
        )

    def caption_target_mask(self, texts: torch.Tensor) -> torch.Tensor:
        """
        Return the mask of the caption targets (texts[:, 1:]) that contribute to the loss
        """

        targets = texts[:, 1:]
        valid = text_valid_mask(
            texts, mode=self.text_mask_mode, pad_token_id=self.pad_token_id, eos_token_id=self.eos_token_id
        )
        loss_mask = valid[:, 1:] & (targets != IGNORE_INDEX)
        for token_id in self.ignore_token_ids:
            loss_mask = loss_mask & (targets != token_id)

        return loss_mask

    def forward(self, logits: torch.Tensor, texts: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.caption_loss_weight == 0.0 and self.z_loss_weight == 0.0:
            return {"caption_loss": logits.new_zeros(())}

        logits, targets = self._align_logits_and_targets(logits, texts)
        loss_mask = self.caption_target_mask(texts)

        token_loss = F.cross_entropy(
            logits.permute(0, 2, 1),
            targets.masked_fill(~loss_mask, IGNORE_INDEX),
            ignore_index=IGNORE_INDEX,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )

        num_targets = loss_mask.sum().clamp_min(1)
        caption_loss = torch.where(loss_mask, token_loss.float(), 0.0).sum() / num_targets
        caption_loss = caption_loss * self.caption_loss_weight
        losses = {"caption_loss": caption_loss}

        if self.z_loss_weight > 0.0:
            log_z = torch.logsumexp(logits.float(), dim=-1)
            z_loss = torch.where(loss_mask, log_z.square(), 0.0).sum() / num_targets
            losses["caption_z_loss"] = z_loss * self.z_loss_weight

        return losses
