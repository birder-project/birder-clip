import unittest

import torch
import torch.nn.functional as F

from birder_clip.loss.caption import CaptionLoss
from birder_clip.loss.coca import CoCaLoss
from birder_clip.loss.contrastive import CLIPLoss


class TestContrastiveLoss(unittest.TestCase):
    def test_clip_loss(self) -> None:
        criterion = CLIPLoss()
        image_features = torch.rand(4, 8, requires_grad=True)
        text_features = torch.rand(4, 8, requires_grad=True)
        logit_scale = torch.ones([])

        losses = criterion(image_features, text_features, logit_scale)
        loss = losses["contrastive_loss"]

        self.assertFalse(torch.isnan(loss).any())
        self.assertEqual(loss.ndim, 0)

        loss.backward()
        self.assertIsNotNone(image_features.grad)
        self.assertIsNotNone(text_features.grad)
        self.assertTrue(torch.isfinite(image_features.grad).all().item())
        self.assertTrue(torch.isfinite(text_features.grad).all().item())

    def test_clip_loss_with_logit_bias(self) -> None:
        criterion = CLIPLoss()
        image_features = torch.rand(4, 8)
        text_features = torch.rand(4, 8)
        logit_scale = torch.ones([])
        logit_bias = torch.ones([])

        losses = criterion(image_features, text_features, logit_scale, logit_bias=logit_bias)

        self.assertListEqual(list(losses.keys()), ["contrastive_loss"])
        self.assertFalse(torch.isnan(losses["contrastive_loss"]).any())
        self.assertEqual(losses["contrastive_loss"].ndim, 0)

    def test_clip_loss_unpaired_batch(self) -> None:
        criterion = CLIPLoss()
        image_features = torch.rand(4, 8)
        text_features = torch.rand(3, 8)
        logit_scale = torch.ones([])

        with self.assertRaises(ValueError):
            criterion(image_features, text_features, logit_scale)


class TestCoCaLoss(unittest.TestCase):
    def test_coca_loss(self) -> None:
        criterion = CoCaLoss()
        image_features = torch.rand(4, 8, requires_grad=True)
        text_features = torch.rand(4, 8, requires_grad=True)
        logits = torch.rand(4, 5, 10, requires_grad=True)
        texts = torch.tensor(
            [
                [1, 2, 3, 0, 0],
                [1, 4, 5, 6, 0],
                [1, 7, 8, 9, 0],
                [1, 2, 4, 6, 8],
            ]
        )
        logit_scale = torch.ones([])

        losses = criterion(image_features, text_features, logits, texts, logit_scale)

        self.assertListEqual(list(losses.keys()), ["contrastive_loss", "caption_loss"])
        self.assertFalse(torch.isnan(losses["contrastive_loss"]).any())
        self.assertFalse(torch.isnan(losses["caption_loss"]).any())
        self.assertEqual(losses["contrastive_loss"].ndim, 0)
        self.assertEqual(losses["caption_loss"].ndim, 0)

        loss = sum(losses.values())
        loss.backward()
        self.assertIsNotNone(image_features.grad)
        self.assertIsNotNone(text_features.grad)
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(image_features.grad).all().item())
        self.assertTrue(torch.isfinite(text_features.grad).all().item())
        self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_coca_loss_weights(self) -> None:
        image_features = torch.rand(4, 8)
        text_features = torch.rand(4, 8)
        logits = torch.rand(4, 5, 10)
        texts = torch.tensor(
            [
                [1, 2, 3, 0, 0],
                [1, 4, 5, 6, 0],
                [1, 7, 8, 9, 0],
                [1, 2, 4, 6, 8],
            ]
        )
        logit_scale = torch.ones([])

        unweighted_losses = CoCaLoss()(image_features, text_features, logits, texts, logit_scale)
        weighted_losses = CoCaLoss(caption_loss_weight=2.0, clip_loss_weight=0.5)(
            image_features,
            text_features,
            logits,
            texts,
            logit_scale,
        )

        self.assertTrue(
            torch.allclose(weighted_losses["contrastive_loss"], unweighted_losses["contrastive_loss"] * 0.5)
        )
        self.assertTrue(torch.allclose(weighted_losses["caption_loss"], unweighted_losses["caption_loss"] * 2.0))

    def test_coca_caption_loss_ignores_padding(self) -> None:
        criterion = CoCaLoss(clip_loss_weight=0.0, pad_token_id=0)
        image_features = torch.rand(2, 8)
        text_features = torch.rand(2, 8)
        logits = torch.rand(2, 4, 6)
        texts = torch.tensor([[1, 2, 0, 0], [1, 3, 4, 0]])
        logit_scale = torch.ones([])

        losses = criterion(image_features, text_features, logits, texts, logit_scale)
        expected_caption_loss = F.cross_entropy(
            logits[:, :-1].permute(0, 2, 1),
            texts[:, 1:],
            ignore_index=0,
        )

        self.assertEqual(losses["contrastive_loss"].item(), 0.0)
        self.assertTrue(torch.allclose(losses["caption_loss"], expected_caption_loss))

    def test_coca_caption_loss_suppressed_padding_logit(self) -> None:
        criterion = CoCaLoss(clip_loss_weight=0.0, pad_token_id=0)
        features = torch.rand(2, 8)
        logits = torch.rand(2, 4, 6)
        logits[..., 0] = float("-inf")
        texts = torch.tensor([[1, 2, 0, 0], [1, 3, 4, 0]])

        caption_loss = criterion(features, features, logits, texts, torch.ones([]))["caption_loss"]
        expected_caption_loss = F.cross_entropy(logits[:, :-1].permute(0, 2, 1), texts[:, 1:], ignore_index=0)

        self.assertTrue(torch.isfinite(caption_loss))
        torch.testing.assert_close(caption_loss, expected_caption_loss)


class TestCaptionLoss(unittest.TestCase):
    def test_caption_loss_full_length_logits(self) -> None:
        criterion = CaptionLoss(pad_token_id=0)
        logits = torch.rand(2, 4, 6, requires_grad=True)
        texts = torch.tensor([[1, 2, 0, 0], [1, 3, 4, 0]])

        losses = criterion(logits, texts)
        expected_caption_loss = F.cross_entropy(
            logits[:, :-1].permute(0, 2, 1),
            texts[:, 1:],
            ignore_index=0,
        )

        self.assertListEqual(list(losses.keys()), ["caption_loss"])
        self.assertTrue(torch.allclose(losses["caption_loss"], expected_caption_loss))
        losses["caption_loss"].backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_caption_loss_shifted_logits(self) -> None:
        criterion = CaptionLoss(pad_token_id=0)
        logits = torch.rand(2, 3, 6)
        texts = torch.tensor([[1, 2, 0, 0], [1, 3, 4, 0]])

        losses = criterion(logits, texts)
        expected_caption_loss = F.cross_entropy(
            logits.permute(0, 2, 1),
            texts[:, 1:],
            ignore_index=0,
        )

        self.assertTrue(torch.allclose(losses["caption_loss"], expected_caption_loss))

    def test_caption_loss_ignores_extra_token_ids(self) -> None:
        criterion = CaptionLoss(ignore_token_ids=(0, 101))
        logits = torch.rand(2, 4, 128)
        texts = torch.tensor([[1, 2, 0, 101], [1, 3, 4, 101]])

        losses = criterion(logits, texts)
        token_loss = F.cross_entropy(logits[:, :-1].permute(0, 2, 1), texts[:, 1:], reduction="none")
        mask = (texts[:, 1:] != 0) & (texts[:, 1:] != 101)
        expected_caption_loss = (token_loss * mask).sum() / mask.sum()

        self.assertTrue(torch.allclose(losses["caption_loss"], expected_caption_loss))

    def test_caption_loss_target_mask(self) -> None:
        criterion = CaptionLoss(pad_token_id=0)
        logits = torch.rand(2, 3, 6)
        texts = torch.tensor([[1, 2, 0, 0], [1, 3, 4, 0]])
        target_mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool)

        losses = criterion(logits, texts, target_mask=target_mask)
        token_loss = F.cross_entropy(logits.permute(0, 2, 1), texts[:, 1:], reduction="none")
        mask = (texts[:, 1:] != 0) & target_mask
        expected_caption_loss = (token_loss * mask).sum() / mask.sum()

        self.assertTrue(torch.allclose(losses["caption_loss"], expected_caption_loss))

    def test_caption_loss_z_loss(self) -> None:
        criterion = CaptionLoss(pad_token_id=0, z_loss_weight=1e-2)
        logits = torch.rand(2, 4, 6)
        texts = torch.tensor([[1, 2, 0, 0], [1, 3, 4, 0]])

        losses = criterion(logits, texts)
        mask = texts[:, 1:] != 0
        log_z = torch.logsumexp(logits[:, :-1], dim=-1)
        expected_z_loss = (log_z.square() * mask).sum() / mask.sum() * 1e-2
        expected_caption_loss = CaptionLoss(pad_token_id=0)(logits, texts)["caption_loss"]

        self.assertListEqual(list(losses.keys()), ["caption_loss", "caption_z_loss"])
        torch.testing.assert_close(losses["caption_z_loss"], expected_z_loss)
        torch.testing.assert_close(losses["caption_loss"], expected_caption_loss)
