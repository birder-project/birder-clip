import math
import unittest

import torch
import torch.nn.functional as F

from birder_clip.loss.caption import CaptionLoss
from birder_clip.loss.coca import CoCaLoss
from birder_clip.loss.contrastive import CLIPLoss
from birder_clip.loss.contrastive import SigLIPLoss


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

    def test_clip_loss_reduced_precision(self) -> None:
        criterion = CLIPLoss()
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                # Every positive pair scores -100 against 256 candidates at +100
                image_features = torch.ones(512, 1, dtype=dtype)
                image_features[:256].neg_()
                text_features = -image_features
                logit_scale = torch.tensor(100.0, dtype=dtype)

                losses = criterion(image_features, text_features, logit_scale)

                # The logits are reduced in fp32
                self.assertEqual(losses["contrastive_loss"].dtype, torch.float32)
                torch.testing.assert_close(losses["contrastive_loss"], torch.tensor(200.0 + math.log(256)))

    def test_clip_loss_unpaired_batch(self) -> None:
        criterion = CLIPLoss()
        image_features = torch.rand(4, 8)
        text_features = torch.rand(3, 8)
        logit_scale = torch.ones([])

        with self.assertRaises(ValueError):
            criterion(image_features, text_features, logit_scale)

    def test_siglip_loss(self) -> None:
        criterion = SigLIPLoss()
        image_features = torch.randn(4, 8, requires_grad=True)
        text_features = torch.randn(4, 8, requires_grad=True)
        logit_scale = torch.tensor(10.0)
        logit_bias = torch.tensor(-10.0)

        losses = criterion(image_features, text_features, logit_scale, logit_bias=logit_bias)
        loss = losses["contrastive_loss"]

        self.assertListEqual(list(losses.keys()), ["contrastive_loss"])
        self.assertEqual(loss.ndim, 0)

        # Every pair is a binary classification, positive only for the matching pair
        expected_loss = torch.zeros([])
        for i in range(4):
            for j in range(4):
                label = 1.0 if i == j else -1.0
                logit = logit_scale * (image_features[i] @ text_features[j]) + logit_bias
                expected_loss = expected_loss - F.logsigmoid(label * logit)

        torch.testing.assert_close(loss, expected_loss / 4)

        loss.backward()
        self.assertTrue(torch.isfinite(image_features.grad).all().item())
        self.assertTrue(torch.isfinite(text_features.grad).all().item())

    def test_siglip_loss_without_logit_bias(self) -> None:
        criterion = SigLIPLoss()
        image_features = torch.randn(4, 8)
        text_features = torch.randn(4, 8)
        logit_scale = torch.tensor(10.0)

        loss = criterion(image_features, text_features, logit_scale)["contrastive_loss"]
        expected_loss = criterion(image_features, text_features, logit_scale, logit_bias=torch.zeros([]))

        torch.testing.assert_close(loss, expected_loss["contrastive_loss"])

    def test_siglip_loss_reduced_precision(self) -> None:
        criterion = SigLIPLoss()
        image_features = torch.randn(4, 8)
        text_features = torch.randn(4, 8)
        logit_scale = torch.tensor(10.0)
        logit_bias = torch.tensor(-10.0)

        loss = criterion(
            image_features.bfloat16(),
            text_features.bfloat16(),
            logit_scale.bfloat16(),
            logit_bias=logit_bias.bfloat16(),
        )["contrastive_loss"]
        expected_loss = criterion(
            image_features.bfloat16().float(), text_features.bfloat16().float(), logit_scale, logit_bias=logit_bias
        )["contrastive_loss"]

        # The logits are reduced in fp32
        self.assertEqual(loss.dtype, torch.float32)
        torch.testing.assert_close(loss, expected_loss, rtol=1e-2, atol=1e-2)

    def test_siglip_loss_unpaired_batch(self) -> None:
        criterion = SigLIPLoss()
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

    def test_coca_caption_loss_eos_mode(self) -> None:
        criterion = CoCaLoss(clip_loss_weight=0.0, text_mask_mode="eos", pad_token_id=0, eos_token_id=9)
        features = torch.rand(2, 8)
        logits = torch.rand(2, 5, 10)
        texts = torch.tensor([[1, 2, 0, 9, 0], [1, 3, 4, 5, 9]])

        caption_loss = criterion(features, features, logits, texts, torch.ones([]))["caption_loss"]
        expected_criterion = CaptionLoss(text_mask_mode="eos", pad_token_id=0, eos_token_id=9)

        torch.testing.assert_close(caption_loss, expected_criterion(logits, texts)["caption_loss"])
        self.assertTrue(
            torch.equal(criterion.caption_target_mask(texts), expected_criterion.caption_target_mask(texts))
        )

    def test_coca_caption_loss_label_smoothing(self) -> None:
        criterion = CoCaLoss(clip_loss_weight=0.0, pad_token_id=0, label_smoothing=0.1)
        features = torch.rand(2, 8)
        logits = torch.rand(2, 4, 6)
        texts = torch.tensor([[1, 2, 0, 0], [1, 3, 4, 0]])

        caption_loss = criterion(features, features, logits, texts, torch.ones([]))["caption_loss"]
        expected_caption_loss = F.cross_entropy(
            logits[:, :-1].permute(0, 2, 1),
            texts[:, 1:],
            ignore_index=0,
            label_smoothing=0.1,
        )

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

    def test_caption_loss_eos_mode(self) -> None:
        criterion = CaptionLoss(text_mask_mode="eos", pad_token_id=0, eos_token_id=9)
        logits = torch.rand(2, 6, 10)
        texts = torch.tensor([[1, 2, 0, 9, 0, 0], [1, 3, 4, 5, 9, 0]])

        losses = criterion(logits, texts)
        token_loss = F.cross_entropy(logits[:, :-1].permute(0, 2, 1), texts[:, 1:], reduction="none")

        # A real token sharing the pad id remains a target
        mask = torch.tensor([[True, True, True, False, False], [True, True, True, True, False]])
        expected_caption_loss = (token_loss * mask).sum() / mask.sum()

        self.assertTrue(torch.equal(criterion.caption_target_mask(texts), mask))
        torch.testing.assert_close(losses["caption_loss"], expected_caption_loss)

    def test_caption_target_mask(self) -> None:
        # The first EOS remains a target when PAD and EOS share an id
        criterion = CaptionLoss(text_mask_mode="eos", pad_token_id=9, eos_token_id=9)
        texts = torch.tensor([[1, 5, 6, 9, 9, 9]])
        mask = criterion.caption_target_mask(texts)
        self.assertTrue(torch.equal(mask, torch.tensor([[True, True, True, False, False]])))

        # The trailing OpenVision CLS token is excluded
        criterion = CaptionLoss(text_mask_mode="eos", pad_token_id=0, eos_token_id=2)
        texts = torch.tensor([[1, 5, 6, 2, 0, 0, 101]])
        mask = criterion.caption_target_mask(texts)
        self.assertTrue(torch.equal(mask, torch.tensor([[True, True, True, False, False, False]])))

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
