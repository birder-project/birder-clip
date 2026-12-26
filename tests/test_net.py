import copy
import json
import logging
import math
import unittest
from typing import Any

import torch
from birder.common.lib import env_bool
from birder.conf.settings import DEFAULT_NUM_CHANNELS
from parameterized import parameterized

from birder_clip.model_registry import registry
from birder_clip.net.base import BaseNet
from birder_clip.net.base import CaptionGeneratorMixin
from birder_clip.net.base import ZeroShotMixin

logging.disable(logging.CRITICAL)

TEST_IMAGE_SIZE = (64, 64)
TEST_CONTEXT_LENGTH = 8
TEST_EMBED_DIM = 384
TEST_EOS_TOKEN_ID = 9
TEST_VOCAB_SIZE = 10

CLIP_TEST_CASES = [
    # Image encoder, text encoder, text config
    ("convnext_v1_atto", "transformer_encoder_small", {"pool_type": "first"}),
    ("rope_vit_s32", "transformer_encoder_small", {"causal_mask": False, "pad_token_id": 0}),
    ("swin_transformer_v2_t", "transformer_encoder_small", {"pool_type": "last"}),
    ("vit_s16", "transformer_encoder_small", {}),
    ("vit_s16", "transformer_encoder_rope_ap", {"output_dim": TEST_EMBED_DIM}),
]

COCA_TEST_CASES = [
    # Image encoder, text encoder, text config
    ("regnet_y_200m", "transformer_encoder_small", {"pool_type": "last"}),
    ("focalnet_t_srf", "transformer_encoder_small", {"pool_type": "last"}),
    ("vit_s16", "transformer_encoder_small", {"pool_type": "last", "abs_pos_embed": False, "rope": True}),
]

MAMMUT_TEST_CASES = [
    # Image encoder
    ("regnet_y_200m",),
    ("vit_s16",),
]

OPENVISION_V2_TEST_CASES = [
    # Image encoder
    ("vit_s16",),
]

MOE_TEST_CASES = [
    # Network, image encoder, has auxiliary loss, expert loads size
    ("clip", "vit_vmoe_vs32_8e_2k_last2s2", True, (0, 0)),
    ("clip", "vit_moe_t16_4e1s1p_2k_last1o1", False, (1, 4)),
    ("coca", "rope_vit_vmoe_vs32_8e_2k_last2s2", True, (0, 0)),
    ("mammut", "vit_vmoe_vs32_8e_2k_last2s2", True, (0, 0)),
    ("openvision_v2", "vit_vmoe_vs32_8e_2k_last2s2", True, (0, 0)),
]


def _text_tokens(count: int) -> torch.Tensor:
    tokens = torch.tensor(
        [
            [1, 2, TEST_EOS_TOKEN_ID, 0, 0, 0, 0, 0],
            [1, 2, 5, 6, TEST_EOS_TOKEN_ID, 0, 0, 0],
            [1, 2, 5, 6, 7, 2, 4, TEST_EOS_TOKEN_ID],
        ]
    )

    return tokens[:count]


class TestBase(unittest.TestCase):
    def test_config_override_does_not_mutate_registered_config(self) -> None:
        class RegisteredNet(BaseNet):  # pylint: disable=abstract-method
            config = {"name": "registered", "nested": {"value": 1}}

        net = RegisteredNet(config={"name": "override"})
        net.config["nested"]["value"] = 2
        next_net = RegisteredNet()

        self.assertEqual(net.config["name"], "override")
        self.assertEqual(next_net.config["name"], "registered")
        self.assertEqual(next_net.config["nested"]["value"], 1)
        self.assertEqual(RegisteredNet.config["nested"]["value"], 1)

    def test_config_override_merges_nested_dicts(self) -> None:
        class RegisteredNet(BaseNet):  # pylint: disable=abstract-method
            config = {"name": "registered", "nested": {"value": 1, "other": 2}}

        net = RegisteredNet(config={"nested": {"value": 3}})

        self.assertEqual(net.config["name"], "registered")
        self.assertDictEqual(net.config["nested"], {"value": 3, "other": 2})
        self.assertDictEqual(RegisteredNet.config["nested"], {"value": 1, "other": 2})


class TestMoE(unittest.TestCase):
    @parameterized.expand(MOE_TEST_CASES)  # type: ignore[untyped-decorator]
    def test_moe_training_output(
        self, network: str, image_encoder: str, has_auxiliary_loss: bool, expert_loads_size: tuple[int, int]
    ) -> None:
        config: dict[str, Any] = {
            "image": {
                "network": image_encoder,
                "config": {"num_layers": 4, "num_heads": 3, "hidden_dim": 96, "mlp_dim": 192},
                "size": TEST_IMAGE_SIZE,
            },
            "tokenizer": "simple_tokenizer",
        }
        if network == "openvision_v2":
            config["decoder"] = {
                "network": "visual_causal_text_decoder",
                "config": {
                    "vocab_size": TEST_VOCAB_SIZE,
                    "hidden_dim": 96,
                    "num_heads": 3,
                    "num_layers": 1,
                    "mlp_dim": 192,
                },
                "context_length": TEST_CONTEXT_LENGTH,
            }
        elif network == "mammut":
            config["embed_dim"] = TEST_EMBED_DIM
            config["decoder"] = {
                "network": "dual_mode_decoder",
                "config": {
                    "vocab_size": TEST_VOCAB_SIZE,
                    "eos_token_id": TEST_EOS_TOKEN_ID,
                    "hidden_dim": TEST_EMBED_DIM,
                    "num_heads": 6,
                    "num_layers": 2,
                },
                "context_length": TEST_CONTEXT_LENGTH,
            }
        else:
            config["embed_dim"] = TEST_EMBED_DIM
            config["text"] = {
                "network": "transformer_encoder_small",
                "config": {
                    "vocab_size": TEST_VOCAB_SIZE,
                    "eos_token_id": TEST_EOS_TOKEN_ID,
                    "num_layers": 1,
                    "class_token": network == "coca",
                    "pad_token_id": 0,
                },
                "context_length": TEST_CONTEXT_LENGTH,
            }
            if network == "coca":
                config["decoder"] = {"network": "conditioned_decoder", "config": {"num_heads": 6, "num_layers": 1}}
                config["visual_pool"] = {"num_heads": 6, "latent_len": 8}

        batch_size = 8
        n = registry.net_factory(network, config=config)
        images = torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE))
        texts = _text_tokens(1).expand(batch_size, -1)
        output, moe_training_output = n(images, texts, return_features=True, return_moe_training_output=True)

        features = output["image_features"] if network == "clip" else output["logits"]
        self.assertTrue(torch.isfinite(features).all().item())
        for value in moe_training_output.values():
            self.assertTrue(torch.isfinite(value).all().item())

        self.assertEqual(moe_training_output["auxiliary_loss"].ndim, 0)
        self.assertEqual(moe_training_output["auxiliary_loss"].requires_grad, has_auxiliary_loss)
        self.assertEqual(moe_training_output["expert_loads"].size(), expert_loads_size)
        if moe_training_output["expert_loads"].numel() > 0:
            seq_len = (TEST_IMAGE_SIZE[0] // n.image_encoder.max_stride) * (
                TEST_IMAGE_SIZE[1] // n.image_encoder.max_stride
            )
            self.assertEqual(moe_training_output["expert_loads"].sum(), batch_size * seq_len * 2)  # Top-2 routing

        (features.sum() + moe_training_output["auxiliary_loss"]).backward()
        router_grads = [param.grad for name, param in n.image_encoder.named_parameters() if "router.gate" in name]
        self.assertGreater(len(router_grads), 0)
        for router_grad in router_grads:
            self.assertIsNotNone(router_grad)
            self.assertTrue(torch.isfinite(router_grad).all().item())


class TestCLIP(unittest.TestCase):
    @parameterized.expand(CLIP_TEST_CASES)  # type: ignore[untyped-decorator]
    def test_net(self, image_encoder: str, text_encoder: str, text_config: dict[str, Any]) -> None:
        batch_size = 2
        n = registry.net_factory(
            "clip",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "text": {
                    "network": text_encoder,
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        **text_config,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )
        size = TEST_IMAGE_SIZE

        self.assertEqual(n.embedding_size, TEST_EMBED_DIM)
        self.assertEqual(n.tokenizer_name, "simple_tokenizer")

        # Ensure config is serializable
        _ = json.dumps(n.config)

        # Test network
        image = torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size))
        text = _text_tokens(batch_size)
        logits = n(image, text)

        self.assertEqual(logits.numel(), batch_size * batch_size)
        self.assertFalse(torch.isnan(logits).any())

        # Non-equal batch size
        logits = n(torch.rand((1, DEFAULT_NUM_CHANNELS, *size)), _text_tokens(3))

        self.assertSequenceEqual(logits.shape, (1, 3))
        self.assertFalse(torch.isnan(logits).any())

        n.eval()
        with torch.inference_mode():
            image_features = n.encode_image(image)
            text_features = n.encode_text(text)
            logits = n(image, text)
            out = n(image, text, return_features=True)

        n.train()

        self.assertSequenceEqual(image_features.shape, (batch_size, TEST_EMBED_DIM))
        self.assertSequenceEqual(text_features.shape, (batch_size, TEST_EMBED_DIM))
        self.assertFalse(torch.isnan(image_features).any())
        self.assertFalse(torch.isnan(text_features).any())

        self.assertSetEqual(set(out.keys()), {"image_features", "text_features", "logit_scale", "logit_bias"})
        image_features = out["image_features"]
        text_features = out["text_features"]
        logit_scale = out["logit_scale"]

        self.assertSequenceEqual(image_features.shape, (batch_size, TEST_EMBED_DIM))
        self.assertSequenceEqual(text_features.shape, (batch_size, TEST_EMBED_DIM))
        self.assertEqual(logit_scale.ndim, 1)
        self.assertIsNone(out["logit_bias"])
        self.assertFalse(torch.isnan(image_features).any())
        self.assertFalse(torch.isnan(text_features).any())
        torch.testing.assert_close(n.forward_logits(image_features, text_features), logits)

        # Adjust size
        size = (n.image_encoder.size[0] + 32, n.image_encoder.size[1] + 32)
        n.adjust_image_size(size)
        logits = n(torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size)), text)

        self.assertEqual(logits.numel(), batch_size * batch_size)
        self.assertFalse(torch.isnan(logits).any())

        # Adjust context length
        context_length = 10
        n.adjust_context_length(context_length)
        text = torch.tensor(
            [
                [1, 2, TEST_EOS_TOKEN_ID, 0, 0, 0, 0, 0, 0, 0],
                [1, 2, 5, 6, TEST_EOS_TOKEN_ID, 0, 0, 0, 0, 0],
            ]
        )
        logits = n(torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size)), text)

        self.assertSequenceEqual(logits.shape, (batch_size, batch_size))
        self.assertFalse(torch.isnan(logits).any())

        # Ensure model is copyable
        n_copy = copy.deepcopy(n)
        self.assertIsNotNone(n_copy)

    @parameterized.expand(CLIP_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_net_meta(self, image_encoder: str, text_encoder: str, text_config: dict[str, Any]) -> None:
        with torch.device("meta"):
            meta_net = registry.net_factory(
                "clip",
                config={
                    "image": {
                        "network": image_encoder,
                        "input_channels": DEFAULT_NUM_CHANNELS,
                        "size": TEST_IMAGE_SIZE,
                    },
                    "text": {
                        "network": text_encoder,
                        "config": {
                            "vocab_size": TEST_VOCAB_SIZE,
                            "eos_token_id": TEST_EOS_TOKEN_ID,
                            **text_config,
                        },
                        "context_length": TEST_CONTEXT_LENGTH,
                    },
                    "embed_dim": TEST_EMBED_DIM,
                    "tokenizer": "simple_tokenizer",
                },
            )

        non_meta_tensors = [
            f"parameter '{name}': {parameter.device}"
            for name, parameter in meta_net.named_parameters()
            if parameter.is_meta is False
        ]
        non_meta_tensors.extend(
            f"buffer '{name}': {buffer.device}" for name, buffer in meta_net.named_buffers() if buffer.is_meta is False
        )
        self.assertListEqual(non_meta_tensors, [])

    def test_logit_init(self) -> None:
        config = {
            "image": {
                "network": "vit_s16",
                "input_channels": DEFAULT_NUM_CHANNELS,
                "size": TEST_IMAGE_SIZE,
            },
            "text": {
                "network": "transformer_encoder_small",
                "config": {
                    "vocab_size": TEST_VOCAB_SIZE,
                    "eos_token_id": TEST_EOS_TOKEN_ID,
                },
                "context_length": TEST_CONTEXT_LENGTH,
            },
            "embed_dim": TEST_EMBED_DIM,
            "tokenizer": "simple_tokenizer",
        }

        n = registry.net_factory("clip", config=config)
        torch.testing.assert_close(n.logit_scale, torch.tensor([math.log(1 / 0.07)]))
        self.assertIsNone(n.logit_bias)

        # SigLIP initialization
        n = registry.net_factory("siglip", config=config)
        torch.testing.assert_close(n.logit_scale, torch.tensor([math.log(10.0)]))
        torch.testing.assert_close(n.logit_bias, torch.tensor([-10.0]))

        # An explicit initialization overrides the default
        n = registry.net_factory("siglip", config={**config, "init_logit_scale": 0.0, "init_logit_bias": 0.0})
        torch.testing.assert_close(n.logit_scale, torch.tensor([0.0]))
        torch.testing.assert_close(n.logit_bias, torch.tensor([0.0]))

    @parameterized.expand(CLIP_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_net_backward(self, image_encoder: str, text_encoder: str, text_config: dict[str, Any]) -> None:
        batch_size = 2
        n = registry.net_factory(
            "clip",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "text": {
                    "network": text_encoder,
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        **text_config,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )

        logits = n(torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE)), _text_tokens(batch_size))

        loss = logits.sum()
        loss.backward()
        for name, param in n.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"missing grad for {name}")
            self.assertTrue(torch.isfinite(param.grad).all().item(), msg=f"non-finite grad for {name}")

    @parameterized.expand(CLIP_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_grad_checkpointing(self, image_encoder: str, text_encoder: str, text_config: dict[str, Any]) -> None:
        batch_size = 1
        n = registry.net_factory(
            "clip",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "text": {
                    "network": text_encoder,
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        **text_config,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )
        image = torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE))
        text = _text_tokens(batch_size)

        n.eval()
        with torch.no_grad():
            expected = n(image, text)

        n.set_grad_checkpointing(segments=4)
        out = n(image, text)

        # Verify forward with checkpointing
        self.assertEqual(out.size(), expected.size())
        self.assertTrue(torch.allclose(out, expected))
        self.assertEqual(out.numel(), batch_size * batch_size)
        self.assertTrue(torch.isfinite(out).all().item())

        # Check grads
        loss = out.sum()
        loss.backward()
        for name, param in n.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"missing grad for {name}")
            self.assertTrue(torch.isfinite(param.grad).all().item(), msg=f"non-finite grad for {name}")

    @parameterized.expand(CLIP_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_net_pt2(self, image_encoder: str, text_encoder: str, text_config: dict[str, Any]) -> None:
        n = registry.net_factory(
            "clip",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "text": {
                    "network": text_encoder,
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        **text_config,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )
        n.eval()

        image_batch_dim = torch.export.Dim("image_batch")
        text_batch_dim = torch.export.Dim("text_batch")
        with torch.no_grad():
            torch.export.export(
                n,
                (torch.randn(2, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE), _text_tokens(2)),
                dynamic_shapes={
                    "image": {0: image_batch_dim},
                    "text": {0: text_batch_dim},
                },
            )


class TestCoCa(unittest.TestCase):
    @parameterized.expand(COCA_TEST_CASES)  # type: ignore[untyped-decorator]
    def test_net(self, image_encoder: str, text_encoder: str, text_config: dict[str, Any]) -> None:
        batch_size = 2
        n = registry.net_factory(
            "coca",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "text": {
                    "network": text_encoder,
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        "class_token": True,
                        "norm_after_pool": True,
                        "pad_token_id": 0,
                        **text_config,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "decoder": {
                    "network": "conditioned_decoder",
                    "config": {
                        "num_heads": 6,
                        "num_layers": 2,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "visual_pool": {
                    "num_heads": 6,
                    "latent_len": 8,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )
        size = TEST_IMAGE_SIZE

        self.assertEqual(n.embedding_size, TEST_EMBED_DIM)
        self.assertEqual(n.tokenizer_name, "simple_tokenizer")

        # Ensure config is serializable
        _ = json.dumps(n.config)

        # Test network
        image = torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size))
        text = _text_tokens(batch_size)
        logits = n(image, text)

        self.assertEqual(logits.numel(), batch_size * batch_size)
        self.assertFalse(torch.isnan(logits).any())

        # Non-equal batch size
        logits = n(torch.rand((1, DEFAULT_NUM_CHANNELS, *size)), _text_tokens(3))

        self.assertSequenceEqual(logits.shape, (1, 3))
        self.assertFalse(torch.isnan(logits).any())

        n.eval()
        with torch.inference_mode():
            image_features = n.encode_image(image)
            text_features = n.encode_text(text)
            logits = n(image, text)
            out = n(image, text, return_features=True)

        n.train()

        self.assertSequenceEqual(image_features.shape, (batch_size, TEST_EMBED_DIM))
        self.assertSequenceEqual(text_features.shape, (batch_size, TEST_EMBED_DIM))
        self.assertFalse(torch.isnan(image_features).any())
        self.assertFalse(torch.isnan(text_features).any())

        self.assertSetEqual(set(out.keys()), {"image_features", "text_features", "logits", "logit_scale", "logit_bias"})
        image_features = out["image_features"]
        text_features = out["text_features"]
        decoder_logits = out["logits"]
        logit_scale = out["logit_scale"]

        self.assertSequenceEqual(image_features.shape, (batch_size, TEST_EMBED_DIM))
        self.assertSequenceEqual(text_features.shape, (batch_size, TEST_EMBED_DIM))
        self.assertSequenceEqual(decoder_logits.shape, (batch_size, TEST_CONTEXT_LENGTH, TEST_VOCAB_SIZE))
        self.assertEqual(logit_scale.ndim, 1)
        self.assertIsNone(out["logit_bias"])
        self.assertFalse(torch.isnan(image_features).any())
        self.assertFalse(torch.isnan(text_features).any())
        self.assertFalse(torch.isnan(decoder_logits).any())
        torch.testing.assert_close(n.forward_logits(image_features, text_features), logits)

        # Adjust size
        size = (n.image_encoder.size[0] + 32, n.image_encoder.size[1] + 32)
        n.adjust_image_size(size)
        logits = n(torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size)), text)

        self.assertEqual(logits.numel(), batch_size * batch_size)
        self.assertFalse(torch.isnan(logits).any())

        # Adjust context length
        context_length = 10
        n.adjust_context_length(context_length)
        text = torch.tensor(
            [
                [1, 2, TEST_EOS_TOKEN_ID, 0, 0, 0, 0, 0, 0, 0],
                [1, 2, 5, 6, TEST_EOS_TOKEN_ID, 0, 0, 0, 0, 0],
            ]
        )
        out = n(torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size)), text, return_features=True)

        self.assertSequenceEqual(out["image_features"].shape, (batch_size, TEST_EMBED_DIM))
        self.assertSequenceEqual(out["text_features"].shape, (batch_size, TEST_EMBED_DIM))
        self.assertSequenceEqual(out["logits"].shape, (batch_size, context_length, TEST_VOCAB_SIZE))
        self.assertFalse(torch.isnan(out["logits"]).any())

        # Ensure model is copyable
        n_copy = copy.deepcopy(n)
        self.assertIsNotNone(n_copy)

    @parameterized.expand(COCA_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_net_meta(self, image_encoder: str, text_encoder: str, text_config: dict[str, Any]) -> None:
        with torch.device("meta"):
            meta_net = registry.net_factory(
                "coca",
                config={
                    "image": {
                        "network": image_encoder,
                        "input_channels": DEFAULT_NUM_CHANNELS,
                        "size": TEST_IMAGE_SIZE,
                    },
                    "text": {
                        "network": text_encoder,
                        "config": {
                            "vocab_size": TEST_VOCAB_SIZE,
                            "eos_token_id": TEST_EOS_TOKEN_ID,
                            "class_token": True,
                            "norm_after_pool": True,
                            "pad_token_id": 0,
                            **text_config,
                        },
                        "context_length": TEST_CONTEXT_LENGTH,
                    },
                    "decoder": {
                        "network": "conditioned_decoder",
                        "config": {
                            "num_heads": 6,
                            "num_layers": 2,
                        },
                        "context_length": TEST_CONTEXT_LENGTH,
                    },
                    "visual_pool": {
                        "num_heads": 6,
                        "latent_len": 8,
                    },
                    "embed_dim": TEST_EMBED_DIM,
                    "tokenizer": "simple_tokenizer",
                },
            )

        non_meta_tensors = [
            f"parameter '{name}': {parameter.device}"
            for name, parameter in meta_net.named_parameters()
            if parameter.is_meta is False
        ]
        non_meta_tensors.extend(
            f"buffer '{name}': {buffer.device}" for name, buffer in meta_net.named_buffers() if buffer.is_meta is False
        )
        self.assertListEqual(non_meta_tensors, [])

    def test_freeze_contrastive(self) -> None:
        batch_size = 2
        n = registry.net_factory(
            "coca",
            config={
                "image": {
                    "network": "vit_s16",
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "text": {
                    "network": "transformer_encoder_small",
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        "class_token": True,
                        "norm_after_pool": True,
                        "pad_token_id": 0,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "decoder": {
                    "network": "conditioned_decoder",
                    "config": {
                        "num_heads": 6,
                        "num_layers": 2,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "visual_pool": {
                    "num_heads": 6,
                    "latent_len": 8,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )
        n.freeze_contrastive()

        out = n(
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE)),
            _text_tokens(batch_size),
            return_features=True,
        )

        out["logits"].sum().backward()
        for name, param in n.named_parameters():
            if param.requires_grad is True:
                self.assertIsNotNone(param.grad, msg=f"missing grad for {name}")

        self.assertFalse(n.logit_scale.requires_grad)

    def test_text_mask_mode(self) -> None:
        config: dict[str, Any] = {
            "image": {
                "network": "vit_s16",
                "input_channels": DEFAULT_NUM_CHANNELS,
                "size": TEST_IMAGE_SIZE,
            },
            "text": {
                "network": "transformer_encoder_small",
                "config": {
                    "vocab_size": TEST_VOCAB_SIZE,
                    "eos_token_id": TEST_EOS_TOKEN_ID,
                    "class_token": True,
                    "norm_after_pool": True,
                    "pad_token_id": 0,
                },
                "context_length": TEST_CONTEXT_LENGTH,
            },
            "decoder": {
                "network": "conditioned_decoder",
                "config": {
                    "num_heads": 6,
                    "num_layers": 2,
                },
                "context_length": TEST_CONTEXT_LENGTH,
            },
            "visual_pool": {
                "num_heads": 6,
                "latent_len": 8,
            },
            "embed_dim": TEST_EMBED_DIM,
            "tokenizer": "simple_tokenizer",
        }
        n = registry.net_factory("coca", config=config)
        self.assertEqual(n.text_encoder.text_mask_mode, "eos")  # type: ignore[union-attr]

        # The default survives reconstruction from the model config
        n = registry.net_factory("coca", config=n.config)
        self.assertEqual(n.text_encoder.text_mask_mode, "eos")  # type: ignore[union-attr]

        # Legacy semantics, the legacy attention mask compares against the pad id
        n = registry.net_factory("openclip_legacy_coca", config=config)
        self.assertEqual(n.text_encoder.text_mask_mode, "pad")  # type: ignore[union-attr]

        # An explicit mode overrides the default
        config["text"]["config"]["text_mask_mode"] = "pad"
        n = registry.net_factory("coca", config=config)
        self.assertEqual(n.text_encoder.text_mask_mode, "pad")  # type: ignore[union-attr]

    @parameterized.expand(COCA_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_generate(self, image_encoder: str, text_encoder: str, text_config: dict[str, Any]) -> None:
        batch_size = 2
        n = registry.net_factory(
            "coca",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "text": {
                    "network": text_encoder,
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        "class_token": True,
                        "norm_after_pool": True,
                        "pad_token_id": 0,
                        **text_config,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "decoder": {
                    "network": "conditioned_decoder",
                    "config": {
                        "num_heads": 6,
                        "num_layers": 2,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "visual_pool": {
                    "num_heads": 6,
                    "latent_len": 8,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )

        image = torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE))
        prompt = torch.ones((batch_size, 1), dtype=torch.long)
        generated = n.generate(
            image,
            start_token_id=1,
            max_new_tokens=1,
            eos_token_id=TEST_EOS_TOKEN_ID,
            pad_token_id=0,
        )
        beam_generated = n.generate(
            image[:1],
            prompt[:1],
            max_new_tokens=1,
            num_beams=2,
            eos_token_id=TEST_EOS_TOKEN_ID,
            pad_token_id=0,
        )

        self.assertEqual(generated.dtype, torch.long)
        self.assertSequenceEqual(generated.shape, (batch_size, 2))
        self.assertSequenceEqual(beam_generated.shape, (1, 2))

    @parameterized.expand(COCA_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_net_backward(self, image_encoder: str, text_encoder: str, text_config: dict[str, Any]) -> None:
        batch_size = 2
        n = registry.net_factory(
            "coca",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "text": {
                    "network": text_encoder,
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        "class_token": True,
                        "norm_after_pool": True,
                        "pad_token_id": 0,
                        **text_config,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "decoder": {
                    "network": "conditioned_decoder",
                    "config": {
                        "num_heads": 6,
                        "num_layers": 2,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "visual_pool": {
                    "num_heads": 6,
                    "latent_len": 8,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )

        out = n(
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE)),
            _text_tokens(batch_size),
            return_features=True,
        )

        loss = n.forward_logits(out["image_features"], out["text_features"]).sum() + out["logits"].sum()
        loss.backward()
        for name, param in n.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"missing grad for {name}")
            self.assertTrue(torch.isfinite(param.grad).all().item(), msg=f"non-finite grad for {name}")

    @parameterized.expand(COCA_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_grad_checkpointing(self, image_encoder: str, text_encoder: str, text_config: dict[str, Any]) -> None:
        batch_size = 1
        n = registry.net_factory(
            "coca",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "text": {
                    "network": text_encoder,
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        "class_token": True,
                        "norm_after_pool": True,
                        "pad_token_id": 0,
                        **text_config,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "decoder": {
                    "network": "conditioned_decoder",
                    "config": {
                        "num_heads": 6,
                        "num_layers": 2,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "visual_pool": {
                    "num_heads": 6,
                    "latent_len": 8,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )
        image = torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE))
        text = _text_tokens(batch_size)

        n.eval()
        with torch.no_grad():
            expected = n(image, text, return_features=True)

        n.set_grad_checkpointing(segments=4)
        out = n(image, text, return_features=True)

        # Verify forward with checkpointing
        torch.testing.assert_close(out["image_features"], expected["image_features"])
        torch.testing.assert_close(out["text_features"], expected["text_features"])
        torch.testing.assert_close(out["logits"], expected["logits"])
        self.assertTrue(torch.isfinite(out["image_features"]).all().item())
        self.assertTrue(torch.isfinite(out["text_features"]).all().item())
        self.assertTrue(torch.isfinite(out["logits"]).all().item())

        # Check grads
        loss = n.forward_logits(out["image_features"], out["text_features"]).sum() + out["logits"].sum()
        loss.backward()
        for name, param in n.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"missing grad for {name}")
            self.assertTrue(torch.isfinite(param.grad).all().item(), msg=f"non-finite grad for {name}")

    @parameterized.expand(COCA_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_net_pt2(self, image_encoder: str, text_encoder: str, text_config: dict[str, Any]) -> None:
        n = registry.net_factory(
            "coca",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "text": {
                    "network": text_encoder,
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        "class_token": True,
                        "norm_after_pool": True,
                        "pad_token_id": 0,
                        **text_config,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "decoder": {
                    "network": "conditioned_decoder",
                    "config": {
                        "num_heads": 6,
                        "num_layers": 2,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "visual_pool": {
                    "num_heads": 6,
                    "latent_len": 8,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )
        n.eval()

        image_batch_dim = torch.export.Dim("image_batch")
        text_batch_dim = torch.export.Dim("text_batch")
        with torch.no_grad():
            torch.export.export(
                n,
                (torch.randn(2, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE), _text_tokens(2)),
                dynamic_shapes={
                    "image": {0: image_batch_dim},
                    "text": {0: text_batch_dim},
                },
            )


class TestMaMMUT(unittest.TestCase):
    @parameterized.expand(MAMMUT_TEST_CASES)  # type: ignore[untyped-decorator]
    def test_net(self, image_encoder: str) -> None:
        batch_size = 2
        n = registry.net_factory(
            "mammut",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "decoder": {
                    "network": "dual_mode_decoder",
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        "hidden_dim": TEST_EMBED_DIM,
                        "num_heads": 6,
                        "num_layers": 2,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )
        size = TEST_IMAGE_SIZE

        self.assertEqual(n.embedding_size, TEST_EMBED_DIM)
        self.assertEqual(n.tokenizer_name, "simple_tokenizer")
        self.assertIsNone(n.text_encoder)

        # Ensure config is serializable
        _ = json.dumps(n.config)

        # Test network
        image = torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size))
        text = _text_tokens(batch_size)
        logits = n(image, text)

        self.assertEqual(logits.numel(), batch_size * batch_size)
        self.assertFalse(torch.isnan(logits).any())

        # Non-equal batch size
        logits = n(torch.rand((1, DEFAULT_NUM_CHANNELS, *size)), _text_tokens(3))

        self.assertSequenceEqual(logits.shape, (1, 3))
        self.assertFalse(torch.isnan(logits).any())

        n.eval()
        with torch.inference_mode():
            image_features = n.encode_image(image)
            text_features = n.encode_text(text)
            logits = n(image, text)
            out = n(image, text, return_features=True)
            caption_logits = n.forward_caption_logits(image, text)

        n.train()

        self.assertSequenceEqual(image_features.shape, (batch_size, TEST_EMBED_DIM))
        self.assertSequenceEqual(text_features.shape, (batch_size, TEST_EMBED_DIM))
        self.assertFalse(torch.isnan(image_features).any())
        self.assertFalse(torch.isnan(text_features).any())

        self.assertSetEqual(set(out.keys()), {"image_features", "text_features", "logits", "logit_scale", "logit_bias"})
        image_features = out["image_features"]
        text_features = out["text_features"]
        decoder_logits = out["logits"]
        logit_scale = out["logit_scale"]

        self.assertSequenceEqual(image_features.shape, (batch_size, TEST_EMBED_DIM))
        self.assertSequenceEqual(text_features.shape, (batch_size, TEST_EMBED_DIM))
        self.assertSequenceEqual(decoder_logits.shape, (batch_size, TEST_CONTEXT_LENGTH, TEST_VOCAB_SIZE))
        self.assertEqual(logit_scale.ndim, 1)
        self.assertIsNone(out["logit_bias"])
        self.assertFalse(torch.isnan(image_features).any())
        self.assertFalse(torch.isnan(text_features).any())
        self.assertFalse(torch.isnan(decoder_logits).any())
        torch.testing.assert_close(n.forward_logits(image_features, text_features), logits)
        torch.testing.assert_close(caption_logits, decoder_logits)

        # Adjust size
        size = (n.image_encoder.size[0] + 32, n.image_encoder.size[1] + 32)
        n.adjust_image_size(size)
        logits = n(torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size)), text)

        self.assertEqual(logits.numel(), batch_size * batch_size)
        self.assertFalse(torch.isnan(logits).any())

        # Adjust context length
        context_length = 10
        n.adjust_context_length(context_length)
        text = torch.tensor(
            [
                [1, 2, TEST_EOS_TOKEN_ID, 0, 0, 0, 0, 0, 0, 0],
                [1, 2, 5, 6, TEST_EOS_TOKEN_ID, 0, 0, 0, 0, 0],
            ]
        )
        out = n(torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size)), text, return_features=True)

        self.assertSequenceEqual(out["image_features"].shape, (batch_size, TEST_EMBED_DIM))
        self.assertSequenceEqual(out["text_features"].shape, (batch_size, TEST_EMBED_DIM))
        self.assertSequenceEqual(out["logits"].shape, (batch_size, context_length, TEST_VOCAB_SIZE))
        self.assertFalse(torch.isnan(out["logits"]).any())

        # Ensure model is copyable
        n_copy = copy.deepcopy(n)
        self.assertIsNotNone(n_copy)

    @parameterized.expand(MAMMUT_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_net_meta(self, image_encoder: str) -> None:
        with torch.device("meta"):
            meta_net = registry.net_factory(
                "mammut",
                config={
                    "image": {
                        "network": image_encoder,
                        "input_channels": DEFAULT_NUM_CHANNELS,
                        "size": TEST_IMAGE_SIZE,
                    },
                    "decoder": {
                        "network": "dual_mode_decoder",
                        "config": {
                            "vocab_size": TEST_VOCAB_SIZE,
                            "eos_token_id": TEST_EOS_TOKEN_ID,
                            "hidden_dim": TEST_EMBED_DIM,
                            "num_heads": 6,
                            "num_layers": 2,
                        },
                        "context_length": TEST_CONTEXT_LENGTH,
                    },
                    "embed_dim": TEST_EMBED_DIM,
                    "tokenizer": "simple_tokenizer",
                },
            )

        non_meta_tensors = [
            f"parameter '{name}': {parameter.device}"
            for name, parameter in meta_net.named_parameters()
            if parameter.is_meta is False
        ]
        non_meta_tensors.extend(
            f"buffer '{name}': {buffer.device}" for name, buffer in meta_net.named_buffers() if buffer.is_meta is False
        )
        self.assertListEqual(non_meta_tensors, [])

    def test_naflex(self) -> None:
        batch_size = 2
        n = registry.net_factory(
            "mammut",
            config={
                "image": {
                    "network": "naflex_vit_s16",
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "decoder": {
                    "network": "dual_mode_decoder",
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        "hidden_dim": TEST_EMBED_DIM,
                        "num_heads": 6,
                        "num_layers": 2,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )
        n.eval()

        # A 2x2 patch grid and a 1x2 patch grid padded to the same sequence length (random padding values)
        patch_dim = DEFAULT_NUM_CHANNELS * n.image_encoder.stem_stride**2
        patches = torch.rand((batch_size, 4, patch_dim))
        grid_sizes = torch.tensor([[2, 2], [1, 2]])
        valid_mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
        text = _text_tokens(batch_size)

        with torch.inference_mode():
            out = n(patches, text, return_features=True, grid_sizes=grid_sizes, valid_mask=valid_mask)
            single_out = n(
                patches[1:, :2],
                text[1:],
                return_features=True,
                grid_sizes=grid_sizes[1:],
                valid_mask=valid_mask[1:, :2],
            )

        self.assertSequenceEqual(out["image_features"].shape, (batch_size, TEST_EMBED_DIM))
        self.assertSequenceEqual(out["logits"].shape, (batch_size, TEST_CONTEXT_LENGTH, TEST_VOCAB_SIZE))

        # Padding is masked out of the image pooling and the caption cross-attention
        torch.testing.assert_close(out["image_features"][1:], single_out["image_features"])
        torch.testing.assert_close(out["logits"][1:], single_out["logits"])

    def test_freeze_contrastive(self) -> None:
        batch_size = 2
        n = registry.net_factory(
            "mammut",
            config={
                "image": {
                    "network": "vit_s16",
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "decoder": {
                    "network": "dual_mode_decoder",
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        "hidden_dim": TEST_EMBED_DIM,
                        "num_heads": 6,
                        "num_layers": 2,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )
        n.freeze_contrastive()

        out = n(
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE)),
            _text_tokens(batch_size),
            return_features=True,
        )

        out["logits"].sum().backward()
        for name, param in n.named_parameters():
            if param.requires_grad is True:
                self.assertIsNotNone(param.grad, msg=f"missing grad for {name}")

        self.assertFalse(n.logit_scale.requires_grad)

    def test_text_mask_mode(self) -> None:
        config = {
            "image": {
                "network": "vit_s16",
                "input_channels": DEFAULT_NUM_CHANNELS,
                "size": TEST_IMAGE_SIZE,
            },
            "decoder": {
                "network": "dual_mode_decoder",
                "config": {
                    "vocab_size": TEST_VOCAB_SIZE,
                    "eos_token_id": TEST_EOS_TOKEN_ID,
                    "hidden_dim": TEST_EMBED_DIM,
                    "num_heads": 6,
                    "num_layers": 2,
                },
                "context_length": TEST_CONTEXT_LENGTH,
            },
            "embed_dim": TEST_EMBED_DIM,
            "tokenizer": "simple_tokenizer",
        }
        n = registry.net_factory("mammut", config=config)
        self.assertEqual(n.text_decoder.text_mask_mode, "eos")  # type: ignore[union-attr]

        # The default survives reconstruction from the model config
        n = registry.net_factory("mammut", config=n.config)
        self.assertEqual(n.text_decoder.text_mask_mode, "eos")  # type: ignore[union-attr]

        # Legacy semantics, no text masking
        n = registry.net_factory("openclip_legacy_mammut", config=config)
        self.assertIsNone(n.text_decoder._valid_mask(_text_tokens(3)))  # type: ignore[union-attr]

    @parameterized.expand(MAMMUT_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_generate(self, image_encoder: str) -> None:
        batch_size = 2
        n = registry.net_factory(
            "mammut",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "decoder": {
                    "network": "dual_mode_decoder",
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        "hidden_dim": TEST_EMBED_DIM,
                        "num_heads": 6,
                        "num_layers": 2,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )

        image = torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE))
        prompt = torch.ones((batch_size, 1), dtype=torch.long)
        generated = n.generate(
            image,
            start_token_id=1,
            max_new_tokens=1,
            eos_token_id=TEST_EOS_TOKEN_ID,
            pad_token_id=0,
        )
        beam_generated = n.generate(
            image[:1],
            prompt[:1],
            max_new_tokens=1,
            num_beams=2,
            eos_token_id=TEST_EOS_TOKEN_ID,
            pad_token_id=0,
        )

        self.assertEqual(generated.dtype, torch.long)
        self.assertSequenceEqual(generated.shape, (batch_size, 2))
        self.assertSequenceEqual(beam_generated.shape, (1, 2))

    @parameterized.expand(MAMMUT_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_net_backward(self, image_encoder: str) -> None:
        batch_size = 2
        n = registry.net_factory(
            "mammut",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "decoder": {
                    "network": "dual_mode_decoder",
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        "hidden_dim": TEST_EMBED_DIM,
                        "num_heads": 6,
                        "num_layers": 2,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )

        out = n(
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE)),
            _text_tokens(batch_size),
            return_features=True,
        )

        loss = n.forward_logits(out["image_features"], out["text_features"]).sum() + out["logits"].sum()
        loss.backward()
        for name, param in n.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"missing grad for {name}")
            self.assertTrue(torch.isfinite(param.grad).all().item(), msg=f"non-finite grad for {name}")

    @parameterized.expand(MAMMUT_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_grad_checkpointing(self, image_encoder: str) -> None:
        batch_size = 1
        n = registry.net_factory(
            "mammut",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "decoder": {
                    "network": "dual_mode_decoder",
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        "hidden_dim": TEST_EMBED_DIM,
                        "num_heads": 6,
                        "num_layers": 2,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )
        image = torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE))
        text = _text_tokens(batch_size)

        n.eval()
        with torch.no_grad():
            expected = n(image, text, return_features=True)

        n.set_grad_checkpointing(segments=4)
        out = n(image, text, return_features=True)

        # Verify forward with checkpointing
        torch.testing.assert_close(out["image_features"], expected["image_features"])
        torch.testing.assert_close(out["text_features"], expected["text_features"])
        torch.testing.assert_close(out["logits"], expected["logits"])
        self.assertTrue(torch.isfinite(out["image_features"]).all().item())
        self.assertTrue(torch.isfinite(out["text_features"]).all().item())
        self.assertTrue(torch.isfinite(out["logits"]).all().item())

        # Check grads
        loss = n.forward_logits(out["image_features"], out["text_features"]).sum() + out["logits"].sum()
        loss.backward()
        for name, param in n.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"missing grad for {name}")
            self.assertTrue(torch.isfinite(param.grad).all().item(), msg=f"non-finite grad for {name}")

    @parameterized.expand(MAMMUT_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_net_pt2(self, image_encoder: str) -> None:
        n = registry.net_factory(
            "mammut",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "decoder": {
                    "network": "dual_mode_decoder",
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "eos_token_id": TEST_EOS_TOKEN_ID,
                        "hidden_dim": TEST_EMBED_DIM,
                        "num_heads": 6,
                        "num_layers": 2,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "embed_dim": TEST_EMBED_DIM,
                "tokenizer": "simple_tokenizer",
            },
        )
        n.eval()

        image_batch_dim = torch.export.Dim("image_batch")
        text_batch_dim = torch.export.Dim("text_batch")
        with torch.no_grad():
            torch.export.export(
                n,
                (torch.randn(2, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE), _text_tokens(2)),
                dynamic_shapes={
                    "image": {0: image_batch_dim},
                    "text": {0: text_batch_dim},
                },
            )


class TestOpenVisionV2(unittest.TestCase):
    @parameterized.expand(OPENVISION_V2_TEST_CASES)  # type: ignore[untyped-decorator]
    def test_net(self, image_encoder: str) -> None:
        batch_size = 2
        n = registry.net_factory(
            "openvision_v2",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "decoder": {
                    "network": "visual_causal_text_decoder",
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "hidden_dim": 192,
                        "num_heads": 3,
                        "num_layers": 2,
                        "mlp_dim": 768,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "keep_ratio": 1.0,
                "tokenizer": "simple_tokenizer",
            },
        )
        size = TEST_IMAGE_SIZE

        self.assertIsInstance(n, CaptionGeneratorMixin)
        self.assertNotIsInstance(n, ZeroShotMixin)
        self.assertIsNone(n.text_encoder)
        self.assertIsNotNone(n.text_decoder)
        self.assertEqual(n.embedding_size, n.text_decoder.hidden_dim)  # type: ignore[union-attr]
        self.assertEqual(n.tokenizer_name, "simple_tokenizer")

        # Ensure config is serializable
        _ = json.dumps(n.config)

        # Test network
        image = torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size))
        text = _text_tokens(batch_size)
        logits = n(image, text)

        self.assertSequenceEqual(logits.shape, (batch_size, TEST_CONTEXT_LENGTH - 1, TEST_VOCAB_SIZE))
        self.assertFalse(torch.isnan(logits).any())

        n.eval()
        with torch.inference_mode():
            eval_logits = n(image, text)
            caption_logits = n.forward_caption_logits(image, text)
            out = n(image, text, return_features=True)

        n.train()

        torch.testing.assert_close(caption_logits, eval_logits)
        self.assertSetEqual(set(out.keys()), {"features", "logits"})
        self.assertSequenceEqual(out["features"].shape, (batch_size, TEST_CONTEXT_LENGTH - 1, n.embedding_size))
        self.assertSequenceEqual(out["logits"].shape, (batch_size, TEST_CONTEXT_LENGTH - 1, TEST_VOCAB_SIZE))
        self.assertFalse(torch.isnan(out["features"]).any())
        self.assertFalse(torch.isnan(out["logits"]).any())

        # Adjust size
        size = (n.image_encoder.size[0] + 32, n.image_encoder.size[1] + 32)
        n.adjust_image_size(size)
        logits = n(torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size)), text)

        self.assertSequenceEqual(logits.shape, (batch_size, TEST_CONTEXT_LENGTH - 1, TEST_VOCAB_SIZE))
        self.assertFalse(torch.isnan(logits).any())

        # Adjust context length
        context_length = 10
        n.adjust_context_length(context_length)
        text = torch.tensor(
            [
                [1, 2, TEST_EOS_TOKEN_ID, 0, 0, 0, 0, 0, 0, 0],
                [1, 2, 5, 6, TEST_EOS_TOKEN_ID, 0, 0, 0, 0, 0],
            ]
        )
        logits = n(torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size)), text)

        self.assertSequenceEqual(logits.shape, (batch_size, context_length - 1, TEST_VOCAB_SIZE))
        self.assertFalse(torch.isnan(logits).any())

        # Ensure model is copyable
        n_copy = copy.deepcopy(n)
        self.assertIsNotNone(n_copy)

    @parameterized.expand(OPENVISION_V2_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_net_meta(self, image_encoder: str) -> None:
        with torch.device("meta"):
            meta_net = registry.net_factory(
                "openvision_v2",
                config={
                    "image": {
                        "network": image_encoder,
                        "input_channels": DEFAULT_NUM_CHANNELS,
                        "size": TEST_IMAGE_SIZE,
                    },
                    "decoder": {
                        "network": "visual_causal_text_decoder",
                        "config": {
                            "vocab_size": TEST_VOCAB_SIZE,
                            "hidden_dim": 192,
                            "num_heads": 3,
                            "num_layers": 2,
                            "mlp_dim": 768,
                        },
                        "context_length": TEST_CONTEXT_LENGTH,
                    },
                    "keep_ratio": 1.0,
                    "tokenizer": "simple_tokenizer",
                },
            )

        non_meta_tensors = [
            f"parameter '{name}': {parameter.device}"
            for name, parameter in meta_net.named_parameters()
            if parameter.is_meta is False
        ]
        non_meta_tensors.extend(
            f"buffer '{name}': {buffer.device}" for name, buffer in meta_net.named_buffers() if buffer.is_meta is False
        )
        self.assertListEqual(non_meta_tensors, [])

    def test_sample_image_tokens(self) -> None:
        batch_size = 2
        n = registry.net_factory(
            "openvision_v2",
            config={
                "image": {
                    "network": "vit_s16",
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "decoder": {
                    "network": "visual_causal_text_decoder",
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "hidden_dim": 192,
                        "num_heads": 3,
                        "num_layers": 2,
                        "mlp_dim": 768,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "keep_ratio": 0.35,
                "tokenizer": "simple_tokenizer",
            },
        )
        n.train()

        for num_tokens in (3, 5, 6, 9, 49, 196):
            with self.subTest(num_tokens=num_tokens):
                image_tokens, valid_mask = n._sample_image_tokens(torch.rand(batch_size, num_tokens, 8))

                self.assertSequenceEqual(image_tokens.shape, (batch_size, max(1, int(num_tokens * 0.35)), 8))
                self.assertIsNone(valid_mask)

    @parameterized.expand(OPENVISION_V2_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_generate(self, image_encoder: str) -> None:
        batch_size = 2
        n = registry.net_factory(
            "openvision_v2",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "decoder": {
                    "network": "visual_causal_text_decoder",
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "hidden_dim": 192,
                        "num_heads": 3,
                        "num_layers": 2,
                        "mlp_dim": 768,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "keep_ratio": 1.0,
                "tokenizer": "simple_tokenizer",
            },
        )

        image = torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE))
        prompt = torch.ones((batch_size, 1), dtype=torch.long)
        generated = n.generate(
            image,
            start_token_id=1,
            max_new_tokens=1,
            eos_token_id=TEST_EOS_TOKEN_ID,
            pad_token_id=0,
        )
        beam_generated = n.generate(
            image[:1],
            prompt[:1],
            max_new_tokens=1,
            num_beams=2,
            eos_token_id=TEST_EOS_TOKEN_ID,
            pad_token_id=0,
        )

        self.assertEqual(generated.dtype, torch.long)
        self.assertSequenceEqual(generated.shape, (batch_size, 2))
        self.assertSequenceEqual(beam_generated.shape, (1, 2))

    @parameterized.expand(OPENVISION_V2_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_net_backward(self, image_encoder: str) -> None:
        batch_size = 2
        n = registry.net_factory(
            "openvision_v2",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "decoder": {
                    "network": "visual_causal_text_decoder",
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "hidden_dim": 192,
                        "num_heads": 3,
                        "num_layers": 2,
                        "mlp_dim": 768,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "keep_ratio": 1.0,
                "tokenizer": "simple_tokenizer",
            },
        )

        out = n(
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE)),
            _text_tokens(batch_size),
            return_features=True,
        )

        loss = out["features"].sum() + out["logits"].sum()
        loss.backward()
        for name, param in n.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"missing grad for {name}")
            self.assertTrue(torch.isfinite(param.grad).all().item(), msg=f"non-finite grad for {name}")

    @parameterized.expand(OPENVISION_V2_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_grad_checkpointing(self, image_encoder: str) -> None:
        batch_size = 1
        n = registry.net_factory(
            "openvision_v2",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "decoder": {
                    "network": "visual_causal_text_decoder",
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "hidden_dim": 192,
                        "num_heads": 3,
                        "num_layers": 2,
                        "mlp_dim": 768,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "keep_ratio": 1.0,
                "tokenizer": "simple_tokenizer",
            },
        )
        image = torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE))
        text = _text_tokens(batch_size)

        n.eval()
        with torch.no_grad():
            expected = n(image, text, return_features=True)

        n.set_grad_checkpointing(segments=4)
        out = n(image, text, return_features=True)

        # Verify forward with checkpointing
        torch.testing.assert_close(out["features"], expected["features"])
        torch.testing.assert_close(out["logits"], expected["logits"])
        self.assertTrue(torch.isfinite(out["features"]).all().item())
        self.assertTrue(torch.isfinite(out["logits"]).all().item())

        # Check grads
        loss = out["features"].sum() + out["logits"].sum()
        loss.backward()
        for name, param in n.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"missing grad for {name}")
            self.assertTrue(torch.isfinite(param.grad).all().item(), msg=f"non-finite grad for {name}")

    @parameterized.expand(OPENVISION_V2_TEST_CASES)  # type: ignore[untyped-decorator]
    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_net_pt2(self, image_encoder: str) -> None:
        n = registry.net_factory(
            "openvision_v2",
            config={
                "image": {
                    "network": image_encoder,
                    "input_channels": DEFAULT_NUM_CHANNELS,
                    "size": TEST_IMAGE_SIZE,
                },
                "decoder": {
                    "network": "visual_causal_text_decoder",
                    "config": {
                        "vocab_size": TEST_VOCAB_SIZE,
                        "hidden_dim": 192,
                        "num_heads": 3,
                        "num_layers": 2,
                        "mlp_dim": 768,
                    },
                    "context_length": TEST_CONTEXT_LENGTH,
                },
                "keep_ratio": 1.0,
                "tokenizer": "simple_tokenizer",
            },
        )
        n.eval()

        batch_dim = torch.export.Dim("batch")
        with torch.no_grad():
            torch.export.export(
                n,
                (torch.randn(2, DEFAULT_NUM_CHANNELS, *TEST_IMAGE_SIZE), _text_tokens(2)),
                dynamic_shapes={
                    "image": {0: batch_dim},
                    "text": {0: batch_dim},
                },
            )
