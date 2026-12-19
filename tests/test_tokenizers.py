import logging
import unittest

import torch

from birder_clip.tokenizers import get_tokenizer
from birder_clip.tokenizers import list_tokenizers
from birder_clip.tokenizers import register_tokenizer
from birder_clip.tokenizers import simple_tokenizer
from birder_clip.tokenizers.base import text_valid_mask
from birder_clip.tokenizers.registry import exists
from birder_clip.tokenizers.registry import get_tokenizer_info

logging.disable(logging.CRITICAL)


class TestTokenizerRegistry(unittest.TestCase):
    def test_tokenizer_registry(self) -> None:
        self.assertIn("simple_tokenizer", list_tokenizers())
        self.assertIn("openai_clip_bpe", list_tokenizers())
        self.assertTrue(exists("simple_tokenizer"))
        self.assertFalse(exists("missing_tokenizer"))
        self.assertIsInstance(get_tokenizer("simple_tokenizer"), simple_tokenizer.SimpleTokenizer)

    def test_duplicate_tokenizer_warning(self) -> None:
        with self.assertWarns(UserWarning):
            register_tokenizer(
                "simple_tokenizer",
                simple_tokenizer.SimpleTokenizer,
                context_length=simple_tokenizer.DEFAULT_CONTEXT_LENGTH,
            )

    def test_tokenizer_info_kwargs_are_copied(self) -> None:
        _, tokenizer_kwargs = get_tokenizer_info("pe_base_bpe")
        tokenizer_kwargs["context_length"] = 999

        _, next_tokenizer_kwargs = get_tokenizer_info("pe_base_bpe")
        self.assertEqual(next_tokenizer_kwargs["context_length"], 32)


class TestSimpleTokenizer(unittest.TestCase):
    def test_encode(self) -> None:
        tokenizer = simple_tokenizer.SimpleTokenizer()

        self.assertEqual(tokenizer.encode("a photo of a bird"), [320, 1125, 539, 320, 3329])
        self.assertEqual(tokenizer.encode("A   PHOTO of a bird"), [320, 1125, 539, 320, 3329])

    def test_encode_decode(self) -> None:
        tokenizer = simple_tokenizer.SimpleTokenizer()

        decoded = tokenizer.decode(tokenizer.encode("a photo of a bird"))
        self.assertEqual(decoded, "a photo of a bird")
        self.assertEqual(tokenizer.decode(tokenizer.encode("a bird!")), "a bird !")

    def test_decode_model_tokens(self) -> None:
        tokenizer = simple_tokenizer.SimpleTokenizer(context_length=12)
        self.assertEqual(tokenizer.bos_token_id, tokenizer.sot_token_id)
        self.assertEqual(tokenizer.eos_token_id, tokenizer.eot_token_id)

        # Special tokens and the padding after EOS are dropped
        tokens = tokenizer("a photo of a bird")[0]
        self.assertEqual(tokenizer.decode(tokens), "a photo of a bird")
        self.assertEqual(tokenizer.decode(tokens.tolist()), "a photo of a bird")

        # Anything after the first EOS is dropped (e.g., tokens generated past EOS)
        body = tokenizer.encode("a bird")
        extra = tokenizer.encode("photo")
        token_ids = [tokenizer.sot_token_id, *body, tokenizer.eot_token_id, *extra, tokenizer.eot_token_id]
        self.assertEqual(tokenizer.decode(token_ids), "a bird")

        # Without EOS (e.g., generation stopped at max length) all tokens are kept
        self.assertEqual(tokenizer.decode([tokenizer.sot_token_id, *body]), "a bird")
        self.assertEqual(tokenizer.decode([]), "")

        # BOS inside the sequence is dropped as well, while token id 0 ("!") is kept
        token_ids = [tokenizer.sot_token_id, body[0], tokenizer.sot_token_id, body[1], 0, tokenizer.eot_token_id]
        self.assertEqual(tokenizer.decode(token_ids), "a bird !")

    def test_call(self) -> None:
        tokenizer = simple_tokenizer.SimpleTokenizer()

        tokens = tokenizer(["a photo of a bird", "bird"])
        self.assertSequenceEqual(tokens.shape, (2, simple_tokenizer.DEFAULT_CONTEXT_LENGTH))
        self.assertEqual(tokens.dtype, torch.long)
        self.assertEqual(tokens[0, 0].item(), tokenizer.sot_token_id)
        self.assertEqual(tokens[0, 6].item(), tokenizer.eot_token_id)
        self.assertTrue(
            torch.equal(tokens[0, 7:], torch.zeros(simple_tokenizer.DEFAULT_CONTEXT_LENGTH - 7, dtype=torch.long))
        )

    def test_truncation_keeps_eot(self) -> None:
        tokenizer = simple_tokenizer.SimpleTokenizer()

        tokens = tokenizer("a photo of a bird", context_length=4)
        expected = torch.tensor([[tokenizer.sot_token_id, 320, 1125, tokenizer.eot_token_id]], dtype=torch.long)
        self.assertTrue(torch.equal(tokens, expected))


class TestTextValidMask(unittest.TestCase):
    def test_simple_tokenizer_pad_collision(self) -> None:
        tokenizer = simple_tokenizer.SimpleTokenizer(context_length=6)

        # The "!" in "!/" shares the pad id
        text = tokenizer("!/")
        pad_mask = text_valid_mask(text, mode="pad", pad_token_id=tokenizer.pad_token_id)
        eos_mask = text_valid_mask(text, mode=tokenizer.text_mask_mode, eos_token_id=tokenizer.eos_token_id)

        self.assertTrue(torch.equal(pad_mask, torch.tensor([[True, False, True, True, False, False]])))
        self.assertTrue(torch.equal(eos_mask, torch.tensor([[True, True, True, True, False, False]])))

    def test_eos_mode(self) -> None:
        # Only positions after the first EOS are invalid
        text = torch.tensor([[1, 5, 9, 9, 9], [1, 5, 6, 7, 8]])
        mask = text_valid_mask(text, mode="eos", pad_token_id=9, eos_token_id=9)

        expected = torch.tensor([[True, True, True, False, False], [True, True, True, True, True]])
        self.assertTrue(torch.equal(mask, expected))
