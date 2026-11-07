"""Behavior checks: causality, cache equivalence, and a next-token backward pass."""

import unittest

import torch
from torch.nn import functional as F

from model import GPT, GPTConfig


class DecoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.config = GPTConfig(block_size=12, vocab_size=17, n_layer=2,
                                n_head=2, n_embd=16)
        self.model = GPT(self.config).eval()
        self.ids = torch.randint(0, 17, (2, 9))

    @torch.inference_mode()
    def test_future_tokens_cannot_change_earlier_logits(self):
        changed = self.ids.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % self.config.vocab_size
        original_logits, _ = self.model(self.ids)
        changed_logits, _ = self.model(changed)
        torch.testing.assert_close(original_logits[:, :4], changed_logits[:, :4],
                                   rtol=0, atol=0)

    @torch.inference_mode()
    def test_cache_matches_full_forward_for_single_and_multi_token_chunks(self):
        full_logits, _ = self.model(self.ids)
        for chunks in ((3, 1, 1, 1, 1, 1, 1), (2, 3, 4)):
            with self.subTest(chunks=chunks):
                cache, offset, outputs = None, 0, []
                for length in chunks:
                    trace = {}
                    logits, cache = self.model(self.ids[:, offset:offset + length],
                                              past_key_values=cache, use_cache=True,
                                              trace=trace)
                    self.assertEqual(trace["position IDs"], list(range(offset, offset + length)))
                    offset += length
                    self.assertEqual(len(cache), self.config.n_layer)
                    for k, v in cache:
                        self.assertEqual(k.shape, (2, 2, offset, 8))
                        self.assertEqual(k.shape, v.shape)
                    outputs.append(logits)
                torch.testing.assert_close(torch.cat(outputs, dim=1), full_logits,
                                           rtol=1e-4, atol=1e-6)

    @torch.inference_mode()
    def test_attention_is_normalized_and_causal(self):
        trace = {}
        self.model(self.ids, trace=trace)
        weights = trace["attention weights (batch 0, head 0)"]
        torch.testing.assert_close(weights.sum(-1), torch.ones(9))
        self.assertEqual(torch.count_nonzero(weights.triu(1)).item(), 0)
        self.assertEqual(weights[0, 0].item(), 1.0)

    def test_shifted_next_token_loss_backpropagates(self):
        self.model.train()
        # Token at position t is trained to predict the token at t+1.
        logits, cache = self.model(self.ids[:, :-1])
        targets = self.ids[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, self.config.vocab_size), targets.reshape(-1))
        loss.backward()
        self.assertIsNone(cache)
        self.assertTrue(torch.isfinite(loss).item())
        for parameter in self.model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())
        self.assertGreater(self.model.transformer.h[0].attn.c_attn.weight.grad.norm().item(), 0)

    @torch.inference_mode()
    def test_generation_and_last_only_projection_match(self):
        logits, _ = self.model(self.ids)
        last_logits, _ = self.model(self.ids, last_token_only=True)
        torch.testing.assert_close(last_logits, logits[:, -1:, :])
        cached = self.model.generate(self.ids[:, :3], 5, use_cache=True)
        uncached = self.model.generate(self.ids[:, :3], 5, use_cache=False)
        torch.testing.assert_close(cached, uncached, rtol=0, atol=0)
        self.assertEqual(cached.shape, (2, 8))

    @torch.inference_mode()
    def test_invalid_context_and_cache_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "block_size"):
            self.model(torch.zeros(1, 13, dtype=torch.long))
        _, cache = self.model(self.ids, use_cache=True)
        with self.assertRaisesRegex(ValueError, "block_size"):
            self.model(self.ids[:, :4], past_key_values=cache)
        with self.assertRaisesRegex(ValueError, "per layer"):
            self.model(self.ids[:, :1], past_key_values=cache[:1])
        with self.assertRaisesRegex(ValueError, "same sequence length"):
            self.model(self.ids[:, :1], past_key_values=(cache[0],
                       tuple(t[:, :, :-1] for t in cache[1])))
        with self.assertRaisesRegex(ValueError, "nonempty"):
            self.model(self.ids[:, :0])

    def test_gpt2_parameter_counts_and_weight_tying_without_allocating_weights(self):
        for vocab_size, expected in ((50304, 124475904), (50257, 124439808)):
            with self.subTest(vocab_size=vocab_size), torch.device("meta"):
                model = GPT(GPTConfig(vocab_size=vocab_size))
                self.assertIs(model.transformer.wte.weight, model.lm_head.weight)
                self.assertEqual(model.num_parameters(), expected)


if __name__ == "__main__":
    unittest.main()
