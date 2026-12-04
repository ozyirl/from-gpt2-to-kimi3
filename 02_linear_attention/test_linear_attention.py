"""Behavior checks: causality, state equivalence, constant memory, and training."""

import unittest

import torch
from torch.nn import functional as F

from linear_attention import GPT, LinearGPT
from model import GPTConfig


class LinearAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.config = GPTConfig(block_size=12, vocab_size=17, n_layer=2,
                                n_head=2, n_embd=16)
        self.model = LinearGPT(self.config).eval()
        self.ids = torch.randint(0, 17, (2, 9))

    @torch.inference_mode()
    def test_future_tokens_cannot_change_earlier_logits(self):
        changed = self.ids.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % self.config.vocab_size
        original_logits, _ = self.model(self.ids)
        changed_logits, _ = self.model(changed)
        torch.testing.assert_close(original_logits[:, :4], changed_logits[:, :4],
                                   rtol=0, atol=1e-6)

    @torch.inference_mode()
    def test_state_matches_full_forward_for_single_and_multi_token_chunks(self):
        # One token at a time is the recurrent form; the full pass is the
        # parallel form. Both must give the same logits.
        full_logits, _ = self.model(self.ids)
        for chunks in ((3, 1, 1, 1, 1, 1, 1), (2, 3, 4), (1,) * 9):
            with self.subTest(chunks=chunks):
                state, offset, outputs = None, 0, []
                for length in chunks:
                    logits, state = self.model(self.ids[:, offset:offset + length],
                                               past_key_values=state, use_cache=True)
                    offset += length
                    outputs.append(logits)
                torch.testing.assert_close(torch.cat(outputs, dim=1), full_logits,
                                           rtol=1e-4, atol=1e-5)

    @torch.inference_mode()
    def test_state_size_does_not_grow_with_tokens(self):
        _, state = self.model(self.ids[:, :1], use_cache=True)
        first_shapes = [(S.shape, z.shape) for S, z, _ in state]
        for t in range(1, 9):
            _, state = self.model(self.ids[:, t:t + 1], past_key_values=state, use_cache=True)
        self.assertEqual([(S.shape, z.shape) for S, z, _ in state], first_shapes)
        self.assertEqual(first_shapes[0][0], (2, 2, 8, 8))
        self.assertEqual({length for _, _, length in state}, {9})

    @torch.inference_mode()
    def test_attention_is_positive_normalized_and_causal(self):
        trace = {}
        self.model(self.ids, trace=trace)
        weights = trace["attention weights (batch 0, head 0)"]
        torch.testing.assert_close(weights.sum(-1), torch.ones(9))
        self.assertEqual(torch.count_nonzero(weights.triu(1)).item(), 0)
        self.assertTrue((weights.tril() > 0).masked_select(torch.ones(9, 9).tril().bool()).all())

    def test_shifted_next_token_loss_backpropagates(self):
        self.model.train()
        logits, _ = self.model(self.ids[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, self.config.vocab_size),
                               self.ids[:, 1:].reshape(-1))
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        for parameter in self.model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())

    @torch.inference_mode()
    def test_generation_with_and_without_state_match(self):
        with_state = self.model.generate(self.ids[:, :3], 5, use_cache=True)
        without_state = self.model.generate(self.ids[:, :3], 5, use_cache=False)
        torch.testing.assert_close(with_state, without_state, rtol=0, atol=0)

    @torch.inference_mode()
    def test_invalid_state_is_rejected(self):
        _, state = self.model(self.ids, use_cache=True)
        with self.assertRaisesRegex(ValueError, "per layer"):
            self.model(self.ids[:, :1], past_key_values=state[:1])
        with self.assertRaisesRegex(ValueError, "same length"):
            self.model(self.ids[:, :1], past_key_values=(state[0], (*state[1][:2], 3)))
        with self.assertRaisesRegex(ValueError, "batch size"):
            self.model(self.ids[:1, :1], past_key_values=state)

    def test_same_parameter_count_as_gpt2(self):
        # Linear attention changes the math, not the weights.
        with torch.device("meta"):
            gpt2, linear = GPT(GPTConfig()), LinearGPT(GPTConfig())
        self.assertEqual(linear.num_parameters(), gpt2.num_parameters())


if __name__ == "__main__":
    unittest.main()
