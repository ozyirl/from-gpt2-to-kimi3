"""Behavior checks: overwriting, causality, state equivalence, and training."""

import unittest

import torch
from torch.nn import functional as F

from deltanet import DeltaGPT, delta_rule
from model import GPT, GPTConfig


class DeltaRuleTests(unittest.TestCase):
    def test_writing_the_same_key_twice_replaces_the_value(self):
        k = torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 1, 4)
        first, second = torch.tensor([1.0, 2, 3, 4]), torch.tensor([5.0, 6, 7, 8])
        keys = k.repeat(1, 1, 2, 1)
        values = torch.stack((first, second)).view(1, 1, 2, 4)
        beta = torch.ones(1, 1, 2, 1)
        outputs, S = delta_rule(keys, keys, values, beta, torch.zeros(1, 1, 4, 4))
        torch.testing.assert_close((k @ S).flatten(), second)       # delta rule: replaced
        linear_S = keys.transpose(-2, -1) @ values
        torch.testing.assert_close((k @ linear_S).flatten(), first + second)  # additive: blended
        torch.testing.assert_close(outputs[0, 0, 0], first)         # before the overwrite

    def test_small_beta_only_moves_part_way(self):
        k = torch.tensor([0.0, 1.0]).view(1, 1, 1, 2)
        v = torch.tensor([10.0, 20.0]).view(1, 1, 1, 2)
        _, S = delta_rule(k, k, v, torch.full((1, 1, 1, 1), 0.25), torch.zeros(1, 1, 2, 2))
        torch.testing.assert_close((k @ S).flatten(), torch.tensor([2.5, 5.0]))


class DeltaGPTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.config = GPTConfig(block_size=12, vocab_size=17, n_layer=2,
                                n_head=2, n_embd=16)
        self.model = DeltaGPT(self.config).eval()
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
    def test_state_matches_full_forward_for_single_and_multi_token_chunks(self):
        full_logits, _ = self.model(self.ids)
        for chunks in ((3, 1, 1, 1, 1, 1, 1), (2, 3, 4)):
            with self.subTest(chunks=chunks):
                state, offset, outputs = None, 0, []
                for length in chunks:
                    logits, state = self.model(self.ids[:, offset:offset + length],
                                               past_key_values=state, use_cache=True)
                    offset += length
                    outputs.append(logits)
                    self.assertEqual(state[0][0].shape, (2, 2, 8, 8))
                torch.testing.assert_close(torch.cat(outputs, dim=1), full_logits,
                                           rtol=1e-4, atol=1e-5)

    @torch.inference_mode()
    def test_beta_is_a_strength_between_zero_and_one(self):
        trace = {}
        self.model(self.ids, trace=trace)
        beta = trace["beta (batch 0, head 0)"]
        self.assertEqual(beta.shape, (9,))
        self.assertTrue(((beta > 0) & (beta < 1)).all())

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
            self.model(self.ids[:, :1], past_key_values=(state[0], (state[1][0], 3)))
        with self.assertRaisesRegex(ValueError, "batch size"):
            self.model(self.ids[:1, :1], past_key_values=state)

    def test_only_new_weights_are_the_beta_projections(self):
        with torch.device("meta"):
            gpt2, delta = GPT(GPTConfig()), DeltaGPT(GPTConfig())
        beta_weights = 12 * (768 * 12 + 12)  # per layer: Linear(n_embd, n_head)
        self.assertEqual(delta.num_parameters(), gpt2.num_parameters() + beta_weights)


if __name__ == "__main__":
    unittest.main()
