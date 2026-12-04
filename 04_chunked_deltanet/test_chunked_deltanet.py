"""Behavior checks: the chunked delta rule equals chapter 3's token-by-token loop."""

import unittest

import torch
from torch.nn import functional as F

from chunked_deltanet import ChunkedDeltaGPT, chunked_delta_rule
from deltanet import DeltaGPT, delta_rule
from model import GPTConfig


def random_inputs(B=2, h=3, T=11, d=8):
    q = F.normalize(torch.randn(B, h, T, d), dim=-1)
    k = F.normalize(torch.randn(B, h, T, d), dim=-1)
    v = torch.randn(B, h, T, d)
    beta = torch.rand(B, h, T, 1)
    return q, k, v, beta


class ChunkedDeltaRuleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_every_chunk_size_matches_the_sequential_loop(self):
        q, k, v, beta = random_inputs()
        S0 = torch.randn(2, 3, 8, 8)  # also covers continuing from a saved state
        expected_o, expected_S = delta_rule(q, k, v, beta, S0)
        # 1 = pure recurrence, 11 = one chunk, others leave a padded last chunk.
        for C in (1, 2, 4, 5, 11, 16):
            with self.subTest(chunk_size=C):
                o, S = chunked_delta_rule(q, k, v, beta, S0, C)
                torch.testing.assert_close(o, expected_o, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(S, expected_S, rtol=1e-4, atol=1e-5)

    def test_gradients_match_the_sequential_loop(self):
        inputs = random_inputs(T=9)
        grads = []
        for rule in (lambda *x: delta_rule(*x)[0],
                     lambda *x: chunked_delta_rule(*x, chunk_size=4)[0]):
            leaves = [x.clone().requires_grad_() for x in inputs]
            rule(*leaves, torch.zeros(2, 3, 8, 8)).square().sum().backward()
            grads.append([x.grad for x in leaves])
        for sequential, chunked in zip(*grads):
            torch.testing.assert_close(chunked, sequential, rtol=1e-4, atol=1e-5)


class ChunkedDeltaGPTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.config = GPTConfig(block_size=12, vocab_size=17, n_layer=2,
                                n_head=2, n_embd=16)
        self.sequential = DeltaGPT(self.config).eval()
        self.chunked = ChunkedDeltaGPT(self.config).eval()
        # Same parameter names and shapes, so chapter 3 weights load directly.
        self.chunked.load_state_dict(self.sequential.state_dict())
        self.ids = torch.randint(0, 17, (2, 9))

    @torch.inference_mode()
    def test_same_weights_give_the_same_logits_as_chapter_3(self):
        expected, _ = self.sequential(self.ids)
        for C in (1, 4, 16):
            for block in self.chunked.transformer.h:
                block.attn.chunk_size = C
            with self.subTest(chunk_size=C):
                logits, _ = self.chunked(self.ids)
                torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-5)

    @torch.inference_mode()
    def test_chunked_prefill_then_token_by_token_decode(self):
        full_logits, _ = self.sequential(self.ids)
        logits, state = self.chunked(self.ids[:, :5], use_cache=True)
        outputs = [logits]
        for t in range(5, 9):
            logits, state = self.chunked(self.ids[:, t:t + 1], past_key_values=state,
                                         use_cache=True)
            outputs.append(logits)
        torch.testing.assert_close(torch.cat(outputs, dim=1), full_logits,
                                   rtol=1e-4, atol=1e-5)
        self.assertEqual(state[0][1], 9)

    @torch.inference_mode()
    def test_future_tokens_cannot_change_earlier_logits(self):
        changed = self.ids.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % self.config.vocab_size
        original_logits, _ = self.chunked(self.ids)
        changed_logits, _ = self.chunked(changed)
        torch.testing.assert_close(original_logits[:, :4], changed_logits[:, :4],
                                   rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
