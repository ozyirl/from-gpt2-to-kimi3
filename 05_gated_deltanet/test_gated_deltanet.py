"""Behavior checks for the gated delta rule and GatedDeltaGPT."""

import unittest

import torch
from torch.nn import functional as F

from gated_deltanet import GatedDeltaGPT, chunked_gated_delta_rule, gated_delta_rule
from deltanet import DeltaGPT, delta_rule  # importable once gated_deltanet set the path
from model import GPTConfig


def random_inputs(B=2, h=3, T=11, d=8):
    q = F.normalize(torch.randn(B, h, T, d), dim=-1)
    k = F.normalize(torch.randn(B, h, T, d), dim=-1)
    v = torch.randn(B, h, T, d)
    beta = torch.rand(B, h, T, 1)
    # alpha spread over (0.05, 1), so some tokens forget almost everything.
    log_alpha = torch.empty(B, h, T, 1).uniform_(0.05, 1.0).log()
    return q, k, v, beta, log_alpha


class GatedDeltaRuleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_alpha_one_is_exactly_chapter_3(self):
        q, k, v, beta, _ = random_inputs()
        S0 = torch.randn(2, 3, 8, 8)
        expected = delta_rule(q, k, v, beta, S0)
        got = gated_delta_rule(q, k, v, beta, torch.zeros(2, 3, 11, 1), S0)
        for a, b in zip(got, expected):
            torch.testing.assert_close(a, b)

    def test_alpha_zero_wipes_everything_before(self):
        q, k, v, beta, log_alpha = random_inputs()
        log_alpha[:, :, 6] = float("-inf")  # alpha = 0 at token 6
        o, S = gated_delta_rule(q, k, v, beta, log_alpha, torch.randn(2, 3, 8, 8))
        # Change everything before token 6, including the starting memory.
        changed = [x.clone() for x in (q, k, v, beta)]
        for x in changed:
            x[:, :, :6] = torch.rand_like(x[:, :, :6])
        o2, S2 = gated_delta_rule(*changed, log_alpha, torch.randn(2, 3, 8, 8))
        torch.testing.assert_close(o[:, :, 6:], o2[:, :, 6:])
        torch.testing.assert_close(S, S2)

    def test_a_fact_fades_by_the_product_of_alphas(self):
        d = 4
        k = torch.eye(d)[[0, 1, 1, 1]].view(1, 1, 4, d)        # write key A, then 3 other tokens
        v = torch.tensor([1.0, 2, 3, 4]).expand(1, 1, 4, d)
        beta = torch.tensor([1.0, 0, 0, 0]).view(1, 1, 4, 1)   # only the first token writes
        alpha = torch.tensor([1.0, 0.5, 0.8, 0.9]).view(1, 1, 4, 1)
        _, S = gated_delta_rule(k, k, v, beta, alpha.log(), torch.zeros(1, 1, d, d))
        read_a = (k[:, :, :1] @ S).flatten()
        torch.testing.assert_close(read_a, 0.5 * 0.8 * 0.9 * torch.tensor([1.0, 2, 3, 4]))

    def test_every_chunk_size_matches_the_loop(self):
        q, k, v, beta, log_alpha = random_inputs()
        S0 = torch.randn(2, 3, 8, 8)
        expected_o, expected_S = gated_delta_rule(q, k, v, beta, log_alpha, S0)
        for C in (1, 2, 4, 5, 11, 16):
            with self.subTest(chunk_size=C):
                o, S = chunked_gated_delta_rule(q, k, v, beta, log_alpha, S0, C)
                torch.testing.assert_close(o, expected_o, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(S, expected_S, rtol=1e-4, atol=1e-5)

    def test_gradients_match_the_loop(self):
        inputs = random_inputs(T=9)
        grads = []
        for rule in (lambda *x: gated_delta_rule(*x)[0],
                     lambda *x: chunked_gated_delta_rule(*x, chunk_size=4)[0]):
            leaves = [x.clone().requires_grad_() for x in inputs]
            rule(*leaves, torch.zeros(2, 3, 8, 8)).square().sum().backward()
            grads.append([x.grad for x in leaves])
        for loop, chunked in zip(*grads):
            self.assertFalse(chunked.isnan().any())
            torch.testing.assert_close(chunked, loop, rtol=1e-4, atol=1e-5)


class GatedDeltaGPTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.config = GPTConfig(block_size=12, vocab_size=17, n_layer=2, n_head=2, n_embd=16)
        self.model = GatedDeltaGPT(self.config).eval()
        self.ids = torch.randint(0, 17, (2, 9))

    def test_parameter_count_adds_one_alpha_projection_per_layer(self):
        c = self.config
        extra = c.n_layer * (c.n_embd * c.n_head + c.n_head)
        self.assertEqual(self.model.num_parameters(), DeltaGPT(c).num_parameters() + extra)

    @torch.inference_mode()
    def test_alpha_starts_near_one(self):
        trace = {}
        self.model(self.ids, trace=trace)
        alpha = trace["alpha (batch 0, head 0)"]
        self.assertTrue(((alpha > 0.97) & (alpha < 0.99)).all())

    @torch.inference_mode()
    def test_with_alpha_forced_to_one_it_is_chapter_3(self):
        delta = DeltaGPT(self.config).eval()
        missing, unexpected = self.model.load_state_dict(delta.state_dict(), strict=False)
        self.assertTrue(all("w_alpha" in name for name in missing))
        self.assertEqual(unexpected, [])
        for block in self.model.transformer.h:
            block.attn.w_alpha.weight.zero_()
            block.attn.w_alpha.bias.fill_(40.0)  # sigmoid(40) == 1.0 in float32
        torch.testing.assert_close(self.model(self.ids)[0], delta(self.ids)[0],
                                   rtol=1e-4, atol=1e-5)

    @torch.inference_mode()
    def test_chunked_prefill_then_token_by_token_decode(self):
        full_logits, _ = self.model(self.ids)
        logits, state = self.model(self.ids[:, :5], use_cache=True)
        outputs = [logits]
        for t in range(5, 9):
            logits, state = self.model(self.ids[:, t:t + 1], past_key_values=state,
                                       use_cache=True)
            outputs.append(logits)
        torch.testing.assert_close(torch.cat(outputs, dim=1), full_logits,
                                   rtol=1e-4, atol=1e-5)
        self.assertEqual(state[0][1], 9)

    @torch.inference_mode()
    def test_future_tokens_cannot_change_earlier_logits(self):
        changed = self.ids.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % self.config.vocab_size
        original, _ = self.model(self.ids)
        after, _ = self.model(changed)
        torch.testing.assert_close(original[:, :4], after[:, :4], rtol=0, atol=1e-6)

    def test_backpropagation_reaches_alpha(self):
        self.model.train()
        logits, _ = self.model(self.ids)
        F.cross_entropy(logits.flatten(0, 1), self.ids.flatten()).backward()
        grad = self.model.transformer.h[0].attn.w_alpha.weight.grad
        self.assertGreater(grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
