"""Gated DeltaNet: the delta rule from 03_deltanet plus a learned forget gate alpha.

Read in this order: gated_delta_rule, chunked_gated_delta_rule,
GatedDeltaNetAttention, then GatedDeltaGPT.

DeltaNet write:        S = S + k^T (beta * (v - k S))
Gated DeltaNet write:  S = alpha * S                      (1. fade every memory a little)
                       S = S + k^T (beta * (v - k S))     (2. the same delta write)

alpha is one number in (0, 1) per token and head:
    alpha = 1  -> exactly chapter 3's delta rule (nothing fades)
    alpha = 0  -> wipe the memory, start fresh from this token
The delta rule can replace ONE fact; alpha can clear or fade ALL of them, for
example when the text changes topic. That is Mamba-2's decay and the delta
rule in one update (Yang, Kautz and Hatamizadeh, 2024, Gated Delta Networks).
"""

import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "03_deltanet"))
from deltanet import DeltaGPT, DeltaNetAttention  # noqa: E402


def gated_delta_rule(q, k, v, beta, log_alpha, S):
    """The gated delta rule, one token at a time. Returns (outputs, final S).

    q, k, v: (B, h, T, d); beta, log_alpha: (B, h, T, 1); S: (B, h, d, d).
    alpha is passed as its log so the chunked version can add instead of multiply.
    """
    outputs = []
    for t in range(q.size(2)):
        q_t, k_t, v_t, beta_t, log_alpha_t = (x[:, :, t:t + 1] for x in (q, k, v, beta, log_alpha))
        S = log_alpha_t.exp() * S              # 1. new: fade the whole memory by alpha
        v_old = k_t @ S                        # 2. read what (faded) memory holds at this key
        u_t = beta_t * (v_t - v_old)           # 3. the delta: only what is actually new
        S = S + k_t.transpose(-2, -1) @ u_t    # 4. write
        outputs.append(q_t @ S)                # 5. read with the query
    return torch.cat(outputs, dim=2), S


def chunked_gated_delta_rule(q, k, v, beta, log_alpha, S, chunk_size):
    """Same inputs and results as gated_delta_rule, chunk_size tokens per step.

    Chapter 4's algorithm with one addition: every product inside a chunk is
    scaled by how much it decayed in between. A value written at token i and
    read at token r has been multiplied by alpha_{i+1} * ... * alpha_r, which
    is gamma_r / gamma_i with gamma_r = alpha_1 * ... * alpha_r (the
    multiplicative version of a prefix sum). In logs it is an ordinary
    cumulative sum: log gamma_r - log gamma_i.
    """
    B, h, T, d = q.shape
    C = chunk_size
    # Padded tokens: beta = 0 and k = 0 write nothing; log_alpha = 0 (alpha = 1) forgets nothing.
    pad = (-T) % C
    q, k, v, beta, log_alpha = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v, beta, log_alpha))
    n = (T + pad) // C
    q, k, v, beta, log_alpha = (x.view(B, h, n, C, -1) for x in (q, k, v, beta, log_alpha))

    # New: decay inside each chunk.
    g = log_alpha.cumsum(dim=-2)                  # (B, h, n, C, 1): log gamma_r
    gamma = g.exp()                               # how much S_start has faded by token r
    causal = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    # decay[r, i] = gamma_r / gamma_i for i <= r, else 0. Mask BEFORE exp:
    # above the diagonal g_r - g_i is positive and exp could overflow.
    decay = (g - g.transpose(-2, -1)).masked_fill(~causal, float("-inf")).exp()

    # Step 1 (every chunk at once), as in chapter 4 but with decay.
    #   u_r = beta_r (v_r - gamma_r k_r S_start - sum_{i<r} decay[r,i] (k_r . k_i) u_i)
    earlier = torch.ones(C, C, dtype=torch.bool, device=q.device).tril(-1)
    A = (beta * (k @ k.transpose(-2, -1)) * decay).masked_fill(~earlier, 0.0)
    A = A + torch.eye(C, device=q.device, dtype=q.dtype)
    # S_start reaches token r faded by gamma_r, so W solves for gamma * k.
    W = torch.linalg.solve_triangular(A, beta * gamma * k, upper=False, unitriangular=True)
    U_partial = torch.linalg.solve_triangular(A, beta * v, upper=False, unitriangular=True)

    # Step 2 (one step per chunk).
    outputs = []
    for c in range(n):
        q_c, k_c, g_c = q[:, :, c], k[:, :, c], g[:, :, c]
        u = U_partial[:, :, c] - W[:, :, c] @ S
        scores = (q_c @ k_c.transpose(-2, -1)) * decay[:, :, c]   # zero above the diagonal
        # Earlier chunks, faded by gamma_r, plus this chunk, faded by gamma_r / gamma_i.
        outputs.append((gamma[:, :, c] * q_c) @ S + scores @ u)
        # Fold the chunk in: S fades by the whole chunk's decay; each write
        # fades by the decay still to come after it (gamma_C / gamma_i).
        g_end = g_c[:, :, -1:]                                     # (B, h, 1, 1)
        S = g_end.exp() * S + (k_c * (g_end - g_c).exp()).transpose(-2, -1) @ u
    return torch.cat(outputs, dim=2)[:, :, :T], S


class GatedDeltaNetAttention(DeltaNetAttention):
    """Chapter 3's attention plus w_alpha; prompts run chunked, decoding runs the loop."""

    chunk_size = 16

    def __init__(self, config):
        super().__init__(config)
        # New: a forget gate per token and head. Always has a bias: GatedDeltaGPT
        # sets it so alpha starts near 1, i.e. training starts as plain DeltaNet.
        self.w_alpha = nn.Linear(config.n_embd, config.n_head, bias=True)

    def project(self, x):
        """Chapter 3's q, k, v, beta, plus log alpha of shape (B, h, T, 1)."""
        q, k, v, beta = super().project(x)
        log_alpha = F.logsigmoid(self.w_alpha(x)).transpose(1, 2).unsqueeze(-1)
        return q, k, v, beta, log_alpha

    def forward(self, x, past=None, use_cache=False, trace=None):
        q, k, v, beta, log_alpha = self.project(x)
        S, past_length = self.initial_state(q, past)
        if q.size(2) == 1:
            # Decoding one token: a chunk would only add padding.
            o, S = gated_delta_rule(q, k, v, beta, log_alpha, S)
        else:
            o, S = chunked_gated_delta_rule(q, k, v, beta, log_alpha, S, self.chunk_size)
        if trace is not None:
            trace["Q, K after SiLU + unit length"] = tuple(q.shape)
            trace["beta, write strength"] = tuple(beta.shape)
            trace["alpha, keep fraction"] = tuple(log_alpha.shape)
            trace["state S (fixed size)"] = tuple(S.shape)
            trace["alpha (batch 0, head 0)"] = log_alpha[0, 0, :, 0].exp().detach().cpu()
        present = (S, past_length + q.size(2)) if use_cache else None
        return self.merge_heads(o), present


class GatedDeltaGPT(DeltaGPT):
    """GPT-2 with every attention layer replaced by Gated DeltaNet attention."""

    attention_class = GatedDeltaNetAttention
    # sigmoid(4) = 0.982: each token keeps 98% of memory, so a fact fades to
    # half in about 38 tokens. Training moves alpha per token from here.
    alpha_bias_init = 4.0

    def __init__(self, config):
        super().__init__(config)  # builds and initializes the attention layers
        for block in self.transformer.h:
            nn.init.constant_(block.attn.w_alpha.bias, self.alpha_bias_init)
