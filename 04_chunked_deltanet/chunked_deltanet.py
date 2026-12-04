"""Chunked DeltaNet: the delta rule from 03_deltanet, computed C tokens at a time.

Read in this order: chunked_delta_rule, then ChunkedDeltaNetAttention.
Same weights and same outputs as 03_deltanet; only the order of computation changes.

The obstacle: u_t = beta_t (v_t - k_t S_{t-1}) needs the state after EVERY
previous token, so the tokens look stuck in a sequential loop. The fix
(Yang et al., 2024) splits each chunk's u into two parts:

    U = U_partial - W @ S_start

W and U_partial depend only on the chunk's own k, v and beta, so every chunk
computes them at once. Only the cheap "- W @ S_start" waits for earlier chunks.
"""

import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "03_deltanet"))
from deltanet import DeltaGPT, DeltaNetAttention  # noqa: E402


def chunked_delta_rule(q, k, v, beta, S, chunk_size):
    """Same inputs and results as deltanet.delta_rule, chunk_size tokens per step."""
    B, h, T, d = q.shape
    C = chunk_size
    # Pad to a whole number of chunks. Padded tokens have beta = 0 and k = 0,
    # so they write nothing; their outputs are dropped at the end.
    pad = (-T) % C
    q, k, v, beta = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v, beta))
    n = (T + pad) // C
    q, k, v, beta = (x.view(B, h, n, C, -1) for x in (q, k, v, beta))

    # Step 1 (every chunk at once). Inside a chunk, writing out the loop gives
    #   u_r = beta_r (v_r - k_r S_start - sum_{i<r} (k_r . k_i) u_i)
    # Moving the sum to the left side gives a triangular system:
    #   (I + beta * strictly_lower(K K^T)) U = beta (V - K S_start)
    earlier = torch.ones(C, C, dtype=torch.bool, device=q.device).tril(-1)
    A = (beta * (k @ k.transpose(-2, -1))).masked_fill(~earlier, 0.0)
    A = A + torch.eye(C, device=q.device, dtype=q.dtype)        # (B, h, n, C, C)
    # Solving it once for K and once for V splits U into two S-free parts.
    W = torch.linalg.solve_triangular(A, beta * k, upper=False, unitriangular=True)
    U_partial = torch.linalg.solve_triangular(A, beta * v, upper=False, unitriangular=True)

    # Step 2 (one step per chunk, not per token). This is chunked LINEAR
    # attention from 02, with the true deltas u in place of the values v.
    causal = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    outputs = []
    for c in range(n):
        q_c, k_c = q[:, :, c], k[:, :, c]
        u = U_partial[:, :, c] - W[:, :, c] @ S           # the chunk's true deltas
        scores = (q_c @ k_c.transpose(-2, -1)).masked_fill(~causal, 0.0)
        outputs.append(q_c @ S + scores @ u)              # earlier chunks + this chunk
        S = S + k_c.transpose(-2, -1) @ u                 # fold this chunk into memory
    return torch.cat(outputs, dim=2)[:, :, :T], S


class ChunkedDeltaNetAttention(DeltaNetAttention):
    """Chapter 3's attention, with prompts processed chunk by chunk."""

    chunk_size = 16

    def forward(self, x, past=None, use_cache=False, trace=None):
        if x.size(1) == 1:
            # Decoding one token: a chunk would only add padding, so use the loop.
            return super().forward(x, past, use_cache, trace)
        q, k, v, beta = self.project(x)
        S, past_length = self.initial_state(q, past)
        o, S = chunked_delta_rule(q, k, v, beta, S, self.chunk_size)
        if trace is not None:
            T = q.size(2)
            trace["Q, K after SiLU + unit length"] = tuple(q.shape)
            trace["chunks of size C"] = f"{-(-T // self.chunk_size)} x {self.chunk_size}"
            trace["W, U_partial per chunk"] = (q.size(0), q.size(1), self.chunk_size, q.size(3))
            trace["state S (fixed size)"] = tuple(S.shape)
        present = (S, past_length + q.size(2)) if use_cache else None
        return self.merge_heads(o), present


class ChunkedDeltaGPT(DeltaGPT):
    """DeltaGPT whose attention runs chunk-parallel. Checkpoints are interchangeable."""

    attention_class = ChunkedDeltaNetAttention
