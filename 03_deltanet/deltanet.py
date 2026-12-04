"""DeltaNet: linear attention that overwrites memory instead of only adding to it.

Read in this order: delta_rule, DeltaNetAttention, then DeltaGPT.
Everything outside attention (embeddings, blocks, MLP, LayerNorm, lm_head) is
reused unchanged from 01_gpt2.

Linear attention write:  S = S + k^T v                     (old value stays, new is piled on)
Delta rule write:        S = S + k^T (beta * (v - k S))     (replace what k used to read)
"""

import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# Reuse chapter 1's model code instead of copying it.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01_gpt2"))
from model import GPT, CausalSelfAttention  # noqa: E402

# Each layer stores (S, length):
#   S: (B, n_head, head_size, head_size)  key -> value memory; a key k reads k @ S
#   length: how many tokens have been written (for position embeddings)
DeltaState = tuple[torch.Tensor, int]


def delta_rule(q, k, v, beta, S):
    """The delta rule, one token at a time. Returns (outputs, final S).

    q, k, v: (B, h, T, d); beta: (B, h, T, 1); S: (B, h, d, d).
    Keys must be unit length so that k @ (k^T v) gives back exactly v.
    """
    outputs = []
    for t in range(q.size(2)):
        q_t, k_t, v_t, beta_t = (x[:, :, t:t + 1] for x in (q, k, v, beta))
        v_old = k_t @ S                        # 1. read what memory holds at this key
        u_t = beta_t * (v_t - v_old)           # 2. the delta: only what is actually new
        S = S + k_t.transpose(-2, -1) @ u_t    # 3. write, the same outer product as linear attention
        outputs.append(q_t @ S)                # 4. read with the query; no denominator
    return torch.cat(outputs, dim=2), S


class DeltaNetAttention(CausalSelfAttention):
    """CausalSelfAttention's layers plus w_beta; forward runs the delta rule."""

    def __init__(self, config):
        super().__init__(config)
        # New: a write strength per token and head, squashed into (0, 1).
        self.w_beta = nn.Linear(config.n_embd, config.n_head, bias=config.bias)

    def project(self, x):
        """Return q, k, v of shape (B, h, T, d) and beta of shape (B, h, T, 1)."""
        B, T, C = x.shape
        head_size = C // self.n_head
        q, k, v = self.c_attn(x).split(C, dim=-1)
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)
        # SiLU, then scale to unit length: reads of a stored key come back exact.
        q = F.normalize(F.silu(q), dim=-1)
        k = F.normalize(F.silu(k), dim=-1)
        beta = torch.sigmoid(self.w_beta(x)).transpose(1, 2).unsqueeze(-1)
        return q, k, v, beta

    def merge_heads(self, o):
        """(B, h, T, d) -> (B, T, C), then the output projection, as in GPT-2."""
        B, _, T, _ = o.shape
        o = o.transpose(1, 2).contiguous().view(B, T, -1)
        return self.resid_dropout(self.c_proj(o))

    def initial_state(self, q, past):
        if past is None:
            B, h, _, d = q.shape
            return q.new_zeros(B, h, d, d), 0
        return past

    def forward(self, x, past=None, use_cache=False, trace=None):
        q, k, v, beta = self.project(x)
        S, past_length = self.initial_state(q, past)
        o, S = delta_rule(q, k, v, beta, S)
        if trace is not None:
            trace["Q, K after SiLU + unit length"] = tuple(q.shape)
            trace["V"] = tuple(v.shape)
            trace["beta, write strength"] = tuple(beta.shape)
            trace["state S (fixed size)"] = tuple(S.shape)
            trace["beta (batch 0, head 0)"] = beta[0, 0, :, 0].detach().cpu()
        present = (S, past_length + q.size(2)) if use_cache else None
        return self.merge_heads(o), present


class DeltaGPT(GPT):
    """GPT-2 with every attention layer replaced by DeltaNet attention."""

    attention_class = DeltaNetAttention

    def __init__(self, config):
        super().__init__(config)
        for block in self.transformer.h:
            block.attn = self.attention_class(config)
            # Same initialization GPT applies to its own attention layers.
            block.attn.apply(self._init_weights)
            nn.init.normal_(block.attn.c_proj.weight, std=0.02 / math.sqrt(2 * config.n_layer))

    def _past_length(self, past_key_values, idx):
        """Validate a DeltaNet state instead of a KV cache."""
        if past_key_values is None:
            return 0
        if len(past_key_values) != self.config.n_layer:
            raise ValueError("The state must contain one (S, length) per layer.")
        h = self.config.n_head
        d = self.config.n_embd // h
        lengths = set()
        for S, length in past_key_values:
            if tuple(S.shape) != (idx.size(0), h, d, d):
                raise ValueError("State batch size, head count, or head size is incorrect.")
            if S.device != idx.device:
                raise ValueError("State device must match input.")
            lengths.add(length)
        if len(lengths) != 1:
            raise ValueError("Every layer's state must have the same length.")
        return lengths.pop()
