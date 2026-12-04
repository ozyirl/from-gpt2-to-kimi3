"""Linear attention: the GPT from 01_gpt2 with softmax attention swapped out.

Read in this order: LinearAttention.forward, then LinearGPT.
Everything else (embeddings, blocks, MLP, LayerNorm, lm_head) is reused unchanged.

Softmax attention:  softmax(Q K^T) V       needs every past K and V (a growing cache)
Linear attention:   phi(Q) (phi(K)^T V)    needs only a fixed d x d running sum S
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

# Each layer stores (S, z, length):
#   S: (B, n_head, head_size, head_size)  running sum of phi(k)^T v
#   z: (B, n_head, head_size)             running sum of phi(k), for normalizing
#   length: how many tokens have been folded in (for position embeddings)
LinearState = tuple[torch.Tensor, torch.Tensor, int]


def feature_map(x):
    """ELU + 1: a positive stand-in for softmax's exp, applied to q and k separately."""
    return F.elu(x) + 1


class LinearAttention(CausalSelfAttention):
    """Same layers as CausalSelfAttention (c_attn, c_proj); only forward differs."""

    def forward(self, x, past=None, use_cache=False, trace=None):
        B, T, C = x.shape  # T counts NEW tokens when a state is supplied.
        head_size = C // self.n_head

        # Identical to GPT-2: one projection, split into Q, K, V, then into heads.
        q, k, v = self.c_attn(x).split(C, dim=-1)
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2)  # (B, h, T, d)
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)

        # Step 1. Make q and k positive SEPARATELY. Softmax instead applies exp
        # to q.k jointly, which is what prevents regrouping the matmuls.
        q = feature_map(q)
        k = feature_map(k)

        # Step 2. Earlier tokens: read the fixed-size summary, never their K/V.
        if past is None:
            S = q.new_zeros(B, self.n_head, head_size, head_size)
            z = q.new_zeros(B, self.n_head, head_size)
            past_length = 0
        else:
            S, z, past_length = past
        numerator = q @ S                    # (B,h,T,d) @ (B,h,d,d) -> (B,h,T,d)
        denominator = q @ z.unsqueeze(-1)    # (B,h,T,d) @ (B,h,d,1) -> (B,h,T,1)

        # Step 3. Tokens in this chunk: GPT-2's Q K^T, but with no exp and no
        # scaling, and future positions masked with 0 instead of -inf.
        scores = q @ k.transpose(-2, -1)     # (B, h, T, T), all positive
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~causal, 0.0)
        numerator = numerator + scores @ v
        denominator = denominator + scores.sum(dim=-1, keepdim=True)

        # Step 4. Divide by the sum: a weighted average of values, as in softmax.
        y = numerator / denominator          # (B, h, T, d)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))

        # Step 5. Fold this chunk into the summary. Its size never changes.
        present = None
        if use_cache:
            S = S + k.transpose(-2, -1) @ v  # (B,h,d,T) @ (B,h,T,d) -> (B,h,d,d)
            z = z + k.sum(dim=-2)
            present = (S, z, past_length + T)

        if trace is not None:
            trace["Q after ELU+1"] = tuple(q.shape)
            trace["K after ELU+1"] = tuple(k.shape)
            trace["V"] = tuple(v.shape)
            trace["state S (fixed size)"] = tuple(S.shape)
            trace["normalizer z"] = tuple(z.shape)
            trace["scores within this chunk"] = tuple(scores.shape)
            if past_length == 0:
                # Only meaningful without a state: cached tokens are compressed
                # into S, so their individual weights no longer exist.
                weights = scores / scores.sum(dim=-1, keepdim=True)
                trace["attention weights (batch 0, head 0)"] = weights[0, 0].detach().cpu()
        return y, present


class LinearGPT(GPT):
    """GPT-2 with every attention layer replaced by LinearAttention."""

    def __init__(self, config):
        super().__init__(config)
        for block in self.transformer.h:
            block.attn = LinearAttention(config)
            # Same initialization GPT applies to its own attention layers.
            block.attn.apply(self._init_weights)
            nn.init.normal_(block.attn.c_proj.weight, std=0.02 / math.sqrt(2 * config.n_layer))

    def _past_length(self, past_key_values, idx):
        """Validate a linear-attention state instead of a KV cache."""
        if past_key_values is None:
            return 0
        if len(past_key_values) != self.config.n_layer:
            raise ValueError("The state must contain one (S, z, length) per layer.")
        h = self.config.n_head
        d = self.config.n_embd // h
        lengths = set()
        for S, z, length in past_key_values:
            if tuple(S.shape) != (idx.size(0), h, d, d) or tuple(z.shape) != (idx.size(0), h, d):
                raise ValueError("State batch size, head count, or head size is incorrect.")
            if S.device != idx.device or z.device != idx.device:
                raise ValueError("State device must match input.")
            lengths.add(length)
        if len(lengths) != 1:
            raise ValueError("Every layer's state must have the same length.")
        return lengths.pop()
