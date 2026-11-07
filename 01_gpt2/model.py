"""Readable GPT-2 decoder: learned positions, pre-norm blocks, and manual attention.

Read in this order: GPT.forward -> Block.forward -> CausalSelfAttention.forward.
No pretrained weights or tokenizer are needed. See demo.py for a small example.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

# Each layer stores (keys, values), each shaped (B, n_head, past_T, head_size).
KVCache = tuple[torch.Tensor, torch.Tensor]
PastKeyValues = tuple[KVCache, ...]


@dataclass(frozen=True)
class GPTConfig:
    # GPT-2 small dimensions; vocabulary padded as in the supplied example.
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self):
        dimensions = (self.block_size, self.vocab_size, self.n_layer,
                      self.n_head, self.n_embd)
        if any(value <= 0 for value in dimensions):
            raise ValueError("All model dimensions must be positive.")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1).")


class LayerNorm(nn.Module):
    """Normalize each token's features, with a learned scale and optional bias."""

    def __init__(self, n_embd, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_embd))
        self.bias = nn.Parameter(torch.zeros(n_embd)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, (x.size(-1),), self.weight, self.bias, eps=1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x, past=None, use_cache=False, trace=None):
        B, T, C = x.shape  # T counts NEW tokens when a cache is supplied.
        head_size = C // self.n_head

        # Three learned projections, computed together then separated.
        q, k, v = self.c_attn(x).split(C, dim=-1)  # each (B, T, C)
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)
        # Each head now has its own (B, n_head, T, head_size) tensors.

        past_length = 0 if past is None else past[0].size(-2)
        if past is not None:
            # Only new K/V were projected. Reuse the previous tokens' K/V.
            k = torch.cat((past[0], k), dim=-2)
            v = torch.cat((past[1], v), dim=-2)
        present = (k, v) if use_cache else None

        # Scores: (B, n_head, new_T, past_T + new_T).
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_size)

        # Absolute positions matter with a cache. A query at position p may
        # see keys 0..p, including itself, but never a future position.
        query_positions = torch.arange(past_length, past_length + T, device=x.device)
        key_positions = torch.arange(k.size(-2), device=x.device)
        allowed = key_positions[None, :] <= query_positions[:, None]
        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = F.softmax(scores, dim=-1)

        # Weighted sums of values, then concatenate the heads.
        y = self.attn_dropout(weights) @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))

        if trace is not None:
            trace["Q"] = tuple(q.shape)
            trace["K (including cache)"] = tuple(k.shape)
            trace["V (including cache)"] = tuple(v.shape)
            trace["attention scores"] = tuple(scores.shape)
            trace["causal mask"] = allowed.detach().cpu()
            # Only one head in one batch item, so the printed matrix is small.
            trace["attention weights (batch 0, head 0)"] = weights[0, 0].detach().cpu()
        return y, present


class MLP(nn.Module):
    """A separate feature transformation at each token: C -> 4C -> C."""

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU(approximate="tanh")  # GPT-2's tanh approximation
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    """Pre-norm attention and MLP, each followed by a residual addition."""

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, config.bias)
        self.mlp = MLP(config)

    def forward(self, x, past=None, use_cache=False, trace=None):
        attention_output, present = self.attn(self.ln_1(x), past, use_cache, trace)
        x = x + attention_output
        x = x + self.mlp(self.ln_2(x))
        return x, present


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.n_embd),
            "wpe": nn.Embedding(config.block_size, config.n_embd),
            "drop": nn.Dropout(config.dropout),
            "h": nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            "ln_f": LayerNorm(config.n_embd, config.bias),
        })
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # The same matrix is used to look up tokens and score vocabulary items.
        self.lm_head.weight = self.transformer.wte.weight
        self.apply(self._init_weights)
        for name, parameter in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(parameter, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _past_length(self, past_key_values, idx):
        """Catch common cache mistakes before positional embeddings are applied."""
        if past_key_values is None:
            return 0
        if len(past_key_values) != self.config.n_layer:
            raise ValueError("The cache must contain one (K, V) pair per layer.")
        length = None
        for k, v in past_key_values:
            if k.ndim != 4 or k.shape != v.shape:
                raise ValueError("Cached K and V must have the same 4D shape.")
            expected = (idx.size(0), self.config.n_head, k.size(-2),
                        self.config.n_embd // self.config.n_head)
            if tuple(k.shape) != expected:
                raise ValueError("Cache batch size, head count, or head size is incorrect.")
            if k.device != idx.device or v.device != idx.device or k.dtype != v.dtype:
                raise ValueError("Cache device must match input; K/V dtypes must match.")
            if length is not None and k.size(-2) != length:
                raise ValueError("Every layer's cache must have the same sequence length.")
            length = k.size(-2)
        return length

    def forward(self, idx, *, past_key_values=None, use_cache=False,
                last_token_only=False, trace=None):
        """Return (logits, cache_or_None).

        idx: integer token IDs of shape (B, T). With a cache, pass ONLY new IDs.
        logits: (B, T, vocab_size), or (B, 1, vocab_size) if last_token_only.
        For cached inference, use model.eval() and torch.no_grad()/inference_mode().
        Never reuse a cache with a different prompt or after changing weights.
        """
        if idx.ndim != 2 or idx.size(0) == 0 or idx.size(1) == 0:
            raise ValueError("idx must have shape (nonempty batch, nonempty sequence).")
        past_length = self._past_length(past_key_values, idx)
        T = idx.size(1)
        if past_length + T > self.config.block_size:
            raise ValueError("Cached + new tokens exceed block_size; start a new context.")

        # Without cache: 0..T-1. With cache: past_T..past_T+T-1.
        pos = torch.arange(past_length, past_length + T, device=idx.device)
        tok_emb = self.transformer.wte(idx)  # (B, T, C)
        pos_emb = self.transformer.wpe(pos)  # (T, C), broadcast over batch
        x = self.transformer.drop(tok_emb + pos_emb)
        if trace is not None:
            trace["token IDs"] = tuple(idx.shape)
            trace["position IDs"] = pos.detach().cpu().tolist()
            trace["token embeddings"] = tuple(tok_emb.shape)
            trace["position embeddings"] = tuple(pos_emb.shape)
            trace["embedding sum"] = tuple(x.shape)

        presents = []
        for i, block in enumerate(self.transformer.h):
            past = None if past_key_values is None else past_key_values[i]
            x, present = block(x, past, use_cache, trace if i == 0 else None)
            if use_cache:
                presents.append(present)
            if trace is not None:
                trace[f"block {i} output"] = tuple(x.shape)
        x = self.transformer.ln_f(x)
        # Optional inference optimization: avoid vocabulary projection at old positions.
        logits = self.lm_head(x[:, -1:, :] if last_token_only else x)
        if trace is not None:
            trace["final hidden states"] = tuple(x.shape)
            trace["vocabulary logits"] = tuple(logits.shape)
        return logits, tuple(presents) if use_cache else None

    @torch.inference_mode()
    def generate(self, idx, max_new_tokens, *, use_cache=True):
        """Greedy decoding; returns prompt + generated IDs. Does not slide context."""
        if self.training:
            raise ValueError("Call model.eval() before generating.")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative.")
        # The final generated token is returned, but need not be forwarded again.
        if idx.size(1) + max(0, max_new_tokens - 1) > self.config.block_size:
            raise ValueError("Generation would exceed block_size; use fewer new tokens.")
        cache = None
        new_input = idx
        for _ in range(max_new_tokens):
            logits, cache = self(new_input, past_key_values=cache,
                                 use_cache=use_cache, last_token_only=True)
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            idx = torch.cat((idx, next_id), dim=1)
            # After prefill, the cached path forwards only the newly selected token.
            new_input = next_id if use_cache else idx
        return idx

    def num_parameters(self):
        # parameters() counts the shared embedding/head matrix only once.
        return sum(parameter.numel() for parameter in self.parameters())
