"""Run from the repository root: python3 05_gated_deltanet/demo.py."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from gated_deltanet import GatedDeltaGPT, chunked_gated_delta_rule, gated_delta_rule
from deltanet import delta_rule  # importable once gated_deltanet set the path
from model import GPTConfig
from tokenizer import CharTokenizer

HERE = Path(__file__).resolve().parent
SAMPLE = "ROMEO:\nBut soft, what light through yonder window breaks?\n\nJULIET:\nAy me!"


def fmt(row):
    return "[" + ", ".join(f"{x:4.1f}" for x in row.tolist()) + "]"


@torch.inference_mode()
def topic_switch():
    print("1. Topic switch: store facts A and B, then a new topic starts")
    d = 4
    eye = torch.eye(d)
    # Tokens: write A, write B, then a "new topic" token that writes C.
    k = eye[[0, 1, 2]].view(1, 1, 3, d)
    v = torch.tensor([[1.0, 1, 1, 1], [2.0, 2, 2, 2], [3.0, 3, 3, 3]]).view(1, 1, 3, d)
    beta = torch.ones(1, 1, 3, 1)
    S0 = torch.zeros(1, 1, d, d)
    _, delta_S = delta_rule(k, k, v, beta, S0)
    # alpha = 0 on the third token: forget everything, then write C.
    alpha = torch.tensor([1.0, 1.0, 0.0]).view(1, 1, 3, 1)
    _, gated_S = gated_delta_rule(k, k, v, beta, alpha.log(), S0)
    print(f"  {'read key':8} | {'DeltaNet':24} | Gated, alpha = 0 at C")
    for i, name in enumerate("ABC"):
        key = k[:, :, i:i + 1]
        print(f"  {name:8} | {fmt((key @ delta_S).flatten()):24} | {fmt((key @ gated_S).flatten())}")
    print("  DeltaNet can only overwrite a key it is given again, so A and B stay.")
    print("  One alpha = 0 clears every old fact at once; C is still written in full.")


@torch.inference_mode()
def fading():
    print("\n2. Fading: write one fact, then let tokens pass that write nothing")
    d, T = 4, 41
    k = torch.eye(d)[[0] + [1] * (T - 1)].view(1, 1, T, d)
    v = torch.ones(1, 1, T, d)
    beta = torch.zeros(1, 1, T, 1)
    beta[:, :, 0] = 1.0                       # only the first token writes
    print(f"  {'alpha':>5} | " + " | ".join(f"after {t:2d}" for t in (1, 10, 20, 40)))
    for a in (1.0, 0.98, 0.9, 0.5):
        log_alpha = torch.full((1, 1, T, 1), a).log()
        o, _ = gated_delta_rule(k[:, :, :1].expand(1, 1, T, d), k, v, beta, log_alpha,
                                torch.zeros(1, 1, d, d))
        kept = o[0, 0, :, 0]                  # what key A reads back after each token
        print(f"  {a:5.2f} | " + " | ".join(f"{kept[t].item():8.3f}" for t in (1, 10, 20, 40)))
    print("  After t tokens the fact is multiplied by alpha^t: the gamma_r / gamma_i")
    print("  term in the chunked math. In logs, a product becomes a running sum.")


@torch.inference_mode()
def chunks():
    print("\n3. Chunks: same answer as the loop; decay enters as a C x C matrix")
    torch.manual_seed(0)
    B, h, T, d = 1, 2, 20, 8
    q = F.normalize(torch.randn(B, h, T, d), dim=-1)
    k = F.normalize(torch.randn(B, h, T, d), dim=-1)
    v = torch.randn(B, h, T, d)
    beta = torch.rand(B, h, T, 1)
    log_alpha = torch.empty(B, h, T, 1).uniform_(0.5, 1.0).log()
    expected, _ = gated_delta_rule(q, k, v, beta, log_alpha, torch.zeros(B, h, d, d))
    for C in (1, 4, 16, 20):
        o, _ = chunked_gated_delta_rule(q, k, v, beta, log_alpha, torch.zeros(B, h, d, d), C)
        steps = -(-T // C)
        print(f"  chunk size {C:2d}: {steps:2d} sequential step{'s' if steps > 1 else ' '}, "
              f"max difference from loop {(o - expected).abs().max().item():.1e}")
    g = log_alpha[0, 0, :4].cumsum(0)
    decay = (g - g.T).masked_fill(~torch.ones(4, 4, dtype=torch.bool).tril(), float("-inf")).exp()
    alphas = " ".join(f"{a:.2f}" for a in log_alpha[0, 0, :4, 0].exp().tolist())
    print(f"  alphas of the first 4 tokens: {alphas}")
    print("  decay[r, i] = alpha_(i+1) * ... * alpha_r (how much write i faded by read r):")
    for row in decay:
        print("   ", " ".join(f"{x:4.2f}" for x in row.tolist()))


@torch.inference_mode()
def inside_the_model():
    print("\n4. Inside the model: what alpha learned on Tiny Shakespeare")
    path = HERE / "out" / "ckpt.pt"
    if not path.exists():
        model = GatedDeltaGPT(GPTConfig(block_size=64, vocab_size=12, n_layer=2,
                                        n_head=2, n_embd=32)).eval()
        trace = {}
        model(torch.tensor([[0, 1, 2, 3, 4, 5]]), trace=trace)
        print(f"  untrained alpha (head 0): {trace['alpha (batch 0, head 0)']}")
        print("  Starts at sigmoid(4) = 0.98 everywhere, so training begins as DeltaNet.")
        print("  Train with python3 05_gated_deltanet/train.py to see learned gates.")
        return
    checkpoint = torch.load(path, map_location="cpu")
    model = GatedDeltaGPT(GPTConfig(**checkpoint["config"])).eval()
    model.load_state_dict(checkpoint["model"])
    tokenizer = CharTokenizer.load(HERE / "out" / "vocab.json")
    ids = torch.tensor([tokenizer.encode(SAMPLE)])
    # Collect alpha for every layer and head with a forward hook on w_alpha.
    alphas = []
    hooks = [block.attn.w_alpha.register_forward_hook(
        lambda _m, _i, out: alphas.append(torch.sigmoid(out[0])))
        for block in model.transformer.h]
    model(ids)
    for hook in hooks:
        hook.remove()
    alpha = torch.stack(alphas)               # (layers, T, heads)
    print(f"  {'layer':>5} | mean alpha per head")
    for layer, a in enumerate(alpha):
        print(f"  {layer:5d} | " + " ".join(f"{m:.2f}" for m in a.mean(0).tolist()))
    # For each character: the strongest forget across heads, averaged over layers
    # and over every place the character appears in the sample.
    strongest = alpha.min(2).values.mean(0)
    by_char = {}
    for t, ch in enumerate(SAMPLE):
        by_char.setdefault(ch, []).append(strongest[t].item())
    ranked = sorted((sum(v) / len(v), ch) for ch, v in by_char.items())
    show = lambda pairs: ", ".join(f"{ch!r} {a:.2f}" for a, ch in pairs)
    print(f"  most forgetting (lowest alpha):  {show(ranked[:5])}")
    print(f"  least forgetting (highest alpha): {show(ranked[-5:][::-1])}")
    print("  alpha is chosen per character: the model learned to clear memory at")
    print("  spaces, punctuation and line breaks, and to keep it inside a word.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    topic_switch()
    fading()
    chunks()
    inside_the_model()


if __name__ == "__main__":
    main()
