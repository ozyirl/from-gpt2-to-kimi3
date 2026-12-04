"""Run from the repository root: python3 03_deltanet/demo.py."""

import argparse

import torch
from torch.nn import functional as F

from deltanet import DeltaGPT, delta_rule
from model import GPTConfig


def additive_write(k, v):
    """Linear attention's memory: S = sum of k^T v, nothing is ever removed."""
    return k.transpose(-2, -1) @ v


def read_error(S, k, v):
    """Average distance between what each key reads back and what it stored."""
    return ((k @ S - v).norm(dim=-1) / v.norm(dim=-1)).mean().item()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_printoptions(precision=2, sci_mode=False, linewidth=100)

    print("1. Update one fact: write key A twice, then read key A back")
    keys = torch.eye(4)[[0, 1, 0]].view(1, 1, 3, 4)  # key A, key B, key A again
    values = torch.tensor([[1.0, 2, 3, 4], [9.0, 9, 9, 9], [5.0, 6, 7, 8]]).view(1, 1, 3, 4)
    beta = torch.ones(1, 1, 3, 1)
    key_a = keys[:, :, :1]
    _, delta_S = delta_rule(keys, keys, values, beta, torch.zeros(1, 1, 4, 4))
    print(f"  stored for A: {values[0, 0, 0].tolist()}, then {values[0, 0, 2].tolist()}")
    print(f"  linear attention reads A: {(key_a @ additive_write(keys, values)).flatten().tolist()}"
          "  <- both values piled together")
    print(f"  delta rule reads A:       {(key_a @ delta_S).flatten().tolist()}"
          "  <- the old value was replaced")

    print("\n2. Store N random facts in a 16 x 16 memory, then read them all back")
    print("  (error 0 = perfect recall; facts with random keys interfere)")
    d = 16
    print(f"  {'facts':>5} | {'linear: all':>11} | {'delta: all':>10} | "
          f"{'linear: newest':>14} | {'delta: newest':>13}")
    for n in (4, 16, 64, 256):
        k = F.normalize(torch.randn(1, 1, n, d), dim=-1)
        v = torch.randn(1, 1, n, d)
        linear_S = additive_write(k, v)
        _, delta_S = delta_rule(k, k, v, torch.ones(1, 1, n, 1), torch.zeros(1, 1, d, d))
        newest = slice(n - 1, n)
        print(f"  {n:5d} | {read_error(linear_S, k, v):11.2f} | {read_error(delta_S, k, v):10.2f} | "
              f"{read_error(linear_S, k[:, :, newest], v[:, :, newest]):14.2f} | "
              f"{read_error(delta_S, k[:, :, newest], v[:, :, newest]):13.2f}")
    print("  Linear attention's errors keep growing because nothing leaves memory.")
    print("  The delta rule always recalls the newest fact exactly (with beta = 1);")
    print("  older facts fade as newer, overlapping keys overwrite them.")

    print("\n3. Inside the model: beta decides how strongly each token writes")
    config = GPTConfig(block_size=64, vocab_size=12, n_layer=2, n_head=2, n_embd=32)
    model = DeltaGPT(config).eval()
    trace = {}
    ids = torch.tensor([[0, 1, 2, 3, 4, 5]])
    model(ids, trace=trace)
    for name in ("Q, K after SiLU + unit length", "V", "beta, write strength",
                 "state S (fixed size)", "beta (batch 0, head 0)"):
        print(f"  {name:30s} {trace[name]}")
    print("  Untrained, beta is about 0.5 everywhere; training learns when to overwrite.")
    print(f"  Parameters: {model.num_parameters():,} "
          f"(GPT-2 shape + {config.n_layer} x Linear({config.n_embd}, {config.n_head}) for beta)")


if __name__ == "__main__":
    main()
