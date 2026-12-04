"""Run from the repository root: python3 04_chunked_deltanet/demo.py."""

import argparse
import time

import torch
from torch.nn import functional as F

from chunked_deltanet import chunked_delta_rule
from deltanet import delta_rule


def random_inputs(B, h, T, d):
    q = F.normalize(torch.randn(B, h, T, d), dim=-1)
    k = F.normalize(torch.randn(B, h, T, d), dim=-1)
    v = torch.randn(B, h, T, d)
    beta = torch.rand(B, h, T, 1)
    return q, k, v, beta, torch.zeros(B, h, d, d)


def milliseconds(fn, repeats=3):
    """Forward + backward time: training needs both."""
    fn()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) / repeats * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_printoptions(precision=3, sci_mode=False, linewidth=100)

    print("1. Same answer, different order of work")
    q, k, v, beta, S0 = random_inputs(1, 1, 8, 4)
    with torch.no_grad():
        loop_o, _ = delta_rule(q, k, v, beta, S0)
        for C in (1, 2, 4, 8):
            chunk_o, _ = chunked_delta_rule(q, k, v, beta, S0, C)
            steps = 8 // C
            print(f"  chunk size {C}: {steps} sequential step{'s' if steps > 1 else ''}, "
                  f"max difference from the loop {(chunk_o - loop_o).abs().max().item():.1e}")
    print("  C = 1 is chapter 3's loop. C = T is one fully parallel step.")

    print("\n2. The pieces of one chunk (C = 4, head size 4)")
    C = 4
    kc, vc, bc = k[0, 0, :C], v[0, 0, :C], beta[0, 0, :C]
    A = torch.eye(C) + (bc * (kc @ kc.T)).tril(-1)
    W = torch.linalg.solve_triangular(A, bc * kc, upper=False, unitriangular=True)
    U_partial = torch.linalg.solve_triangular(A, bc * vc, upper=False, unitriangular=True)
    print(f"  A = I + beta * strictly_lower(K K^T), how token r's write depends on earlier ones:\n{A}")
    print(f"  W (C x d), multiplies the starting state:\n{W}")
    print(f"  U_partial (C x d), the deltas if the chunk started from an empty memory:\n{U_partial}")
    print("  True deltas: U = U_partial - W @ S_start. Only this line waits for the previous chunk.")

    print("\n3. Forward + backward time on CPU, batch 32, 4 heads, head size 32")
    print(f"  {'tokens':>6} | {'loop (ch. 3)':>12} | {'C = 16':>8} | {'C = 64':>8} | speedup")
    for T in (128, 512):
        inputs = [x.requires_grad_() for x in random_inputs(32, 4, T, 32)[:4]]
        S0 = torch.zeros(32, 4, 32, 32)
        loop = milliseconds(lambda: delta_rule(*inputs, S0)[0].sum().backward())
        c16 = milliseconds(lambda: chunked_delta_rule(*inputs, S0, 16)[0].sum().backward())
        c64 = milliseconds(lambda: chunked_delta_rule(*inputs, S0, 64)[0].sum().backward())
        print(f"  {T:6d} | {loop:9.1f} ms | {c16:5.1f} ms | {c64:5.1f} ms | {loop / c64:5.1f}x")
    print("  Fewer, bigger matrix multiplies keep the hardware busy. The loop pays")
    print("  per-token overhead T times; chunks pay it T / C times.")
    print("  On Apple's MPS backend PyTorch's triangular solve is slow, so the loop")
    print("  can win there. Production kernels (e.g. flash-linear-attention) avoid that.")


if __name__ == "__main__":
    main()
