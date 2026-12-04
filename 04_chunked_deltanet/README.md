# 04 — Chunked DeltaNet: the delta rule, a chunk at a time

The DeltaNet from [03_deltanet](../03_deltanet/README.md), computed with the
chunkwise parallel form from Yang et al., 2024, *Parallelizing Linear
Transformers with the Delta Rule over Sequence Length*. Same weights, same
outputs, same gradients: only the order of the arithmetic changes.

## Run it

From the repository root:

```sh
python3 04_chunked_deltanet/demo.py
python3 -m unittest discover -s 04_chunked_deltanet -v
python3 04_chunked_deltanet/train.py   # defaults to CPU; see "Speed" below
```

A chapter 3 checkpoint loads straight into `ChunkedDeltaGPT` and gives the
same logits.

## Why chapter 3 cannot simply be chunked

Chapter 2 sped up linear attention by handling `C` tokens at once: earlier
chunks through `S`, this chunk through a masked `Q Kᵀ` grid. That works because
each token writes `kᵀ v`, and `v` is known up front.

DeltaNet writes `kᵀ u` with `u_t = beta_t (v_t - k_t S_{t-1})`. Each `u` needs
the memory after the previous token, which needs the previous `u`, and so on.

## The trick: split `u` into a known part and a part that waits

Inside one chunk that starts from memory `S_start`, unroll the loop:

```text
u_r = beta_r (v_r - k_r S_start - sum over earlier i in the chunk of (k_r · k_i) u_i)
```

Moving the sum to the left side gives a triangular system for all of the
chunk's `u` at once:

```text
(I + beta · strictly_lower(K Kᵀ)) U = beta (V - K S_start)
```

Solve it once for `V` and once for `K`:

```text
U = U_partial - W @ S_start
U_partial = solve(A, beta V)     # no S: every chunk computes it in parallel
W         = solve(A, beta K)     # no S: every chunk computes it in parallel
```

Only the cheap `- W @ S_start` waits for the previous chunk. After that, the
chunk is ordinary chunked linear attention with `U` in place of `V`:

```python
u = U_partial[c] - W[c] @ S
o = q_c @ S + masked(q_c @ k_cᵀ) @ u   # earlier chunks + this chunk
S = S + k_cᵀ @ u
```

A sequence of `T` tokens now takes `T / C` sequential steps instead of `T`.
`C = 1` is exactly chapter 3's loop; `C = T` is a single parallel step with a
`T x T` grid.

## Read the code in this order

| Where | What to follow |
| --- | --- |
| [chunked_deltanet.py](chunked_deltanet.py), `chunked_delta_rule` | Pad, build `A`, solve for `W` and `U_partial`, then loop over chunks |
| `ChunkedDeltaNetAttention` | Chunks for prompts; chapter 3's loop for one-token decoding |
| [demo.py](demo.py) | Equality with the loop, one chunk's `A`, `W`, `U_partial`, timings |
| [test_chunked_deltanet.py](test_chunked_deltanet.py) | Outputs, states and gradients match chapter 3 for every chunk size |

## Speed

Forward + backward on CPU, batch 32, 4 heads, head size 32 (`demo.py`):

| Tokens | Loop (chapter 3) | C = 16 | C = 64 | Speedup |
| --- | --- | --- | --- | --- |
| 128 | 172.9 ms | 36.2 ms | 13.9 ms | 12.5x |
| 512 | 849.3 ms | 148.2 ms | 55.9 ms | 15.2x |

For the whole training step on CPU, chunking cut 20 steps from 13 s to 4 s.

On Apple's MPS backend, PyTorch's `torch.linalg.solve_triangular` is about
300x slower than a matrix multiply of the same size, so chapter 3's loop can
win there. That is a backend gap, not a property of the algorithm: production
kernels such as flash-linear-attention compute the same `W` and `U` with
custom GPU code. `train.py` therefore defaults to `--device cpu`.

## Results on Tiny Shakespeare (2,000 steps, same settings)

| Model | Device | Training time | Val loss |
| --- | --- | --- | --- |
| 03 DeltaNet, token loop | MPS | 379 s | 1.655 |
| 04 DeltaNet, chunks of 16 | CPU | 402 s | 1.640 |

Run on the same device with the same seed, the two give identical losses
(checked over 20 steps). The small gap above comes from the different
backends' rounding and random numbers, not from a difference in the model.
Chunked training on CPU roughly matches the loop on the GPU; on CPU alone,
the chunked form is about 3x faster per training step.
