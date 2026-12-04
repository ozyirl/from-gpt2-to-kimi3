# 02 — Linear attention: a fixed-size state instead of a growing KV cache

The GPT from [01_gpt2](../01_gpt2/README.md) with one change: every attention
layer uses linear attention (Katharopoulos et al., 2020). Embeddings, blocks,
MLP, LayerNorm, the tied head and every weight shape are reused unchanged, so
both models have exactly the same parameter count.

## Run it

From the repository root:

```sh
python3 02_linear_attention/demo.py
python3 -m unittest discover -s 02_linear_attention -v
python3 02_linear_attention/train.py   # same loop and flags as 01_gpt2/train.py
```

## The one idea

GPT-2 computes `softmax(Q Kᵀ) V`. Softmax sits between the two matrix
products, so every new query must be compared with every stored key, and the
KV cache grows by one row per token.

Linear attention makes q and k positive **separately**, with `phi(x) = ELU(x) + 1`,
and drops the softmax. With nothing between the products, they can be regrouped:

```text
(phi(Q) phi(K)ᵀ) V   =   phi(Q) (phi(K)ᵀ V)
   T x T grid             d x d running sum S
```

`S = Σ phi(k_i)ᵀ v_i` is the same size after 10 tokens or a million. A running
sum `z = Σ phi(k_i)` provides the normalizer, so outputs remain a weighted
average of values, just as in softmax attention.

## Read the code in this order

| Where | What to follow |
| --- | --- |
| [linear_attention.py](linear_attention.py), `LinearAttention.forward` | Steps 1–5: feature map, read the state, this chunk's masked scores, normalize, update the state |
| `LinearGPT` | Swaps the attention layer into chapter 1's `GPT`; validates `(S, z, length)` states |
| [demo.py](demo.py) | Attention matrix, KV cache vs state per decode step, GPT-2-scale memory |
| [test_linear_attention.py](test_linear_attention.py) | Causality, one-token-at-a-time vs full pass, constant state size |

One `forward` covers both forms. Without a state it is the **parallel** form
used for training: a causal `T x T` score grid, masked with `0` rather than
`-inf`. With a state and one new token it is the **recurrent** form used for
decoding: `o = phi(q) S / phi(q) z`. Multi-token chunks combine both. The tests
check that every chunking gives the same logits.

## Results on Tiny Shakespeare (2,000 steps, 818K parameters, same settings)

| Model | Val loss |
| --- | --- |
| 01 GPT-2 (softmax) | 1.778 |
| 02 linear attention | 1.794 |

Slightly worse at equal size, as expected: ELU+1 scores are flatter than
softmax's, so the model focuses less sharply. Training here is still
O(T²) because the parallel form builds a `T x T` grid; the memory savings
apply to decoding.

## Limits that motivate the next chapters

- **Blurry recall.** Every token is added into one `d x d` matrix, so a single
  old token cannot be retrieved as precisely as with a full KV cache.
- **No forgetting.** `S` only ever grows by addition. DeltaNet replaces the
  addition with an error-correcting update, and Gated DeltaNet adds decay.
- **Modest real speedups.** Large claimed speedups compare against decoding
  without a KV cache; gains over a modern KV-cached model are smaller.
