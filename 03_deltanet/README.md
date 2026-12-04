# 03 — DeltaNet: overwrite memory instead of only adding to it

The GPT from [01_gpt2](../01_gpt2/README.md) with every attention layer
replaced by the delta rule (Schlag et al., 2021, *Linear Transformers Are
Secretly Fast Weight Programmers*). Like [02_linear_attention](../02_linear_attention/README.md),
it keeps a fixed-size `d x d` memory `S` instead of a growing KV cache.

## Run it

From the repository root:

```sh
python3 03_deltanet/demo.py
python3 -m unittest discover -s 03_deltanet -v
python3 03_deltanet/train.py   # same loop and flags as 01_gpt2/train.py
```

## The problem with linear attention

Linear attention writes `S = S + kᵀ v`. Nothing ever leaves `S`. Write a new
value for a key that is already stored and the two values pile up: reading
that key returns their sum. With more tokens than `S` can hold, every fact
blurs into every other.

## The delta rule

Before writing, read what the memory currently returns for this key, and
write only the difference:

```python
v_old = k @ S                    # 1. what memory holds at this key
u     = beta * (v - v_old)       # 2. the delta: only what is new
S     = S + kᵀ @ u               # 3. the same outer-product write as linear attention
o     = q @ S                    # 4. read with the query
```

With `beta = 1`, reading `k` afterwards returns exactly `v`: the old value is
replaced. With `beta = 0.25`, it moves a quarter of the way. `beta` comes from
a small learned layer, `w_beta`, so the model decides per token and per head
how strongly to overwrite.

Three details differ from linear attention:

- **Unit-length keys.** `k @ (kᵀ v) = |k|² v`, so a key must have length 1
  for a read to return exactly what was written. `q` and `k` pass through
  SiLU and then `F.normalize`.
- **No denominator.** Linear attention divided by `q · z` to make a weighted
  average. The delta rule keeps `S` bounded by construction, so `o = q @ S`.
- **One extra weight matrix.** `w_beta: Linear(n_embd, n_head)` per layer, the
  only new parameters.

## Read the code in this order

| Where | What to follow |
| --- | --- |
| [deltanet.py](deltanet.py), `delta_rule` | The four lines above, in a loop over tokens |
| `DeltaNetAttention` | Projects `q, k, v, beta`, runs `delta_rule`, merges heads |
| `DeltaGPT` | Swaps the attention into chapter 1's `GPT`; validates `(S, length)` states |
| [demo.py](demo.py) | Updating one fact, recall error as memory fills, `beta` inside the model |
| [test_deltanet.py](test_deltanet.py) | Overwriting, partial `beta`, causality, state equivalence |

## Results on Tiny Shakespeare (2,000 steps, same settings)

| Model | Parameters | Val loss |
| --- | --- | --- |
| 01 GPT-2 (softmax) | 818,048 | 1.778 |
| 02 linear attention | 818,048 | 1.794 |
| 03 DeltaNet | 820,112 | 1.655 |

The 2,064 extra parameters are the `beta` layers. DeltaNet beats linear
attention by a wide margin with the same fixed-size memory: being able to
replace a stored value makes that memory far more useful. It even beats
GPT-2 here, though at 128 characters of context GPT-2's cache is small too, so
this tiny run is not a general verdict on long-context recall.

Training took about 6.5 minutes on Apple Silicon (MPS), against under a
minute for chapters 1 and 2, because `delta_rule` loops over all 128
positions in every layer.

## Limits that motivate the next chapters

- **Training loops over every token.** `v_old` needs the memory after the
  previous token, so `delta_rule` runs one step per token. Chapter 4 computes
  the same result a chunk at a time.
- **Only overwrites, never forgets.** A key that is never written again keeps
  its value forever. Gated DeltaNet adds a decay so stale memory fades.
- **Not the full DeltaNet block.** The paper's layer also adds short
  convolutions on `q, k, v`, an output RMSNorm, and SwiGLU MLPs. This chapter
  changes only the attention rule so it compares cleanly with chapters 1 and 2.
