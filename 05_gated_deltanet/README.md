# 05 — Gated DeltaNet: the delta rule plus a forget gate

The DeltaNet from [03_deltanet](../03_deltanet/README.md) with one more
learned number per token and head, the forget gate `alpha`. It follows Yang,
Kautz and Hatamizadeh, 2024, *Gated Delta Networks: Improving Mamba2 with
Delta Rule*. Prompts run chunk by chunk, using
[04_chunked_deltanet](../04_chunked_deltanet/README.md)'s method plus a decay term.

## Run it

From the repository root:

```sh
python3 05_gated_deltanet/demo.py
python3 -m unittest discover -s 05_gated_deltanet -v
python3 05_gated_deltanet/train.py   # defaults to CPU, as in chapter 4
python3 generate.py --model delta,gated
```

## The problem: DeltaNet cannot forget in general

The delta rule edits one fact at a time: a key that arrives again replaces its
old value. A fact whose key never comes back stays in memory for good. When
the text changes topic, old facts keep taking up the fixed-size state and
interfere with new ones.

Mamba-2 solves this differently. Each token multiplies the whole memory by a
number below one, so everything fades evenly:

```python
S = alpha * S + k.T @ v      # Mamba-2: fade everything, then add
```

But fading is uniform, so it cannot target one fact. The gated delta rule
combines the two ideas:

```python
S = alpha * S                # 1. fade every fact a little (Mamba-2)
v_old = k @ S                # 2. the delta write from chapter 3
u = beta * (v - v_old)
S = S + k.T @ u
o = q @ S
```

| alpha | Meaning |
| --- | --- |
| 1 | Nothing fades: exactly chapter 3's DeltaNet |
| 0.98 | A fact keeps half its strength after about 38 tokens |
| 0 | Wipe the memory; start fresh from this token |

`alpha = sigmoid(w_alpha(x))` depends on the token, so the model decides when
to keep memory and when to clear it. The bias starts at 4, so `alpha` starts
at 0.98 and training begins close to plain DeltaNet. The paper uses Mamba-2's
`exp(-A * softplus(...))` form for alpha; a sigmoid has the same range and is
easier to read.

## Chunking with decay: gamma_r / gamma_i

A value written at token `i` and read at token `r` has been multiplied by
every alpha in between: `alpha_(i+1) * ... * alpha_r`. Write
`gamma_r = alpha_1 * ... * alpha_r`; the product is then `gamma_r / gamma_i`.
This is the multiplicative version of a prefix sum, and in logs it is an
ordinary one: `log gamma_r - log gamma_i`. The code passes `log alpha` for
that reason.

Chapter 4's chunk equations then gain one factor in three places:

```text
A          = I + beta * strictly_lower(K Kᵀ * decay)    decay[r, i] = gamma_r / gamma_i
W          = solve(A, beta * gamma * K)                 S_start has faded by gamma_r
U_partial  = solve(A, beta * V)                         unchanged
U          = U_partial - W @ S_start
o          = (gamma * Q) @ S_start + (Q Kᵀ * decay) @ U
S_end      = gamma_C * S_start + (K * gamma_C / gamma)ᵀ @ U
```

The `decay` matrix is lower triangular, like the causal mask. The code masks
it before taking `exp`, because the entries above the diagonal would be
`exp` of positive numbers and could overflow.

## Read the code in this order

| Where | What to follow |
| --- | --- |
| [gated_deltanet.py](gated_deltanet.py), `gated_delta_rule` | Chapter 3's loop with one new line: `S = alpha * S` |
| `chunked_gated_delta_rule` | Chapter 4's chunks plus `g`, `gamma` and `decay` |
| `GatedDeltaNetAttention`, `GatedDeltaGPT` | `w_alpha`, its starting bias, chunks for prompts, the loop for decoding |
| [demo.py](demo.py) | Topic switch, fading, one chunk's decay matrix, learned alphas |
| [test_gated_deltanet.py](test_gated_deltanet.py) | alpha = 1 is chapter 3, alpha = 0 forgets, chunks match the loop |

## Results on Tiny Shakespeare (2,000 steps, same settings)

| Model | Device | Training time | Val loss |
| --- | --- | --- | --- |
| 01 GPT-2, softmax attention | MPS | 41 s | 1.778 |
| 02 Linear attention | MPS | 44 s | 1.794 |
| 03 DeltaNet, token loop | MPS | 379 s | 1.655 |
| 04 DeltaNet, chunks of 16 | CPU | 402 s | 1.640 |
| 05 Gated DeltaNet, chunks of 16 | CPU | 440 s | 1.624 |

The gate costs about 10% more time than chapter 4 and gives the lowest loss
so far. One run each, so treat small gaps with care.

## What alpha learned

`demo.py` prints the trained model's gates for a short sample. Measured over
5,120 validation characters, taking for each character the head that forgets most:

| Characters | Average alpha |
| --- | --- |
| Letters | 0.65 |
| Spaces, punctuation, line breaks | 0.10 |
| Lowest: comma, space, line break, full stop | 0.08 to 0.14 |

Nobody told the model where words end. It learned on its own to keep memory
inside a word and to nearly wipe at least one head's memory at each word or
line boundary. Other heads stay long-lived (one head in layer 2 averages
0.92), so the layers split into short-term and longer-term memory.

## Limits

- One `alpha` per head scales every channel of the memory by the same amount.
  KDA, the next step in the article, learns a separate decay per channel.
- The chunked form still uses `torch.linalg.solve_triangular`, which is slow
  on Apple's MPS backend; see chapter 4.
- The state still has a fixed size, so recall of exact old details stays
  weaker than softmax attention. Kimi Linear and Kimi K3 add full-attention
  layers for that.
