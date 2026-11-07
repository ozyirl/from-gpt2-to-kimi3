# 01 — GPT-2: the decoder-only baseline

This chapter turns the GPT-2 section you supplied into runnable PyTorch.
It implements learned token/position embeddings, causal multi-head attention,
pre-norm residual blocks, a GELU MLP, a final layer norm, and a tied vocabulary
head. Attention is written out as matrix multiplications, masking, and softmax
so you can inspect every step.

The default demo uses **random weights** and a tiny word vocabulary. It teaches
the architecture; it is not a pretrained GPT-2 model and will not generate
meaningful language. No encoder or cross-attention is involved.

## Run it

From the repository root, with Python 3.10 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r 01_gpt2/requirements.txt
python 01_gpt2/demo.py
```

If your Python already has PyTorch installed, run `python3 01_gpt2/demo.py`
directly. The demo runs on CPU and downloads no weights or data.

Try another prompt or random initialization:

```sh
python 01_gpt2/demo.py --prompt "the dog ran" --new-tokens 6
python 01_gpt2/demo.py --seed 7
python -m unittest discover -s 01_gpt2 -v
```

The teaching tokenizer splits on whitespace, is case-sensitive, and accepts:

```text
the cat sat on a mat dog ran near tree . <end>
```

Each word is one token here. Real GPT-2 uses a byte-level BPE tokenizer with
50,257 vocabulary entries. `<end>` is just another demo vocabulary entry;
generation runs for the requested number of tokens.

## Read the code in this order

| File / entry point | What to follow |
| --- | --- |
| [model.py](model.py), `GPT.forward` | IDs → embeddings → blocks → logits |
| `Block.forward` | Two residual connections, each with normalization before its branch |
| `CausalSelfAttention.forward` | Q/K/V → split heads → masked scores → weighted values |
| `MLP.forward` | Per-token feature expansion from C to 4C, GELU, then back to C |
| [demo.py](demo.py) | Print shapes and probabilities, compare decoding with/without cache |
| [test_model.py](test_model.py) | Numerical checks of causality, caching, and next-token learning |

Start with the main forward path. Return to the cache validation helper after
you understand a normal forward pass.

## One forward pass

```mermaid
flowchart TD
    IDs[Token IDs] --> Tok[Token embeddings]
    Pos[Position IDs] --> PE[Learned position embeddings]
    Tok --> Sum[Add embeddings, then dropout]
    PE --> Sum
    Sum --> X[Block input x]
    X --> LN1[LayerNorm 1]
    LN1 --> Attn[Causal multi-head self-attention]
    X --> Add1[Residual add]
    Attn --> Add1
    Add1 --> LN2[LayerNorm 2]
    LN2 --> MLP[Linear C to 4C, GELU, linear 4C to C]
    Add1 --> Add2[Residual add]
    MLP --> Add2
    Add2 --> More[Repeat for remaining blocks]
    More --> Final[Final LayerNorm]
    Final --> Head[Vocabulary head]
    Head --> Logits[Next-token logits]
```

For the default prompt `the cat sat`, IDs are `[[0, 1, 2]]`. Here `B=1`,
`T=3`, `C=32`, there are two heads, and each head has `D=C/2=16` features.

| Stage | Default shape | Meaning |
| --- | --- | --- |
| Input IDs | `(1, 3)` | One sequence, three token IDs |
| Token embeddings | `(1, 3, 32)` | A learned 32-number vector per token |
| Position embeddings | `(3, 32)` | A learned vector per position, broadcast over the batch |
| Embedding sum / block outputs | `(1, 3, 32)` | One hidden vector per position |
| Q, K, V after splitting heads | `(1, 2, 3, 16)` | Each head works with 16 features |
| Attention scores / weights | `(1, 2, 3, 3)` | A row for each query, a column for each key |
| Final hidden states | `(1, 3, 32)` | Contextual vectors after the final normalization |
| Logits | `(1, 3, 12)` | Twelve vocabulary scores for each position |

Queries describe what each position looks for; keys describe what positions
can match; values supply the information to combine. These are learned linear
projections of normalized hidden states, not token IDs.

For each head the calculation is:

```text
scores  = (Q @ K.transpose(-2, -1)) / sqrt(D)
weights = softmax(scores with future positions set to -infinity)
output  = weights @ V
```

The default run prints this matrix for the first head in the first block
(last decimals may vary with PyTorch/platform):

```text
tensor([[1.000, 0.000, 0.000],
        [0.501, 0.499, 0.000],
        [0.329, 0.335, 0.336]])
```

Row 0 can see only `the`. Row 1 can see `the` and `cat`. Row 2 can see all three
tokens. Every row sums to one before attention dropout. The zeroes above the
diagonal enforce causality: changing a later token cannot change earlier
positions' outputs. The demo runs in evaluation mode, so dropout is disabled.

## Reading the logits

The vocabulary head multiplies each final hidden vector by the shared token
embedding matrix, producing one score for every possible next token. Scores
can be negative and do not sum to one. Applying softmax across the vocabulary
produces probabilities.

| Input position | Available context | Its logit row predicts |
| --- | --- | --- |
| 0: `the` | `the` | The token after `the` |
| 1: `cat` | `the cat` | The token after `the cat` |
| 2: `sat` | `the cat sat` | The token to append to the current prompt |

The default run chooses `.` after `the cat sat` and generates
`the cat sat . . . .`. This is an observation of a seeded random model, not a
learned prediction. The decoder uses **greedy selection** (`argmax`); it does
not sample from the probabilities.

During next-token training, all positions supply useful predictions. For the
four-token example `the cat sat .`, the shifted inputs and targets are:

```text
inputs:   the  cat  sat
targets:  cat  sat  .
```

The backward-pass test computes cross-entropy against these kinds of shifted
targets. There is no training loop or downloaded checkpoint in this chapter.

## Prefill versus cached decoding

**Prefill** processes all prompt positions. Those hidden states are needed:
later positions attend to earlier ones at every layer. Only the final position's
vocabulary logits are needed to choose the next generated token.
`last_token_only=True` saves the vocabulary projection for the other positions;
by itself it does not save their work inside the Transformer blocks.

**Without a cache**, appending a token and forwarding the growing sequence
recomputes the old positions' projections and hidden states.

**With a KV cache**, each layer retains its own old key/value vectors. Causality
means those vectors remain valid when future tokens arrive. Only the new token
passes through embeddings, projections, and MLPs. Its query attends to the old
cached keys/values together with its own new key/value.

After processing `the cat sat`, each layer holds K and V of shape `(1, 2, 3, 16)`.
After appending the selected token:

| Tensor | Shape |
| --- | --- |
| New input IDs | `(1, 1)` |
| New Q | `(1, 2, 1, 16)` |
| Cached + new K, V | `(1, 2, 4, 16)` each |
| Attention scores | `(1, 2, 1, 4)` |
| New logits | `(1, 1, 12)` |

The new token's position ID is **3**, not 0. The mask also uses absolute
positions, so the single query can see all four keys. This implementation
supports multiple new tokens per cached call too; each receives the appropriate
position and causal visibility.

Minimal use from a Python session started inside `01_gpt2`:

```python
import torch
from model import GPT, GPTConfig

model = GPT(GPTConfig(block_size=32, vocab_size=12,
                      n_layer=2, n_head=2, n_embd=32)).eval()
prompt = torch.tensor([[0, 1, 2]])

with torch.inference_mode():
    logits, cache = model(prompt, use_cache=True)  # prefill
    next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    logits, cache = model(next_id, past_key_values=cache, use_cache=True)
    # logits now predict the token AFTER next_id.
```

Supply only new token IDs when passing a cache. Start with a fresh cache for a
different prompt or after changing model weights. Cached plus new tokens must
fit `block_size`; this chapter does not slide or evict the context. `generate`
returns the prompt plus the requested tokens and does not need to forward the
last selected token again.

The demo verifies cached logits against recomputing the full sequence at every
step. A typical float32 difference is around `1e-8` to `1e-7`; different matrix
shapes can produce small rounding differences. It also checks that both greedy
generation paths return identical token IDs for the run.

The comparison loop additionally forwards the final selected token to verify
its logits. That is one more forward pass than generation itself needs.

## Scaling up and the limit of the cache

`GPTConfig()` defaults to 12 layers, 12 heads, C=768, a 1,024-token context, and
the padded 50,304-token vocabulary from your snippet. The demo uses the same
model class with smaller dimensions for quick inspection.

The token embedding and language-model head share one parameter matrix.
Including position embeddings and counting that matrix once gives:

| Configuration | Parameters |
| --- | ---: |
| Tiny demo | 27,904 |
| GPT-2 small with original vocabulary of 50,257 | 124,439,808 |
| GPT-2 small with padded vocabulary of 50,304 | 124,475,904 |

The demo counts full-size parameters on PyTorch's `meta` device, without
allocating their storage or running the full-size model. You can instantiate
`GPT(GPTConfig())` normally to run that larger architecture with random weights.
The tiny demo's tokenizer is not interchangeable with GPT-2's BPE tokenizer.

For this multi-head attention cache:

```text
cache bytes = 2 × layers × batch × cached_tokens × n_embd × bytes_per_element
              ^ K and V
```

For GPT-2 small at batch size 1, float16 cache storage is 4.5 MiB at 128 tokens,
18 MiB at 512, and 36 MiB at 1,024. The tiny demo actually uses float32, and prints
its measured tensor storage. These counts exclude weights, temporary tensors,
allocator overhead, and attention scores.

The cache saves recomputation, but grows linearly with context length. Each new
query still attends over the entire retained history, and reading that history
can become a bandwidth bottleneck. Manual full-sequence attention also creates
a T-by-T score matrix per head. This provides the baseline for later experiments
with attention mechanisms that store a fixed-size recurrent state.

For readability, cache updates concatenate tensors and copy the previous cache.
Production implementations can preallocate storage and use optimized attention
kernels. This walkthrough measures numerical agreement and tensor sizes, not
runtime speedups.

## Things to try

1. Change the prompt and follow the new token IDs, attention rows, and logits.
2. Change `n_head=2` to `n_head=4` in `demo.py`. C stays 32, so each head now has
   8 features. Total K/V storage stays the same.
3. Change `n_layer` or `n_embd` and observe the parameter count and cache bytes.
4. Set a breakpoint at `scores.masked_fill` and inspect scores before and after
   masking. The tests check that future tokens cannot influence earlier logits.

## References

- [Ali's Baseten article](https://www.baseten.co/blog/22580-gpt-2-to-kimi-k3-explained/)
  supplies the learning sequence for this repository; the code here covers its GPT-2 starting point.
- [OpenAI's original GPT-2 implementation](https://github.com/openai/gpt-2/blob/master/src/model.py)
  is the reference for learned positions, causal attention, the GELU approximation,
  tied embeddings, and cached positional offsets.
- [Karpathy's nanoGPT](https://github.com/karpathy/nanoGPT/blob/master/model.py)
  is the reference behind the PyTorch naming and padded configuration in the
  supplied snippets. This chapter adds an explicit cache and inspection demo.
