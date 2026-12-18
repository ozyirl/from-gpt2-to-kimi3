# From GPT-2 to Kimi

A hands-on repository for understanding the attention mechanisms discussed in
[Ali's Baseten article, *22,580: GPT-2 to Kimi K3, explained*](https://www.baseten.co/blog/22580-gpt-2-to-kimi-k3-explained/).

| Chapter | What changes |
| --- | --- |
| [01_gpt2](01_gpt2/README.md) | Decoder-only Transformer with explicit causal softmax attention and a KV cache |
| [02_linear_attention](02_linear_attention/README.md) | Same model; attention keeps a fixed-size state instead of a growing cache |
| [03_deltanet](03_deltanet/README.md) | The state is overwritten with the delta rule instead of only added to |
| [04_chunked_deltanet](04_chunked_deltanet/README.md) | Chapter 3's exact computation, a chunk at a time instead of a token at a time |
| [05_gated_deltanet](05_gated_deltanet/README.md) | A learned forget gate alpha fades the whole state; computed chunk by chunk |

From this directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r 01_gpt2/requirements.txt
python 01_gpt2/demo.py
python -m unittest discover -s 01_gpt2 -v
```

The demo runs locally on CPU, with random weights and a tiny word vocabulary.
It requires no dataset, model download, API key, or GPU.

## Prompt the trained models

Train each chapter's model on Tiny Shakespeare, then prompt them all from one
command line. Chapters 1 and 2 train in under a minute on Apple Silicon;
chapters 3 to 5 take several minutes.

```sh
python 01_gpt2/train.py
python 02_linear_attention/train.py
python 03_deltanet/train.py
python 04_chunked_deltanet/train.py
python 05_gated_deltanet/train.py
python generate.py                          # interactive; /help lists commands
python generate.py --prompt "ROMEO:"        # one prompt, then exit
python generate.py --model linear,delta     # only some models
```

Every model receives the same random seed, so their outputs can be compared.
Models that have not been trained yet are skipped.
