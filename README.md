# From GPT-2 to Kimi

A hands-on repository for understanding the attention mechanisms discussed in
[Ali's Baseten article, *22,580: GPT-2 to Kimi K3, explained*](https://www.baseten.co/blog/22580-gpt-2-to-kimi-k3-explained/).

| Chapter | What changes |
| --- | --- |
| [01_gpt2](01_gpt2/README.md) | Decoder-only Transformer with explicit causal softmax attention and a KV cache |
| [02_linear_attention](02_linear_attention/README.md) | Same model; attention keeps a fixed-size state instead of a growing cache |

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

Train each chapter's model on Tiny Shakespeare (under a minute each on Apple
Silicon), then prompt both from one command line:

```sh
python 01_gpt2/train.py
python 02_linear_attention/train.py
python generate.py                     # interactive; /help lists commands
python generate.py --prompt "ROMEO:"   # one prompt, then exit
```

Both models receive the same random seed, so their outputs can be compared.
