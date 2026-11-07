# From GPT-2 to Kimi

A hands-on repository for understanding the attention mechanisms discussed in
[Ali's Baseten article, *22,580: GPT-2 to Kimi K3, explained*](https://www.baseten.co/blog/22580-gpt-2-to-kimi-k3-explained/).

Start with [01_gpt2](01_gpt2/README.md): a decoder-only Transformer with explicit
causal attention, a tensor-by-tensor walkthrough, and a KV-cache comparison.
Only the GPT-2 baseline is implemented so far.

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
