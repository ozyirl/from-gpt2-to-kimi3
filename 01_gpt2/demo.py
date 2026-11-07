"""Run from the repository root: python3 01_gpt2/demo.py."""

import argparse

import torch

from model import GPT, GPTConfig


# A teaching tokenizer: whitespace-separated words, with IDs small enough to read.
# This is deliberately NOT the GPT-2 byte-pair tokenizer.
WORDS = "the cat sat on a mat dog ran near tree . <end>".split()
WORD_TO_ID = {word: i for i, word in enumerate(WORDS)}


def encode(text):
    words = text.split()
    if not words:
        raise ValueError("The prompt must contain at least one word.")
    unknown = sorted(set(words) - WORD_TO_ID.keys())
    if unknown:
        raise ValueError(f"Unknown words: {unknown}. Choose from: {' '.join(WORDS)}")
    return torch.tensor([[WORD_TO_ID[word] for word in words]], dtype=torch.long)


def decode(ids):
    return " ".join(WORDS[i] for i in ids)


def show_trace(trace):
    for name, value in trace.items():
        if isinstance(value, torch.Tensor):
            print(f"  {name}:\n{value}")
        else:
            print(f"  {name:30s} {value}")


def cache_bytes(cache):
    return sum(t.numel() * t.element_size() for pair in cache for t in pair)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="the cat sat")
    parser.add_argument("--new-tokens", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.new_tokens < 1:
        parser.error("--new-tokens must be at least 1 for the cache walkthrough")
    try:
        idx = encode(args.prompt)
    except ValueError as error:
        parser.error(str(error))

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.set_printoptions(precision=3, sci_mode=False, linewidth=100)
    config = GPTConfig(block_size=64, vocab_size=len(WORDS), n_layer=2,
                       n_head=2, n_embd=32)
    if idx.size(1) + args.new_tokens > config.block_size:
        parser.error("The walkthrough needs prompt length + new tokens <= 64.")
    model = GPT(config).eval()

    print("1. A tiny GPT-2 architecture with RANDOM weights (not pretrained)")
    print(f"  {config}")
    print(f"  Trainable parameters: {model.num_parameters():,} (embedding/head tied)")
    print(f"  Vocabulary: {WORD_TO_ID}")
    print(f"  Prompt: {args.prompt!r} -> IDs {idx.tolist()}")
    print("  B=batch, T=tokens, C=embedding size; head_size=C/n_head=16")

    print("\n2. Prefill: process every prompt token in parallel")
    trace = {}
    logits, cache = model(idx, use_cache=True, trace=trace)
    show_trace(trace)
    print("  Mask: True = visible. Each attention row sums to 1; future weights are 0.")
    print("  Attention mixes token positions. The MLP transforms each position separately.")

    print("\n3. Logits predict the NEXT token after each position")
    print("  Logits are scores, not probabilities. softmax turns them into probabilities.")
    for position, token_id in enumerate(idx[0].tolist()):
        scores = logits[0, position]
        probabilities = scores.softmax(dim=-1)
        top_probabilities, top_ids = probabilities.topk(3)
        predictions = ", ".join(
            f"{WORDS[i]}: logit={scores[i].item():+.3f}, p={p:.3f}"
            for p, i in zip(top_probabilities.tolist(), top_ids.tolist())
        )
        print(f"  position {position}, input={WORDS[token_id]!r}: {predictions}")
    next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    print(f"  Use only the last row to append {decode(next_id[0].tolist())!r}.")
    print("  Random weights have learned no language; repetition/nonsense is expected.")

    print("\n4. Decode: append one token, reuse old K/V at every layer")
    print(f"  Prefill cache per layer: K={tuple(cache[0][0].shape)}, V={tuple(cache[0][1].shape)}")
    print(f"  Total prefill cache: {cache_bytes(cache):,} bytes")
    all_ids = idx
    for step in range(args.new_tokens):
        all_ids = torch.cat((all_ids, next_id), dim=1)
        step_trace = {} if step == 0 else None
        cached_logits, cache = model(next_id, past_key_values=cache,
                                     use_cache=True, trace=step_trace)
        full_logits, _ = model(all_ids)
        error = (cached_logits[:, -1] - full_logits[:, -1]).abs().max().item()
        torch.testing.assert_close(cached_logits[:, -1], full_logits[:, -1],
                                   rtol=1e-4, atol=1e-6)
        print(f"  step {step + 1}: cached input=1 token, uncached input={all_ids.size(1)} tokens; "
              f"max logit difference={error:.2e}; cache={cache_bytes(cache):,} bytes")
        if step_trace is not None:
            show_trace(step_trace)
        next_id = cached_logits[:, -1, :].argmax(dim=-1, keepdim=True)
    print("  PASS: cached and uncached next-token logits match within float32 tolerance.")
    # The final loop iteration above also forwards the last generated token to
    # verify its predictions; generate() stops as soon as that token is selected.
    cached_ids = model.generate(idx, args.new_tokens, use_cache=True)
    uncached_ids = model.generate(idx, args.new_tokens, use_cache=False)
    torch.testing.assert_close(cached_ids, uncached_ids, rtol=0, atol=0)
    print(f"  Greedy generation (both paths): {decode(cached_ids[0].tolist())}")

    print("\n5. Scale the same architecture to GPT-2 small")
    # The meta device stores shapes, allocating no full-size parameter tensors.
    with torch.device("meta"):
        full_model = GPT(GPTConfig())
    print(f"  Padded vocab=50,304: {full_model.num_parameters():,} parameters (~124M)")
    with torch.device("meta"):
        original_vocab_model = GPT(GPTConfig(vocab_size=50257))
    print(f"  Original vocab=50,257: {original_vocab_model.num_parameters():,} parameters")
    print("  KV bytes = 2 (K,V) * layers * B * cached_tokens * C * bytes_per_element")
    for tokens in (128, 512, 1024):
        size = 2 * 12 * 1 * tokens * 768 * 2  # float16, batch 1
        print(f"  GPT-2 cache at {tokens:4d} tokens, float16, B=1: {size / 2**20:5.1f} MiB")
    print("  Cache avoids old projections/MLPs; each new query still reads all cached K/V.")
    print("  These are memory calculations, not performance benchmarks.")


if __name__ == "__main__":
    main()
