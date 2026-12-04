"""Run from the repository root: python3 02_linear_attention/demo.py."""

import argparse

import torch

from linear_attention import GPT, LinearGPT
from model import GPTConfig

# Same teaching vocabulary as 01_gpt2/demo.py.
WORDS = "the cat sat on a mat dog ran near tree . <end>".split()
WORD_TO_ID = {word: i for i, word in enumerate(WORDS)}


def encode(text):
    unknown = sorted(set(text.split()) - WORD_TO_ID.keys())
    if not text.split() or unknown:
        raise ValueError(f"Use 1+ words from: {' '.join(WORDS)}")
    return torch.tensor([[WORD_TO_ID[word] for word in text.split()]], dtype=torch.long)


def show_trace(trace):
    for name, value in trace.items():
        if isinstance(value, torch.Tensor):
            print(f"  {name}:\n{value}")
        elif not name.startswith("block 1"):
            print(f"  {name:30s} {value}")


def memory_bytes(state):
    return sum(t.numel() * t.element_size() for layer in state for t in layer
               if isinstance(t, torch.Tensor))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="the cat sat on a")
    parser.add_argument("--new-tokens", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        idx = encode(args.prompt)
    except ValueError as error:
        parser.error(str(error))

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.set_printoptions(precision=3, sci_mode=False, linewidth=100)
    config = GPTConfig(block_size=64, vocab_size=len(WORDS), n_layer=2, n_head=2, n_embd=32)
    if idx.size(1) + args.new_tokens > config.block_size:
        parser.error("Prompt length + new tokens must be <= 64.")
    gpt2, linear = GPT(config).eval(), LinearGPT(config).eval()

    print("1. Same architecture, same weights count; only attention's math differs")
    print(f"  GPT-2 parameters:            {gpt2.num_parameters():,}")
    print(f"  Linear attention parameters: {linear.num_parameters():,}")

    print("\n2. Prefill the prompt through linear attention (layer 0 shown)")
    trace = {}
    logits, state = linear(idx, use_cache=True, trace=trace)
    show_trace(trace)
    print("  Same causal triangle as GPT-2, rows still sum to 1, but weights are")
    print("  flatter: ELU+1 scores are less peaked than softmax's exp.")

    print("\n3. Decode one token at a time: growing KV cache vs fixed state")
    _, cache = gpt2(idx, use_cache=True)
    print(f"  {'tokens seen':>11} | {'GPT-2 K per layer':>19} | {'linear S per layer':>19} "
          f"| {'GPT-2 bytes':>11} | {'linear bytes':>12}")
    next_id = logits[:, -1:].argmax(-1)
    all_ids = idx
    for step in range(args.new_tokens):
        seen = cache[0][0].size(-2)
        print(f"  {seen:11d} | {str(tuple(cache[0][0].shape)):>19} | "
              f"{str(tuple(state[0][0].shape)):>19} | {memory_bytes(cache):11,} | "
              f"{memory_bytes(state):12,}")
        all_ids = torch.cat((all_ids, next_id), dim=1)
        _, cache = gpt2(next_id, past_key_values=cache, use_cache=True)
        step_logits, state = linear(next_id, past_key_values=state, use_cache=True)
        # The recurrent (one token + state) path must match a full recompute.
        full_logits, _ = linear(all_ids)
        torch.testing.assert_close(step_logits[:, -1], full_logits[:, -1], rtol=1e-4, atol=1e-5)
        next_id = step_logits[:, -1:].argmax(-1)
    print("  PASS: one-token-plus-state logits match a full forward pass at every step.")

    print("\n4. Scale to GPT-2 small (12 layers, 12 heads of 64), float16, batch 1")
    layers, heads, d = 12, 12, 64
    state_bytes = layers * heads * (d * d + d) * 2
    for tokens in (1_024, 32_768, 1_048_576):
        kv_bytes = 2 * layers * tokens * heads * d * 2
        print(f"  {tokens:>9,} tokens: KV cache {kv_bytes / 2**20:9,.1f} MiB | "
              f"linear state {state_bytes / 2**20:.1f} MiB")
    print("  (GPT-2's learned positions stop at 1,024; longer rows show the trend only.)")
    print("  Each decode step reads the whole cache in GPT-2, but only S in linear attention.")


if __name__ == "__main__":
    main()
