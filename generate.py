"""Prompt the trained models from the command line.

    python3 generate.py                          # interactive, every trained model
    python3 generate.py --prompt "ROMEO:"        # one prompt, then exit
    python3 generate.py --model linear,delta     # only some models

Train first with each chapter's train.py; untrained models are skipped.
Generation reuses the KV cache (GPT-2) or the fixed-size state (the others).
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
for chapter in ("05_gated_deltanet", "04_chunked_deltanet", "03_deltanet", "02_linear_attention", "01_gpt2"):
    sys.path.insert(0, str(ROOT / chapter))
from chunked_deltanet import ChunkedDeltaGPT  # noqa: E402
from deltanet import DeltaGPT  # noqa: E402
from gated_deltanet import GatedDeltaGPT  # noqa: E402
from linear_attention import LinearGPT  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402
from tokenizer import CharTokenizer  # noqa: E402

MODELS = {
    "gpt2": (GPT, ROOT / "01_gpt2" / "out"),
    "linear": (LinearGPT, ROOT / "02_linear_attention" / "out"),
    "delta": (DeltaGPT, ROOT / "03_deltanet" / "out"),
    "chunked": (ChunkedDeltaGPT, ROOT / "04_chunked_deltanet" / "out"),
    "gated": (GatedDeltaGPT, ROOT / "05_gated_deltanet" / "out"),
}
HELP = f"""Commands:
  /model all | NAME[,NAME]  choose which models answer ({', '.join(MODELS)})
  /len N                    characters to generate
  /temp X                   randomness (0.1 = safe, 1.5 = wild)
  /help, /quit
Type \\n in a prompt for a line break. Prompts may use only characters seen in training."""


def parse_names(text):
    names = list(MODELS) if text == "all" else [n.strip() for n in text.split(",")]
    unknown = [n for n in names if n not in MODELS]
    if unknown or not names:
        raise ValueError(f"Unknown model {unknown}. Choose all, or from: {', '.join(MODELS)}")
    return names


def load(name, device):
    """Return (model, tokenizer, val_loss), or None if that chapter is untrained."""
    model_class, out = MODELS[name]
    path = out / "ckpt.pt"
    if not path.exists():
        print(f"Skipping {name}: no {path.relative_to(ROOT)}. "
              f"Train it with: python3 {out.parent.name}/train.py")
        return None
    checkpoint = torch.load(path, map_location=device)
    model = model_class(GPTConfig(**checkpoint["config"])).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    return model, CharTokenizer.load(out / "vocab.json"), checkpoint["val_loss"]


def memory_bytes(cache):
    return sum(t.numel() * t.element_size() for layer in cache for t in layer
               if isinstance(t, torch.Tensor))


@torch.inference_mode()
def stream(model, tokenizer, prompt, length, temperature, top_k, device):
    """Yield generated characters one at a time, then the final cache size in bytes."""
    block_size = model.config.block_size
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    cache, cached, next_input = None, 0, None
    for _ in range(length):
        if cache is None or cached == block_size:
            # Prefill: read the most recent block_size characters. Once the
            # window is full, positions run out, so re-read a sliding window.
            context = ids[:, -block_size:]
            logits, cache = model(context, use_cache=True, last_token_only=True)
            cached = context.size(1)
        else:
            # Decode: feed only the new character; older ones live in the cache.
            logits, cache = model(next_input, past_key_values=cache,
                                  use_cache=True, last_token_only=True)
            cached += 1
        logits = logits[:, -1, :] / temperature
        cutoff = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
        logits = logits.masked_fill(logits < cutoff, float("-inf"))
        next_input = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        ids = torch.cat((ids, next_input), dim=1)
        yield tokenizer.decode(next_input[0].tolist())
    yield memory_bytes(cache)


def respond(models, prompt, args, device):
    for name, (model, tokenizer, _) in models.items():
        torch.manual_seed(args.seed)  # same randomness for both, so outputs are comparable
        print(f"\n── {name} ──\n{prompt}", end="", flush=True)
        start, count, size = time.perf_counter(), 0, 0
        try:
            for piece in stream(model, tokenizer, prompt, args.length,
                                args.temperature, args.top_k, device):
                if isinstance(piece, int):
                    size = piece
                else:
                    print(piece, end="", flush=True)
                    count += 1
        except ValueError as error:
            print(f"\n{error}")
            return
        seconds = time.perf_counter() - start
        print(f"\n[{count} chars, {count / seconds:.0f} chars/s, "
              f"cache/state {size / 1024:.1f} KiB]")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="all",
                        help=f"all, or a comma list of: {', '.join(MODELS)}")
    parser.add_argument("--prompt", help="generate once and exit instead of prompting")
    parser.add_argument("--length", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", help="cpu is fastest for tiny models")
    args = parser.parse_args()
    if args.length < 1 or args.temperature <= 0 or args.top_k < 1:
        parser.error("--length and --top-k must be positive; --temperature > 0.")

    try:
        names = parse_names(args.model)
    except ValueError as error:
        parser.error(str(error))
    loaded = {}
    for name in names:
        if (result := load(name, args.device)) is not None:
            loaded[name] = result
            model, _, val_loss = result
            print(f"Loaded {name}: {model.num_parameters():,} parameters, val loss {val_loss:.3f}")
    if not loaded:
        sys.exit("No trained models found.")

    if args.prompt is not None:
        respond(loaded, args.prompt.replace("\\n", "\n"), args, args.device)
        return

    print(HELP)
    active = list(loaded)
    while True:
        try:
            line = input("\nprompt> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        command, _, value = line.strip().partition(" ")
        try:
            if command in ("/quit", "/exit"):
                return
            if command == "/help":
                print(HELP)
            elif command == "/model":
                for name in parse_names(value):
                    if name not in loaded and (result := load(name, args.device)) is not None:
                        loaded[name] = result
                chosen = [n for n in parse_names(value) if n in loaded]
                if chosen:
                    active = chosen
                print(f"Using: {', '.join(active)}")
            elif command == "/len":
                args.length = max(1, int(value))
            elif command == "/temp":
                if float(value) <= 0:
                    raise ValueError("Temperature must be > 0.")
                args.temperature = float(value)
            elif command.startswith("/"):
                print(HELP)
            else:
                prompt = line.replace("\\n", "\n") or "\n"
                respond({n: loaded[n] for n in active}, prompt, args, args.device)
        except ValueError as error:
            print(error)


if __name__ == "__main__":
    main()
