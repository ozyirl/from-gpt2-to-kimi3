"""Run from the repository root: python3 01_gpt2/train.py.

Trains the GPT in model.py as a character-level language model on Tiny
Shakespeare (downloaded on first run), printing losses and generated text as it
learns. The checkpoint and vocabulary are saved to 01_gpt2/out/.
"""

import argparse
import dataclasses
import math
import time
import urllib.request
from pathlib import Path

import torch
from torch.nn import functional as F

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

HERE = Path(__file__).resolve().parent
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def load_text(path):
    if not path.exists():
        print(f"Downloading Tiny Shakespeare to {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, path)
    return path.read_text(encoding="utf-8")


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_batch(data, batch_size, block_size, device):
    # Random windows of block_size + 1 characters. y is x shifted left by one:
    # the target at every position is the character that comes next.
    starts = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[s:s + block_size] for s in starts])
    y = torch.stack([data[s + 1:s + block_size + 1] for s in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits, args, device):
    """Average loss over several batches; a single batch is too noisy to compare."""
    model.eval()
    losses = {}
    for name, data in splits.items():
        total = 0.0
        for _ in range(args.eval_batches):
            x, y = get_batch(data, args.batch_size, args.block_size, device)
            logits, _ = model(x)
            total += F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item()
        losses[name] = total / args.eval_batches
    model.train()
    return losses


@torch.inference_mode()
def sample(model, tokenizer, prompt, length, temperature, top_k, device):
    """Random sampling with temperature and top-k; greedy decoding repeats itself."""
    was_training = model.training
    model.eval()
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    for _ in range(length):
        # Keep only the most recent block_size characters as context.
        context = idx[:, -model.config.block_size:]
        logits, _ = model(context, last_token_only=True)
        logits = logits[:, -1, :] / temperature
        if top_k:
            cutoff = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
            logits = logits.masked_fill(logits < cutoff, float("-inf"))
        next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        idx = torch.cat((idx, next_id), dim=1)
    model.train(was_training)
    return tokenizer.decode(idx[0].cpu())


def learning_rate(step, args):
    """Linear warmup, then cosine decay to 10% of the peak rate."""
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def main(model_class=GPT, default_out=HERE / "out", default_device="auto"):
    """model_class lets later chapters train a GPT variant with this same loop."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "tinyshakespeare.txt")
    parser.add_argument("--out", type=Path, default=default_out)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--prompt", default="ROMEO:")
    parser.add_argument("--sample-length", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--device", default=default_device, help="auto, cpu, mps, or cuda")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if args.steps < 1 or args.eval_interval < 1 or args.temperature <= 0:
        parser.error("--steps and --eval-interval must be positive; --temperature > 0.")

    torch.manual_seed(args.seed)
    device = pick_device(args.device)

    # 1. Text -> character IDs, with the last 10% held out to detect memorizing.
    text = load_text(args.data)
    tokenizer = CharTokenizer.from_text(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split = int(0.9 * len(data))
    splits = {"train": data[:split], "val": data[split:]}
    print(f"Text: {len(text):,} characters, vocabulary: {tokenizer.vocab_size} characters")

    # 2. The same architecture as GPT-2, only smaller.
    config = GPTConfig(block_size=args.block_size, vocab_size=tokenizer.vocab_size,
                       n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
                       dropout=args.dropout)
    model = model_class(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    print(f"Model: {model.num_parameters():,} parameters on {device}")
    print(f"Untrained loss should be near ln({tokenizer.vocab_size}) = "
          f"{math.log(tokenizer.vocab_size):.2f}\n")

    args.out.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    start = time.time()

    # 3. Training loop: predict the next character, measure the error, adjust weights.
    for step in range(args.steps + 1):
        if step % args.eval_interval == 0 or step == args.steps:
            losses = estimate_loss(model, splits, args, device)
            print(f"step {step:5d} | train loss {losses['train']:.3f} | "
                  f"val loss {losses['val']:.3f} | {time.time() - start:5.0f}s")
            print("-" * 60)
            print(sample(model, tokenizer, args.prompt, args.sample_length,
                         args.temperature, args.top_k, device))
            print("-" * 60 + "\n")
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({"model": model.state_dict(),
                            "config": dataclasses.asdict(config),
                            "step": step, "val_loss": best_val},
                           args.out / "ckpt.pt")
                tokenizer.save(args.out / "vocab.json")
        if step == args.steps:
            break

        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, args)
        x, y = get_batch(splits["train"], args.batch_size, args.block_size, device)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Prevent a single bad batch from making a huge update.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    print(f"Best val loss {best_val:.3f}; saved {args.out / 'ckpt.pt'} "
          f"and {args.out / 'vocab.json'}")


if __name__ == "__main__":
    main()
