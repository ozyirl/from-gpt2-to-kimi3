"""Character-level tokenizer: every distinct character in the training text is one token.

Simpler than GPT-2's byte-pair tokenizer, so IDs are easy to read and the
vocabulary is small (about 65 for Tiny Shakespeare). Save it next to trained
weights: a model only understands the IDs of the tokenizer it was trained with.
"""

import json
from pathlib import Path


class CharTokenizer:
    def __init__(self, chars):
        chars = list(chars)
        if not chars:
            raise ValueError("The vocabulary must contain at least one character.")
        if any(not isinstance(c, str) or len(c) != 1 for c in chars):
            raise ValueError("Every vocabulary entry must be a single character.")
        if len(set(chars)) != len(chars):
            raise ValueError("Vocabulary characters must be unique.")
        self.chars = chars
        self.char_to_id = {c: i for i, c in enumerate(chars)}

    @classmethod
    def from_text(cls, text):
        """Build the vocabulary from every character that appears in text, sorted."""
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        unknown = sorted(set(text) - self.char_to_id.keys())
        if unknown:
            raise ValueError(f"Characters not in the vocabulary: {unknown}")
        return [self.char_to_id[c] for c in text]

    def decode(self, ids):
        # Accepts a list of ints or a 1D tensor of token IDs.
        ids = ids.tolist() if hasattr(ids, "tolist") else ids
        if any(not 0 <= i < self.vocab_size for i in ids):
            raise ValueError(f"Token IDs must be in [0, {self.vocab_size}).")
        return "".join(self.chars[i] for i in ids)

    def save(self, path):
        Path(path).write_text(json.dumps({"chars": self.chars}), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["chars"])
