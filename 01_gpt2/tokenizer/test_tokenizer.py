"""Behavior checks: round trips, unknown input, and saving the vocabulary."""

import tempfile
import unittest
from pathlib import Path

import torch

from tokenizer import CharTokenizer


class CharTokenizerTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharTokenizer.from_text("hello world\n")

    def test_vocabulary_is_sorted_unique_characters(self):
        self.assertEqual(self.tokenizer.chars, ["\n", " ", "d", "e", "h", "l", "o", "r", "w"])
        self.assertEqual(self.tokenizer.vocab_size, 9)

    def test_encode_decode_round_trip(self):
        ids = self.tokenizer.encode("hello")
        self.assertEqual(ids, [4, 3, 5, 5, 6])
        self.assertEqual(self.tokenizer.decode(ids), "hello")
        self.assertEqual(self.tokenizer.decode(torch.tensor(ids)), "hello")

    def test_unknown_characters_and_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "not in the vocabulary"):
            self.tokenizer.encode("hello!")
        with self.assertRaisesRegex(ValueError, "Token IDs"):
            self.tokenizer.decode([9])

    def test_invalid_vocabularies_are_rejected(self):
        for chars in ([], ["ab"], ["a", "a"]):
            with self.subTest(chars=chars), self.assertRaises(ValueError):
                CharTokenizer(chars)

    def test_save_and_load_keep_the_same_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vocab.json"
            self.tokenizer.save(path)
            loaded = CharTokenizer.load(path)
        self.assertEqual(loaded.chars, self.tokenizer.chars)
        self.assertEqual(loaded.encode("world"), self.tokenizer.encode("world"))


if __name__ == "__main__":
    unittest.main()
