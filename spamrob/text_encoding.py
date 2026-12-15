"""Turn messages into integer tensors, at the word level or the character level.

The two levels are the main thing this project compares:

- word level : "Claim your FREE prize!" -> ["claim", "your", "free", "prize", "!"]
  A disguised word such as "fr33" is not in the vocabulary, so the model only
  sees an <unk> token.
- char level : "fr33" -> ["f", "r", "3", "3"]
  Most of the word is still visible to the model.
"""

import re
from collections import Counter

import torch

PAD = 0  # used to fill short messages up to the length of the longest in a batch
UNK = 1  # used for any token that is not in the vocabulary

# Longest message (in tokens) the models read; longer messages are cut off.
# Chosen so that even fully "spaced out" spam (rate 1.0) fits: its 99th
# percentile is about 220 word-level tokens and 270 characters.
MAX_LEN = {"word": 256, "char": 320}

# A token must appear at least this many times in the training data to get its
# own id; rarer ones become <unk>.
MIN_FREQ = {"word": 2, "char": 5}

_WORD_TOKEN = re.compile(r"\w+|[^\w\s]")  # a run of letters/digits, or one symbol


def word_tokenize(text: str) -> list[str]:
    return _WORD_TOKEN.findall(text.lower())


def char_tokenize(text: str) -> list[str]:
    return list(text)  # case is kept: spam uses a lot of CAPITALS


TOKENIZERS = {"word": word_tokenize, "char": char_tokenize}


class TextEncoder:
    """Maps a list of messages to a padded tensor of token ids."""

    def __init__(self, level: str, tokens: list[str]):
        self.level = level
        self.tokenize = TOKENIZERS[level]
        self.max_len = MAX_LEN[level]
        self.itos = ["<pad>", "<unk>"] + tokens
        self.stoi = {token: i for i, token in enumerate(self.itos)}

    @classmethod
    def fit(cls, level: str, texts: list[str],
            extra_texts: list[str] | None = None) -> "TextEncoder":
        """Build the vocabulary from the training texts.

        `extra_texts` are disguised copies of training messages (used with
        adversarial augmentation). Only tokens that do NOT occur in the clean
        texts are taken from them. Counting the copies together with the
        originals would be a mistake: every word of a copied message would be
        counted several times, so rare words of the copied class (spam) would
        all enter the vocabulary while rare ham words stay <unk>, and the
        model would learn "<unk> means ham".
        """
        tokenize, min_freq = TOKENIZERS[level], MIN_FREQ[level]
        counts = Counter()
        for text in texts:
            counts.update(tokenize(text))
        tokens = {t for t, c in counts.items() if c >= min_freq}
        if extra_texts:
            extra = Counter()
            for text in extra_texts:
                extra.update(tokenize(text))
            tokens |= {t for t, c in extra.items() if c >= min_freq and t not in counts}
        return cls(level, sorted(tokens))

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode_one(self, text: str) -> list[int]:
        ids = [self.stoi.get(t, UNK) for t in self.tokenize(text)[: self.max_len]]
        return ids or [UNK]  # never return an empty sequence

    def __call__(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ids of shape (B, T) and the true lengths of shape (B,)."""
        encoded = [self.encode_one(text) for text in texts]
        lengths = torch.tensor([len(ids) for ids in encoded])
        ids = torch.full((len(encoded), int(lengths.max())), PAD, dtype=torch.long)
        for row, sequence in enumerate(encoded):
            ids[row, : len(sequence)] = torch.tensor(sequence)
        return ids, lengths

    def unknown_fraction(self, text: str) -> float:
        """Share of a message's tokens that the model cannot see (<unk>)."""
        ids = self.encode_one(text)
        return sum(i == UNK for i in ids) / len(ids)

    # Saving / loading (the vocabulary is stored inside the model checkpoint)
    def state(self) -> dict:
        return {"level": self.level, "tokens": self.itos[2:]}

    @classmethod
    def from_state(cls, state: dict) -> "TextEncoder":
        return cls(state["level"], state["tokens"])
