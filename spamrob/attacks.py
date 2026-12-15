"""Obfuscation attacks that a spammer could use to slip past a filter.

Each attack takes a message and a `rate` in [0, 1] that controls how strong the
perturbation is, and returns a new message that a human still reads the same way:

- leetspeak : replace letters with look-alike digits          ("free"  -> "fr33")
- spacing   : put a separator between the letters of a word   ("free"  -> "f r e e")
- homoglyph : replace Latin letters with identical-looking
              Cyrillic letters                                 ("free"  -> "frее", e is Cyrillic)
- synonym   : replace typical spam words with less typical
              words that mean the same                         ("claim" -> "collect")

`rate` is the probability that each eligible unit is changed: a letter for
leetspeak and homoglyph, a word for spacing and synonym. With rate = 0 the
message is unchanged.

Run as a script to print some attacked spam messages from the test set:

    uv run python -m spamrob.attacks
"""

import random
import re
from collections.abc import Callable
from difflib import SequenceMatcher

import pandas as pd

# ---------------------------------------------------------------------------
# Character maps
# ---------------------------------------------------------------------------

LEET_MAP = {
    "a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7",
    "A": "4", "E": "3", "I": "1", "O": "0", "S": "5", "T": "7",
}

# Latin letter -> Cyrillic letter that looks the same in most fonts
HOMOGLYPH_MAP = {
    "a": "а", "c": "с", "e": "е", "i": "і", "o": "о",
    "p": "р", "x": "х", "y": "у",
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н",
    "K": "К", "M": "М", "O": "О", "P": "Р", "T": "Т",
    "X": "Х",
}

SPACING_SEPARATORS = [" ", ".", "-", "*"]

# Typical spam words -> substitutes with (roughly) the same meaning. The keys were
# chosen from the most spam-indicative words in the training set (highest
# log-odds of appearing in spam vs. ham, e.g. claim, prize, guaranteed, awarded)
# plus well-known spam words (free, win, cash, urgent, ...).
SYNONYMS = {
    "free": "complimentary",
    "claim": "collect",
    "prize": "reward",
    "prizes": "rewards",
    "win": "get",
    "won": "got",
    "winner": "lucky person",
    "guaranteed": "assured",
    "awarded": "given",
    "award": "gift",
    "cash": "money",
    "urgent": "important",
    "call": "ring",
    "txt": "message",
    "text": "message",
    "mobile": "phone",
    "reply": "respond",
    "ringtone": "phone melody",
    "tone": "melody",
    "tones": "melodies",
    "entry": "ticket",
    "bonus": "extra",
    "weekly": "every week",
    "latest": "newest",
    "offer": "deal",
    "valid": "good",
    "expires": "ends",
    "collection": "pickup",
    "selected": "chosen",
    "congratulations": "well done",
    "chat": "talk",
    "dating": "meeting people",
    "quiz": "game",
    "voucher": "coupon",
    "landline": "home phone",
    "stop": "end",
    "subscription": "membership",
    "unsubscribe": "opt out",
}

# ---------------------------------------------------------------------------
# Individual attacks
# ---------------------------------------------------------------------------


def leetspeak(text: str, rate: float, rng: random.Random) -> str:
    """Replace each letter that has a digit look-alike with probability `rate`."""
    return "".join(
        LEET_MAP[ch] if ch in LEET_MAP and rng.random() < rate else ch for ch in text
    )


def homoglyph(text: str, rate: float, rng: random.Random) -> str:
    """Replace each letter that has a Cyrillic look-alike with probability `rate`."""
    return "".join(
        HOMOGLYPH_MAP[ch] if ch in HOMOGLYPH_MAP and rng.random() < rate else ch
        for ch in text
    )


_WORD = re.compile(r"[A-Za-z]{3,}")  # words of 3+ letters; shorter ones are left alone


def spacing(text: str, rate: float, rng: random.Random) -> str:
    """Split each word of 3+ letters with a separator, with probability `rate`."""

    def split_word(match: re.Match) -> str:
        word = match.group(0)
        if rng.random() >= rate:
            return word
        return rng.choice(SPACING_SEPARATORS).join(word)

    return _WORD.sub(split_word, text)


_SYNONYM_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(SYNONYMS, key=len, reverse=True)) + r")\b", re.IGNORECASE
)


def _match_case(original: str, replacement: str) -> str:
    """Give `replacement` the same capitalisation style as `original`."""
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def synonym(text: str, rate: float, rng: random.Random) -> str:
    """Replace each known spam word with its substitute, with probability `rate`."""

    def replace(match: re.Match) -> str:
        word = match.group(0)
        if rng.random() >= rate:
            return word
        return _match_case(word, SYNONYMS[word.lower()])

    return _SYNONYM_PATTERN.sub(replace, text)


AttackFn = Callable[[str, float, random.Random], str]

ATTACKS: dict[str, AttackFn] = {
    "leetspeak": leetspeak,
    "spacing": spacing,
    "homoglyph": homoglyph,
    "synonym": synonym,
}

# ---------------------------------------------------------------------------
# Helpers used by the experiments
# ---------------------------------------------------------------------------


def apply_attack(text: str, kind: str, rate: float, seed: int = 0) -> str:
    """Apply one attack to one message. The same seed always gives the same output.

    kind can be one of ATTACKS, "none" (no change), or "mixed" (one attack chosen
    at random for this message, used for adversarial training).
    """
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"rate must be in [0, 1], got {rate}")
    rng = random.Random(seed)
    if kind == "none" or rate == 0.0:
        return text
    if kind == "mixed":
        kind = rng.choice(sorted(ATTACKS))
    if kind not in ATTACKS:
        raise ValueError(f"unknown attack {kind!r}; choose from {sorted(ATTACKS)}")
    return ATTACKS[kind](text, rate, rng)


def attack_messages(
    df: pd.DataFrame, kind: str, rate: float, seed: int = 0, label: int = 1
) -> pd.DataFrame:
    """Return a copy of df where only the messages with the given label are attacked.

    Each message gets its own seed (seed, row position), so results do not
    depend on the order in which messages are processed.
    """
    out = df.copy()
    texts = out["text"].tolist()
    for i, (text, row_label) in enumerate(zip(texts, out["label"])):
        if row_label == label:
            texts[i] = apply_attack(text, kind, rate, seed=seed * 100_003 + i)
    out["text"] = texts
    return out


def attack_spam(df: pd.DataFrame, kind: str, rate: float, seed: int = 0) -> pd.DataFrame:
    """Attack only the spam messages (label == 1).

    Ham is left unchanged because in practice only spammers try to evade the filter.
    """
    return attack_messages(df, kind, rate, seed, label=1)


def changed_fraction(original: str, attacked: str) -> float:
    """How different two messages are: 0 = identical, 1 = nothing in common.

    Uses difflib's alignment-based similarity, so an inserted separator only
    counts as a small change (a position-by-position comparison would count
    every character after the insertion as changed).
    """
    return 1.0 - SequenceMatcher(None, original, attacked, autojunk=False).ratio()


if __name__ == "__main__":
    from spamrob.data import load_splits

    test = load_splits()["test"]
    spam = test[test["label"] == 1]["text"].tolist()[:3]
    for rate in (0.3, 1.0):
        print(f"\n===== rate = {rate} =====")
        for i, message in enumerate(spam):
            print(f"\n[original ] {message}")
            for kind in ATTACKS:
                print(f"[{kind:9s}] {apply_attack(message, kind, rate, seed=i)}")
