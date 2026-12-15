import numpy as np
import pytest
import torch

from spamrob.models.neural import NEURAL_MODELS, build_model
from spamrob.text_encoding import PAD, UNK, TextEncoder
from spamrob.train import TorchSpamModel, make_batches

TEXTS = [
    "Free entry! Claim your prize now",
    "ok see you at 5",
    "URGENT call 0800 to win cash, reply STOP to end",
    "lol",
]


def test_word_encoder_maps_disguised_word_to_unk():
    encoder = TextEncoder("word", ["claim", "free", "prize"])
    assert encoder.encode_one("free prize") == [encoder.stoi["free"], encoder.stoi["prize"]]
    assert encoder.encode_one("fr33 prize")[0] == UNK


def test_char_encoder_keeps_most_of_a_disguised_word():
    encoder = TextEncoder("char", list("efr3"))
    assert UNK not in encoder.encode_one("fr33")


def test_encoder_pads_to_longest_and_reports_lengths():
    encoder = TextEncoder.fit("char", TEXTS * 5)
    ids, lengths = encoder(TEXTS)
    assert ids.shape == (4, len(TEXTS[2]))
    assert lengths.tolist() == [len(t) for t in TEXTS]
    assert (ids[3, 3:] == PAD).all()


def test_empty_message_does_not_crash():
    encoder = TextEncoder.fit("word", TEXTS)
    ids, lengths = encoder([""])
    assert lengths.tolist() == [1]


@pytest.mark.parametrize("name", sorted(NEURAL_MODELS))
def test_prediction_does_not_depend_on_batch(name):
    """A message must get the same score alone and inside a padded batch."""
    torch.manual_seed(0)
    level, _ = NEURAL_MODELS[name]
    encoder = TextEncoder.fit(level, TEXTS * 5)
    model = TorchSpamModel(name, encoder, build_model(name, encoder.vocab_size))
    together = model.predict_proba(TEXTS)
    alone = np.concatenate([model.predict_proba([t]) for t in TEXTS])
    assert np.allclose(together, alone, atol=1e-6)


def test_make_batches_uses_every_message_once():
    import random

    batches = make_batches(["x" * n for n in range(1000)], 64, random.Random(0))
    flat = [i for batch in batches for i in batch]
    assert sorted(flat) == list(range(1000))


def test_disguised_copies_do_not_inflate_counts_of_clean_words():
    # "rare" occurs once in the clean texts, so it must stay <unk> even though
    # it also occurs in three disguised copies. "fr33" exists only in the copies.
    clean = ["free prize rare", "free prize"]
    copies = ["fr33 prize rare", "fr33 prize rare", "fr33 prize rare"]
    encoder = TextEncoder.fit("word", clean, extra_texts=copies)
    assert "rare" not in encoder.stoi
    assert "fr33" in encoder.stoi
    assert "free" in encoder.stoi


def test_baseline_weights_keep_the_class_balance():
    import pandas as pd

    from spamrob.train import train_baseline

    df = pd.DataFrame({
        "text": ["win a free prize now", "claim your cash prize", "see you at lunch",
                 "ok thanks", "call me later", "on my way home", "good night", "where are you"],
        "label": [1, 1, 0, 0, 0, 0, 0, 0],
    })
    plain = train_baseline("nb", df, "none")
    augmented = train_baseline("nb", df, "mixed")
    prior = lambda m: m.pipeline.steps[-1][1].class_log_prior_
    assert np.allclose(prior(plain), prior(augmented))
