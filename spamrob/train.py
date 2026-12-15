"""Training. Every trained model, classical or neural, ends up behind the same
small interface:

    model.predict_proba(list_of_messages) -> numpy array of P(spam)

so the evaluation code and the demo never need to know which kind it is.

Training regimes:

- "none"       : standard training on the clean messages.
- "<attack>"   : adversarial data augmentation. Spam messages are randomly
                 disguised with that attack during training ("mixed" = a
                 random attack for each message). The labels stay the same.
- "mixed_both" : like "mixed", but ham messages are disguised too. With
                 spam-only augmentation a model can learn the shortcut
                 "looks disguised = spam"; here that shortcut does not work,
                 so the model has to recognise the content.

Quick check from the command line:

    uv run python -m spamrob.train char_cnn --regime mixed
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

from spamrob.attacks import ATTACKS, apply_attack
from spamrob.models.baselines import BASELINE_MODELS, build_baseline
from spamrob.models.neural import NEURAL_MODELS, build_model, count_parameters
from spamrob.text_encoding import TextEncoder

ALL_MODELS = BASELINE_MODELS + list(NEURAL_MODELS)
REGIMES = ["none", "mixed", "mixed_both"] + list(ATTACKS)

BATCH_SIZE = 64
LEARNING_RATE = 2e-3
EPOCHS = {"word_lstm": 8, "word_cnn": 8, "char_lstm": 15, "char_cnn": 15}

AUGMENT_PROB = 0.5           # chance that a spam message is disguised in a batch
AUGMENT_RATES = (0.1, 1.0)   # attack strength is drawn uniformly from this range
STATIC_COPIES = 3            # disguised copies per spam message (see below)


# ---------------------------------------------------------------------------
# Data augmentation
# ---------------------------------------------------------------------------


def disguise(text: str, kind: str, rng: random.Random) -> str:
    """Attack one message with a random strength."""
    rate = rng.uniform(*AUGMENT_RATES)
    return apply_attack(text, kind, rate, seed=rng.randrange(2**31))


def parse_regime(regime: str) -> tuple[str, bool]:
    """Regime name -> (attack kind, whether ham is disguised too)."""
    if regime == "mixed_both":
        return "mixed", True
    return regime, False


def disguised_copies(df: pd.DataFrame, regime: str, copies: int, seed: int) -> pd.DataFrame:
    """`copies` disguised versions of every spam message (of every message for
    the "mixed_both" regime). Empty for the "none" regime.

    Used where augmentation cannot happen on the fly: to fit the scikit-learn
    baselines, to add disguised tokens to the vocabulary of the neural models,
    and to build the validation set used for model selection.
    """
    kind, disguise_ham = parse_regime(regime)
    rows = []
    if kind != "none":
        rng = random.Random(seed)
        source = df if disguise_ham else df[df["label"] == 1]
        rows = [
            {"text": disguise(text, kind, rng), "label": label}
            for _ in range(copies)
            for text, label in zip(source["text"], source["label"])
        ]
    return pd.DataFrame(rows, columns=["text", "label"])


def make_batches(texts: list[str], batch_size: int, rng: random.Random) -> list[list[int]]:
    """Random batches of message indices, with similar lengths grouped together.

    A batch is padded to its longest message, so mixing a 20-character message
    with a 300-character one wastes most of the computation on padding. We
    shuffle, sort chunks of 50 batches by length, cut them into batches and
    shuffle the batches again. Training is 2-3x faster with the same result.
    """
    order = list(range(len(texts)))
    rng.shuffle(order)
    chunk = batch_size * 50
    batches = []
    for start in range(0, len(order), chunk):
        part = sorted(order[start : start + chunk], key=lambda i: len(texts[i]))
        batches += [part[i : i + batch_size] for i in range(0, len(part), batch_size)]
    rng.shuffle(batches)
    return batches


# ---------------------------------------------------------------------------
# Model wrappers
# ---------------------------------------------------------------------------


class SklearnSpamModel:
    def __init__(self, name: str, pipeline):
        self.name = name
        self.pipeline = pipeline

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.predict_proba(list(texts))[:, 1]


class TorchSpamModel:
    def __init__(self, name: str, encoder: TextEncoder, net: nn.Module):
        self.name = name
        self.encoder = encoder
        self.net = net

    @torch.no_grad()
    def predict_proba(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        self.net.eval()
        texts = list(texts)
        probs = []
        for start in range(0, len(texts), batch_size):
            ids, lengths = self.encoder(texts[start : start + batch_size])
            probs.append(torch.sigmoid(self.net(ids, lengths)))
        return torch.cat(probs).numpy()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"name": self.name, "encoder": self.encoder.state(),
             "weights": self.net.state_dict()},
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "TorchSpamModel":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        encoder = TextEncoder.from_state(checkpoint["encoder"])
        net = build_model(checkpoint["name"], encoder.vocab_size)
        net.load_state_dict(checkpoint["weights"])
        net.eval()
        return cls(checkpoint["name"], encoder, net)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_baseline(name: str, train_df: pd.DataFrame, regime: str = "none",
                   seed: int = 0) -> SklearnSpamModel:
    copies = disguised_copies(train_df, regime, STATIC_COPIES, seed)
    data = pd.concat([train_df[["text", "label"]], copies], ignore_index=True)

    # Weights keep the spam/ham balance exactly as in the clean data: a message
    # that has disguised copies counts 0.5 itself and its copies share the other
    # 0.5 (the same 50/50 mix the neural models see during training).
    kind, disguise_ham = parse_regime(regime)
    has_copies = (train_df["label"] == 1) | disguise_ham if kind != "none" else train_df["label"] < 0
    weights = np.concatenate([
        np.where(has_copies, 1 - AUGMENT_PROB, 1.0),
        np.full(len(copies), AUGMENT_PROB / STATIC_COPIES),
    ])

    pipeline = build_baseline(name)
    classifier_step = pipeline.steps[-1][0]
    pipeline.fit(data["text"].tolist(), data["label"].astype(int).tolist(),
                 **{f"{classifier_step}__sample_weight": weights})
    return SklearnSpamModel(name, pipeline)


def train_neural(name: str, train_df: pd.DataFrame, val_df: pd.DataFrame,
                 regime: str = "none", seed: int = 0, epochs: int | None = None,
                 verbose: bool = False) -> tuple[TorchSpamModel, list[dict]]:
    """Train one PyTorch model. Returns the model (best epoch) and its history."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    level, _ = NEURAL_MODELS[name]
    epochs = epochs or EPOCHS[name]
    kind, disguise_ham = parse_regime(regime)

    texts = train_df["text"].tolist()
    labels = train_df["label"].tolist()

    # Vocabulary: the usual one from the clean text, plus tokens that only
    # exist because of the disguise (e.g. "fr33") if we augment.
    extra = disguised_copies(train_df, regime, STATIC_COPIES, seed)["text"].tolist()
    encoder = TextEncoder.fit(level, texts, extra_texts=extra)
    net = build_model(name, encoder.vocab_size)
    model = TorchSpamModel(name, encoder, net)

    # Model selection: clean validation data, plus disguised validation
    # messages when training with augmentation.
    val = pd.concat([val_df[["text", "label"]],
                     disguised_copies(val_df, regime, 1, seed=10_000 + seed)])
    val_texts, val_labels = val["text"].tolist(), val["label"].to_numpy().astype(int)

    # Spam is only ~12% of the data, so its errors get a larger weight.
    n_spam = sum(labels)
    pos_weight = torch.tensor((len(labels) - n_spam) / n_spam)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)

    history, best_f1, best_weights = [], -1.0, None
    for epoch in range(1, epochs + 1):
        net.train()
        total_loss = 0.0
        for batch in make_batches(texts, BATCH_SIZE, rng):
            batch_texts = [texts[i] for i in batch]
            batch_labels = [labels[i] for i in batch]
            if kind != "none":
                batch_texts = [
                    disguise(t, kind, rng)
                    if (y == 1 or disguise_ham) and rng.random() < AUGMENT_PROB
                    else t
                    for t, y in zip(batch_texts, batch_labels)
                ]
            ids, lengths = encoder(batch_texts)
            target = torch.tensor(batch_labels, dtype=torch.float32)

            optimizer.zero_grad()
            loss = loss_fn(net(ids, lengths), target)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(batch)

        val_f1 = f1_score(val_labels, model.predict_proba(val_texts) >= 0.5)
        history.append({"epoch": epoch, "train_loss": total_loss / len(texts), "val_f1": val_f1})
        if verbose:
            print(f"  epoch {epoch:2d}  train loss {history[-1]['train_loss']:.4f}  val F1 {val_f1:.4f}")
        if val_f1 > best_f1:  # keep the weights of the best epoch (early stopping)
            best_f1 = val_f1
            best_weights = {k: v.clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_weights)
    net.eval()
    return model, history


def fit_model(name: str, splits: dict[str, pd.DataFrame], regime: str = "none",
              seed: int = 0, verbose: bool = False):
    """Train any model by name."""
    if name in BASELINE_MODELS:
        return train_baseline(name, splits["train"], regime, seed)
    model, _ = train_neural(name, splits["train"], splits["val"], regime, seed, verbose=verbose)
    return model


if __name__ == "__main__":
    from spamrob.data import load_splits

    parser = argparse.ArgumentParser(description="Train one model and print validation F1.")
    parser.add_argument("model", choices=ALL_MODELS)
    parser.add_argument("--regime", default="none", choices=REGIMES)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    splits = load_splits()
    start = time.time()
    model = fit_model(args.model, splits, args.regime, args.seed, verbose=True)
    if isinstance(model, TorchSpamModel):
        print(f"parameters: {count_parameters(model.net):,}  vocabulary: {model.encoder.vocab_size}")
    val = splits["val"]
    f1 = f1_score(val["label"], model.predict_proba(val["text"].tolist()) >= 0.5)
    print(f"{args.model} (regime={args.regime}): clean validation F1 {f1:.4f}, "
          f"{time.time() - start:.1f}s")
