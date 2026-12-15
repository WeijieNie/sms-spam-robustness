"""Evaluation: clean performance and robustness to each attack.

Spam is only about 12% of the messages, so accuracy is misleading (always
answering "ham" already gives 88%). We report, for the spam class:

- recall    : share of spam that is caught. THE robustness metric: an attack
              "works" when recall drops.
- precision : share of flagged messages that really are spam.
- f1        : harmonic mean of the two.
- fpr       : share of ham wrongly flagged (false positive rate).
- pr_auc    : area under the precision-recall curve (average precision). It
              does not depend on the 0.5 threshold.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from spamrob.attacks import ATTACKS, attack_messages

RATES = [0.1, 0.3, 0.5, 1.0]  # attack strengths that are tested
HAM_ATTACK_RATE = 0.5         # strength used for the "disguised ham" check
ATTACK_SEED = 2026            # fixed, so every model is tested on the same attacked messages
THRESHOLD = 0.5


def binary_metrics(labels: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels)
    predicted = np.asarray(probs) >= THRESHOLD
    tp = int((predicted & (labels == 1)).sum())
    fp = int((predicted & (labels == 0)).sum())
    fn = int((~predicted & (labels == 1)).sum())
    tn = int((~predicted & (labels == 0)).sum())
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "pr_auc": float(average_precision_score(labels, probs)),
        "accuracy": (tp + tn) / len(labels),
    }


def evaluate_model(model, test_df: pd.DataFrame) -> list[dict]:
    """Score one trained model on the clean test set and on every attack.

    Returns one row per test condition. `target` says which messages were
    attacked:

    - "spam": the realistic case, spam is disguised and ham is untouched.
    - "ham" : a diagnostic. If a model flags disguised *ham* as spam, it has
      learned "looks obfuscated = spam" rather than recognising the content.
    """
    labels = test_df["label"].to_numpy()
    clean_probs = model.predict_proba(test_df["text"].tolist())
    rows = [{"target": "spam", "attack": "none", "rate": 0.0,
             **binary_metrics(labels, clean_probs)}]

    conditions = [("spam", kind, rate) for kind in ATTACKS for rate in RATES]
    conditions += [("ham", kind, HAM_ATTACK_RATE) for kind in ATTACKS]
    for target, kind, rate in conditions:
        attacked_label = 1 if target == "spam" else 0
        attacked = attack_messages(test_df, kind, rate, seed=ATTACK_SEED, label=attacked_label)
        # Only the attacked messages changed, so only they need a new prediction.
        changed = labels == attacked_label
        probs = clean_probs.copy()
        probs[changed] = model.predict_proba(attacked.loc[changed, "text"].tolist())
        rows.append({"target": target, "attack": kind, "rate": rate,
                     **binary_metrics(labels, probs)})
    return rows
