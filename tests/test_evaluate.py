import numpy as np
import pandas as pd

from spamrob.evaluate import binary_metrics, evaluate_model


def test_binary_metrics_on_a_hand_checked_example():
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    probs = np.array([0.9, 0.8, 0.6, 0.2, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1])
    m = binary_metrics(labels, probs)
    # TP = 3, FN = 1, FP = 1, TN = 5
    assert m["recall"] == 3 / 4
    assert m["precision"] == 3 / 4
    assert m["f1"] == 3 / 4
    assert m["fpr"] == 1 / 6
    assert m["accuracy"] == 8 / 10


def test_no_predicted_spam_gives_zero_not_an_error():
    m = binary_metrics(np.array([1, 0]), np.array([0.1, 0.1]))
    assert m["recall"] == 0.0 and m["precision"] == 0.0 and m["f1"] == 0.0


class KeywordModel:
    """Flags a message as spam only if it contains the exact word 'prize'."""

    def predict_proba(self, texts):
        return np.array([1.0 if "prize" in t.split() else 0.0 for t in texts])


def test_evaluate_model_shows_the_keyword_filter_breaking():
    test = pd.DataFrame({
        "text": ["claim your prize", "big prize today", "see you later", "ok thanks"],
        "label": [1, 1, 0, 0],
    })
    rows = pd.DataFrame(evaluate_model(KeywordModel(), test))
    clean = rows[rows["attack"] == "none"].iloc[0]
    assert clean["recall"] == 1.0 and clean["fpr"] == 0.0
    # At full strength every attack rewrites the word "prize", so nothing is caught.
    full = rows[(rows["target"] == "spam") & (rows["rate"] == 1.0)]
    assert len(full) == 4
    assert (full["recall"] == 0.0).all()
    # Ham never contained the keyword, disguised or not.
    assert (rows[rows["target"] == "ham"]["fpr"] == 0.0).all()
