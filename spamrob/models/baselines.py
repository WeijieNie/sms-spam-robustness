"""Classical baselines (scikit-learn). No deep learning here on purpose:
they show what the neural models have to beat.

- nb            : Naive Bayes on word counts (the classic spam filter)
- tfidf_word_lr : logistic regression on TF-IDF of words and word pairs
- tfidf_char_lr : logistic regression on TF-IDF of character 2- to 5-grams.
                  A strong, cheap baseline that also "sees inside" words.
"""

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, make_pipeline

from spamrob.text_encoding import word_tokenize

BASELINE_MODELS = ["nb", "tfidf_word_lr", "tfidf_char_lr"]


def build_baseline(name: str) -> Pipeline:
    # LogisticRegression's alpha is the regularization strength (scikit-learn
    # >= 1.10). 0.1 regularizes less than the default 1.0, which works better
    # for high-dimensional TF-IDF features.
    # The word-level baselines use the same tokenizer as the word-level neural
    # models, so differences are not caused by different tokenization.
    if name == "nb":
        return make_pipeline(
            CountVectorizer(tokenizer=word_tokenize, token_pattern=None, lowercase=False),
            MultinomialNB(alpha=1.0),  # add-one smoothing, as in HW1
        )
    if name == "tfidf_word_lr":
        return make_pipeline(
            TfidfVectorizer(tokenizer=word_tokenize, token_pattern=None,
                            lowercase=False, ngram_range=(1, 2), min_df=2),
            LogisticRegression(alpha=0.1, class_weight="balanced", max_iter=2000),
        )
    if name == "tfidf_char_lr":
        return make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                            lowercase=False, sublinear_tf=True),
            LogisticRegression(alpha=0.1, class_weight="balanced", max_iter=2000),
        )
    raise ValueError(f"unknown baseline {name!r}")
