# How Robust Are Deep Learning SMS Spam Filters to Disguised Spam?

Spammers disguise messages to slip past filters: `FREE` → `fr33`, `f r e e`, or
look-alike Unicode letters. This project measures how much seven spam classifiers
degrade under four such disguises, whether character-level models hold up better
than word-level ones, and what adversarial data augmentation really teaches a model.

Final project for APAN 5910 Applied Deep Learning & AI (Columbia, Fall 2026).

![Spam recall as the disguise gets stronger](results/figures/fig2_recall_under_attack.png)

## Main findings

All numbers are on a held-out test set (774 messages, 96 spam), averaged over 3 seeds.
Full tables: [results/summary.md](results/summary.md).

1. **On clean data everything looks fine.** All seven models reach F1 0.89–0.95. A
   character n-gram TF-IDF + logistic regression baseline (0.946) matches the best
   neural model (char CNN, 0.945).
2. **Word-level models break under disguise; character-level models mostly do not.**
   With half of the letters/words disguised, word-level models catch 71–81% of spam
   (Naive Bayes only 38% under the spacing attack), character-level models 89–92%.
   The reason is visible in the vocabulary: about 50% of the tokens of leetspeak or
   homoglyph spam become `<unk>` for a word model.
3. **Part of that robustness is for the wrong reason.** The neural character models
   catch *more* spam after leetspeak (97–99%) because digits look spammy to them.
   They also flag 29–40% of harmless messages written in leetspeak.
4. **Adversarial augmentation with disguised spam looks like a full fix, but teaches a
   shortcut.** Recall under attack rises to 93–98% for every model, but the models
   now flag 12–48% of *harmless* messages written in the same style. They learned
   "looks disguised = spam".
5. **Disguising ham as well removes the shortcut** (false alarms on disguised ham drop
   to 0–3%), and tokenization matters again: character-level models keep 91% recall
   under attack, word-level neural models fall back to 83–84%, Naive Bayes to 61%.
   One exception: word-level TF-IDF + logistic regression reaches 92%, by memorising
   the disguised word forms it saw in training.
6. **Word-level robustness is mostly attack-specific.** Trained against one disguise,
   word models reach 95–100% on that disguise. Leetspeak and homoglyph training help
   each other (both turn words into `<unk>`), but neither helps against spacing
   (55–75% for the neural word models). Character-level models stay at 86–100%
   whatever they were trained on.

## Setup

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 and all packages).

```bash
uv sync
```

## Run the demo

```bash
uv run python app.py
```

Then open <http://127.0.0.1:7860>. Type a message, choose a disguise and its strength,
and compare how the seven filters react under each training regime. The trained
PyTorch models are included in `results/models/`, so the demo works right after
checkout (the data is downloaded automatically on first start).

## Reproduce the results

```bash
uv run python -m spamrob.data          # download the data, make the train/val/test split
uv run python -m spamrob.experiments   # train and evaluate everything (about 1.5 hours on a laptop CPU)
uv run python -m spamrob.plots         # figures -> results/figures, tables -> results/summary.md
```

Shorter options:

```bash
uv run python -m spamrob.experiments --quick     # 1 seed, 3 regimes: about 15 minutes
uv run python -m spamrob.train char_cnn --regime mixed   # train a single model
uv run python -m spamrob.attacks                 # print disguised examples
uv run pytest                                    # unit tests
```

`experiments` appends to `results/runs/<model>.csv` and skips runs that are already
there. Delete that folder to start from scratch.

## What is compared

**Data.** UCI SMS Spam Collection: 5,574 English SMS messages, 5,160 after removing
exact duplicates (12.5% spam), split 70/15/15 with stratification.

**Models** (all trained from scratch on 3,612 messages):

| | word-level | character-level |
|---|---|---|
| classical baseline | Naive Bayes; TF-IDF + logistic regression | TF-IDF (2–5-grams) + logistic regression |
| PyTorch LSTM | Word LSTM | Char LSTM |
| PyTorch CNN | Word CNN | Char CNN |

**Disguises (attacks).** Only spam is attacked at test time. `rate` is the probability
that each eligible letter or word is changed.

| Attack | Example | Unit changed |
|---|---|---|
| leetspeak | `claim your prize` → `cl41m y0ur pr1z3` | letter |
| spacing | `claim your prize` → `c l a i m your p-r-i-z-e` | word (3+ letters) |
| homoglyph | `prize` → `prіzе` (Cyrillic і, е; looks identical) | letter |
| synonym | `claim your prize` → `collect your reward` | spam word from a fixed list |

**Training regimes.** `none` (standard), `mixed` (spam is randomly disguised during
training), `mixed_both` (spam and ham are disguised), and one regime per single attack
to test transfer to unseen attacks.

**Metrics.** Spam-class precision, recall, F1 and PR-AUC on clean data; spam recall
under each attack at four strengths; false positive rate on clean and on disguised ham.

## More figures

| | |
|---|---|
| ![](results/figures/fig1_clean_performance.png) | ![](results/figures/fig5_unknown_tokens.png) |
| ![](results/figures/fig3_training_regimes.png) | ![](results/figures/fig4_attack_transfer.png) |

## Project layout

```
spamrob/
  config.py         paths, split fractions, seed
  data.py           download, de-duplicate, stratified split
  attacks.py        the four disguises
  text_encoding.py  word- and character-level encoders
  models/           baselines.py (scikit-learn), neural.py (PyTorch LSTM and CNN)
  train.py          training loop, augmentation regimes
  evaluate.py       metrics, robustness evaluation
  experiments.py    runs every model x regime x seed
  plots.py          figures and summary tables
app.py              Gradio demo
tests/              unit tests
results/            runs/ (raw metrics), figures/, models/ (demo checkpoints), summary.md
AGENT_LOG.md        how coding agents were used
report/outline.md   outline and fact sheet for the written report
REFERENCES.md       data source and prior work
```

## Limitations

- One small English dataset published in 2011; the absolute numbers will not carry over
  to modern spam.
- The attacks are random, not optimized against a specific model. A targeted attacker
  would do more damage.
- In the augmented regimes the test attacks come from the same generators as the
  training augmentation (with different random draws). The single-attack regimes are
  the only test of unseen attacks.
- The "disguised ham" test is a diagnostic: real users write `gr8` or `2moro`, but
  rarely use homoglyphs.

## Data and references

See [REFERENCES.md](REFERENCES.md). Data: Almeida, Gómez Hidalgo & Yamakami (2011),
SMS Spam Collection, UCI Machine Learning Repository,
<https://archive.ics.uci.edu/dataset/228/sms+spam+collection>.
