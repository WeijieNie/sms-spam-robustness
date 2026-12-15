# How Robust Are Deep Learning SMS Spam Filters to Adversarial Obfuscation?

Spammers disguise messages to slip past filters ("FREE" → "fr33", "f r e e",
look-alike Unicode letters). This project measures how much different spam
classifiers degrade under such perturbations, and whether character-level
models or adversarial data augmentation make them more robust.

Course final project, APAN 5910 Applied Deep Learning & AI, Fall 2026.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Usage

Download the data and create the train/validation/test split:

```bash
uv run python -m spamrob.data
```

Print examples of the four obfuscation attacks on real spam messages:

```bash
uv run python -m spamrob.attacks
```

Run the unit tests:

```bash
uv run pytest
```

More commands (training, experiments, demo) will be added as the project develops.

## Attacks

Only spam messages are attacked (a real spammer has no reason to disguise ham).
`rate` is the probability that each eligible letter or word is changed.

| Attack | Example | Unit changed |
|---|---|---|
| leetspeak | `claim your prize` → `cl41m y0ur pr1z3` | letter |
| spacing | `claim your prize` → `c l a i m your p-r-i-z-e` | word (3+ letters) |
| homoglyph | `prize` → `prіzе` (Cyrillic і, е; looks identical) | letter |
| synonym | `claim your prize` → `collect your reward` | spam word from a fixed list |

## Data

- **SMS Spam Collection** (Almeida, Gómez Hidalgo & Yamakami, 2011), 5,574 English SMS
  messages labeled ham/spam. UCI Machine Learning Repository, dataset 228,
  <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>
  (DOI 10.24432/C5CC84).

## Project layout

```
spamrob/          code (data, attacks, models, training, evaluation),
                  run modules with `uv run python -m spamrob.<module>`
tests/            unit tests (run with `uv run pytest`)
results/          metrics and figures produced by the scripts
AGENT_LOG.md      notes on how coding agents were used during development
```
