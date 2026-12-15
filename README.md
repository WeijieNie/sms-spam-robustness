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

More commands (training, experiments, demo) will be added as the project develops.

## Data

- **SMS Spam Collection** (Almeida, Gómez Hidalgo & Yamakami, 2011), 5,574 English SMS
  messages labeled ham/spam. UCI Machine Learning Repository, dataset 228,
  <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>
  (DOI 10.24432/C5CC84).

## Project layout

```
src/spamrob/      library code (data, attacks, models, training, evaluation)
scripts/          entry points for running experiments and making figures
tests/            unit tests (run with `uv run pytest`)
results/          metrics and figures produced by the scripts
AGENT_LOG.md      notes on how coding agents were used during development
```
