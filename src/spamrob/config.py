"""Central place for paths, random seeds and data settings."""

from pathlib import Path

# Project root = two levels above this file (src/spamrob/config.py -> repo root)
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SPLIT_DIR = DATA_DIR / "splits"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"

# UCI SMS Spam Collection (dataset 228). The first URL is the original archive
# location; the second is the newer UCI static link. We try them in order.
DATA_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
]
RAW_FILE = RAW_DIR / "SMSSpamCollection"

# Train / validation / test fractions (stratified by label)
VAL_FRAC = 0.15
TEST_FRAC = 0.15

# Seed for the data split. Kept fixed so every model sees the same split.
SPLIT_SEED = 42
