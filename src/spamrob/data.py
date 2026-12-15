"""Download, clean and split the UCI SMS Spam Collection.

Run as a script to create the splits and print summary statistics:

    uv run python -m spamrob.data
"""

import io
import urllib.request
import zipfile

import pandas as pd
from sklearn.model_selection import train_test_split

from spamrob import config


def download_data(force: bool = False) -> None:
    """Download the raw data file into data/raw/ (skipped if it already exists)."""
    if config.RAW_FILE.exists() and not force:
        return
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)

    last_error = None
    for url in config.DATA_URLS:
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = response.read()
            archive = zipfile.ZipFile(io.BytesIO(payload))  # fails if not a zip
            with archive.open("SMSSpamCollection") as src:
                config.RAW_FILE.write_bytes(src.read())
            print(f"Downloaded data from {url}")
            return
        except Exception as error:  # try the next mirror
            last_error = error
            print(f"Could not download from {url}: {error}")
    raise RuntimeError(f"All download URLs failed; last error: {last_error}")


def load_data() -> pd.DataFrame:
    """Load the raw file as a DataFrame with columns text, label (1 = spam, 0 = ham).

    Exact duplicate messages are dropped, so that the same message cannot end up
    in both the training and the test set.
    """
    download_data()
    df = pd.read_csv(
        config.RAW_FILE,
        sep="\t",
        header=None,
        names=["label_name", "text"],
        quoting=3,  # csv.QUOTE_NONE: messages contain quote characters
        encoding="utf-8",
    )
    df["text"] = df["text"].str.strip()
    df["label"] = (df["label_name"] == "spam").astype(int)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    return df[["text", "label"]]


def split_data(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Stratified train / val / test split, so each part has the same spam ratio."""
    train_val, test = train_test_split(
        df,
        test_size=config.TEST_FRAC,
        stratify=df["label"],
        random_state=config.SPLIT_SEED,
    )
    # VAL_FRAC is a fraction of the full data, so rescale it to the remaining part
    val_size = config.VAL_FRAC / (1 - config.TEST_FRAC)
    train, val = train_test_split(
        train_val,
        test_size=val_size,
        stratify=train_val["label"],
        random_state=config.SPLIT_SEED,
    )
    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def make_splits(force: bool = False) -> dict[str, pd.DataFrame]:
    """Create the splits once and save them as CSV files in data/splits/."""
    paths = {name: config.SPLIT_DIR / f"{name}.csv" for name in ("train", "val", "test")}
    if all(p.exists() for p in paths.values()) and not force:
        return load_splits()
    splits = split_data(load_data())
    config.SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_csv(paths[name], index=False)
    return splits


def load_splits() -> dict[str, pd.DataFrame]:
    """Read the saved splits (creating them first if needed)."""
    paths = {name: config.SPLIT_DIR / f"{name}.csv" for name in ("train", "val", "test")}
    if not all(p.exists() for p in paths.values()):
        return make_splits()
    return {
        name: pd.read_csv(p, keep_default_na=False) for name, p in paths.items()
    }


def summarize(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Size, spam count, spam ratio and message length for each split."""
    rows = []
    for name, part in splits.items():
        lengths = part["text"].str.len()
        rows.append(
            {
                "split": name,
                "messages": len(part),
                "spam": int(part["label"].sum()),
                "spam_ratio": round(part["label"].mean(), 3),
                "mean_chars": round(lengths.mean(), 1),
                "max_chars": int(lengths.max()),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    download_data()
    raw = pd.read_csv(config.RAW_FILE, sep="\t", header=None, quoting=3)
    clean = load_data()
    print(f"Raw messages: {len(raw)}, after removing duplicates: {len(clean)} "
          f"({len(raw) - len(clean)} duplicates dropped)")
    splits = make_splits(force=True)
    print(summarize(splits).to_string(index=False))
    spam_len = clean.loc[clean.label == 1, "text"].str.len()
    ham_len = clean.loc[clean.label == 0, "text"].str.len()
    print(f"Mean length: spam {spam_len.mean():.1f} chars, ham {ham_len.mean():.1f} chars")
    print(f"95th percentile length (all messages): {clean['text'].str.len().quantile(0.95):.0f} chars")
