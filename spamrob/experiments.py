"""Run the experiments: train every model under every training regime, with
several random seeds, and score each one on the clean and attacked test set.

    uv run python -m spamrob.experiments            # everything (about 1 hour on a laptop CPU)
    uv run python -m spamrob.experiments --quick    # 1 seed, 3 regimes (about 10 minutes)

Results are appended to results/runs/<model>.csv after every run, so the
script can be stopped and restarted: finished runs are skipped.

Training regimes (the `regime` column):
    none       standard training on clean messages
    mixed      adversarial augmentation: spam is disguised with all four attacks
    mixed_both the same, but ham is disguised too (removes the shortcut
               "looks disguised = spam")
    leetspeak, spacing, homoglyph, synonym
               augmentation with one attack only. Testing these models on the
               other three attacks shows whether robustness transfers to
               attacks the model has never seen.
"""

import argparse
import time

import pandas as pd
import torch

from spamrob import config
from spamrob.data import load_splits
from spamrob.evaluate import evaluate_model
from spamrob.models.neural import count_parameters
from spamrob.train import ALL_MODELS, REGIMES, TorchSpamModel, fit_model

SEEDS = [0, 1, 2]
RUNS_DIR = config.RESULTS_DIR / "runs"
MODELS_DIR = config.RESULTS_DIR / "models"  # trained models used by the demo
DEMO_REGIMES = ["none", "mixed", "mixed_both"]


def finished_runs(path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    done = pd.read_csv(path, keep_default_na=False)[["regime", "seed"]].drop_duplicates()
    return {(regime, int(seed)) for regime, seed in done.itertuples(index=False)}


def run(models: list[str], regimes: list[str], seeds: list[int]) -> None:
    splits = load_splits()
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    for name in models:
        path = RUNS_DIR / f"{name}.csv"
        done = finished_runs(path)
        for regime in regimes:
            for seed in seeds:
                if (regime, seed) in done:
                    continue
                start = time.time()
                model = fit_model(name, splits, regime=regime, seed=seed)
                train_seconds = time.time() - start
                rows = evaluate_model(model, splits["test"])

                is_neural = isinstance(model, TorchSpamModel)
                info = {
                    "model": name,
                    "regime": regime,
                    "seed": seed,
                    "parameters": count_parameters(model.net) if is_neural else 0,
                    "train_seconds": round(train_seconds, 1),
                }
                table = pd.DataFrame([{**info, **row} for row in rows])
                table.to_csv(path, mode="a", header=not path.exists(), index=False)

                if is_neural and seed == 0 and regime in DEMO_REGIMES:
                    model.save(MODELS_DIR / f"{name}_{regime}.pt")

                clean = rows[0]
                print(f"{name:14s} regime={regime:10s} seed={seed}  "
                      f"clean F1 {clean['f1']:.3f}  recall {clean['recall']:.3f}  "
                      f"({train_seconds:.0f}s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    parser.add_argument("--regimes", nargs="+", default=REGIMES, choices=REGIMES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--quick", action="store_true",
                        help="one seed; regimes none, mixed and mixed_both only")
    parser.add_argument("--threads", type=int, default=None,
                        help="number of CPU threads PyTorch may use")
    args = parser.parse_args()
    if args.quick:
        args.regimes, args.seeds = DEMO_REGIMES, [0]
    if args.threads:
        torch.set_num_threads(args.threads)
    run(args.models, args.regimes, args.seeds)
