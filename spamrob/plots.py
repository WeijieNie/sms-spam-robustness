"""Make the figures and summary tables from results/runs/*.csv.

    uv run python -m spamrob.plots

Writes PNG files to results/figures/ and the tables to results/summary.md.

Colour is used the same way in every figure: orange = word-level model,
blue = character-level model. Training regimes are shown with marker shape
as well as colour, so the figures also work in grayscale.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from spamrob import config
from spamrob.attacks import ATTACKS, attack_spam
from spamrob.data import load_splits
from spamrob.evaluate import ATTACK_SEED
from spamrob.text_encoding import TextEncoder

RUNS_DIR = config.RESULTS_DIR / "runs"

# ---- style -----------------------------------------------------------------
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
WORD, CHAR = "#f47230", "#257de0"          # tokenization level
AQUA, VIOLET, GRAY = "#00b894", "#6a4ce2", "#9c9c9c"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#eef5fe", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]
)

MODEL_ORDER = ["nb", "tfidf_word_lr", "word_lstm", "word_cnn",
               "tfidf_char_lr", "char_lstm", "char_cnn"]
MODEL_LABEL = {
    "nb": "Naive Bayes",
    "tfidf_word_lr": "TF-IDF + LR (word)",
    "word_lstm": "Word LSTM",
    "word_cnn": "Word CNN",
    "tfidf_char_lr": "TF-IDF + LR (char)",
    "char_lstm": "Char LSTM",
    "char_cnn": "Char CNN",
}
LEVEL_COLOR = {"nb": WORD, "tfidf_word_lr": WORD, "word_lstm": WORD, "word_cnn": WORD,
               "tfidf_char_lr": CHAR, "char_lstm": CHAR, "char_cnn": CHAR}
# classical baselines: dashed line; neural models: solid line
LINE_STYLE = {"nb": (0, (1, 2)), "tfidf_word_lr": (0, (5, 3)), "tfidf_char_lr": (0, (5, 3)),
              "word_lstm": "-", "word_cnn": "-", "char_lstm": "-", "char_cnn": "-"}
MARKER = {"nb": "v", "tfidf_word_lr": "D", "tfidf_char_lr": "D",
          "word_lstm": "o", "word_cnn": "s", "char_lstm": "o", "char_cnn": "s"}

REGIME_LABEL = {
    "none": "Standard training",
    "mixed": "Augmented: disguised spam",
    "mixed_both": "Augmented: disguised spam + ham",
}
REGIME_STYLE = {  # colour, marker
    "none": (GRAY, "o"),
    "mixed": (VIOLET, "^"),
    "mixed_both": (AQUA, "s"),
}

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": MUTED,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
})


def clean_axes(ax, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name)
    plt.close(fig)
    print(f"wrote results/figures/{name}")


# ---- data ------------------------------------------------------------------


def load_runs() -> pd.DataFrame:
    # one file per known model (ignores stray files such as cloud-sync copies)
    files = [RUNS_DIR / f"{m}.csv" for m in MODEL_ORDER if (RUNS_DIR / f"{m}.csv").exists()]
    if not files:
        raise SystemExit("No results found. Run `uv run python -m spamrob.experiments` first.")
    return pd.concat([pd.read_csv(f, keep_default_na=False) for f in files], ignore_index=True)


def models_in(df: pd.DataFrame) -> list[str]:
    return [m for m in MODEL_ORDER if m in set(df["model"])]


def per_seed_attack_mean(df: pd.DataFrame, target: str, metric: str, rate: float) -> pd.DataFrame:
    """For each model/regime/seed: `metric` averaged over the four attacks."""
    part = df[(df["target"] == target) & (df["rate"] == rate) & (df["attack"] != "none")]
    return part.groupby(["model", "regime", "seed"], as_index=False)[metric].mean()


# ---- figures ---------------------------------------------------------------


def fig_clean(df: pd.DataFrame) -> None:
    """Clean test performance (standard training), mean and std over seeds."""
    clean = df[(df["regime"] == "none") & (df["attack"] == "none")]
    models = models_in(df)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, metric, title in zip(axes, ["f1", "pr_auc"], ["F1 (spam class)", "PR-AUC"]):
        for y, model in enumerate(models):
            values = clean.loc[clean["model"] == model, metric]
            mean, std = values.mean(), values.std(ddof=0)
            ax.errorbar(mean, y, xerr=std, color=LEVEL_COLOR[model], lw=2, capsize=0, zorder=2)
            ax.scatter(mean, y, s=60, color=LEVEL_COLOR[model], edgecolor="white", lw=1.5, zorder=3)
            ax.text(mean + std + 0.006, y, f"{mean:.3f}", va="center", fontsize=8, color=INK)
        ax.set_title(title)
        ax.set_xlim(0.80, 1.0)
        ax.set_ylim(-0.6, len(models) - 0.4)
        clean_axes(ax, "x")
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(models)), [MODEL_LABEL[m] for m in models])
    axes[0].tick_params(axis="y", labelsize=9, labelcolor=INK)
    handles = [Line2D([], [], marker="o", ls="", color=WORD, markersize=7, label="word-level"),
               Line2D([], [], marker="o", ls="", color=CHAR, markersize=7, label="character-level")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Clean test set, standard training: character-level models lead (mean ± std, 3 seeds)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig1_clean_performance.png")


def fig_robustness(df: pd.DataFrame, regime: str = "none",
                   name: str = "fig2_recall_under_attack.png") -> None:
    """Spam recall as the attack gets stronger, one panel per attack."""
    part = df[(df["regime"] == regime) & (df["target"] == "spam")]
    base = part[part["attack"] == "none"].groupby("model")["recall"].mean()
    models = models_in(df)
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 3.0), sharey=True)
    for ax, attack in zip(axes, ATTACKS):
        curve = part[part["attack"] == attack].groupby(["model", "rate"])["recall"].mean()
        for model in models:
            rates = [0.0] + sorted(curve[model].index)
            values = [base[model]] + [curve[model][r] for r in rates[1:]]
            ax.plot(rates, values, color=LEVEL_COLOR[model], ls=LINE_STYLE[model], lw=2,
                    marker=MARKER[model], markersize=6, markeredgecolor="white",
                    markeredgewidth=1, solid_capstyle="round")
        ax.set_title(attack)
        ax.set_xticks([0, 0.1, 0.3, 0.5, 1.0], ["0", ".1", ".3", ".5", "1"])
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("attack strength (rate)")
        clean_axes(ax)
    axes[0].set_ylabel("spam recall")
    handles = [Line2D([], [], color=LEVEL_COLOR[m], ls=LINE_STYLE[m], lw=2, marker=MARKER[m],
                      markersize=6, markeredgecolor="white", label=MODEL_LABEL[m])
               for m in models]
    fig.legend(handles=handles, loc="lower center", ncol=len(models), bbox_to_anchor=(0.5, -0.1),
               handlelength=3, columnspacing=1.2)
    fig.suptitle(f"Share of spam still caught as the disguise gets stronger "
                 f"({REGIME_LABEL[regime].lower()})",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, name)


def fig_regimes(df: pd.DataFrame) -> None:
    """What adversarial augmentation buys, and what it costs."""
    models = models_in(df)[::-1]
    clean = df[df["attack"] == "none"].groupby(["model", "regime", "seed"], as_index=False)["f1"].mean()
    panels = [
        ("Clean F1", clean, "f1", (0.8, 1.0)),
        ("Spam recall under attack", per_seed_attack_mean(df, "spam", "recall", 0.5), "recall", (0.3, 1.0)),
        ("False alarms on disguised ham", per_seed_attack_mean(df, "ham", "fpr", 0.5), "fpr", (-0.03, 1.0)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.8), sharey=True)
    for ax, (title, table, metric, xlim) in zip(axes, panels):
        for y, model in enumerate(models):
            if y % 2 == 0:  # light band behind every other model row
                ax.axhspan(y - 0.5, y + 0.5, color="#f6f6f6", zorder=0)
            # the three regimes are stacked slightly so that equal values stay visible
            for offset, (regime, (color, marker)) in zip((0.22, 0.0, -0.22), REGIME_STYLE.items()):
                values = table.loc[(table["model"] == model) & (table["regime"] == regime), metric]
                if values.empty:
                    continue
                ax.scatter(values.mean(), y + offset, s=50, color=color, marker=marker,
                           edgecolor="white", lw=1.2, zorder=3)
        ax.set_title(title)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.6, len(models) - 0.4)
        clean_axes(ax, "x")
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(models)), [MODEL_LABEL[m] for m in models])
    axes[0].tick_params(axis="y", labelsize=9, labelcolor=INK)
    axes[1].set_xlabel("mean over the 4 attacks, strength 0.5")
    axes[2].set_xlabel("false positive rate, mean over the 4 attacks")
    handles = [Line2D([], [], marker=marker, ls="", color=color, markersize=8,
                      markeredgecolor="white", label=REGIME_LABEL[regime])
               for regime, (color, marker) in REGIME_STYLE.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Augmenting only spam teaches a shortcut: anything disguised gets flagged",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig3_training_regimes.png")


def fig_transfer(df: pd.DataFrame) -> None:
    """Train with one attack, test on every attack: does robustness transfer?"""
    train_regimes = ["none"] + list(ATTACKS) + ["mixed"]
    row_labels = ["none (standard)"] + [f"{a} only" for a in ATTACKS] + ["all four (mixed)"]
    models = [m for m in ["word_lstm", "word_cnn", "char_lstm", "char_cnn"] if m in set(df["model"])]
    part = df[(df["target"] == "spam") & (df["rate"] == 0.5)]
    fig, axes = plt.subplots(1, len(models), figsize=(2.4 * len(models) + 1.2, 3.1), sharey=True)
    for ax, model in zip(np.atleast_1d(axes), models):
        grid = (part[part["model"] == model]
                .pivot_table(index="regime", columns="attack", values="recall")
                .reindex(index=train_regimes, columns=list(ATTACKS)))
        ax.imshow(grid.to_numpy(), cmap=BLUES, vmin=0.2, vmax=1.0, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                value = grid.iat[i, j]
                if np.isnan(value):
                    continue
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if value > 0.62 else INK)
        # white gaps between cells
        ax.set_xticks(np.arange(-0.5, grid.shape[1]), minor=True)
        ax.set_yticks(np.arange(-0.5, grid.shape[0]), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0)
        ax.set_xticks(range(len(ATTACKS)), list(ATTACKS), rotation=30, ha="right")
        ax.set_title(MODEL_LABEL[model])
        for side in ax.spines.values():
            side.set_visible(False)
    first = np.atleast_1d(axes)[0]
    first.set_yticks(range(len(row_labels)), row_labels)
    first.tick_params(axis="y", labelsize=8.5, labelcolor=INK)
    first.set_ylabel("disguise used in training")
    fig.supxlabel("disguise used at test time (strength 0.5); cell = spam recall", fontsize=8.5,
                  color=MUTED, y=-0.04)
    fig.suptitle("Word-level models become robust mainly to the disguise they were trained on",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig4_attack_transfer.png")


def fig_unknown_tokens() -> None:
    """Why word-level models break: how much of a disguised message they cannot see."""
    splits = load_splits()
    train_texts = splits["train"]["text"].tolist()
    encoders = {"word": TextEncoder.fit("word", train_texts),
                "char": TextEncoder.fit("char", train_texts)}
    test = splits["test"]
    conditions = ["clean"] + list(ATTACKS)
    shares = {level: [] for level in encoders}
    for condition in conditions:
        data = test if condition == "clean" else attack_spam(test, condition, 0.5, seed=ATTACK_SEED)
        spam = data.loc[data["label"] == 1, "text"]
        for level, encoder in encoders.items():
            shares[level].append(float(np.mean([encoder.unknown_fraction(t) for t in spam])))

    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    x = np.arange(len(conditions))
    width = 0.3
    for offset, level, color, label in [(-width / 2 - 0.02, "word", WORD, "word-level vocabulary"),
                                        (width / 2 + 0.02, "char", CHAR, "character-level vocabulary")]:
        bars = ax.bar(x + offset, shares[level], width, color=color, label=label)
        for bar, value in zip(bars, shares[level]):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.0%}",
                    ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, conditions)
    ax.tick_params(axis="x", labelsize=9, labelcolor=INK)
    ax.set_ylim(0, max(max(v) for v in shares.values()) * 1.18)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylabel("tokens mapped to <unk>")
    clean_axes(ax)
    ax.legend(loc="upper left", ncol=2)
    ax.set_title("Share of a spam message the model cannot see (test spam, strength 0.5)")
    fig.tight_layout()
    save(fig, "fig5_unknown_tokens.png")


# ---- tables ----------------------------------------------------------------


def mean_std(values: pd.Series) -> str:
    return f"{values.mean():.3f} ± {values.std(ddof=0):.3f}"


def write_summary(df: pd.DataFrame) -> None:
    models = models_in(df)
    lines = ["# Results summary", "",
             "Generated by `uv run python -m spamrob.plots`. All numbers are on the test set "
             "(774 messages, 96 spam), mean ± std over seeds.", ""]

    lines += ["## 1. Clean test set, standard training", "",
              "| Model | Precision | Recall | F1 | PR-AUC | FPR | Parameters |", "|---|---|---|---|---|---|---|"]
    clean = df[(df["regime"] == "none") & (df["attack"] == "none")]
    for m in models:
        part = clean[clean["model"] == m]
        lines.append(f"| {MODEL_LABEL[m]} | " + " | ".join(
            mean_std(part[c]) for c in ["precision", "recall", "f1", "pr_auc", "fpr"])
            + f" | {int(part['parameters'].iloc[0]):,} |")

    for regime in ["none", "mixed", "mixed_both"]:
        if regime not in set(df["regime"]):
            continue
        lines += ["", f"## Spam recall under attack (strength 0.5): {REGIME_LABEL[regime]}", "",
                  "| Model | clean | " + " | ".join(ATTACKS) + " | mean of 4 attacks |",
                  "|---|---|" + "---|" * (len(ATTACKS) + 1)]
        part = df[(df["regime"] == regime) & (df["target"] == "spam")]
        for m in models:
            rows = part[part["model"] == m]
            cells = [mean_std(rows[rows["attack"] == "none"]["recall"])]
            cells += [mean_std(rows[(rows["attack"] == a) & (rows["rate"] == 0.5)]["recall"]) for a in ATTACKS]
            per_seed = rows[(rows["rate"] == 0.5)].groupby("seed")["recall"].mean()
            cells.append(mean_std(per_seed))
            lines.append(f"| {MODEL_LABEL[m]} | " + " | ".join(cells) + " |")

    lines += ["", "## False positive rate on ham", "",
              "Clean ham vs. ham disguised with each attack (strength 0.5, mean of the 4 attacks).", "",
              "| Model | Regime | Clean ham | Disguised ham |", "|---|---|---|---|"]
    ham = per_seed_attack_mean(df, "ham", "fpr", 0.5)
    for m in models:
        for regime in ["none", "mixed", "mixed_both"]:
            a = df[(df["model"] == m) & (df["regime"] == regime) & (df["attack"] == "none")]["fpr"]
            b = ham[(ham["model"] == m) & (ham["regime"] == regime)]["fpr"]
            if len(a):
                lines.append(f"| {MODEL_LABEL[m]} | {REGIME_LABEL[regime]} | {mean_std(a)} | {mean_std(b)} |")

    path = config.RESULTS_DIR / "summary.md"
    path.write_text("\n".join(lines) + "\n")
    print("wrote results/summary.md")


SKIP_IN_EXAMPLES = ["horny", "naked", "sex", "xxx", "adult", "shit"]  # keep the report clean


def write_examples(per_attack: int = 3) -> None:
    """Real test spam, disguised, with the score of every standard-trained model."""
    from spamrob.models.baselines import BASELINE_MODELS
    from spamrob.models.neural import NEURAL_MODELS
    from spamrob.train import TorchSpamModel, train_baseline

    splits = load_splits()
    models = {name: train_baseline(name, splits["train"]) for name in BASELINE_MODELS}
    for name in NEURAL_MODELS:
        path = config.RESULTS_DIR / "models" / f"{name}_none.pt"
        if not path.exists():
            print(f"skipping examples: {path} not found")
            return
        models[name] = TorchSpamModel.load(path)
    order = [m for m in MODEL_ORDER if m in models]

    test = splits["test"]
    spam = test[test["label"] == 1]["text"].tolist()
    clean_scores = {m: models[m].predict_proba(spam) for m in order}
    lines = ["", "## Examples: disguised test spam and each model's P(spam)", "",
             "Standard training, seed 0, attack strength 0.5. Messages that every model "
             "caught before the disguise; **bold** = the model is fooled (P < 0.5).", ""]
    for kind in ATTACKS:
        attacked = attack_spam(test, kind, 0.5, seed=ATTACK_SEED)
        texts = attacked[attacked["label"] == 1]["text"].tolist()
        scores = {m: models[m].predict_proba(texts) for m in order}
        fooled = np.array([[scores[m][i] < 0.5 for m in order] for i in range(len(texts))])
        caught_before = np.array([all(clean_scores[m][i] >= 0.5 for m in order)
                                  for i in range(len(texts))])
        # most informative: fools some models but not all
        mixed = [i for i in np.argsort(-fooled.sum(axis=1), kind="stable")
                 if caught_before[i] and 0 < fooled[i].sum() < len(order)
                 and not any(word in spam[i].lower() for word in SKIP_IN_EXAMPLES)]
        lines += [f"### {kind}", "",
                  "| Disguised message | " + " | ".join(MODEL_LABEL[m] for m in order) + " |",
                  "|---|" + "---|" * len(order)]
        for i in mixed[:per_attack]:
            cells = [f"**{scores[m][i]:.2f}**" if scores[m][i] < 0.5 else f"{scores[m][i]:.2f}"
                     for m in order]
            message = texts[i].replace("|", "/")
            lines.append(f"| {message} | " + " | ".join(cells) + " |")
        lines.append("")
    path = config.RESULTS_DIR / "summary.md"
    path.write_text(path.read_text() + "\n".join(lines) + "\n")
    print("added examples to results/summary.md")


if __name__ == "__main__":
    runs = load_runs()
    fig_clean(runs)
    fig_robustness(runs)
    fig_regimes(runs)
    fig_transfer(runs)
    fig_unknown_tokens()
    write_summary(runs)
    write_examples()
