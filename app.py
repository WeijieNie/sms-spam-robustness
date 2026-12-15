"""Interactive demo: type an SMS, disguise it, and watch each spam filter react.

    uv run python app.py

The neural models are loaded from results/models/ (created by
`uv run python -m spamrob.experiments`, and included in the repository).
The three scikit-learn baselines are re-trained at start-up, which takes a
few seconds.
"""

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from spamrob import config
from spamrob.attacks import ATTACKS, apply_attack
from spamrob.data import load_splits
from spamrob.models.baselines import BASELINE_MODELS
from spamrob.models.neural import NEURAL_MODELS
from spamrob.text_encoding import UNK
from spamrob.train import TorchSpamModel, train_baseline

MODELS_DIR = config.RESULTS_DIR / "models"

REGIMES = {
    "Standard training (clean messages only)": "none",
    "Adversarial training (disguised spam)": "mixed",
    "Adversarial training (disguised spam and ham)": "mixed_both",
}

MODEL_LABELS = {
    "nb": "Naive Bayes (words)",
    "tfidf_word_lr": "TF-IDF + LogReg (words)",
    "tfidf_char_lr": "TF-IDF + LogReg (char n-grams)",
    "word_lstm": "Word LSTM",
    "word_cnn": "Word CNN",
    "char_lstm": "Char LSTM",
    "char_cnn": "Char CNN",
}

EXAMPLES = [
    ["URGENT! You have won a guaranteed £1000 cash prize. Call 09061701461 to claim now.", "leetspeak", 0.5],
    ["Free entry in a weekly competition to win FA Cup final tickets. Text WIN to 87121 now!", "spacing", 0.5],
    ["Congratulations! Your mobile number was selected for a free ringtone. Reply YES to claim.", "homoglyph", 0.5],
    ["You have been awarded a bonus prize. Call our landline to claim your cash reward today.", "synonym", 1.0],
    ["Hey, are we still on for lunch tomorrow? I can pick you up at noon.", "leetspeak", 0.5],
]


def load_models() -> dict[str, dict[str, object]]:
    """regime -> model name -> trained model."""
    train_df = load_splits()["train"]
    models = {}
    for regime in REGIMES.values():
        models[regime] = {
            name: train_baseline(name, train_df, regime, seed=0) for name in BASELINE_MODELS
        }
        for name in NEURAL_MODELS:
            path = MODELS_DIR / f"{name}_{regime}.pt"
            if not path.exists():
                raise SystemExit(
                    f"Missing {path}.\nCreate the demo models first with:\n"
                    "    uv run python -m spamrob.experiments --quick"
                )
            models[regime][name] = TorchSpamModel.load(path)
    return models


MODELS = load_models()


def probability_figure(table: pd.DataFrame, attacked: bool):
    """One row per model: P(spam) before (hollow dot) and after (filled dot) the disguise."""
    ink, muted, grid = "#191919", "#666666", "#e7e7e7"
    blue, red = "#257de0", "#dc3c3d"
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=110)
    rows = list(range(len(table)))[::-1]
    for y, (_, r) in zip(rows, table.iterrows()):
        before, after = r["P(spam) original"], r["P(spam) disguised"]
        if attacked:
            ax.plot([before, after], [y, y], color="#c2c2c2", lw=2, zorder=1,
                    solid_capstyle="round")
            ax.scatter(before, y, s=70, facecolor="white", edgecolor=muted, lw=1.5, zorder=2)
        caught = after >= 0.5
        ax.scatter(after, y, s=90, color=red if caught else blue, edgecolor="white",
                   lw=1.5, zorder=3)
    ax.axvline(0.5, color=muted, lw=1.5, ls=(0, (6, 4)), zorder=0)
    ax.text(0.5, len(table) - 0.35, "decision threshold 0.5", color=muted, fontsize=8,
            ha="center", va="bottom")
    ax.set_yticks(rows, table["Model"], fontsize=9, color=ink)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.6, len(table) - 0.1)
    ax.set_xlabel("P(spam)", color=muted, fontsize=9)
    ax.tick_params(axis="x", colors=muted, labelsize=8, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=grid, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=red, markeredgecolor="white",
                   markersize=9, label="flagged as spam"),
        plt.Line2D([], [], marker="o", ls="", color=blue, markeredgecolor="white",
                   markersize=9, label="let through as ham"),
    ]
    if attacked:
        handles.append(plt.Line2D([], [], marker="o", ls="", markerfacecolor="white",
                                  markeredgecolor=muted, markersize=8,
                                  label="before the disguise"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3,
              frameon=False, fontsize=8, labelcolor=muted)
    fig.tight_layout()
    return fig


def word_model_view(text: str, regime: str) -> list[tuple[str, str | None]]:
    """The message as the word-level LSTM reads it: unknown tokens are highlighted."""
    encoder = MODELS[regime]["word_lstm"].encoder
    tokens = encoder.tokenize(text)[: encoder.max_len]
    return [
        (token + " ", "unknown to the model" if encoder.stoi.get(token, UNK) == UNK else None)
        for token in tokens
    ]


def analyze(message: str, attack: str, rate: float, regime_label: str, seed: float):
    message = (message or "").strip()
    if not message:
        raise gr.Error("Please type a message first.")
    regime = REGIMES[regime_label]
    disguised = apply_attack(message, attack, rate, seed=int(seed))
    attacked = disguised != message

    rows = []
    for name, model in MODELS[regime].items():
        before, after = model.predict_proba([message, disguised])
        rows.append({
            "Model": MODEL_LABELS[name],
            "P(spam) original": round(float(before), 3),
            "P(spam) disguised": round(float(after), 3),
            "Verdict": ("spam" if before >= 0.5 else "ham") + " → "
                       + ("spam" if after >= 0.5 else "ham"),
        })
    table = pd.DataFrame(rows)
    figure = probability_figure(table, attacked)
    plt.close(figure)
    return disguised, figure, table, word_model_view(disguised, regime)


with gr.Blocks(title="SMS spam filters vs. disguised spam") as demo:
    gr.Markdown(
        "# How robust are SMS spam filters to disguised spam?\n"
        "Type a message, pick a disguise a spammer might use, and compare how seven "
        "spam filters react. Word-level models lose sight of a disguised word "
        "(`fr33` is not in their vocabulary); character-level models still see most of it."
    )
    with gr.Row():
        with gr.Column(scale=1):
            message = gr.Textbox(label="SMS message", lines=4, value=EXAMPLES[0][0])
            attack = gr.Dropdown(["none"] + list(ATTACKS), value="leetspeak", label="Disguise (attack)")
            rate = gr.Slider(0.0, 1.0, value=0.5, step=0.1,
                             label="Strength (share of letters / words changed)")
            regime = gr.Radio(list(REGIMES), value=list(REGIMES)[0], label="How were the filters trained?")
            seed = gr.Number(value=0, precision=0, label="Random seed for the disguise")
            button = gr.Button("Disguise and classify", variant="primary")
        with gr.Column(scale=1):
            disguised = gr.Textbox(label="Disguised message", lines=4, interactive=False)
            plot = gr.Plot(label="Spam probability per filter")
            seen = gr.HighlightedText(
                label="What the word-level models see (highlighted = unknown word)",
                color_map={"unknown to the model": "#f18a59"},
                show_legend=True,
                show_inline_category=False,
            )
    table = gr.Dataframe(label="Details", interactive=False)
    gr.Examples(EXAMPLES, inputs=[message, attack, rate], label="Examples (click one, then press the button)")

    inputs = [message, attack, rate, regime, seed]
    outputs = [disguised, plot, table, seen]
    button.click(analyze, inputs, outputs)
    demo.load(analyze, inputs, outputs)

if __name__ == "__main__":
    demo.launch()
