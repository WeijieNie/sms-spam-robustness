# Coding Agent Log

Notes on how I used coding agents during this project. Raw material for the
"Use of Coding Agents" section of the report. One entry per working session:
what I asked for, what the agent did, what worked, what I had to fix or check.

Tool: Claude Code (desktop app). Stages 0-2 (setup, data, attacks) were done with the
model Claude Opus 5.5, one stage per request. From stage 3 on (models, training,
experiments, figures, demo) I switched to Claude Fable 5.2 and asked it to do the
remaining stages in one go.

---

## 2026-12-15 · Project setup and data module

**Asked for:** set up the repo with uv, write the data loading / splitting module.

**What the agent did:**
- Noticed `uv` was not installed and installed it with Homebrew.
- Created the uv package layout (`src/spamrob`), added PyTorch, scikit-learn,
  pandas, matplotlib, gradio, pytest.
- Wrote `config.py` and `data.py` (download, cleaning, de-duplication, stratified split).
- The newer UCI download link returned a "502 Bad Gateway" HTML page instead of a
  zip. The agent noticed this by testing the download before writing the code, and
  made `download_data()` try the old archive URL first, fall back to the new one, and
  check that the response really is a zip file.
- It checked the data itself: 5,574 rows, 747 spam, but 414 exact duplicate messages.
  It dropped them so that the same message cannot appear in both train and test, and
  verified there is zero text overlap between the three splits.

**What worked well:**
- (fill in)

**What I had to check / fix:**
- (fill in: e.g. did I read data.py and understand the split? any surprises in the data?)

**My impression:**
- (fill in)

---

## 2026-12-15 · Obfuscation attacks (`attacks.py`) and tests

**Asked for:** four attacks (leetspeak, spacing, homoglyph, synonym) with a strength
parameter, plus unit tests.

**What the agent did:**
- Before writing the synonym attack, it ranked words by how much more often they
  appear in spam than ham in the training set (log-odds: claim, prize, guaranteed,
  awarded, ...), and built the synonym list from those plus well-known spam words.
  94.8% of test spam messages contain at least one word from the list.
- Wrote 22 pytest tests (rate 0 = no change, same seed = same output, case is kept,
  "freedom" is not treated as "free", ham is never attacked, ...).
- **Problem it ran into:** pytest could not import the package. The agent traced it
  to macOS: everything in `.venv` had the "hidden" file flag, and this Python version
  ignores hidden `.pth` files, so the editable install of `src/spamrob` was invisible.
  Removing the flag did not help because `uv run` re-created the file each time. It
  switched to a flat layout (`spamrob/` at the repo root, `package = false` in
  pyproject) so nothing depends on the `.pth` file.
- **Bug it caught in its own code:** the first `changed_fraction()` compared
  messages character by character, so one inserted space made the rest of the
  message count as "changed" (spacing at rate 0.1 showed 56% changed). It switched to
  difflib's alignment-based similarity (now 2.3%).

**What worked well:**
- (fill in)

**What I had to check / fix:**
- (fill in: e.g. do the attacked examples still read like the original to me?)

**My impression:**
- (fill in)

---

## 2026-12-15 · Models, training, experiments, figures, demo (one long session)

**Asked for:** "do the rest in one go, only stop if something needs my attention."

**What the agent did:**
- Wrote the encoders, 3 scikit-learn baselines, 4 PyTorch models (LSTM/CNN x
  word/char), one training loop, the evaluation, the experiment runner, the figures
  and the Gradio demo, committing after each module.
- **Design decisions it made on its own** (I should be able to defend these):
  - a 2 x 2 design (architecture x tokenization) instead of just "word LSTM vs char
    CNN", so the effect of tokenization can be separated from the architecture;
  - a character n-gram TF-IDF baseline, so the neural char models are compared with
    a classical model that also sees inside words;
  - max-over-time pooling in the LSTM. It first used the final hidden state, measured
    validation F1 of about 0.90 for the char LSTM, tried max pooling (0.93) and kept it;
  - a "disguised ham" test and a third training regime (`mixed_both`). After the
    first quick run it noticed that models trained with disguised spam flagged up to
    93% of disguised *ham*: they had learned "looks disguised = spam". It added a
    regime that disguises both classes to test whether that shortcut can be removed.
- **Bugs it found in its own code:**
  - CNN padding leak: a message's score changed slightly depending on the other
    messages in the batch, because the padding positions were no longer zero after
    the first convolution. Found by a self-written check ("same prediction with
    batch size 7 and 50?"), fixed by masking, and turned into a unit test.
  - scikit-learn 1.10 deprecated `LogisticRegression(C=...)`; it switched to `alpha`.
  - **The most important one: a vocabulary artifact that produced a fake result.**
    After ~40 minutes of experiments, the transfer heatmap showed word models trained
    with "synonym only" augmentation catching 0% of leetspeak spam. The agent did not
    accept this as a finding. It traced it to its own vocabulary code: the vocabulary
    was counted over the clean data *plus three disguised copies of every spam
    message*, so every rare spam word was counted 4 times and kept, while rare ham
    words became `<unk>`. The models had learned "`<unk>` means ham". It stopped the
    runs, changed the vocabulary to take only genuinely new tokens from the copies,
    gave the scikit-learn baselines sample weights so the class balance stays the
    same, added two unit tests, confirmed that the standard-training results were
    reproduced exactly, threw away all affected results and re-ran them (0% -> 69%).
    Lesson for me: a surprising number is more often a bug than a discovery.
- **Performance work:** the char models took 3 minutes each on the CPU. It benchmarked
  the Mac GPU (MPS: not faster for these small models), then halved the CNN width
  and grouped messages of similar length into batches (CNN: 184 s -> 39 s).
- **Environment problem:** the project folder is inside the iCloud-synced Desktop.
  iCloud created conflict copies such as "README 2.md" in the repo. The agent
  compared them with the real files, found they were stale copies, deleted them and
  added an ignore rule.

- **Checks it ran at the end:** compared every number in the README with the result
  files (and corrected two claims that were too strong), opened the demo in a browser
  and clicked through it, and cloned the repository from GitHub into an empty folder
  to confirm that install, tests, data download, training, figures and demo all work
  from a clean checkout.
- **Cost:** 147 training runs, about 2 hours of CPU time on an M3 laptop, plus about
  40 minutes that were thrown away because of the vocabulary bug.

**What worked well:**
- (fill in)

**What I had to check / fix:**
- (fill in)

**My impression (Opus 5.5 step-by-step vs. Fable 5.2 in one go):**
- (fill in)
