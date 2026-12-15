# Coding Agent Log

Notes on how I used coding agents during this project. Raw material for the
"Use of Coding Agents" section of the report. One entry per working session:
what I asked for, what the agent did, what worked, what I had to fix or check.

Tool: Claude Code (desktop app), model Claude Opus 5.5.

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
