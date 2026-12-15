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
