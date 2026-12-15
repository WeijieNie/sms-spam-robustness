# Report outline and fact sheet

This is NOT the report. It is an outline with the facts and numbers you need, so
that you can write the ~4 pages in your own words (the assignment says the report
must not be written entirely with AI). Every number below comes from
`results/summary.md`; check there if you change anything.

Suggested length per section is in brackets. Figures are in `results/figures/`.

---

## 1. Introduction [~0.3 page]

Points to make (write them your own way):

- Spam filters look very accurate on benchmark data, but spammers do not send
  "benchmark" spam. They disguise it: `fr33`, `f r e e`, look-alike letters.
- Question 1: how much do different models degrade when spam is disguised?
- Question 2: does it matter whether the model reads words or characters?
- Question 3: does adversarial data augmentation fix the problem, and at what cost?
- One-sentence preview of the answer (see section 5).

*Write yourself:* why you picked this topic.

## 2. Prior work [~0.5 page]

Full citations are in `REFERENCES.md`. A possible structure:

- **The dataset and classical filters.** Almeida et al. (2011) built the SMS Spam
  Collection and showed that simple models (SVM, Naive Bayes) already reach high
  accuracy on it. That is why clean accuracy is not an interesting target any more.
- **Character-level models.** Kim (2014): CNNs for sentence classification.
  Zhang, Zhao & LeCun (2015): CNNs that read raw characters, no word vocabulary.
- **Text perturbation attacks.** Belinkov & Bisk (2018): character noise breaks
  translation models. DeepWordBug (Gao et al., 2018), HotFlip (Ebrahimi et al., 2018)
  and TextBugger (Li et al., 2019): small character edits fool classifiers.
  Eger et al. (2019) and Boucher et al. (2022): visually identical characters
  (homoglyphs). Pruthi et al. (2019): defending against misspellings.
- **Robustness of SMS spam filters specifically.** Salman et al. (2022); SpamDam
  (Li et al., 2024); SpaLLM-Guard (Salman et al., 2025); Salman & Islam (2026), who
  report that adversarial training helps within one perturbation family but not
  across families. *Our transfer experiment (Fig. 4) finds the same thing for
  word-level models.*
- **Shortcut learning.** Geirhos et al. (2020). *Our disguised-ham test is an example.*

*What is different here* (say this explicitly, it is the novelty argument):
a controlled 2 x 2 comparison (LSTM/CNN x word/character) with matching classical
baselines; and a test on disguised **ham**, which shows that the usual way of doing
adversarial augmentation teaches a shortcut.

Read at least the abstracts of the papers you cite before citing them.

## 3. Data [~0.4 page]

- UCI SMS Spam Collection, 5,574 English messages, 747 spam.
- 414 exact duplicates removed -> 5,160 messages (12.5% spam). Reason: the same
  message must not be in both train and test.
- Stratified 70/15/15 split: 3,612 train / 774 validation / 774 test (96 test spam).
- Spam is longer: mean 137 characters vs. 71 for ham.
- **Attacked test sets (our own construction).** Four disguises, each with a
  strength `rate` (probability that a letter/word is changed), tested at
  0.1, 0.3, 0.5, 1.0. Only spam is attacked. Examples: README table.
- The synonym list was built from the words with the highest spam-vs-ham log-odds
  in the training set (claim, prize, guaranteed, ...).

## 4. Methods [~0.6 page]

- **Seven models.** Baselines: Naive Bayes (word counts), TF-IDF + logistic
  regression on words/word pairs, TF-IDF + logistic regression on character
  2-5-grams. PyTorch: bidirectional LSTM and 2-layer 1-D CNN, each at word level and
  character level, same embedding size (64) and max-over-time pooling.
  Sizes: 47k-271k parameters (table 1 in `results/summary.md`).
- **Why this design:** architecture and tokenization are varied independently, so
  an effect can be attributed to one of them.
- **Training.** Adam, lr 2e-3, batch 64, BCE loss with class weight for the 12.5%
  spam, gradient clipping, best epoch chosen by validation F1, 3 random seeds.
- **Three training regimes.** (1) standard; (2) adversarial augmentation: each spam
  message is disguised with probability 0.5 with a random attack and strength;
  (3) the same, but ham is disguised too.
  Plus four "single attack" regimes for the transfer experiment.
- **Metrics.** Spam precision/recall/F1 and PR-AUC (accuracy is misleading at 12.5%
  spam). Robustness = spam recall under attack. Shortcut check = false positive
  rate on disguised ham.

## 5. Results [~1.3 pages, 3-4 figures]

**5.1 Clean data (Fig. 1).** F1 0.89-0.95 for all models. Best: char TF-IDF + LR
0.946, char CNN 0.945. The neural models do not beat the best classical baseline.
Word-level neural models are the weakest (0.89). *Be honest about this: with only
3,612 training messages, deep models have no advantage on clean data.*

**5.2 Under attack, standard training (Fig. 2, Fig. 5).** Mean recall over the four
attacks at strength 0.5:

| Naive Bayes | TF-IDF LR (word) | Word LSTM | Word CNN | TF-IDF LR (char) | Char LSTM | Char CNN |
|---|---|---|---|---|---|---|
| 0.71 | 0.77 | 0.81 | 0.79 | 0.89 | 0.92 | 0.91 |

- Spacing destroys the bag-of-words models: Naive Bayes 0.38 at strength 0.5 and
  0.04 at strength 1.0.
- Mechanism (Fig. 5): ~50% of the tokens of leetspeak/homoglyph spam are `<unk>` for
  a word vocabulary; 0% (leetspeak) and 16% (homoglyph) for a character vocabulary.
- The synonym attack barely works on any model (recall stays >= 0.83 even at 1.0):
  messages contain many spam cues besides the replaced words (numbers, URLs, length).
- A caveat worth a sentence: character models catch *more* spam after leetspeak
  (0.97-0.99 vs 0.93 clean) because digits look spammy. They also flag 29-40% of
  leetspeak ham. So part of their robustness is for the wrong reason.

**5.3 Adversarial augmentation and the shortcut (Fig. 3).**

| | Recall under attack | False alarms on disguised ham |
|---|---|---|
| Standard | 0.71-0.92 | 0.00-0.11 |
| Disguised spam only | 0.93-0.98 | 0.12-0.48 |
| Disguised spam + ham | 0.61-0.92 | 0.00-0.03 |

- Spam-only augmentation looks like a complete fix if you only look at recall.
  The disguised-ham test shows the models learned "disguised = spam".
- With both classes disguised, the shortcut is gone. Character models keep 0.91;
  word LSTM/CNN drop to 0.83-0.84; Naive Bayes drops to 0.61 (below its standard
  0.71; its spacing recall is 0.10).
- Exception to discuss: word TF-IDF + LR reaches 0.92 in this regime.
- Clean F1 changes little for most models (within 0.02); Naive Bayes loses 0.03-0.04.

**5.4 Transfer to unseen attacks (Fig. 4).** Word models trained on one disguise:
0.95-1.00 on that disguise; leetspeak <-> homoglyph transfer partly (0.85-0.89);
nothing transfers to spacing (0.55-0.75, below standard training's 0.78-0.81).
Character models: 0.86-1.00 everywhere.

*Write yourself:* which result surprised you most, and why you think it happens.

## 6. Demo [~0.2 page + screenshot]

`uv run python app.py`. Take a screenshot of an example where the models disagree,
e.g. the "Free entry in a weekly competition..." example with the spacing disguise.

## 7. Use of coding agents [~0.6 page] — must be in your own voice

Raw material is in `AGENT_LOG.md`. Things worth discussing:

- How you worked: step-by-step with Claude Opus 5.5 for stages 0-2, then "do the rest
  in one go" with Claude Fable 5.2. Which did you prefer, and why? What did you
  have to do yourself in each mode?
- What worked well, with a concrete example (e.g. it tested the download link
  before writing code; it wrote unit tests that later caught a bug).
- What went wrong, with a concrete example. The best one: the vocabulary artifact
  that produced a fake "0% recall" result and cost 40 minutes of compute. Note that
  the agent found it itself, but only because the number looked too extreme. Would
  you have caught it? How would you check an agent's results in the future?
- Environment problems an agent runs into on a real laptop (iCloud duplicate files,
  hidden `.pth` files, slow CPU training).
- Your honest opinion: how much of the code do you understand? What did you do to
  review it? (The assignment asks you to review and understand all code.)

## 8. Limitations and conclusion [~0.3 page]

Limitations are listed in the README. Conclusion in two or three sentences: clean
accuracy says little about robustness; reading characters helps; and a robustness
number should always be reported together with the false alarm rate on harmless
messages written in the same style.

## Submission checklist

- [ ] Report PDF, about 4 pages, written by you
- [ ] GitHub link: https://github.com/WeijieNie/sms-spam-robustness
- [ ] Data citation (Almeida et al., 2011; UCI dataset 228) in the report
- [ ] `AGENT_LOG.md`: replace every "(fill in)" with your own notes
