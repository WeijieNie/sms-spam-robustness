# Data and references

## Data

- **SMS Spam Collection v.1.** T. A. Almeida, J. M. Gómez Hidalgo, A. Yamakami.
  "Contributions to the Study of SMS Spam Filtering: New Collection and Results."
  *Proc. ACM Symposium on Document Engineering (DocEng)*, 2011.
  UCI Machine Learning Repository, dataset 228, DOI 10.24432/C5CC84.
  <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>
  (5,574 messages; 5,160 after removing exact duplicates.)

No other data is used. The attacked test sets are generated from the test split
by `spamrob/attacks.py` with a fixed seed.

## Prior work

**SMS spam filtering and its robustness**

- M. Salman, M. Ikram, M. A. Kaafar. "An Empirical Analysis of SMS Scam Detection
  Systems." arXiv:2210.10451, 2022. <https://arxiv.org/abs/2210.10451>
- Y. Li, R. Zhang, W. Rong, X. Mi. "SpamDam: Towards Privacy-Preserving and
  Adversary-Resistant SMS Spam Detection." arXiv:2404.09481, 2024.
  <https://arxiv.org/abs/2404.09481>
- M. Salman, M. Ikram, N. Basta, M. A. Kaafar. "SpaLLM-Guard: Pairing SMS Spam Detection
  Using Open-source and Commercial LLMs." arXiv:2501.04985, 2025.
  <https://arxiv.org/abs/2501.04985>
- M. Salman, M. Islam. "Johnny Still Receives Spam SMS: Assessing the Robustness of
  SMS Spam Detection." arXiv:2609.01171, 2026. <https://arxiv.org/abs/2609.01171>

**Character-level and convolutional text models**

- Y. Kim. "Convolutional Neural Networks for Sentence Classification." EMNLP 2014.
- X. Zhang, J. Zhao, Y. LeCun. "Character-level Convolutional Networks for Text
  Classification." NeurIPS 2015.

**Adversarial perturbations of text**

- Y. Belinkov, Y. Bisk. "Synthetic and Natural Noise Both Break Neural Machine
  Translation." ICLR 2018.
- J. Gao, J. Lanchantin, M. L. Soffa, Y. Qi. "Black-box Generation of Adversarial Text
  Sequences to Evade Deep Learning Classifiers" (DeepWordBug). IEEE S&P Workshops 2018.
- J. Ebrahimi, A. Rao, D. Lowd, D. Dou. "HotFlip: White-Box Adversarial Examples for
  Text Classification." ACL 2018.
- J. Li, S. Ji, T. Du, B. Li, T. Wang. "TextBugger: Generating Adversarial Text Against
  Real-world Applications." NDSS 2019.
- S. Eger et al. "Text Processing Like Humans Do: Visually Attacking and Shielding NLP
  Systems." NAACL 2019. (visually similar characters, i.e. homoglyphs)
- D. Pruthi, B. Dhingra, Z. C. Lipton. "Combating Adversarial Misspellings with Robust
  Word Recognition." ACL 2019.
- N. Boucher, I. Shumailov, R. Anderson, N. Papernot. "Bad Characters: Imperceptible NLP
  Attacks." IEEE S&P 2022. (homoglyphs and invisible characters)

**Shortcut learning**

- R. Geirhos et al. "Shortcut Learning in Deep Neural Networks." *Nature Machine
  Intelligence*, 2020.

## Tools

PyTorch, scikit-learn, pandas, matplotlib, Gradio, uv. Development was done with the
Claude Code coding agent (see `AGENT_LOG.md`).
