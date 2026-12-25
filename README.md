<p align="right">
  <a href="README_zh.md">
    <img src="https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-blue?style=for-the-badge" alt="Switch to Chinese">
  </a>
</p>

# LLM Authorship Attribution (Name That LLM)

Standalone solution for **Kaggle Name That LLM** (Large Language Model authorship attribution challenge). Models stylistic and authorial signals across multiple responses to the same prompt context, combining four-view sparse/stylometric representations, automatic same-prompt article cluster alignment, and compute-budget-aware ranking, evaluated on the official **Balanced Accuracy** metric.

---

## Key Experiments & Leaderboard Results

| Stage / Experiment | Core Method | Evaluation Performance |
|---|---|---|
| **Best Historical Public LB Score (Sub `59029624`)** | Cross-model multi-view features & balanced-prior post-processing | **Balanced Accuracy = 0.730** |
| **Same-Prompt Pair Consistency & Queue Re-ranking (Sub `59285174`, Dec 3)** | Collaborative author disambiguation across high-confidence same-prompt pairs (positive gain across all 5 folds: `+0.00375`) | **0.714** (standalone same-prompt pair sub-pipeline) |

---

## Original Technical Approach

1. **Four-View Stylometric Fingerprints & Prompt-Group Mean Centering (`src/feats.py`, `src/grouping.py`)**:
   - Combines character-level `2–5 gram` (`rawchar`), case-preserving tokens (`word`), structure/morphology-masked representations (`shapegram`), and 30+ explicit punctuation/Markdown formatting statistics;
   - Applies hierarchical clustering over text cosine similarity to discover shared-prompt clusters and performs within-group residual centering to remove topic-vocabulary interference.
2. **Same-Prompt Pair Detection & Prior-Conflict Re-adjudication (`src/ntl_prompt_pairs.py`, `src/ntl_likelihood_queue.py`)**:
   - Fits a Histogram Gradient Boosting classifier (`PromptPairs`) on content-word overlap rates and low-frequency shared-word statistics; among high-confidence responses to the same prompt, applies prior mutual-exclusion and boundary-uncertainty metrics (`ambiguity-cost` / `token-cost`) for collaborative re-ranking. Holdout validation shows a consistent **+0.00375** 5-fold Balanced Accuracy lift in paired-per-prompt settings (**+0.00148 to +0.00281** in sparse mixed regimes).
3. **Zero-Heavy-Dependency Linear Matrix Export for Inference (`src/export.py`, `src/ktransform.py`, `src/infer.py`)**:
   - Exports trained high-dimensional TF-IDF weights into pure `numpy`/`scipy` sparse vector kernels, avoiding cross-environment library version compatibility risks at inference time.

---

## Repository Structure

```text
llm-authorship/
├── src/
│   ├── feats.py                 # Four-view text feature extraction & within-group centering
│   ├── grouping.py              # Hierarchical clustering for automatic prompt-cluster discovery
│   ├── ntl_prompt_pairs.py      # Same-prompt article detector & cross-article author disambiguation classifier
│   ├── ntl_likelihood_queue.py  # Token-budget & boundary-uncertainty-aware compute priority queue
│   ├── cv.py / pool_cv.py       # Grouped holdout CV & prior-threshold calibration
│   └── export.py / ktransform.py / infer.py / kaggle_main.py
├── requirements.txt
└── LICENSE
```

---

## Quick Start

```bash
pip install -r requirements.txt
python src/cv.py --data data
python src/export.py --data data --out artifacts
```
