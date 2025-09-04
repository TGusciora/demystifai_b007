# Do machines understand words? — Supplementary Code

**Author:** Tomasz Guściora
**Publish date:** 2025-09-20
Companion repo for the post: **“Do machines understand words? — Debugging Life #005”**

## What’s inside

* One-hot encoding mini-demo
* Bag-of-Words (counts) on a toy corpus
* TF-IDF: from-scratch vs `scikit-learn` (smooth IDF + L2) — why numbers differ
* Train/test split hygiene to avoid leakage
* Small utilities to inspect vocabulary and document vectors

## Quick start

```bash
# 1) Setup
python -m venv .venv && source .venv/bin/activate  # or use uv if you prefer
pip install -r requirements.txt

# 2) Run
# Notebooks
jupyter lab  # open notebooks/ and play
# or Scripts
python -m src.tfidf_demo
```

**Requires:** Python 3.10+, `numpy`, `pandas`, `scikit-learn` (listed in `requirements.txt`).

## Links

* Read the post (canonical): [https://demystifai.blog/how-do-machines-speak-debugging-life-005](https://demystifai.blog/how-do-machines-speak-debugging-life-005)
* Blog home (EN/PL): [https://demystifai.blog](https://demystifai.blog)

## CTAs

* Run it, tweak it, break it—then share what you found.
* Teaching or blogging? Link back so others can learn faster.
* Curious about embeddings next (Word2Vec/GloVe)? Watch the blog for the follow-up.
