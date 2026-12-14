# MarketLens

**Analyse customer reviews using data cleaning, sentiment classification, and topic clustering.**

## 1. Problem Explored

> **Core Question:** *Can basic NLP techniques identify sentiment patterns and recurring themes in a collection of customer reviews?*

MarketLens is a college-level Customer Feedback Analysis using NLP project. It provides an interactive 4-page Streamlit application to upload customer review CSVs, clean and inspect the text, train and evaluate a classical sentiment classifier against a majority-class baseline, and explore recurring lexical themes with K-Means clustering—completely offline, with no API keys or external AI services required.

## 2. Dataset and Source

- **Demonstration Dataset (`data/raw/synthetic_feedback_demo.csv`):** A 500-row synthetic customer review dataset included for demonstration and testing.
- **External Benchmark Reference:** UCI Sentiment Labelled Sentences (3,000 binary positive/negative sentences, no neutral class).
- **Custom CSV Upload:** Any CSV containing a review text column (e.g., `review_text`, `review`, `comment`, `text`) and optional `rating` and `created_at` columns.

## 3. How Reviews Are Cleaned

1. **Original text preserved:** The raw review text is kept in a separate column (`raw_text`).
2. **Empty-text removal:** Rows with missing or empty review text are excluded from NLP training, with explicit counts reported (`X rows loaded, Y rows excluded, reason: ...`).
3. **Whitespace normalisation:** Leading/trailing whitespace is trimmed and repeated spaces are collapsed.
4. **Duplicate flagging:** Repeated review IDs or identical normalized texts are flagged (`is_duplicate`) and optionally deduplicated.
5. **Rating validation:** Invalid ratings are kept as missing/invalid (never clamped).
6. **Negation & punctuation preserved:** Words such as `not`, `no`, and `never`, as well as punctuation and emojis, are preserved.

## 4. How Sentiment Labels Are Obtained

- **Rating-Derived Labels (Weak Labels):** When a dataset has star ratings, labels are derived heuristically from the rating. These are **weak, heuristic labels, not human-verified**.
- **UCI Sentiment Labelled Sentences:** 3,000 binary (`positive` / `negative`, no neutral class) sentences. Never mixed with three-class rating-derived schemes.

## 5. How TF-IDF, Logistic Regression, and K-Means Work Here

```
CSV Upload ─▶ Cleaning & Validation ─▶ TF-IDF (unigram + bigram)
                                           ├─▶ Logistic Regression (vs. Majority DummyClassifier)
                                           └─▶ K-Means Clustering (top terms + 3 representative reviews)
```

- **Sentiment Classification:** Reviews are vectorised with TF-IDF (unigrams + bigrams, negation-preserving) and classified using Logistic Regression, evaluated on a held-out test split against a `DummyClassifier` majority-class baseline (accuracy, macro-F1, per-class precision/recall/F1, and confusion matrix).
- **Topic Clustering:** Reviews are grouped using K-Means on TF-IDF vectors into clusters of reviews with similar word patterns, surfacing top terms per cluster, 3 representative reviews per cluster, cluster sizes, and silhouette score (when valid for sample size and $k$). Cluster names are human interpretations, not model output.

## 6. Measured Results

- **UCI External Benchmark:** *UCI external benchmark not yet evaluated.*
- **Test Suite:** Verified locally via `pytest` (unit and integration tests covering ingestion, cleaning, negation-preserving preprocessing, train/test separation, baseline comparison, topic clustering, and the 4-page Streamlit UI).

## 7. Limitations

- **Rating-derived labels are noisy weak labels:** Star ratings do not always match the sentiment expressed in the text.
- **UCI is binary:** The UCI Sentiment Labelled Sentences dataset has only positive and negative classes and cannot show neutral-class performance.
- **TF-IDF limitations:** Bag-of-words / n-gram TF-IDF does not understand deep context, long-range dependencies, or sarcasm.
- **K-Means clusters lexical similarity:** Clusters group reviews with similar word patterns, not verified semantic categories; any cluster labels are human interpretations.
- **Domain generalisation:** Results may not generalise across different review domains without retraining.

## 8. How to Run the App

```bash
pip install -e ".[dev]"
streamlit run app.py
```

Run tests:

```bash
pytest -q
```
