# MarketLens Architecture

MarketLens is a modular Python and Streamlit application for **Customer Feedback Analysis using NLP**. It runs completely offline with no API keys or external AI services.

## Pipeline Overview

```
CSV Upload ─▶ Ingestion & Validation ─▶ Text Cleaning ─▶ Sentiment (TF-IDF + LogReg vs. Majority Baseline)
                                                     └─▶ Topic Clustering (K-Means + Top Terms + 3 Representative Reviews)
```

## Module Structure

- `app.py`: Streamlit entry point with 4 pages (`Overview`, `Dataset & Cleaning`, `Sentiment Analysis`, `Topic Analysis`).
- `marketlens/ingestion/`: CSV loading (`csv_loader.py`), column alias mapping (`column_mapping.py`), and row validation (`validators.py`).
- `marketlens/cleaning.py`: Whitespace normalisation, duplicate flagging (`is_duplicate`), rating validation, and negation-preserving text preparation.
- `marketlens/analytics.py`: Dataset summary, rating distribution, temporal trends, and n-gram frequency analysis.
- `marketlens/nlp/`:
  - `sentiment.py`: `TfidfLogisticRegressionSentiment` (unigram + bigram TF-IDF + Logistic Regression) and `MajorityBaselineModel` (`DummyClassifier`).
  - `topics.py`: `TopicDiscoveryModel` (K-Means clustering on TF-IDF vectors with top terms and 3 representative reviews per cluster).
  - `dataset.py`: Rating-to-sentiment weak-label mapping and train/test splitting.
  - `unified.py`: `NLPManager` facade coordinating sentiment and topic models.
- `marketlens/dashboard/`: Session state (`state.py`), UI components (`components.py`), and the 4 Streamlit pages (`pages/`).
