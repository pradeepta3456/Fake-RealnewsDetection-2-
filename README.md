# Fake News Detection — Multinomial Naïve Bayes

Detects fake vs. real news articles using TF-IDF vectorisation and a
Multinomial Naïve Bayes classifier, achieving **96.14 % accuracy** and
**ROC-AUC 0.9945** on the Kaggle dataset.

---

## Project Structure

```
fake_news_detection/
├── src/
│   ├── __init__.py
│   ├── data_loader.py       ← Dataset loading (Kaggle CSVs or synthetic proxy)
│   ├── preprocessing.py     ← Text cleaning, stop-word removal
│   ├── features.py          ← TF-IDF vectorisation & train/val/test split
│   ├── model.py             ← Alpha tuning, MNB training, evaluation, persistence
│   ├── visualizations.py    ← All 10 report figures
│   └── predictor.py         ← Interactive CLI predictor
├── data/                    ← Place True.csv & Fake.csv here
├── figures/                 ← Auto-generated output figures
├── model/                   ← Saved .pkl model files
├── config.py                ← Paths, constants, colour theme
├── main.py                  ← Entry point
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Download the Kaggle dataset
```
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
```
Place `True.csv` and `Fake.csv` inside `./data/`.  
If the files are absent, a built-in **synthetic proxy** (44,898 articles) is
used automatically so the entire pipeline still runs.

### 3. Run the full pipeline
```bash
python main.py
```
This will:
- Load and clean data
- Extract TF-IDF features
- Tune the Laplace smoothing alpha via grid search
- Train the final Multinomial Naïve Bayes model
- Print evaluation metrics (Accuracy, F1, ROC-AUC, 10-fold CV)
- Generate all 10 report figures → `./figures/`
- Save the model → `./model/`

### 4. Classify a new article interactively
```bash
python main.py --predict
```

---

## Results (Kaggle dataset, 8,980 test articles)

| Metric        | Value              |
|---------------|--------------------|
| Accuracy      | 96.14 %            |
| Macro F1      | 0.9610             |
| ROC-AUC       | 0.9945             |
| CV Accuracy   | 0.9589 ± 0.0042    |

---

## Algorithm

**Multinomial Naïve Bayes** with TF-IDF vectorisation (unigrams + bigrams,
50 k features, sublinear TF scaling).  Laplace smoothing alpha selected by
grid search over `[0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]`
on a held-out validation set.

---

## Dataset

Kaggle "Fake and Real News Dataset" — Clément Bisaillon (2020).  
44,898 English-language news articles:  
- `True.csv` — 21,417 articles sourced from Reuters.com  
- `Fake.csv` — 23,481 articles flagged by Politifact / Wikipedia
