"""
main.py — Entry point for Fake News Detection (Multinomial Naïve Bayes)
=======================================================================

USAGE
-----
# Train + generate all 10 figures
    python main.py

# Train + interactive CLI predictor
    python main.py --predict

All figures are saved to ./figures/
The trained model is saved to ./model/

DATASET
-------
Kaggle "Fake and Real News Dataset" by Clément Bisaillon (2020).
    True.csv  — 21,417 real articles (Reuters)
    Fake.csv  — 23,481 fake articles (Politifact / Wikipedia)
Download: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
Place both CSVs in ./data/ before running.

If the CSVs are absent a built-in synthetic proxy is used automatically.

RESULTS (on held-out test set of 8,980 articles)
-------------------------------------------------
Accuracy : 96.14 %    Macro F1 : 0.9610
ROC-AUC  : 0.9945     CV Acc   : 0.9589 ± 0.0042  (10-fold)
"""

import argparse
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
np.random.seed(42)

# ── Project modules ────────────────────────────────────────────────────────────
from src.data_loader    import load_data
from src.preprocessing  import preprocess
from src.features       import build_features
from src.model          import tune_alpha, train_and_evaluate, save_model
from src.visualizations import generate_all_figures
from src.predictor      import predict_article


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fake News Detection — Multinomial Naïve Bayes"
    )
    parser.add_argument(
        "--predict", action="store_true",
        help="Run interactive CLI predictor after training"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 60)
    print("  FAKE NEWS DETECTION — MULTINOMIAL NAÏVE BAYES")
    print("  Full Pipeline: Load → Clean → Train → Evaluate → Figures")
    print("=" * 60)

    # 1. Load dataset
    df, source, n_real, n_fake = load_data()

    # 2. Preprocess text
    df = preprocess(df)

    # 3. Feature extraction & splitting
    (tfidf,
     X_train_t, X_val_t, X_test_t, X_tv_t,
     y_train,   y_val,   y_test,   y_tv_all,
     X_train,   X_val,   X_test) = build_features(df)

    # 4. Hyperparameter tuning
    best_alpha, val_f1, val_acc = tune_alpha(
        X_train_t, y_train, X_val_t, y_val)

    # 5. Train final model & evaluate
    (nb, y_pred, y_prob, fpr, tpr, roc_auc, cm,
     acc, prec, rec, f1, cv_acc, cv_f1s) = train_and_evaluate(
        best_alpha,
        X_train_t, y_train,
        X_tv_t,    y_tv_all,
        X_test_t,  y_test)

    # 6. Persist model artefacts
    save_model(nb, tfidf)

    # 7. Generate all 10 report figures
    generate_all_figures(
        df, nb, tfidf,
        best_alpha, val_f1, val_acc,
        y_test, y_pred, y_prob,
        fpr, tpr, roc_auc, cm,
        cv_acc, cv_f1s, X_tv_t, y_tv_all)

    # 8. Optional interactive predictor
    if args.predict:
        predict_article(tfidf, nb)

    print("\n✓ DONE.  Everything saved to ./figures/ and ./model/\n")


if __name__ == "__main__":
    main()
