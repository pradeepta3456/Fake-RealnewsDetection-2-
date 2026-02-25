"""
src/model.py
============
Model training, hyperparameter tuning, evaluation, and persistence.
  - tune_alpha          : grid search over Laplace smoothing parameter
  - train_and_evaluate  : fit final model + compute all metrics
  - save_model          : pickle the fitted NB and TF-IDF objects
"""

import os
import pickle

import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
)

from config import ALPHA_GRID, MODEL_DIR


# ─────────────────────────────────────────────────────────────────────────────
#  Hyperparameter tuning
# ─────────────────────────────────────────────────────────────────────────────

def tune_alpha(X_train_t, y_train, X_val_t, y_val):
    """
    Grid-search over ALPHA_GRID and select the alpha with the best val F1.

    Returns
    -------
    best_alpha : float
    val_f1     : list[float]  — F1 per alpha value
    val_acc    : list[float]  — Accuracy per alpha value
    """
    print("\n[TUNING] Grid-searching Laplace smoothing alpha …")
    val_f1, val_acc = [], []

    for a in ALPHA_GRID:
        m = MultinomialNB(alpha=a)
        m.fit(X_train_t, y_train)
        preds = m.predict(X_val_t)
        val_f1.append(f1_score(y_val, preds, average="macro", zero_division=0))
        val_acc.append(accuracy_score(y_val, preds))
        print(f"       alpha={a:<6}  val_F1={val_f1[-1]:.4f}  val_Acc={val_acc[-1]:.4f}")

    best_alpha = ALPHA_GRID[int(np.argmax(val_f1))]
    print(f"\n       ★ Best alpha = {best_alpha}  (val F1 = {max(val_f1):.4f})")
    return best_alpha, val_f1, val_acc


# ─────────────────────────────────────────────────────────────────────────────
#  Training & evaluation
# ─────────────────────────────────────────────────────────────────────────────

def train_and_evaluate(best_alpha,
                       X_train_t, y_train,
                       X_tv_t,    y_tv_all,
                       X_test_t,  y_test):
    """
    Fit the final MultinomialNB model, evaluate on the test set,
    and run 10-fold stratified cross-validation.

    Returns
    -------
    nb       : fitted MultinomialNB
    y_pred   : np.ndarray
    y_prob   : np.ndarray  — P(Real) scores
    fpr, tpr : np.ndarray  — ROC curve coordinates
    roc_auc  : float
    cm       : np.ndarray  — confusion matrix (2×2)
    acc, prec, rec, f1 : float  — test-set metrics
    cv_acc, cv_f1s     : np.ndarray  — 10-fold CV scores
    """
    print("\n[TRAINING] Fitting Multinomial Naïve Bayes …")
    nb = MultinomialNB(alpha=best_alpha)
    nb.fit(X_train_t, y_train)

    y_pred = nb.predict(X_test_t)
    y_prob = nb.predict_proba(X_test_t)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_test, y_pred,    average="macro", zero_division=0)
    f1   = f1_score(y_test, y_pred,        average="macro", zero_division=0)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc     = auc(fpr, tpr)
    cm          = confusion_matrix(y_test, y_pred)

    # 10-fold cross-validation
    print("[CV] Running 10-fold stratified cross-validation …")
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    cv_acc = cross_val_score(MultinomialNB(alpha=best_alpha),
                             X_tv_t, y_tv_all, cv=cv, scoring="accuracy")
    cv_f1s = cross_val_score(MultinomialNB(alpha=best_alpha),
                             X_tv_t, y_tv_all, cv=cv, scoring="f1_macro")

    _print_results(acc, prec, rec, f1, roc_auc, cm, cv_acc, cv_f1s, y_test, y_pred)

    return nb, y_pred, y_prob, fpr, tpr, roc_auc, cm, acc, prec, rec, f1, cv_acc, cv_f1s


# ─────────────────────────────────────────────────────────────────────────────
#  Model persistence
# ─────────────────────────────────────────────────────────────────────────────

def save_model(nb, tfidf):
    """Serialise the fitted NB classifier and TF-IDF vectoriser to ./model/."""
    path_nb    = os.path.join(MODEL_DIR, "mnb_model.pkl")
    path_tfidf = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")

    with open(path_nb,    "wb") as f:
        pickle.dump(nb, f)
    with open(path_tfidf, "wb") as f:
        pickle.dump(tfidf, f)

    print(f"\n[SAVED] Model      → {path_nb}")
    print(f"[SAVED] Vectoriser → {path_tfidf}")


# ─────────────────────────────────────────────────────────────────────────────
#  Private helpers
# ─────────────────────────────────────────────────────────────────────────────

def _print_results(acc, prec, rec, f1, roc_auc, cm, cv_acc, cv_f1s, y_test, y_pred):
    print(f"\n{'='*56}")
    print("  FINAL RESULTS")
    print(f"{'='*56}")
    print(f"  Accuracy  : {acc:.4f}  ({acc * 100:.2f} %)")
    print(f"  Precision : {prec:.4f}  (macro avg)")
    print(f"  Recall    : {rec:.4f}  (macro avg)")
    print(f"  F1-Score  : {f1:.4f}  (macro avg)")
    print(f"  ROC-AUC   : {roc_auc:.4f}")
    print(f"  CV Acc    : {cv_acc.mean():.4f} ± {cv_acc.std():.4f}  (10-fold)")
    print(f"  CV F1     : {cv_f1s.mean():.4f} ± {cv_f1s.std():.4f}  (10-fold)")
    print(f"\n  Confusion Matrix:")
    print(f"    TN={cm[0, 0]:>6,}   FP={cm[0, 1]:>6,}")
    print(f"    FN={cm[1, 0]:>6,}   TP={cm[1, 1]:>6,}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Fake', 'Real'])}")
