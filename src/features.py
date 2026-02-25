"""
src/features.py
===============
Feature extraction and dataset splitting.
  - build_features : stratified 70/10/20 split + TF-IDF vectorisation
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


def build_features(df: pd.DataFrame):
    """
    Split the dataset and fit a TF-IDF vectoriser on the training portion.

    Split strategy : stratified 70 % train / 10 % val / 20 % test
    TF-IDF config  : unigrams + bigrams, 50 k features, sublinear TF, min_df=2

    Parameters
    ----------
    df : pd.DataFrame  must contain columns ['clean', 'label']

    Returns
    -------
    tfidf       : fitted TfidfVectorizer
    X_train_t   : sparse matrix — training features
    X_val_t     : sparse matrix — validation features
    X_test_t    : sparse matrix — test features
    X_tv_t      : sparse matrix — train+val features (for CV)
    y_train, y_val, y_test, y_tv_all : np.ndarray labels
    X_train, X_val, X_test           : raw text arrays
    """
    print("\n[FEATURES] Splitting and vectorising …")

    X = df["clean"].values
    y = df["label"].values

    # Stratified 70 / 10 / 20 split
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=0.125, stratify=y_tv, random_state=42)

    print(f"       Train  : {len(X_train):,}")
    print(f"       Val    : {len(X_val):,}")
    print(f"       Test   : {len(X_test):,}")

    # TF-IDF vectoriser (fit on train only)
    tfidf = TfidfVectorizer(
        max_features=50_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
    )
    X_train_t = tfidf.fit_transform(X_train)
    X_val_t   = tfidf.transform(X_val)
    X_test_t  = tfidf.transform(X_test)
    X_tv_t    = tfidf.transform(np.concatenate([X_train, X_val]))
    y_tv_all  = np.concatenate([y_train, y_val])

    print(f"       Vocabulary size : {X_train_t.shape[1]:,} features")

    return (
        tfidf,
        X_train_t, X_val_t, X_test_t, X_tv_t,
        y_train,   y_val,   y_test,   y_tv_all,
        X_train,   X_val,   X_test,
    )
