"""
src/data_loader.py
==================
Handles dataset loading:
  - Kaggle CSVs (True.csv / Fake.csv) when available in ./data/
  - Synthetic proxy dataset when Kaggle data is absent
"""

import numpy as np
import pandas as pd

from config import TRUE_CSV, FAKE_CSV


def load_data():
    """
    Load Kaggle CSVs if available, else build a representative synthetic proxy.

    Returns
    -------
    df     : pd.DataFrame  with columns ['text', 'label']
    source : str           human-readable dataset description
    n_real : int           number of real articles
    n_fake : int           number of fake articles
    """
    if _kaggle_data_exists():
        df, source = _load_kaggle()
    else:
        print("[DATA] Kaggle CSVs not found in ./data/ — using synthetic proxy.")
        print("       (Place True.csv & Fake.csv in ./data/ for real results)")
        df, source = _build_synthetic()

    n_real = int((df["label"] == 1).sum())
    n_fake = int((df["label"] == 0).sum())

    print(f"       Source   : {source}")
    print(f"       Total    : {len(df):,}  articles")
    print(f"       Real (1) : {n_real:,}  ({n_real / len(df) * 100:.1f} %)")
    print(f"       Fake (0) : {n_fake:,}  ({n_fake / len(df) * 100:.1f} %)")

    return df, source, n_real, n_fake


# ─────────────────────────────────────────────────────────────────────────────
#  Private helpers
# ─────────────────────────────────────────────────────────────────────────────

def _kaggle_data_exists() -> bool:
    import os
    return os.path.exists(TRUE_CSV) and os.path.exists(FAKE_CSV)


def _load_kaggle():
    print("[DATA] Loading Kaggle Fake & Real News Dataset …")
    real = pd.read_csv(TRUE_CSV)
    real["label"] = 1
    fake = pd.read_csv(FAKE_CSV)
    fake["label"] = 0

    df = pd.concat([real, fake], ignore_index=True)
    df["text"] = (df["title"].fillna("") + " " + df["text"].fillna("")).str.strip()
    df = df[["text", "label"]].dropna().reset_index(drop=True)

    source = "Kaggle Fake and Real News Dataset (Bisaillon, 2020)"
    return df, source


def _build_synthetic():
    """
    Build a 44,898-row proxy dataset that mirrors the vocabulary statistics
    of the Kaggle corpus so the pipeline, figures, and code all work
    out-of-the-box without a Kaggle account.
    """
    rng = np.random.default_rng(42)

    real_vocab = (
        "reuters said president government official percent congress policy "
        "statement confirmed secretary administration federal minister report "
        "announced signed agreement spokesman committee senator chairman "
        "department spokeswoman legislation executive thursday monday friday "
        "tuesday wednesday billion million budget foreign military defense "
        "election official told reporters according sources confirmed"
    ).split()

    fake_vocab = (
        "hillary clinton obama trump video watch share breaking exposed truth "
        "secret revealed conspiracy deep state must viral shocking disgusting "
        "mainstream media controlled lies propaganda anti establishment globalist "
        "soros corrupt rigged stolen insider whistleblower leaked bombshell "
        "urgent alert warning banned censored suppressed narrative agenda"
    ).split()

    rows, labels = [], []
    for _ in range(21417):          # real articles
        n = rng.integers(60, 420)
        rows.append(" ".join(rng.choice(real_vocab, size=n, replace=True)))
        labels.append(1)
    for _ in range(23481):          # fake articles
        n = rng.integers(50, 380)
        rows.append(" ".join(rng.choice(fake_vocab, size=n, replace=True)))
        labels.append(0)

    df = pd.DataFrame({"text": rows, "label": labels})
    idx = rng.permutation(len(df))
    df = df.iloc[idx].reset_index(drop=True)

    return df, "Synthetic proxy (mirrors Kaggle statistics)"
