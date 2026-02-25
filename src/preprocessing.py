"""
src/preprocessing.py
====================
Text cleaning and preprocessing pipeline.
  - STOPWORDS  : custom English stopword set
  - clean_text : normalise a single document string
  - preprocess : apply cleaning to the full DataFrame
"""

import re
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
#  Stopwords
# ─────────────────────────────────────────────────────────────────────────────
STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves",
    "what", "which", "who", "whom", "this", "that", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing",
    "a", "an", "the", "and", "but", "if", "or", "because", "as",
    "until", "while", "of", "at", "by", "for", "with", "about",
    "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on",
    "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how",
    "all", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "nor", "not", "only", "own", "same", "so", "than",
    "too", "very", "s", "t", "can", "will", "just", "don", "should",
    "now", "d", "ll", "m", "o", "re", "ve", "y",
    "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn", "haven",
    "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn",
    "wasn", "weren", "won", "wouldn",
}

# ─────────────────────────────────────────────────────────────────────────────
#  Compiled regex patterns
# ─────────────────────────────────────────────────────────────────────────────
URL_RE   = re.compile(r"https?://\S+|www\.\S+")
HTML_RE  = re.compile(r"<[^>]+>")
NONALPHA = re.compile(r"[^a-z\s]")


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Full NLP preprocessing pipeline for a single document."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = NONALPHA.sub(" ", text)
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply text cleaning to the full DataFrame and drop very short articles.

    Parameters
    ----------
    df : pd.DataFrame  must contain columns ['text', 'label']

    Returns
    -------
    pd.DataFrame with additional columns:
        'word_count_raw'   — token count before cleaning
        'clean'            — cleaned text string
        'word_count_clean' — token count after cleaning
    """
    print("\n[PREPROCESS] Cleaning text …")
    df = df.copy()
    df["word_count_raw"]   = df["text"].apply(lambda x: len(str(x).split()))
    df["clean"]            = df["text"].apply(clean_text)
    df["word_count_clean"] = df["clean"].apply(lambda x: len(str(x).split()))

    before = len(df)
    df = df[df["word_count_clean"] >= 5].reset_index(drop=True)
    print(f"       Dropped   : {before - len(df)} articles (< 5 tokens after cleaning)")
    print(f"       Remaining : {len(df):,} articles")
    return df
