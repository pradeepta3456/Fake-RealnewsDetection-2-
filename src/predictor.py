"""
src/predictor.py
================
Interactive command-line interface for predicting a single article.
"""

from src.preprocessing import clean_text


def predict_article(tfidf, nb):
    """
    Run an interactive loop: the user pastes article text and receives
    a REAL / FAKE prediction with confidence probabilities.

    Parameters
    ----------
    tfidf : fitted TfidfVectorizer
    nb    : fitted MultinomialNB
    """
    print("\n" + "=" * 60)
    print("  FAKE NEWS DETECTOR — Predict an Article")
    print("  (type 'quit' to exit)")
    print("=" * 60)

    while True:
        print()
        article = input("Paste article text (or 'quit'): ").strip()

        if article.lower() in ("quit", "exit", "q"):
            break
        if not article:
            print("  [!] Please enter some text.")
            continue

        cleaned = clean_text(article)
        vec     = tfidf.transform([cleaned])
        pred    = nb.predict(vec)[0]
        prob    = nb.predict_proba(vec)[0]

        label = "REAL NEWS ✓" if pred == 1 else "FAKE NEWS ✗"
        conf  = prob[pred] * 100

        print(f"\n  Prediction  : {label}")
        print(f"  Confidence  : {conf:.1f} %")
        print(f"  P(Fake = 0) : {prob[0] * 100:.1f} %")
        print(f"  P(Real = 1) : {prob[1] * 100:.1f} %")
