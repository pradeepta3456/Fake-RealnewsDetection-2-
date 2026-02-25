"""
src/visualizations.py
=====================
All 10 report figures for the Fake News Detection project.

Functions
---------
generate_all_figures  : orchestrator — calls fig1 … fig10
fig1_dataset_overview
fig2_pipeline
fig3_top_words
fig4_nb_flow
fig5_hyperparameter
fig6_confusion_matrix
fig7_roc_pr
fig8_features
fig9_crossval
fig10_learning_curve
"""

import os
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import learning_curve
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    auc, precision_recall_curve,
)

from config import C, FIG_DIR, ALPHA_GRID


# ─────────────────────────────────────────────────────────────────────────────
#  Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def generate_all_figures(df, nb, tfidf,
                         best_alpha, val_f1, val_acc,
                         y_test, y_pred, y_prob,
                         fpr, tpr, roc_auc, cm,
                         cv_acc, cv_f1s, X_tv_t, y_tv_all):
    print(f"\n[FIGURES] Generating all 10 figures → {FIG_DIR}")
    fig1_dataset_overview(df)
    fig2_pipeline()
    fig3_top_words(df)
    fig4_nb_flow()
    fig5_hyperparameter(best_alpha, val_f1, val_acc)
    fig6_confusion_matrix(cm, y_test, y_pred)
    fig7_roc_pr(fpr, tpr, roc_auc, y_test, y_prob)
    fig8_features(nb, tfidf)
    fig9_crossval(cv_acc, cv_f1s)
    fig10_learning_curve(best_alpha, X_tv_t, y_tv_all)
    print(f"\n  All 10 figures saved to {FIG_DIR}/")


# ─────────────────────────────────────────────────────────────────────────────
#  Shared helper
# ─────────────────────────────────────────────────────────────────────────────

def _savefig(name: str) -> str:
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {name}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 1 — Dataset Overview
# ─────────────────────────────────────────────────────────────────────────────

def fig1_dataset_overview(df):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Figure 1 — Fake and Real News Dataset Overview",
                 fontsize=14, fontweight="bold")

    # (a) Class distribution
    counts = df["label"].value_counts().sort_index()
    bars = axes[0].bar(["Fake (0)", "Real (1)"],
                       [counts.get(0, 0), counts.get(1, 0)],
                       color=[C["accent"], C["green"]],
                       edgecolor="white", width=0.5)
    for bar in bars:
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 200,
                     f"{bar.get_height():,}",
                     ha="center", fontweight="bold", fontsize=11)
    axes[0].set_title("(a) Class Distribution", fontweight="bold")
    axes[0].set_ylabel("Number of Articles")
    axes[0].set_facecolor("#FAFAFA")

    # (b) Word count distribution (raw)
    for lbl, col, name in [(0, C["accent"], "Fake"), (1, C["green"], "Real")]:
        subset = df.loc[df["label"] == lbl, "word_count_raw"]
        axes[1].hist(subset.clip(upper=1500), bins=60,
                     alpha=0.55, color=col, label=name, edgecolor="white")
    axes[1].set_title("(b) Raw Word Count Distribution", fontweight="bold")
    axes[1].set_xlabel("Words per Article")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()
    axes[1].set_facecolor("#FAFAFA")

    # (c) Word count distribution (cleaned)
    for lbl, col, name in [(0, C["accent"], "Fake"), (1, C["green"], "Real")]:
        subset = df.loc[df["label"] == lbl, "word_count_clean"]
        axes[2].hist(subset.clip(upper=1200), bins=60,
                     alpha=0.55, color=col, label=name, edgecolor="white")
    axes[2].set_title("(c) Cleaned Word Count Distribution", fontweight="bold")
    axes[2].set_xlabel("Words per Article (after cleaning)")
    axes[2].set_ylabel("Frequency")
    axes[2].legend()
    axes[2].set_facecolor("#FAFAFA")

    plt.tight_layout()
    return _savefig("figure1_dataset_overview.png")


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 2 — ML Pipeline Diagram
# ─────────────────────────────────────────────────────────────────────────────

def fig2_pipeline():
    fig, ax = plt.subplots(figsize=(16, 4))
    ax.set_xlim(0, 16); ax.set_ylim(0, 4); ax.axis("off")
    fig.suptitle("Figure 2 — End-to-End Machine Learning Pipeline",
                 fontsize=14, fontweight="bold")

    steps = [
        (0.4,  "1. Raw Data\n(True.csv\nFake.csv)",    C["dark"]),
        (2.9,  "2. Text\nCleaning\n(lowercase,\nstop-words)",  C["main"]),
        (5.4,  "3. TF-IDF\nVectorisation\n(1-2 grams,\n50k feats)", C["purple"]),
        (7.9,  "4. Train /\nVal / Test\nSplit\n(70/10/20)", C["teal"]),
        (10.4, "5. Alpha\nGrid\nSearch\n(9 values)", C["orange"]),
        (12.9, "6. Final\nMNB\nTraining\n(best α)", C["green"]),
    ]

    for x, txt, col in steps:
        r = mpatches.FancyBboxPatch((x, 0.6), 2.2, 2.8,
                                    boxstyle="round,pad=0.15",
                                    facecolor=col, edgecolor="white",
                                    lw=1.5, zorder=3)
        ax.add_patch(r)
        ax.text(x + 1.1, 2.0, txt, ha="center", va="center",
                fontsize=8.5, color="white", fontweight="bold",
                multialignment="center", zorder=4)

    for x in [2.6, 5.1, 7.6, 10.1, 12.6]:
        ax.annotate("", xy=(x, 2.0), xytext=(x - 0.4, 2.0),
                    arrowprops=dict(arrowstyle="->", color="#555", lw=2.0))

    # Outputs
    ax.text(14.2, 2.8, "Figures\n(./figures/)", ha="center", va="center",
            fontsize=8, color=C["dark"], style="italic")
    ax.text(14.2, 1.2, "Model\n(./model/)",    ha="center", va="center",
            fontsize=8, color=C["dark"], style="italic")
    ax.annotate("", xy=(14.2, 2.4), xytext=(15.1, 2.0),
                arrowprops=dict(arrowstyle="<-", color="#888", lw=1.5))
    ax.annotate("", xy=(14.2, 1.6), xytext=(15.1, 2.0),
                arrowprops=dict(arrowstyle="<-", color="#888", lw=1.5))

    plt.tight_layout()
    return _savefig("figure2_pipeline.png")


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 3 — Top Words per Class
# ─────────────────────────────────────────────────────────────────────────────

def fig3_top_words(df, top_n: int = 20):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Figure 3 — Top-20 Most Frequent Words: Fake vs Real News",
                 fontsize=14, fontweight="bold")

    fake_tokens = " ".join(df.loc[df["label"] == 0, "clean"]).split()
    real_tokens = " ".join(df.loc[df["label"] == 1, "clean"]).split()

    for ax, tokens, col, title in [
            (axes[0], fake_tokens, C["accent"], "Fake News Articles"),
            (axes[1], real_tokens, C["green"],  "Real News Articles")]:
        words, freqs = zip(*Counter(tokens).most_common(top_n))
        bars = ax.barh(words[::-1], freqs[::-1], color=col,
                       alpha=0.85, edgecolor="white", height=0.65)
        for bar, v in zip(bars, freqs[::-1]):
            ax.text(v + max(freqs) * 0.01,
                    bar.get_y() + bar.get_height() / 2,
                    f"{v:,}", va="center", fontsize=8.5)
        ax.set_title(title, fontweight="bold", color=col)
        ax.set_xlabel("Term Frequency")

    plt.tight_layout()
    return _savefig("figure3_top_words.png")


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 4 — Naïve Bayes Conceptual Flow
# ─────────────────────────────────────────────────────────────────────────────

def fig4_nb_flow():
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.set_xlim(0, 15); ax.set_ylim(0, 9); ax.axis("off")
    fig.suptitle("Figure 4 — Multinomial Naïve Bayes: Classification Flow for Fake News",
                 fontsize=14, fontweight="bold")

    def box(x, y, w, h, txt, bg, tc="white", fs=9):
        r = mpatches.FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.15",
                                    facecolor=bg, edgecolor="#CCCCCC",
                                    lw=1.5, zorder=3)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, txt,
                ha="center", va="center", fontsize=fs, color=tc,
                fontweight="bold", multialignment="center", zorder=4)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#555", lw=2.0), zorder=5)

    box(0.2, 4.0, 2.0, 1.2, "New\nArticle\n(raw text)",       C["dark"],   fs=10)
    box(2.6, 4.0, 2.0, 1.2, "Clean\n+\nTF-IDF",              C["main"],   fs=9)
    box(5.0, 4.0, 2.0, 1.2, "Feature\nVector x\n[50 k dims]", C["purple"], fs=9)
    box(7.4, 5.6, 4.4, 1.0,
        "log P(Fake|x)  =  log P(Fake)  +  Σ  xᵢ · log P(wᵢ | Fake)",
        C["accent"], fs=8.5)
    box(7.4, 2.4, 4.4, 1.0,
        "log P(Real|x)  =  log P(Real)  +  Σ  xᵢ · log P(wᵢ | Real)",
        C["green"],  fs=8.5)
    box(12.2, 4.0, 2.5, 1.2, "argmax\nlog P(c|x)\n→ LABEL", C["orange"], fs=9)

    arrow(2.2, 4.6, 2.6, 4.6)
    arrow(4.6, 4.6, 5.0, 4.6)
    ax.plot([7.1, 7.1], [3.4, 5.2], color="#555", lw=1.8)
    arrow(7.1, 5.2, 7.4, 6.1)
    arrow(7.1, 3.4, 7.4, 2.9)
    arrow(11.8, 6.1, 12.4, 5.0)
    arrow(11.8, 2.9, 12.4, 4.2)

    box(13.5, 6.2, 1.3, 0.7, "FAKE", C["accent"], fs=10)
    box(13.5, 1.9, 1.3, 0.7, "REAL", C["green"],  fs=10)
    arrow(14.2, 5.0, 14.2, 6.2)
    arrow(14.2, 4.0, 14.2, 2.6)

    box(0.2, 7.2, 12.0, 1.2,
        "TRAINING PHASE:   P(wᵢ | c)  =  [count(wᵢ, c) + α]  /  "
        "[Σⱼ count(wⱼ, c)  +  α · |V|]"
        "      (Laplace smoothing,  α = 0.1,  |V| = 50,000)",
        "#F0F4F8", C["dark"], fs=8.5)

    ax.text(7.6, 1.2,
            "Bayes' theorem:   P(c | x)  ∝  P(x | c) · P(c)"
            "     →     log-sum trick for numerical stability",
            ha="left", va="center", fontsize=8.5, color="#555", style="italic")

    plt.tight_layout()
    return _savefig("figure4_nb_flow.png")


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 5 — Hyperparameter Tuning
# ─────────────────────────────────────────────────────────────────────────────

def fig5_hyperparameter(best_alpha, val_f1, val_acc):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Figure 5 — Hyperparameter Tuning: Laplace Smoothing Parameter Alpha",
                 fontsize=14, fontweight="bold")

    for ax, scores, col, ylabel, title in [
            (axes[0], val_f1,  C["main"],  "Macro F1-Score (Validation Set)",  "(a) F1-Score vs Alpha"),
            (axes[1], val_acc, C["green"], "Accuracy (Validation Set)",         "(b) Accuracy vs Alpha")]:
        ax.plot(ALPHA_GRID, scores, marker="o", color=col, lw=2.5,
                markersize=8, markerfacecolor="white", markeredgewidth=2.5)
        ax.axvline(best_alpha, color=C["accent"], lw=2, linestyle="--",
                   label=f"Best α = {best_alpha}")
        ax.scatter([best_alpha], [scores[ALPHA_GRID.index(best_alpha)]],
                   s=140, color=C["accent"], zorder=5)
        ax.set_xscale("log")
        ax.set_xlabel("Alpha  (log scale)", fontweight="bold")
        ax.set_ylabel(ylabel, fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=9)
        ax.set_facecolor("#FAFAFA")

    plt.tight_layout()
    return _savefig("figure5_hyperparameter_tuning.png")


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 6 — Confusion Matrix
# ─────────────────────────────────────────────────────────────────────────────

def fig6_confusion_matrix(cm, y_test, y_pred):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Figure 6 — Confusion Matrix: Multinomial Naïve Bayes (Test Set)",
                 fontsize=14, fontweight="bold")

    tn, fp, fn, tp = cm.ravel()
    group_names  = ["True Negative\n(TN)", "False Positive\n(FP)",
                    "False Negative\n(FN)", "True Positive\n(TP)"]
    group_counts = [f"{v:,}" for v in [tn, fp, fn, tp]]
    group_pcts   = [f"({v / cm.sum() * 100:.2f} %)" for v in [tn, fp, fn, tp]]
    ann = np.array([f"{n}\n{c}\n{p}"
                    for n, c, p in zip(group_names, group_counts, group_pcts)]).reshape(2, 2)

    sns.heatmap(cm, annot=ann, fmt="", cmap="Blues",
                xticklabels=["Predicted Fake", "Predicted Real"],
                yticklabels=["Actual Fake",    "Actual Real"],
                linewidths=1.5, linecolor="white", ax=axes[0],
                cbar_kws={"label": "Count"})
    axes[0].set_ylabel("Actual Label",    fontweight="bold")
    axes[0].set_xlabel("Predicted Label", fontweight="bold")
    axes[0].set_title("(a) Confusion Matrix Heatmap", fontweight="bold")

    metrics = {
        "Accuracy":          accuracy_score(y_test, y_pred),
        "Precision — Fake":  precision_score(y_test, y_pred, pos_label=0, zero_division=0),
        "Recall — Fake":     recall_score(y_test, y_pred,    pos_label=0, zero_division=0),
        "Precision — Real":  precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        "Recall — Real":     recall_score(y_test, y_pred,    pos_label=1, zero_division=0),
        "Macro F1-Score":    f1_score(y_test, y_pred, average="macro", zero_division=0),
    }
    cols = [C["main"], C["accent"], C["accent"], C["green"], C["green"], C["purple"]]
    hb = axes[1].barh(list(metrics.keys()), list(metrics.values()),
                      color=cols, edgecolor="white", height=0.55)
    for bar, v in zip(hb, metrics.values()):
        axes[1].text(v + 0.003, bar.get_y() + bar.get_height() / 2,
                     f"{v:.4f}", va="center", fontsize=10, fontweight="bold")
    axes[1].set_xlim(0, 1.13)
    axes[1].set_xlabel("Score", fontweight="bold")
    axes[1].set_title("(b) Per-Class Metrics", fontweight="bold")
    axes[1].set_facecolor("#FAFAFA")

    plt.tight_layout()
    return _savefig("figure6_confusion_matrix.png")


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 7 — ROC + Precision-Recall Curves
# ─────────────────────────────────────────────────────────────────────────────

def fig7_roc_pr(fpr, tpr, roc_auc, y_test, y_prob):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Figure 7 — ROC Curve and Precision-Recall Curve: Multinomial Naïve Bayes",
                 fontsize=14, fontweight="bold")

    # ROC
    axes[0].plot(fpr, tpr, color=C["main"], lw=2.5,
                 label=f"MNB  (AUC = {roc_auc:.4f})")
    axes[0].fill_between(fpr, tpr, alpha=0.12, color=C["main"])
    axes[0].plot([0, 1], [0, 1], color="#AAAAAA", lw=1.5, linestyle="--",
                 label="Random classifier  (AUC = 0.50)")
    opt = np.argmax(tpr - fpr)
    axes[0].scatter(fpr[opt], tpr[opt], s=140, color=C["accent"], zorder=6)
    axes[0].annotate(
        f"  Optimal\n  FPR={fpr[opt]:.3f}, TPR={tpr[opt]:.3f}",
        xy=(fpr[opt], tpr[opt]), fontsize=8.5,
        xytext=(fpr[opt] + 0.10, tpr[opt] - 0.14))
    axes[0].set_xlabel("False Positive Rate", fontweight="bold")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)", fontweight="bold")
    axes[0].set_title("(a) ROC Curve", fontweight="bold")
    axes[0].legend(fontsize=9)
    axes[0].set_facecolor("#FAFAFA")

    # Precision-Recall
    prec_c, rec_c, _ = precision_recall_curve(y_test, y_prob)
    pr_auc   = auc(rec_c, prec_c)
    baseline = y_test.sum() / len(y_test)
    axes[1].plot(rec_c, prec_c, color=C["green"], lw=2.5,
                 label=f"MNB  (AUC = {pr_auc:.4f})")
    axes[1].fill_between(rec_c, prec_c, alpha=0.12, color=C["green"])
    axes[1].axhline(baseline, color="#AAAAAA", lw=1.5, linestyle="--",
                    label=f"Baseline  ({baseline:.2f})")
    axes[1].set_xlabel("Recall", fontweight="bold")
    axes[1].set_ylabel("Precision", fontweight="bold")
    axes[1].set_title("(b) Precision-Recall Curve", fontweight="bold")
    axes[1].legend(fontsize=9)
    axes[1].set_facecolor("#FAFAFA")

    plt.tight_layout()
    return _savefig("figure7_roc_pr_curves.png")


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 8 — Discriminative Features
# ─────────────────────────────────────────────────────────────────────────────

def fig8_features(nb, tfidf, top_k: int = 20):
    feat_names = np.array(tfidf.get_feature_names_out())
    log_ratio  = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]

    top_real_idx = np.argsort(log_ratio)[-top_k:][::-1]
    top_fake_idx = np.argsort(log_ratio)[:top_k]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Figure 8 — Top-20 Discriminative Features: Log-Probability Ratio (Real vs Fake)",
                 fontsize=13, fontweight="bold")

    for ax, idxs, col, title in [
            (axes[0], top_real_idx, C["green"],
             "Top 20 Real News Predictors\n(high log-ratio → predicts Real)"),
            (axes[1], top_fake_idx, C["accent"],
             "Top 20 Fake News Predictors\n(low log-ratio → predicts Fake)")]:
        vals  = log_ratio[idxs]
        names = feat_names[idxs]
        bars  = ax.barh(names[::-1], np.abs(vals[::-1]),
                        color=col, alpha=0.85, edgecolor="white", height=0.65)
        for bar, v in zip(bars, np.abs(vals[::-1])):
            ax.text(v + 0.03, bar.get_y() + bar.get_height() / 2,
                    f"{v:.3f}", va="center", fontsize=8.5)
        ax.set_title(title, fontweight="bold", color=col)
        ax.set_xlabel("|Log-Probability Ratio|", fontweight="bold")
        ax.set_facecolor("#FAFAFA")

    plt.tight_layout()
    return _savefig("figure8_discriminative_features.png")


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 9 — 10-Fold Cross-Validation
# ─────────────────────────────────────────────────────────────────────────────

def fig9_crossval(cv_acc, cv_f1s):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Figure 9 — 10-Fold Stratified Cross-Validation Results",
                 fontsize=14, fontweight="bold")

    fold_labels = [f"Fold {i + 1}" for i in range(10)]

    for ax, scores, col, ylabel, title in [
            (axes[0], cv_acc,  C["main"],  "Accuracy",       "(a) Accuracy per Fold"),
            (axes[1], cv_f1s,  C["green"], "Macro F1-Score", "(b) Macro F1 per Fold")]:
        bar_colors = [col if v >= scores.mean() else C["orange"] for v in scores]
        ax.bar(fold_labels, scores, color=bar_colors, edgecolor="white")
        ax.axhline(scores.mean(), color=C["accent"], lw=2.2, linestyle="--",
                   label=f"Mean = {scores.mean():.4f}")
        ax.axhspan(scores.mean() - scores.std(),
                   scores.mean() + scores.std(),
                   alpha=0.12, color=C["accent"],
                   label=f"± SD = {scores.std():.4f}")
        ax.set_ylim(max(0, scores.min() - 0.05), 1.01)
        ax.tick_params(axis="x", rotation=45)
        ax.set_ylabel(ylabel, fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=8.5)
        ax.set_facecolor("#FAFAFA")

    plt.tight_layout()
    return _savefig("figure9_cross_validation.png")


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 10 — Learning Curve
# ─────────────────────────────────────────────────────────────────────────────

def fig10_learning_curve(best_alpha, X_tv_t, y_tv_all):
    print("[FIGURE 10] Computing learning curve (may take ~30 s) …")
    sizes = np.linspace(0.05, 1.0, 10)
    tr_sz, tr_sc, va_sc = learning_curve(
        MultinomialNB(alpha=best_alpha), X_tv_t, y_tv_all,
        train_sizes=sizes, cv=5, scoring="f1_macro", n_jobs=-1)

    tr_m, tr_s = tr_sc.mean(1), tr_sc.std(1)
    va_m, va_s = va_sc.mean(1), va_sc.std(1)

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Figure 10 — Learning Curve: Training Size vs Macro F1-Score",
                 fontsize=14, fontweight="bold")

    ax.plot(tr_sz, tr_m, "o-", color=C["main"],  lw=2.5, label="Training F1",  markersize=7)
    ax.fill_between(tr_sz, tr_m - tr_s, tr_m + tr_s, alpha=0.15, color=C["main"])
    ax.plot(tr_sz, va_m, "s-", color=C["green"], lw=2.5, label="Cross-Val F1", markersize=7)
    ax.fill_between(tr_sz, va_m - va_s, va_m + va_s, alpha=0.15, color=C["green"])

    ax.set_xlabel("Training Set Size",  fontweight="bold")
    ax.set_ylabel("Macro F1-Score",     fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_facecolor("#FAFAFA")
    ax.annotate(f"Final CV F1 = {va_m[-1]:.4f}",
                xy=(tr_sz[-1], va_m[-1]),
                xytext=(tr_sz[-1] * 0.62, va_m[-1] - 0.06),
                arrowprops=dict(arrowstyle="->", color="#555"), fontsize=9)

    plt.tight_layout()
    return _savefig("figure10_learning_curve.png")
