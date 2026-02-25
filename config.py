"""
config.py — Central configuration for Fake News Detection project.
All paths, constants, visual theme, and matplotlib settings live here.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")
FIG_DIR   = os.path.join(BASE_DIR, "figures")
MODEL_DIR = os.path.join(BASE_DIR, "model")
TRUE_CSV  = os.path.join(DATA_DIR, "True.csv")
FAKE_CSV  = os.path.join(DATA_DIR, "Fake.csv")

# Auto-create output directories
for _d in [FIG_DIR, MODEL_DIR]:
    os.makedirs(_d, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
#  MODEL HYPERPARAMETER GRID
# ─────────────────────────────────────────────────────────────────────────────
ALPHA_GRID = [0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]

# ─────────────────────────────────────────────────────────────────────────────
#  VISUAL THEME  (shared across all figures)
# ─────────────────────────────────────────────────────────────────────────────
C = dict(
    main   = "#2E75B6",
    accent = "#C0392B",
    green  = "#1A7A4A",
    orange = "#D35400",
    purple = "#7D3C98",
    teal   = "#148F77",
    dark   = "#1A252F",
    light  = "#EBF5FB",
    gray   = "#F2F3F4",
    gold   = "#B7950B",
)

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "savefig.facecolor": "white",
    "savefig.dpi":       150,
    "savefig.bbox":      "tight",
})
