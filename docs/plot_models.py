"""Chart the model table in the README (test accuracy and ROC AUC).

    python docs/plot_models.py   # needs matplotlib; writes docs/models.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [("Random Forest", 0.833, 0.875), ("SVM", 0.811, 0.863), ("Logistic Regression", 0.806, 0.884),
        ("Gradient Boosting", 0.789, 0.852), ("Neural Network", 0.761, 0.828), ("Voting ensemble", 0.817, 0.872)]
fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
x = range(len(rows))
w = 0.38
a = ax.bar([i - w / 2 for i in x], [r[1] for r in rows], w, label="accuracy", color="#9db8e8")
b = ax.bar([i + w / 2 for i in x], [r[2] for r in rows], w, label="ROC AUC", color="#2f6fdb")
ax.bar_label(a, fmt="%.3f", fontsize=7, padding=2)
ax.bar_label(b, fmt="%.3f", fontsize=7, padding=2)
ax.set_xticks(list(x), [r[0] for r in rows], fontsize=8)
ax.set_ylim(0.7, 0.92)
ax.set_title("Models on the held-out test split (dataset: 899 patients, 4 UCI sites)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncols=2, loc="upper right")
fig.tight_layout()
fig.savefig(Path(__file__).with_name("models.png"))
