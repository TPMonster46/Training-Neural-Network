"""
visualize_training_curves.py

Visualises training progress of the NN agent using the logged
win rates you provided, as line graphs and a summary bar chart.

Requires:
    matplotlib

Run:
    python visualize_training_curves.py
"""

import matplotlib.pyplot as plt
import numpy as np

# -------------------------------------------------------------
# PHASE 1 – Training vs RANDOM
# -------------------------------------------------------------
# Logs every 500 games
phase1_x_8k = [500, 1000, 1500, 2000, 2500, 3000,
               3500, 4000, 4500, 5000, 5500, 6000,
               6500, 7000, 7500, 8000]
phase1_y_8k = [51.4, 48.7, 48.1, 48.0, 48.6, 48.8,
               49.1, 49.7, 50.3, 50.6, 50.9, 51.3,
               51.8, 52.0, 52.1, 52.5]  # ε=0.8

phase1_x_6k_1 = [500, 1000, 1500, 2000, 2500, 3000,
                 3500, 4000, 4500, 5000, 5500, 6000]
phase1_y_6k_1 = [63.6, 62.9, 62.9, 64.2, 65.7, 66.7,
                 67.1, 67.5, 67.8, 68.3, 68.2, 68.4]  # ε=0.5

phase1_x_6k_2 = [500, 1000, 1500, 2000, 2500, 3000,
                 3500, 4000, 4500, 5000, 5500, 6000]
phase1_y_6k_2 = [80.0, 78.6, 79.9, 79.5, 79.3, 79.5,
                 79.8, 80.2, 80.6, 80.7, 80.9, 81.0]  # ε=0.2

# Evaluation vs random after Phase 1: 86.7% (2000 games)
phase1_eval_random = 86.7

# -------------------------------------------------------------
# PHASE 2 – Training vs TACTICAL
# -------------------------------------------------------------
# 8000 games, ε=0.3
phase2_x_8k = [500, 1000, 1500, 2000, 2500, 3000,
               3500, 4000, 4500, 5000, 5500, 6000,
               6500, 7000, 7500, 8000]
phase2_y_8k = [9.0, 8.2, 7.9, 8.0, 7.2, 7.0,
               6.7, 6.9, 7.0, 7.1, 7.2, 7.3,
               7.5, 7.9, 8.2, 8.5]

# 6000 games, ε=0.15
phase2_x_6k_1 = [500, 1000, 1500, 2000, 2500, 3000,
                 3500, 4000, 4500, 5000, 5500, 6000]
phase2_y_6k_1 = [24.6, 25.1, 25.0, 26.6, 29.2, 31.2,
                 31.5, 29.5, 29.4, 29.3, 29.8, 29.5]

# 6000 games, ε=0.05
phase2_x_6k_2 = [500, 1000, 1500, 2000, 2500, 3000,
                 3500, 4000, 4500, 5000, 5500, 6000]
phase2_y_6k_2 = [16.8, 21.9, 28.9, 35.1, 41.8, 46.1,
                 45.2, 47.2, 49.8, 50.5, 52.7, 54.4]

# Evaluations after Phase 2:
phase2_eval_random   = 79.8   # vs random
phase2_eval_tactical = 100.0  # vs tactical

# -------------------------------------------------------------
# PHASE 3 – Training vs MINIMAX (depth 2)
# -------------------------------------------------------------
phase3_x_10k_1 = [500, 1000, 1500, 2000, 2500,
                  3000, 3500, 4000, 4500, 5000,
                  5500, 6000, 6500, 7000, 7500,
                  8000, 8500, 9000, 9500, 10000]
phase3_y_10k_1 = [0.0, 0.4, 0.5, 0.4, 0.4,
                  0.4, 0.4, 0.4, 0.4, 0.4,
                  0.4, 0.4, 0.3, 0.3, 0.3,
                  0.3, 0.3, 0.3, 0.3, 0.3]  # ε=0.2

phase3_x_10k_2 = [500, 1000, 1500, 2000, 2500,
                  3000, 3500, 4000, 4500, 5000,
                  5500, 6000, 6500, 7000, 7500,
                  8000, 8500, 9000, 9500, 10000]
phase3_y_10k_2 = [0.0, 0.1, 0.2, 0.2, 0.3,
                  0.2, 0.2, 0.2, 0.2, 0.2,
                  0.2, 0.2, 0.2, 0.2, 0.2,
                  0.2, 0.2, 0.2, 0.3, 0.3]  # ε=0.1

phase3_x_10k_3 = [500, 1000, 1500, 2000, 2500,
                  3000, 3500, 4000, 4500, 5000,
                  5500, 6000, 6500, 7000, 7500,
                  8000, 8500, 9000, 9500, 10000]
phase3_y_10k_3 = [0.8, 0.7, 2.1, 2.7, 2.3,
                  2.2, 2.0, 1.9, 1.8, 1.8,
                  2.2, 2.6, 2.5, 2.4, 2.3,
                  2.4, 2.3, 2.1, 2.1, 2.0]  # ε=0.05

# Evaluations after Phase 3:
phase3_eval_random   = 67.6   # vs random
phase3_eval_tactical = 50.0   # vs tactical
phase3_eval_minimax2 = 0.0    # vs minimax d=2
phase3_eval_minimax3 = 50.0   # vs minimax d=3

# -------------------------------------------------------------
# FIGURE 1 – Phase 1 vs Random
# -------------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(phase1_x_8k,   phase1_y_8k,   marker="o", label="Phase 1 – ε=0.8, lr=0.001")
plt.plot(phase1_x_6k_1, phase1_y_6k_1, marker="s", label="Phase 1 – ε=0.5, lr=0.001")
plt.plot(phase1_x_6k_2, phase1_y_6k_2, marker="^", label="Phase 1 – ε=0.2, lr=0.001")

plt.axhline(phase1_eval_random, linestyle="--",
            label=f"Eval vs random (ε=0): {phase1_eval_random:.1f}%")

plt.title("Training vs Random (Phase 1)")
plt.xlabel("Games played")
plt.ylabel("Win rate (%)")
plt.grid(True, linestyle=":")
plt.legend()
plt.tight_layout()

# -------------------------------------------------------------
# FIGURE 2 – Phase 2 vs Tactical
# -------------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(phase2_x_8k,   phase2_y_8k,   marker="o", label="Phase 2 – ε=0.3,  lr=0.001")
plt.plot(phase2_x_6k_1, phase2_y_6k_1, marker="s", label="Phase 2 – ε=0.15, lr=0.001")
plt.plot(phase2_x_6k_2, phase2_y_6k_2, marker="^", label="Phase 2 – ε=0.05, lr=0.001")

plt.axhline(phase2_eval_random,   linestyle="--",
            label=f"Eval vs random (ε=0): {phase2_eval_random:.1f}%")
plt.axhline(phase2_eval_tactical, linestyle=":",
            label=f"Eval vs tactical (ε=0): {phase2_eval_tactical:.1f}%")

plt.title("Training vs Tactical (Phase 2)")
plt.xlabel("Games played")
plt.ylabel("Win rate vs tactical (%)")
plt.grid(True, linestyle=":")
plt.legend()
plt.tight_layout()

# -------------------------------------------------------------
# FIGURE 3 – Phase 3 vs Minimax (depth 2)
# -------------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(phase3_x_10k_1, phase3_y_10k_1, marker="o",
         label="Phase 3 – ε=0.2, lr=0.0005")
plt.plot(phase3_x_10k_2, phase3_y_10k_2, marker="s",
         label="Phase 3 – ε=0.1, lr=0.0005")
plt.plot(phase3_x_10k_3, phase3_y_10k_3, marker="^",
         label="Phase 3 – ε=0.05, lr=0.0005")

plt.axhline(phase3_eval_minimax2, linestyle="--",
            label=f"Eval vs minimax d=2 (ε=0): {phase3_eval_minimax2:.1f}%")

plt.title("Training vs Minimax (depth 2) – Phase 3")
plt.xlabel("Games played")
plt.ylabel("Win rate vs minimax-d2 (%)")
plt.grid(True, linestyle=":")
plt.legend()
plt.tight_layout()

# -------------------------------------------------------------
# FIGURE 4 – Summary bar chart of final evaluation win rates
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5))

opponents = ["Random", "Tactical", "Minimax d=2", "Minimax d=3"]
x = np.arange(len(opponents))
width = 0.25

phase1_vals = [phase1_eval_random,       np.nan,               np.nan,               np.nan]
phase2_vals = [phase2_eval_random,       phase2_eval_tactical, np.nan,               np.nan]
phase3_vals = [phase3_eval_random,       phase3_eval_tactical, phase3_eval_minimax2, phase3_eval_minimax3]

# Replace np.nan with 0 for plotting; we will mask them in labels instead.
p1 = ax.bar(x - width, np.nan_to_num(phase1_vals, nan=0.0), width, label="Phase 1")
p2 = ax.bar(x,         np.nan_to_num(phase2_vals, nan=0.0), width, label="Phase 2")
p3 = ax.bar(x + width, np.nan_to_num(phase3_vals, nan=0.0), width, label="Phase 3")

ax.set_ylabel("Final evaluation win rate (%)")
ax.set_title("Final evaluation win rates vs each opponent")
ax.set_xticks(x)
ax.set_xticklabels(opponents)
ax.legend()
ax.grid(True, axis="y", linestyle=":")

def _annotate_bars(bars, values):
    for bar, val in zip(bars, values):
        if np.isnan(val):
            continue
        height = bar.get_height()
        ax.annotate(f"{val:.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)

_annotate_bars(p1, phase1_vals)
_annotate_bars(p2, phase2_vals)
_annotate_bars(p3, phase3_vals)

fig.tight_layout()

# -------------------------------------------------------------
# Show all figures
# -------------------------------------------------------------
plt.show()