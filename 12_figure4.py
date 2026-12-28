"""Figure 4: MAE by forecast horizon, 4-quarter backtest (left) and 8-quarter backtest (right).
Reads accuracy_by_horizon.csv and accuracy_by_horizon_8q.csv written by 10_accuracy_details.py,
so nothing is re-estimated.  Run:  !python 12_figure4.py   ->  fig4_mae_by_horizon.png
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.abspath(__file__)))
h4 = pd.read_csv("accuracy_by_horizon.csv", index_col=0)
h8 = pd.read_csv("accuracy_by_horizon_8q.csv", index_col=0).drop(columns="Mean", errors="ignore")

# one colour per model, the same in both panels; the simulation is introduced only in Section 5.5
COLORS = {"ARIMA(2,2,2)": "#2a78d6", "ETS": "#eb6834", "NBEATSx": "#1baf7a", "TimesFM 3.0": "#6250d6",
          "NBEATS": "#eda100", "Chronos-2": "#e87ba4", "Drift": "#008300", "Theta": "#8a6d3b"}
LEFT = [m for m in ["ARIMA(2,2,2)", "ETS", "NBEATSx", "TimesFM 3.0", "NBEATS", "Chronos-2"] if m in h4.index]
RIGHT = [m for m in ["ARIMA(2,2,2)", "ETS", "Chronos-2", "Drift", "Theta"] if m in h8.index]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.6]})
for ax, tab, keys, title in [(axes[0], h4, LEFT, "4-quarter backtest (17 folds)"),
                             (axes[1], h8, RIGHT, "8-quarter backtest (13 folds)")]:
    x = [int(c) for c in tab.columns]
    for m in keys:
        ax.plot(x, tab.loc[m].values, marker="o", ms=5, lw=2, color=COLORS[m], label=m)
    if "Naive" in tab.index:
        ax.plot(x, tab.loc["Naive"].values, ls="--", lw=1.5, color="#8c8c8c", label="Naive")
    ax.set_xticks(x)
    ax.set_xlabel("Quarters ahead")
    ax.set_title(title, fontsize=11, loc="left")
    ax.grid(axis="y", color="#e6e6e6")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
for ax in axes:
    ax.set_ylim(bottom=0)
axes[0].set_ylabel("MAE (GWh per quarter)")
fig.tight_layout()
fig.savefig("fig4_mae_by_horizon.png", dpi=200)
print("Saved fig4_mae_by_horizon.png")
