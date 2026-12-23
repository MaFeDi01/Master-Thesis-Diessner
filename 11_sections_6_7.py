"""Sections 6 and 7 of the accuracy analysis: simulation vs ARIMA by fold (5.5) and 2030 extrapolation (5.4).
Run after 01_forecasting_benchmark.py and 08_simulation.py:  !python 11_sections_6_7.py
"""
import os, sys, warnings
import numpy as np, pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE); sys.path.insert(0, HERE)
from common import load_data, make_folds, H

df = load_data()
y, quarters = df["dc_gwh"].values.astype(float), list(df["quarter"])
folds = make_folds(len(y))
origin = [quarters[a] for a, _ in folds]

# ---- 6. Simulation vs ARIMA by fold ----
sim = pd.read_csv("sim_backtest_forecasts.csv")
sim_mae = sim.assign(ae=(sim["actual"] - sim["q50"]).abs()).groupby("fold")["ae"].mean().values
fe = pd.read_csv("fold_errors.csv")["ARIMA(2,2,2)"].values.reshape(len(folds), H)
ar_mae = np.abs(fe).mean(1)
n_post = [max(0, quarters.index(o) - quarters.index("2022Q1")) for o in origin]
t6 = pd.DataFrame({"Origin": origin, "Post_break_quarters": n_post,
                   "MAE_simulation": sim_mae, "MAE_ARIMA": ar_mae}).round(1)
t6["Difference"] = (t6["MAE_simulation"] - t6["MAE_ARIMA"]).round(1)
print("=== 6. Simulation vs ARIMA by fold ===\n", t6.to_string(index=False))
keep = t6["Origin"] != "2021Q1"
print(f"\nMAE simulation, all folds:            {sim_mae.mean():.1f}")
print(f"MAE simulation without origin 2021Q1: {sim_mae[keep].mean():.1f}  "
      f"(change {sim_mae[keep].mean() - sim_mae.mean():+.1f} GWh)")
for k in (2, 4, 8):
    s = t6["Post_break_quarters"] >= k
    print(f">= {k} post-break quarters ({s.sum()} folds): simulation {sim_mae[s].mean():.1f}, ARIMA {ar_mae[s].mean():.1f}")

# ---- 7. Extrapolation to 2030 ----
def best_ets(series):
    fits = []
    for err in ["add", "mul"]:
        for damped in [False, True]:
            try:
                f = ETSModel(pd.Series(series), error=err, trend="add", damped_trend=damped).fit(disp=False)
                fits.append((f.aicc, f))
            except Exception:
                pass
    return min(fits, key=lambda x: x[0])[1]

h30 = 20                                   # 2026Q1 .. 2030Q4, the last 4 quarters are 2030
ar = ARIMA(y, order=(2, 2, 2)).fit()
np.random.seed(42)
ar_s = np.asarray(ar.simulate(h30, repetitions=5000, anchor="end")).reshape(h30, -1)[-4:].sum(0)
et = best_ets(y)
np.random.seed(42)
et_s = np.asarray(et.simulate(h30, repetitions=5000, anchor="end")).reshape(h30, -1)[-4:].sum(0)
drift = y[-1] + (y[-1] - y[0]) / (len(y) - 1) * np.arange(1, h30 + 1)
rows = [("ARIMA(2,2,2)", np.asarray(ar.forecast(h30))[-4:].sum(), ar_s),
        ("ETS", np.asarray(et.forecast(h30))[-4:].sum(), et_s), ("Drift", drift[-4:].sum(), None)]
print(f"\n=== 7. Extrapolation to 2030 (TWh; 2025 observed: {y[-4:].sum() / 1000:.2f}) ===")
for m, p, s in rows:
    iv = f"   80% interval {np.percentile(s, 10) / 1000:.1f} to {np.percentile(s, 90) / 1000:.1f}" if s is not None else ""
    print(f"  {m:13s} {p / 1000:.1f}{iv}")
