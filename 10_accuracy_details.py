"""Detailed accuracy analysis of all models and the open values for Chapter 5.

Fills the remaining placeholders of Sections 5.1, 5.4 and 5.5:
  0. Inputs: fold errors from 01 (runs 01 automatically if missing), forecasts from 08 and 09
     (run automatically if missing and RUN_MISSING = True), check against the thesis values
  1. Point accuracy: MAE, RMSE, MASE, skill vs naive, mean error, worst case, stability, mean rank  -> Table 5
  2. Accuracy by horizon (1-4 quarters) and a second backtest with an 8-quarter horizon             -> 5.1, Figure 4
  3. Accuracy by year of the forecast origin                                                         -> 5.1
  4. Model confidence set (Hansen, Lunde & Nason, 2011)                                              -> 5.1
  5. Probabilistic accuracy: 80% interval coverage, width, quantile loss                             -> 5.1
  6. Simulation backtest by fold: where the errors are, MAE without origin 2021Q1, after the break   -> 5.5
  7. 2030 extrapolation of ARIMA, ETS and drift with 80% intervals                                   -> 5.4
  8. Summary of all values for the thesis
Colab: !pip install -q arch pmdarima
"""
import os, sys, runpy, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from arch.bootstrap import MCS
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.forecasting.theta import ThetaModel

os.chdir(os.path.dirname(os.path.abspath(__file__)))          # read and write next to the scripts
sys.path.insert(0, os.getcwd())
from common import load_data, make_folds, H

warnings.filterwarnings("ignore")
RUN_MISSING = True        # run 08 / 09 automatically if their forecast files are missing
BREAK = "2022Q1"          # first quarter after the CRU direction of November 2021
THESIS_MAE = {"ARIMA(2,2,2)": 51.3, "ETS": 52.7, "NBEATSx": 61.8, "Auto-ARIMA": 63.1, "Drift": 66.9,
              "NBEATS": 80.7, "N-HiTS": 83.6, "ARIMAX(2,2,2)": 91.0, "Theta": 103.8, "Naive": 142.8,
              "Seasonal naive": 235.6, "LSTM": 268.1, "TimesFM 3.0": 62.9, "Chronos-2": 84.6,
              "Chronos-2 + CapEx": 91.0, "TimesFM 3.0 + CapEx": 108.2, "Simulation": 92.4}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

df = load_data()
y, quarters = df["dc_gwh"].values.astype(float), list(df["quarter"])
folds = make_folds(len(y))


def run(script):
    print(f"\n>>> running {script} (missing inputs) ...")
    runpy.run_path(script, run_name="__main__")
    plt.close("all")


# ---- 0. inputs ----
if not os.path.exists("fold_errors.csv"):
    run("01_forecasting_benchmark.py")
for script, out in [("09_foundation_models.py", "foundation_forecasts.csv"),
                    ("08_simulation.py", "sim_backtest_forecasts.csv")]:
    if not os.path.exists(out) and RUN_MISSING:
        try:
            run(script)
        except Exception as e:
            print(f"{script} failed ({type(e).__name__}: {e}); its models are skipped")

actual = np.concatenate([y[a:b] for a, b in folds])
fold_idx, h_idx = np.repeat(np.arange(len(folds)), H), np.tile(np.arange(1, H + 1), len(folds))
fe = pd.read_csv("fold_errors.csv")
long = pd.concat([pd.DataFrame({"model": m, "fold": fold_idx, "h": h_idx, "actual": actual,
                                "q50": actual - fe[m].values}) for m in fe.columns], ignore_index=True)
for extra in ["foundation_forecasts.csv", "sim_backtest_forecasts.csv"]:
    if os.path.exists(extra):
        e = pd.read_csv(extra)
        long = pd.concat([long, e[~e["model"].isin(long["model"].unique())]], ignore_index=True)
    else:
        print(f"{extra} not found, skipped")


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


# 80% intervals for ARIMA and ETS (other models bring their own quantiles)
iv = []
for i, (a, b) in enumerate(folds):
    ci = ARIMA(y[:a], order=(2, 2, 2)).fit().get_forecast(H).conf_int(alpha=0.2)
    np.random.seed(42)  # simulated intervals for multiplicative-error ETS
    pe = best_ets(y[:a]).get_prediction(start=a, end=a + H - 1).summary_frame(alpha=0.2)
    for h in range(H):
        iv.append({"model": "ARIMA(2,2,2)", "fold": i, "h": h + 1, "q10i": ci[h, 0], "q90i": ci[h, 1]})
        iv.append({"model": "ETS", "fold": i, "h": h + 1, "q10i": pe["pi_lower"].iloc[h], "q90i": pe["pi_upper"].iloc[h]})
long = long.merge(pd.DataFrame(iv), on=["model", "fold", "h"], how="left")
for c in ["q10", "q90"]:
    if c not in long:
        long[c] = np.nan
    long[c] = long[c].fillna(long[c + "i"])
long = long.drop(columns=["q10i", "q90i"])
long["err"] = long["actual"] - long["q50"]          # observed minus forecast: positive = forecast too low
long.to_csv("all_forecasts_long.csv", index=False)
models = list(long["model"].unique())

# ---- 1. point accuracy ----
scale = np.array([np.mean(np.abs(np.diff(y[:a]))) for a, _ in folds])     # in-sample naive one-step MAE
fold_mae = long.assign(ae=long["err"].abs()).pivot_table(index="fold", columns="model", values="ae", aggfunc="mean")
ranks = fold_mae.rank(axis=1)
naive_mae = fold_mae["Naive"].mean() if "Naive" in fold_mae else np.nan
rows = []
for m in models:
    e = long.loc[long["model"] == m, "err"].values
    rows.append({"Model": m, "MAE": np.abs(e).mean(), "MAE_pct": np.abs(e).mean() / actual.mean() * 100,
                 "RMSE": np.sqrt((e ** 2).mean()), "MASE": np.mean(fold_mae[m].values / scale),
                 "Skill_vs_naive_%": (1 - np.abs(e).mean() / naive_mae) * 100, "Mean_error": e.mean(),
                 "Share_too_low_%": (e > 0).mean() * 100, "Max_abs_error": np.abs(e).max(),
                 "SD_fold_MAE": fold_mae[m].std(), "Mean_rank": ranks[m].mean(),
                 "Folds_best": int((ranks[m] == 1).sum())})
point = pd.DataFrame(rows).sort_values("MAE").round(2)
print(f"\n=== 1. Point accuracy ({len(folds)} folds) ===\n", point.to_string(index=False))

check = point.set_index("Model")["MAE"]
dev = {m: (check[m], v) for m, v in THESIS_MAE.items() if m in check and abs(check[m] - v) > 0.15}
if dev:
    print("\nWARNING: MAE differs from the thesis (now, thesis):", {m: (round(a, 1), b) for m, (a, b) in dev.items()})
    print("-> the values in the thesis must be updated, or the run is not the one the thesis reports")
else:
    print("\nCheck: all MAE values match the thesis (Table 5, Table 9).")

# ---- 2. accuracy by horizon ----
by_h = long.assign(ae=long["err"].abs()).pivot_table(index="model", columns="h", values="ae", aggfunc="mean")
by_h = by_h.loc[point["Model"]].round(1)
print("\n=== 2. MAE by horizon (quarters ahead) ===\n", by_h.to_string())

# ---- 3. accuracy by year of forecast origin ----
origin = {i: quarters[a] for i, (a, _) in enumerate(folds)}
by_year = long.assign(ae=long["err"].abs(), year=long["fold"].map(lambda i: origin[i][:4])) \
    .pivot_table(index="model", columns="year", values="ae", aggfunc="mean").loc[point["Model"]].round(1)
print("\n=== 3. MAE by year of forecast origin ===\n", by_year.to_string())

# ---- 4. model confidence set on fold MAE ----
unique = fold_mae[models].T.drop_duplicates().T          # models with identical losses enter once
mcs = MCS(unique, size=0.10, reps=10000, block_size=H, method="R", bootstrap="stationary", seed=42)
mcs.compute()
mcs_tab = mcs.pvalues.rename(columns={"Pvalue": "MCS_p"})
mcs_tab["In_90%_MCS"] = mcs_tab.index.isin(mcs.included)
mcs_tab = mcs_tab.sort_values("MCS_p", ascending=False).round(3)
print("\n=== 4. Model confidence set (90%) ===\n", mcs_tab.to_string())


# ---- 5. probabilistic accuracy ----
def pinball(yv, q, tau):
    d = yv - q
    return np.maximum(tau * d, (tau - 1) * d)


prob = []
for m, g in long.dropna(subset=["q10", "q90"]).groupby("model"):
    if g["fold"].nunique() < len(folds):
        continue
    ql = np.mean([pinball(g["actual"], g[c], t).mean() for c, t in [("q10", 0.1), ("q50", 0.5), ("q90", 0.9)]])
    prob.append({"Model": m, "Coverage_80_%": ((g["actual"] >= g["q10"]) & (g["actual"] <= g["q90"])).mean() * 100,
                 "Mean_width_GWh": (g["q90"] - g["q10"]).mean(), "Quantile_loss": ql})
prob = pd.DataFrame(prob).sort_values("Quantile_loss").round(2)
print("\n=== 5. Probabilistic accuracy (nominal coverage 80%) ===\n", prob.to_string(index=False))

# ---- 2b. second backtest with an 8-quarter horizon (statistical models, Chronos-2 if installed) ----
H8 = 8
folds8 = make_folds(len(y), h=H8)


def drift(a, h):
    return y[a - 1] + (y[a - 1] - y[0]) / (a - 1) * np.arange(1, h + 1)


LONG_MODELS = {"ARIMA(2,2,2)": lambda a, h: ARIMA(y[:a], order=(2, 2, 2)).fit().forecast(h),
               "ETS": lambda a, h: best_ets(y[:a]).forecast(h),
               "Theta": lambda a, h: ThetaModel(y[:a], period=4, deseasonalize=False).fit().forecast(h).values,
               "Drift": drift, "Naive": lambda a, h: np.repeat(y[a - 1], h)}
try:
    import torch
    from chronos import Chronos2Pipeline
    chronos = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda" if torch.cuda.is_available() else "cpu")

    def chronos2(a, h):
        ctx = pd.DataFrame({"id": "ie", "timestamp": df["ds"][:a], "target": y[:a]})
        return chronos.predict_df(ctx, prediction_length=h, freq="QS", id_column="id",
                                  timestamp_column="timestamp", target="target")["predictions"].values[:h]
    LONG_MODELS["Chronos-2"] = chronos2
except Exception as e:
    print(f"\nChronos-2 not available for the 8-quarter run ({type(e).__name__})")

ae8 = {m: [] for m in LONG_MODELS}
for a, b in folds8:
    for m, f in LONG_MODELS.items():
        ae8[m].append(np.abs(y[a:b] - np.asarray(f(a, H8), float)))
by_h8 = pd.DataFrame({m: np.mean(v, axis=0) for m, v in ae8.items()}, index=range(1, H8 + 1)).T.round(1)
by_h8["Mean"] = by_h8.mean(axis=1).round(1)
print(f"\n=== 2b. MAE by horizon, 8-quarter backtest ({len(folds8)} folds) ===\n", by_h8.to_string())

# ---- 6. simulation backtest by fold ----
sim_tab, sim_vals = None, {}
if "Simulation" in fold_mae:
    n_post = [max(0, quarters.index(origin[i]) - quarters.index(BREAK)) for i in range(len(folds))]
    sim_tab = pd.DataFrame({"Origin": [origin[i] for i in range(len(folds))], "Post_break_quarters": n_post,
                            "MAE_simulation": fold_mae["Simulation"].values,
                            "MAE_ARIMA": fold_mae["ARIMA(2,2,2)"].values}).round(1)
    sim_tab["Difference"] = (sim_tab["MAE_simulation"] - sim_tab["MAE_ARIMA"]).round(1)
    print("\n=== 6. Simulation vs ARIMA by fold ===\n", sim_tab.to_string(index=False))
    s, ar = sim_tab["MAE_simulation"], sim_tab["MAE_ARIMA"]
    worst = sim_tab.nlargest(4, "Difference")["Origin"].tolist()
    sim_vals["largest gaps at origins"] = ", ".join(sorted(worst))
    sim_vals["MAE simulation, all folds"] = float(round(s.mean(), 1))
    keep = sim_tab["Origin"] != "2021Q1"
    sim_vals["MAE simulation without origin 2021Q1"] = float(round(s[keep].mean(), 1))
    sim_vals["change from excluding 2021Q1 (GWh)"] = float(round(s[keep].mean() - s.mean(), 1))
    for k in (2, 4):
        sel = sim_tab["Post_break_quarters"] >= k
        if sel.any():
            sim_vals[f"MAE simulation, >= {k} post-break quarters ({int(sel.sum())} folds)"] = float(round(s[sel].mean(), 1))
            sim_vals[f"MAE ARIMA, same folds (>= {k})"] = float(round(ar[sel].mean(), 1))
    for k, v in sim_vals.items():
        print(f"  {k}: {v}")
else:
    print("\n=== 6. Simulation not in the forecasts (run 08_simulation.py) ===")


# ---- 7. 2030 extrapolation of the statistical models ----
def annual(path, start_q):
    """Sum a quarterly path per calendar year; start_q = label of its first quarter."""
    yrs = pd.Period(start_q, freq="Q") + np.arange(len(path))
    return pd.Series(np.asarray(path, float), index=[p.year for p in yrs]).groupby(level=0).sum()


h30 = 20                                                # 2026Q1 .. 2030Q4
ext = {}
ar_fit = ARIMA(y, order=(2, 2, 2)).fit()
np.random.seed(42)
ar_sims = np.asarray(ar_fit.simulate(h30, repetitions=5000, anchor="end")).reshape(h30, -1)
ext["ARIMA(2,2,2)"] = (ar_fit.forecast(h30), ar_sims[-4:].sum(0))
ets_fit = best_ets(y)
np.random.seed(42)
ets_sims = np.asarray(ets_fit.simulate(h30, repetitions=5000, anchor="end")).reshape(h30, -1)
ext["ETS"] = (np.asarray(ets_fit.forecast(h30)), ets_sims[-4:].sum(0))
ext["Drift"] = (drift(len(y), h30), None)
rows = []
for m, (path, sims30) in ext.items():
    a = annual(path, "2026Q1")
    r = {"Model": m, "TWh_2025_observed": round(y[-4:].sum() / 1000, 2), "TWh_2030": round(a[2030] / 1000, 1)}
    if sims30 is not None:
        r["P10_2030"], r["P90_2030"] = [float(v) for v in np.round(np.percentile(sims30, [10, 90]) / 1000, 1)]
    rows.append(r)
ext_tab = pd.DataFrame(rows)
print("\n=== 7. Extrapolation to 2030 (annual TWh; 80% interval from 5,000 simulated paths) ===\n",
      ext_tab.to_string(index=False))

# ---- figures ----
KEY = [m for m in ["ARIMA(2,2,2)", "ETS", "NBEATSx", "NBEATS", "Chronos-2", "TimesFM 3.0", "Simulation"] if m in by_h.index]


def lines(ax, table, keys, ref="Naive"):
    for i, m in enumerate(keys):
        ax.plot(table.columns, table.loc[m], marker="o", ms=5, lw=2, color=COLORS[i % 8], label=m)
    if ref in table.index:
        ax.plot(table.columns, table.loc[ref], ls="--", lw=1.5, color="#8c8c8c", label=ref)
    ax.grid(axis="y", color="#e6e6e6")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)


fig, ax = plt.subplots(figsize=(9, 4.4))
labels = [origin[i] for i in range(len(folds))]
for i, m in enumerate(KEY):
    ax.plot(labels, fold_mae[m].values, marker="o", ms=4, lw=1.8, color=COLORS[i % 8], label=m)
ax.set_ylabel("MAE of the 4-quarter forecast (GWh)")
ax.set_xlabel("Forecast origin")
ax.tick_params(axis="x", rotation=60)
ax.grid(axis="y", color="#e6e6e6")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figA_mae_by_fold.png", dpi=200)

for name, t in [("point", point), ("by_horizon", by_h), ("by_origin_year", by_year), ("mcs", mcs_tab),
                ("probabilistic", prob), ("by_horizon_8q", by_h8), ("extrapolation_2030", ext_tab)] + \
        ([("simulation_by_fold", sim_tab)] if sim_tab is not None else []):
    t.to_csv(f"accuracy_{name}.csv")

# ---- 8. values for the thesis ----
print("\n" + "=" * 70 + "\nVALUES FOR THE THESIS\n" + "=" * 70)
p = point.set_index("Model")
print("Table 5 (MASE, mean error = observed minus forecast):")
for m in point["Model"]:
    print(f"  {m:22s} MASE {p.loc[m, 'MASE']:.2f}   mean error {p.loc[m, 'Mean_error']:+.1f} GWh")
print("\n5.1 model confidence set (90%):", ", ".join(mcs_tab.index[mcs_tab["In_90%_MCS"]]))
learn = [m for m in ["NBEATSx", "NBEATS", "N-HiTS", "TimesFM 3.0", "Chronos-2"] if m in by_h.index]
print("5.1 MAE one vs four quarters ahead:")
for m in [k for k in ["ARIMA(2,2,2)", "ETS"] if k in by_h.index] + learn:
    print(f"  {m:22s} h1 {by_h.loc[m, 1]:6.1f}   h4 {by_h.loc[m, H]:6.1f}   gap to ARIMA at h4 "
          f"{by_h.loc[m, H] - by_h.loc['ARIMA(2,2,2)', H]:+6.1f}")
print("5.1 ARIMA by origin year:", by_year.loc["ARIMA(2,2,2)"].to_dict())
print(f"5.1 ARIMA 8-quarter backtest, MAE two years ahead: {by_h8.loc['ARIMA(2,2,2)', H8]:.0f} GWh")
print("5.1 coverage of 80% intervals (%):", prob.set_index("Model")["Coverage_80_%"].round(0).to_dict())
if sim_vals:
    print("5.5 simulation:", sim_vals)
print("5.4 extrapolation 2030:", ext_tab.to_dict("records"))
if os.path.exists("12_figure4.py"):                       # Figure 4 from the csv files just written
    runpy.run_path("12_figure4.py", run_name="__main__")
else:
    print("12_figure4.py not found: upload it to draw Figure 4")
print("\nSaved accuracy_*.csv, fig4_mae_by_horizon.png, figA_mae_by_fold.png")
