"""Zero-shot time-series foundation models in the same 17-fold backtest (extension of Sections 5.1-5.3).

Chronos-2 (Amazon, Oct 2025) and TimesFM 3.0 (Google, Aug 2026), each without and with the five CapEx
inputs as known-future covariates. No fine-tuning: the models only see each training window as context.
Colab (GPU recommended):
    !pip install -q "chronos-forecasting>=2.0" "timesfm[torch]>=3.0" pmdarima
If TimesFM 3 is not found: !pip install -q "timesfm[torch] @ git+https://github.com/google-research/timesfm.git"
"""
import os, warnings
import numpy as np, pandas as pd
import torch
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from common import load_data, make_folds, summary, compare, CAPEX, H

warnings.filterwarnings("ignore")
# Reproducibility: FORCE_CPU=1 runs on the CPU (GPU results may differ in the last digit);
# CHRONOS_REVISION / TIMESFM_REVISION pin the Hugging Face commit of the weights (see README).
DEVICE = "cpu" if os.environ.get("FORCE_CPU") == "1" or not torch.cuda.is_available() else "cuda"
torch.manual_seed(1)


def weights(repo, env):
    """Local snapshot of a model repo at a pinned commit (if set); prints the commit actually used."""
    from huggingface_hub import snapshot_download
    path = snapshot_download(repo, revision=os.environ.get(env))
    print(f"{repo}: commit {os.path.basename(os.path.normpath(path))} ({env} to pin)")
    return path
Q = [0.1, 0.5, 0.9]

df = load_data()
y = df["dc_gwh"].values.astype(float)
folds = make_folds(len(y))
test_mean = np.mean(np.concatenate([y[a:b] for a, b in folds]))


# ---- statistical references (identical to 01_forecasting_benchmark.py) ----
def arima(a):
    return ARIMA(y[:a], order=(2, 2, 2)).fit().forecast(H)


def ets(a):
    fits = []
    for err in ["add", "mul"]:
        for damped in [False, True]:
            try:
                f = ETSModel(y[:a], error=err, trend="add", damped_trend=damped).fit(disp=False)
                fits.append((f.aicc, f))
            except Exception:
                pass
    return min(fits, key=lambda x: x[0])[1].forecast(H)


# ---- Chronos-2 ----
from chronos import Chronos2Pipeline
chronos = Chronos2Pipeline.from_pretrained(weights("amazon/chronos-2", "CHRONOS_REVISION"), device_map=DEVICE)
long = pd.DataFrame({"id": "ie", "timestamp": df["ds"], "target": y, **{c: df[c].astype(float) for c in CAPEX}})


def chronos2(a, covariates):
    cols = ["id", "timestamp", "target"] + (CAPEX if covariates else [])
    ctx = long.iloc[:a][cols]
    fut = long.iloc[a:a + H][["id", "timestamp"] + CAPEX] if covariates else None
    pred = chronos.predict_df(ctx, future_df=fut, prediction_length=H, quantile_levels=Q, freq="QS",
                              id_column="id", timestamp_column="timestamp", target="target")
    return {0.1: pred["0.1"].values[:H], 0.5: pred["predictions"].values[:H], 0.9: pred["0.9"].values[:H]}


# ---- TimesFM 3.0 ----
timesfm_model = None
try:
    from timesfm3 import TimesFM3Forecaster
    try:   # local snapshot at the pinned commit; fall back to the repo id if this loader wants an id
        timesfm_model = TimesFM3Forecaster.from_pretrained(weights("google/timesfm-3.0-pytorch", "TIMESFM_REVISION"), device=DEVICE)
    except Exception:
        timesfm_model = TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device=DEVICE)
except Exception as e:
    print(f"TimesFM 3.0 not available ({e}); see the install note in the header. Continuing without it.")
X = df[CAPEX].values.astype(np.float32).T          # (5, quarters)


def timesfm3(a, covariates):
    out = timesfm_model.predict(y[:a].astype(np.float32), horizon=H,
                                past_future_covariates=X[:, :a + H] if covariates else None,
                                return_quantiles=True, make_positive=True)
    q = np.asarray(out.quantiles)                    # (H, 9): deciles 0.1 ... 0.9
    return {0.1: q[:H, 0], 0.5: np.asarray(out.forecast)[:H], 0.9: q[:H, 8]}


# ---- backtest ----
MODELS = {"ARIMA(2,2,2)": lambda a: {0.5: arima(a)}, "ETS": lambda a: {0.5: ets(a)},
          "Chronos-2": lambda a: chronos2(a, False), "Chronos-2 + CapEx": lambda a: chronos2(a, True)}
if timesfm_model is not None:
    MODELS["TimesFM 3.0"] = lambda a: timesfm3(a, False)
    MODELS["TimesFM 3.0 + CapEx"] = lambda a: timesfm3(a, True)

records = []
err = {k: [] for k in MODELS}
cover = {k: [] for k in MODELS}
width = {k: [] for k in MODELS}
for i, (a, b) in enumerate(folds):
    obs = y[a:b]
    for k, f in MODELS.items():
        p = f(a)
        err[k].append(obs - np.asarray(p[0.5], float))
        for h in range(H):
            records.append({"model": k, "fold": i, "h": h + 1, "actual": obs[h], "q50": float(p[0.5][h]),
                            "q10": float(p[0.1][h]) if 0.1 in p else np.nan,
                            "q90": float(p[0.9][h]) if 0.9 in p else np.nan})
        if 0.1 in p:
            lo, hi = np.asarray(p[0.1], float), np.asarray(p[0.9], float)
            cover[k].append(np.mean((obs >= lo) & (obs <= hi)))
            width[k].append(np.mean(hi - lo))
    print(f"fold {i + 1}/{len(folds)}")

rows = []
for k in MODELS:
    r = {"Model": k, **summary(err[k], test_mean)}
    if cover[k]:
        r["coverage_80"] = np.mean(cover[k])
        r["width_80_GWh"] = np.mean(width[k])
    rows.append(r)
table = pd.DataFrame(rows).sort_values("MAE").round(2)
print(table.to_string(index=False))
print("For comparison (Table 5.1): NBEATSx 61.8, NBEATS 80.7, N-HiTS 83.6, LSTM 268.1 GWh MAE.")

rng = np.random.default_rng(42)
pairs = [(k, "ARIMA(2,2,2)") for k in MODELS if k not in ("ARIMA(2,2,2)", "ETS")] + \
        [(k, "ETS") for k in MODELS if k not in ("ARIMA(2,2,2)", "ETS")] + \
        [(f"{m} + CapEx", m) for m in ("Chronos-2", "TimesFM 3.0") if m in MODELS]
dm = pd.DataFrame([{"Comparison": f"{a} - {b}", **compare(err[a], err[b], rng)} for a, b in pairs]).round(3)
print(dm.to_string(index=False))

table.to_csv("table_foundation_models.csv", index=False)
dm.to_csv("table_foundation_models_significance.csv", index=False)
pd.DataFrame(records).to_csv("foundation_forecasts.csv", index=False)  # used by 10_accuracy_details.py
