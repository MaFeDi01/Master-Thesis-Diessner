"""Iteration 1: statistical and neural models in one 17-fold backtest (Tables 5.1, 5.2; Figure 5.1)."""
import json, logging, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import pmdarima as pm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.forecasting.theta import ThetaModel
from neuralforecast.models import NBEATS, NBEATSx, NHITS, LSTM
from common import load_data, make_folds, summary, compare, nf_predict, CAPEX, H, MIN_TRAIN, QUIET

warnings.filterwarnings("ignore")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)

df = load_data()
y, X = df["dc_gwh"].values.astype(float), df[CAPEX].values.astype(float)
folds = make_folds(len(y))
dnf = pd.DataFrame({"unique_id": "ie", "ds": df["ds"], "y": y, **{c: df[c] for c in CAPEX}})
choices = {"auto_arima": [], "ets": []}


def arima(a):
    return ARIMA(y[:a], order=(2, 2, 2)).fit().forecast(H)


def arimax(a):
    return ARIMA(y[:a], order=(2, 2, 2), exog=X[:a]).fit().forecast(H, exog=X[a:a + H])


def auto_arima(a):
    m = pm.auto_arima(y[:a], seasonal=False, test="kpss", max_d=2, max_p=3, max_q=3,
                      information_criterion="aicc", stepwise=False, suppress_warnings=True, error_action="ignore")
    choices["auto_arima"].append(list(m.order))
    return m.predict(n_periods=H)


def ets(a):
    fits = []
    for err in ["add", "mul"]:
        for damped in [False, True]:
            try:
                f = ETSModel(y[:a], error=err, trend="add", damped_trend=damped).fit(disp=False)
                fits.append((f.aicc, f, f"{err[0].upper()},{'Ad' if damped else 'A'},N"))
            except Exception:
                pass
    best = min(fits, key=lambda x: x[0])
    choices["ets"].append(best[2])
    return best[1].forecast(H)


def drift(a):
    return y[a - 1] + (y[a - 1] - y[0]) / (a - 1) * np.arange(1, H + 1)


def naive(a):
    return np.repeat(y[a - 1], H)


def snaive(a):
    return np.array([y[a - 4 + h % 4] for h in range(H)])


def theta(a):
    return ThetaModel(y[:a], period=4, deseasonalize=False).fit().forecast(H).values


def nbeatsx(a):
    model = NBEATSx(h=H, input_size=min(24, a - H), futr_exog_list=CAPEX, max_steps=200, random_seed=1, **QUIET)
    return nf_predict(model, dnf.iloc[:a], dnf.iloc[a:a + H][["unique_id", "ds"] + CAPEX])


def univariate(cls):
    return lambda a: nf_predict(cls(h=H, input_size=min(24, a - H), max_steps=200, random_seed=1, **QUIET),
                                dnf.iloc[:a][["unique_id", "ds", "y"]])


MODELS = {"ARIMA(2,2,2)": arima, "ETS": ets, "Auto-ARIMA": auto_arima, "Drift": drift, "Theta": theta,
          "Naive": naive, "Seasonal naive": snaive, "ARIMAX(2,2,2)": arimax,
          "NBEATSx": nbeatsx, "NBEATS": univariate(NBEATS), "N-HiTS": univariate(NHITS), "LSTM": univariate(LSTM)}

err, fc = {k: [] for k in MODELS}, {k: [] for k in MODELS}
for i, (a, b) in enumerate(folds):
    for k, f in MODELS.items():
        try:
            p = np.asarray(f(a), float)
        except Exception as e:
            print(f"{k}, fold {i + 1}: {e} -> naive fallback")
            p = naive(a)
        fc[k].append(p)
        err[k].append(y[a:b] - p)
    print(f"fold {i + 1}/{len(folds)}")

test_mean = np.mean(np.concatenate([y[a:b] for a, b in folds]))
table = pd.DataFrame([{"Model": k, **summary(err[k], test_mean)} for k in MODELS]).sort_values("MAE").round(1)
print(table.to_string(index=False))
print(f"Mean test consumption: {test_mean:.1f} GWh/quarter")
print("Auto-ARIMA orders:", choices["auto_arima"])
print("ETS:", choices["ets"])

neural = ["NBEATSx", "NBEATS", "N-HiTS", "LSTM"]
pairs = [(k, "ARIMA(2,2,2)") for k in MODELS if k != "ARIMA(2,2,2)"] + [(k, "ETS") for k in neural] + \
        [("NBEATSx", "ARIMAX(2,2,2)"), ("NBEATSx", "N-HiTS"), ("NBEATSx", "Auto-ARIMA")]
rng = np.random.default_rng(42)
dm = pd.DataFrame([{"Comparison": f"{a} - {b}", **compare(err[a], err[b], rng)} for a, b in pairs]).round(3)
print(dm.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
for ax, (k, col) in zip(axes, [("ARIMA(2,2,2)", "#2b6cb0"), ("ETS", "#dd6b20"), ("NBEATSx", "#2f855a")]):
    ax.plot(df["ds"], y, color="black", lw=1.6, label="Observed (CSO)")
    for i, (a, b) in enumerate(folds):
        ax.plot(df["ds"][a - 1:b], np.r_[y[a - 1], fc[k][i]], color=col, lw=0.9, alpha=0.75,
                label="4-quarter forecasts, 17 origins" if i == 0 else None)
    ax.axvline(df["ds"][MIN_TRAIN], color="grey", ls=":", lw=1)
    ax.axvline(pd.Timestamp("2022-01-01"), color="grey", ls="--", lw=0.8)
    ax.text(pd.Timestamp("2022-02-01"), 350, "connection\nrestrictions", fontsize=8, color="grey")
    ax.set_title("ETS, selected in each fold" if k == "ETS" else k)
    ax.set_xlim(pd.Timestamp("2018-01-01"), pd.Timestamp("2026-01-01"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
axes[0].set_ylabel("GWh per quarter")
fig.tight_layout()
fig.savefig("fig5_1_backtest_forecasts.png", dpi=200)

table.to_csv("table5_1_accuracy.csv", index=False)
dm.to_csv("table5_2_significance.csv", index=False)
pd.DataFrame({k: np.concatenate(v) for k, v in err.items()}).to_csv("fold_errors.csv", index=False)
json.dump(choices, open("model_choices.json", "w"))
