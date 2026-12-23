"""Robustness: Irish non-household electricity price (Eurostat nrg_pc_205, excl. taxes) as exogenous input.
Bands IF (70-150 GWh/year, main) and IE (20-70 GWh/year); semi-annual values held for both quarters.
The _lag4 variants use only prices known at the forecast origin."""
import logging, warnings
import numpy as np, pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from neuralforecast.models import NBEATS, NBEATSx
from common import load_data, make_folds, summary, compare, nf_predict, H, QUIET

warnings.filterwarnings("ignore")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)

df = load_data()
y = df["dc_gwh"].values.astype(float)
folds = make_folds(len(y))
dnf = pd.DataFrame({"unique_id": "ie", "ds": df["ds"], "y": y,
                    "price_if": df["price_if"], "price_ie": df["price_ie"]})
for c in ["price_if", "price_ie"]:
    dnf[c + "_lag4"] = dnf[c].shift(4).bfill()
PRICES = ["price_if", "price_ie", "price_if_lag4", "price_ie_lag4"]


def arima(a, exog=None):
    try:
        if exog is None:
            return ARIMA(y[:a], order=(2, 2, 2)).fit().forecast(H)
        x = dnf[[exog]].values
        return ARIMA(y[:a], order=(2, 2, 2), exog=x[:a]).fit().forecast(H, exog=x[a:a + H])
    except Exception:
        return np.repeat(y[a - 1], H)


def nbeats(a, exog=None):
    if exog is None:
        return nf_predict(NBEATS(h=H, input_size=min(24, a - H), max_steps=200, random_seed=1, **QUIET),
                          dnf.iloc[:a][["unique_id", "ds", "y"]])
    return nf_predict(NBEATSx(h=H, input_size=min(24, a - H), futr_exog_list=[exog], max_steps=200, random_seed=1, **QUIET),
                      dnf.iloc[:a][["unique_id", "ds", "y", exog]], dnf.iloc[a:a + H][["unique_id", "ds", exog]])


err = {"ARIMA": [y[a:b] - arima(a) for a, b in folds], "NBEATS": [y[a:b] - nbeats(a) for a, b in folds]}
for v in PRICES:
    err[f"ARIMAX {v}"] = [y[a:b] - arima(a, v) for a, b in folds]
    err[f"NBEATSx {v}"] = [y[a:b] - nbeats(a, v) for a, b in folds]

print(pd.DataFrame([{"Model": k, **summary(v)} for k, v in err.items()]).round(1).to_string(index=False))
rows = []
for v in PRICES:
    rows.append({"Comparison": f"ARIMAX {v} - ARIMA", **compare(err[f"ARIMAX {v}"], err["ARIMA"])})
    rows.append({"Comparison": f"NBEATSx {v} - NBEATS", **compare(err[f"NBEATSx {v}"], err["NBEATS"])})
print(pd.DataFrame(rows).round(3).to_string(index=False))
