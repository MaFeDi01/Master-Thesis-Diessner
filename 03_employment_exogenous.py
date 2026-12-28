"""Robustness: ARIMA with employment in information and communication (NACE J, CSO QLF07)."""
import warnings
import numpy as np, pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from common import load_data, make_folds, summary, compare, CAPEX, H

warnings.filterwarnings("ignore")

df = load_data()
y, emp = df["dc_gwh"].values.astype(float), df[["employment_nace_j"]].values
folds = make_folds(len(y))

print(df[["employment_nace_j"] + CAPEX + ["dc_gwh"]].corr().round(2).to_string())


def forecast(a, exog):
    try:
        if exog:
            return ARIMA(y[:a], order=(2, 2, 2), exog=emp[:a]).fit().forecast(H, exog=emp[a:a + H])
        return ARIMA(y[:a], order=(2, 2, 2)).fit().forecast(H)
    except Exception:
        return np.repeat(y[a - 1], H)


err = {"ARIMA": [y[a:b] - forecast(a, False) for a, b in folds],
       "ARIMAX (NACE J)": [y[a:b] - forecast(a, True) for a, b in folds]}
res = pd.DataFrame([{"Model": k, **summary(v)} for k, v in err.items()]).round(1)
print(res.to_string(index=False))
print(f"Change in MAE: {(res.MAE[1] / res.MAE[0] - 1) * 100:+.1f}%")
print({k: round(v, 3) for k, v in compare(err["ARIMAX (NACE J)"], err["ARIMA"]).items()})
