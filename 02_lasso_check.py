"""Robustness: Lasso autoregression with and without the five CapEx inputs."""
import warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
from common import load_data, make_folds, summary, compare, CAPEX, H

warnings.filterwarnings("ignore")
P = 4  # autoregressive lags

df = load_data()
y, X = df["dc_gwh"].values.astype(float), df[CAPEX].values.astype(float)
folds = make_folds(len(y))


def features(y, x):
    rows = [list(y[t - P:t][::-1]) + (list(x[t]) if x is not None else []) for t in range(P, len(y))]
    return np.array(rows), y[P:]


def lasso_forecast(a, use_exog):
    x_tr = X[:a] if use_exog else None
    F, target = features(y[:a], x_tr)
    sx, sy = StandardScaler().fit(F), StandardScaler().fit(target.reshape(-1, 1))
    model = LassoCV(cv=min(3, max(2, len(F) // 4)), max_iter=20000, random_state=42)
    model.fit(sx.transform(F), sy.transform(target.reshape(-1, 1)).ravel())
    history, out = list(y[:a][-P:]), []
    for h in range(H):
        row = list(np.array(history[-P:])[::-1]) + (list(X[a + h]) if use_exog else [])
        pred = sy.inverse_transform([[model.predict(sx.transform([row]))[0]]])[0, 0]
        out.append(pred)
        history.append(pred)
    return np.array(out), model.coef_


err = {"Lasso-AR": [], "Lasso-ARX": []}
coefs = []
for a, b in folds:
    p_ar, _ = lasso_forecast(a, False)
    p_arx, c = lasso_forecast(a, True)
    err["Lasso-AR"].append(y[a:b] - p_ar)
    err["Lasso-ARX"].append(y[a:b] - p_arx)
    coefs.append(c[P:])

print(pd.DataFrame([{"Model": k, **summary(v)} for k, v in err.items()]).round(1).to_string(index=False))
zero = (np.abs(np.array(coefs)) < 1e-6)
print(f"CapEx coefficients shrunk to zero: {zero.sum()} of {zero.size}")
print(pd.Series(zero.sum(0), index=CAPEX).to_string())
print({k: round(v, 3) for k, v in compare(err["Lasso-ARX"], err["Lasso-AR"]).items()})
