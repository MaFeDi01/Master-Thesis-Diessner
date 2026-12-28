"""Bagging and data augmentation (Bergmeir et al., 2016): Box-Cox, STL, moving-block bootstrap of the remainder.
Synthetic series are generated from each training window only (Table 5.3)."""
import logging, warnings
import numpy as np, pandas as pd
from scipy import stats
from scipy.special import inv_boxcox
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.arima.model import ARIMA
from neuralforecast.models import NBEATS
from common import load_data, make_folds, summary, compare, nf_predict, H, QUIET

warnings.filterwarnings("ignore")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
B, BLOCK, PERIOD, SEEDS = 100, 8, 4, range(1, 6)

df = load_data()
y, dates = df["dc_gwh"].values.astype(float), df["ds"]
folds = make_folds(len(y))


def bootstrap_series(yt, rng):
    lam = float(np.clip(stats.boxcox_normmax(yt, method="mle"), 0, 1))
    stl = STL(stats.boxcox(yt, lmbda=lam), period=PERIOD, robust=True).fit()
    n, out = len(yt), []
    for _ in range(3 * B):
        pieces = []
        while len(pieces) * BLOCK < n:
            s = rng.integers(0, n - BLOCK + 1)
            pieces.append(stl.resid[s:s + BLOCK])
        yb = inv_boxcox(stl.trend + stl.seasonal + np.concatenate(pieces)[:n], lam)
        if np.all(np.isfinite(yb)) and np.all(yb > 0):
            out.append(yb)
        if len(out) == B:
            break
    return out


def arima(series):
    try:
        return ARIMA(series, order=(2, 2, 2)).fit().forecast(H)
    except Exception:
        return None


def nbeats_ensemble(train, a):
    return np.mean([nf_predict(NBEATS(h=H, input_size=min(24, a - H), max_steps=200, random_seed=s, **QUIET),
                               train, uid="orig") for s in SEEDS], axis=0)


err = {k: [] for k in ["ARIMA", "ARIMA bagged", "NBEATS", "NBEATS augmented"]}
for i, (a, b) in enumerate(folds):
    boots = bootstrap_series(y[:a], np.random.default_rng(1000 + i))
    base = arima(y[:a])
    bagged = np.mean([f for f in map(arima, boots) if f is not None], axis=0)
    orig = pd.DataFrame({"unique_id": "orig", "ds": dates[:a], "y": y[:a]})
    aug = pd.concat([orig] + [pd.DataFrame({"unique_id": f"b{j}", "ds": dates[:a], "y": s})
                              for j, s in enumerate(boots)])
    for k, p in [("ARIMA", base), ("ARIMA bagged", bagged),
                 ("NBEATS", nbeats_ensemble(orig, a)), ("NBEATS augmented", nbeats_ensemble(aug, a))]:
        err[k].append(y[a:b] - p)
    print(f"fold {i + 1}/{len(folds)}")

print(pd.DataFrame([{"Model": k, **summary(v)} for k, v in err.items()]).round(1).to_string(index=False))
rng = np.random.default_rng(42)
for a_, b_ in [("NBEATS augmented", "NBEATS"), ("NBEATS augmented", "ARIMA"), ("ARIMA bagged", "ARIMA")]:
    print(a_, "-", b_, {k: round(v, 3) for k, v in compare(err[a_], err[b_], rng).items()})
