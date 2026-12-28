"""Shared data, backtest design and significance tests."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

DATA = Path(__file__).parent / "data" / "ireland_quarterly.csv"
CAPEX = ["nvidia_dc_revenue", "msft_capex", "googl_capex", "amzn_capex", "meta_capex"]
H, MIN_TRAIN, STEP = 4, 24, 1


def load_data():
    df = pd.read_csv(DATA)
    df["ds"] = pd.PeriodIndex(df["quarter"], freq="Q").to_timestamp()
    return df


def make_folds(n, min_train=MIN_TRAIN, h=H, step=STEP):
    """Expanding-window rolling origin: list of (train_end, test_end)."""
    return [(a, a + h) for a in range(min_train, n - h + 1, step)]


def fold_mae(errors):
    return np.array([np.mean(np.abs(e)) for e in errors])


def summary(errors, y_test_mean=None):
    e = np.concatenate(errors)
    out = {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean())}
    if y_test_mean is not None:
        out["MAE_pct_of_mean"] = out["MAE"] / y_test_mean * 100
    return out


def dm_fixed_m(err_a, err_b):
    """Diebold-Mariano test with fixed-smoothing asymptotics (Coroneo & Iacone, 2020).
    Loss differential = fold MAE of A minus B; returns (mean difference, statistic, p)."""
    return fixed_m_test(fold_mae(err_a) - fold_mae(err_b))


def fixed_m_test(d):
    """Fixed-m test on a series of loss differentials d."""
    d = np.asarray(d, float)
    T = len(d)
    m = int(np.floor(T ** (1 / 3)))
    dc, t = d - d.mean(), np.arange(1, T + 1)
    periodogram = [abs(np.sum(dc * np.exp(-2j * np.pi * j / T * t))) ** 2 / (2 * np.pi * T)
                   for j in range(1, m + 1)]
    s = np.sqrt(T) * d.mean() / np.sqrt(2 * np.pi / m * np.sum(periodogram))
    return d.mean(), s, 2 * stats.t.sf(abs(s), 2 * m)


def dm_hln(err_a, err_b, h=H):
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold (1997) correction."""
    d = fold_mae(err_a) - fold_mae(err_b)
    n, dbar = len(d), d.mean()
    gam = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    lrv = gam[0] + 2 * sum(gam[1:])
    lrv = lrv if lrv > 0 else gam[0]
    s = dbar / np.sqrt(lrv / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return dbar, s, 2 * stats.t.sf(abs(s), n - 1)


def fold_bootstrap_p(err_a, err_b, n_boot=10000, rng=None):
    """Two-sided p-value from resampling folds with replacement."""
    d = fold_mae(err_a) - fold_mae(err_b)
    rng = rng if rng is not None else np.random.default_rng(42)
    bs = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return min(1.0, 2 * min((bs >= 0).mean(), (bs <= 0).mean()))


def compare(err_a, err_b, rng=None):
    dbar, _, p_fm = dm_fixed_m(err_a, err_b)
    return {"dMAE": dbar, "p_fixed_m": p_fm, "p_hln": dm_hln(err_a, err_b)[2],
            "p_bootstrap": fold_bootstrap_p(err_a, err_b, rng=rng)}


def nf_predict(model, train, futr=None, uid=None):
    """Fit a neuralforecast model and return the first H predictions."""
    from neuralforecast import NeuralForecast
    nf = NeuralForecast(models=[model], freq="QS")
    nf.fit(df=train, val_size=0)
    p = nf.predict(futr_df=futr) if futr is not None else nf.predict()
    if "unique_id" not in p.columns:
        p = p.reset_index()
    if uid is not None:
        p = p[p["unique_id"] == uid]
    return p.drop(columns=["unique_id", "ds"]).iloc[:, 0].values[:H]


QUIET = dict(enable_progress_bar=False, enable_model_summary=False, logger=False)
