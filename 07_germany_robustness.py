"""Robustness on a second country: German monthly grid load (SMARD, filter 410) with the
unemployment rate (Destatis, not seasonally adjusted) as exogenous input. SARIMA vs SARIMAX."""
import time, warnings
import numpy as np, pandas as pd, requests
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.smard.de/home"}
SMARD = "https://www.smard.de/app/chart_data/410/DE"
DESTATIS = "https://www.destatis.de/static/de_/opendata/data/arbeitslosenquote_deutschland_originalwert.csv"
MIN_TRAIN, H, STEP = 60, 12, 12
ORDER, SEASONAL = (2, 1, 2), (1, 1, 1, 12)


def get_json(url, retries=4):
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(1 + 5 * i)
    raise RuntimeError(f"failed: {url}")


rows = []
for ts in get_json(f"{SMARD}/index_month.json")["timestamps"]:
    for t, v in get_json(f"{SMARD}/410_DE_month_{ts}.json")["series"]:
        if v is not None:
            rows.append({"month": pd.to_datetime(t, unit="ms").to_period("M"), "y": v / 1000})
load = pd.DataFrame(rows).drop_duplicates("month")

MONTHS = {m: i + 1 for i, m in enumerate(["januar", "februar", "märz", "april", "mai", "juni", "juli",
                                          "august", "september", "oktober", "november", "dezember"])}


def parse_month(s):
    s = s.strip().strip('"')
    for fmt in ("%d.%m.%Y", "%d/%m/%Y", "%Y-%m-%d", "%Y-%m", "%m.%Y", "%m/%Y"):
        try:
            return pd.to_datetime(s, format=fmt).to_period("M")
        except ValueError:
            pass
    parts = s.lower().replace(".", "").split()
    if len(parts) == 2 and parts[0] in MONTHS and parts[1].isdigit():
        return pd.Period(year=int(parts[1]), month=MONTHS[parts[0]], freq="M")
    return None


def parse_value(s):
    s = s.strip().strip('"').replace("%", "")
    s = s.replace(".", "").replace(",", ".") if s.count(",") == 1 else s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


text = requests.get(DESTATIS, headers=HEADERS, timeout=30).content.decode("utf-8-sig", errors="replace")
unemp = []
for line in filter(str.strip, text.splitlines()):
    for sep in (";", "\t", ","):
        parts = line.split(sep)
        if len(parts) >= 2 and parse_month(parts[0]) and parse_value(parts[1]) is not None:
            unemp.append({"month": parse_month(parts[0]), "u": parse_value(parts[1])})
            break
df = load.merge(pd.DataFrame(unemp).drop_duplicates("month"), on="month").sort_values("month")
y, x = df["y"].values, df[["u"]].values
print(f"N = {len(df)} months, {df.month.iloc[0]} to {df.month.iloc[-1]}")


def fit_forecast(a, exog):
    for enforce in (True, False):
        try:
            fit = SARIMAX(y[:a], exog=x[:a] if exog else None, order=ORDER, seasonal_order=SEASONAL,
                          enforce_stationarity=enforce, enforce_invertibility=enforce).fit(disp=False)
            p = fit.forecast(H, exog=x[a:a + H] if exog else None)
            if np.all(np.isfinite(p)) and np.max(np.abs(p - y[a - 1])) < 50 * np.ptp(y[:a]):
                return p
        except Exception:
            pass
    return None


res = {}
for name, exog in [("SARIMA", False), ("SARIMAX + unemployment", True)]:
    errs = [y[a:a + H] - p for a in range(MIN_TRAIN, len(y) - H + 1, STEP)
            if (p := fit_forecast(a, exog)) is not None]
    res[name] = np.mean([np.mean(np.abs(e)) for e in errs])
    print(f"{name}: MAE = {res[name]:,.1f} GWh ({len(errs)} folds)")
print(f"Change in MAE: {(res['SARIMAX + unemployment'] / res['SARIMA'] - 1) * 100:+.1f}%")
