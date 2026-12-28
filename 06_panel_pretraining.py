"""Transfer learning: NBEATS pretrained on quarterly national electricity supply of European countries
(Eurostat nrg_cb_em, AIM, Ireland excluded) and applied zero-shot to the Irish series (Table 5.3).
STRICT uses quarters up to 2020Q4 only; FULL uses all quarters."""
import logging, warnings
import json, os
import numpy as np, pandas as pd, requests
from neuralforecast import NeuralForecast
from neuralforecast.models import NBEATS
from common import load_data, make_folds, summary, compare, H

warnings.filterwarnings("ignore")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
INPUT, PRETRAIN_STEPS, SEEDS, MIN_COVERAGE = 16, 1000, range(1, 11), 0.9
URL = ("https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/nrg_cb_em"
       "?format=JSON&lang=en&freq=M&siec=E7000&unit=GWH&nrg_bal=AIM&sinceTimePeriod=2008-01")

y = load_data()["dc_gwh"].values.astype(float)
ie = pd.DataFrame({"unique_id": "ie", "ds": np.arange(1, len(y) + 1), "y": y})
folds = make_folds(len(y))


def parse_jsonstat(js):
    cats = [sorted(js["dimension"][d]["category"]["index"], key=js["dimension"][d]["category"]["index"].get)
            for d in js["id"]]
    rows = []
    for flat, val in js["value"].items():
        pos = np.unravel_index(int(flat), js["size"])
        rows.append({d: cats[i][pos[i]] for i, d in enumerate(js["id"])} | {"value": val})
    return pd.DataFrame(rows)


SNAPSHOT = "data/eurostat_nrg_cb_em.json"            # frozen copy of the panel; delete it to download afresh
if os.path.exists(SNAPSHOT):
    js = json.load(open(SNAPSHOT))
else:
    js = requests.get(URL, timeout=120).json()
    json.dump(js, open(SNAPSHOT, "w"))
m = parse_jsonstat(js)
m = m[(m["geo"].str.len() == 2) & (m["geo"] != "IE")]
m["q"] = pd.PeriodIndex(m["time"], freq="M").asfreq("Q")
q = m.groupby(["geo", "q"])["value"].agg(["sum", "count"]).reset_index()
q = q[q["count"] == 3]
coverage = q.groupby("geo")["q"].nunique() / q["q"].nunique()
q = q[q["geo"].isin(coverage[coverage >= MIN_COVERAGE].index)]


def panel(last=None):
    p = q[q["sum"] > 0] if last is None else q[(q["sum"] > 0) & (q["q"] <= pd.Period(last, freq="Q"))]
    parts = [pd.DataFrame({"unique_id": g, "ds": np.arange(1, len(d) + 1), "y": d["sum"].values})
             for g, d in p.sort_values("q").groupby("geo") if len(d) >= INPUT + H + 4]
    return pd.concat(parts, ignore_index=True)


panels = {"STRICT": panel("2020Q4"), "FULL": panel()}
for k, p in panels.items():
    print(f"{k}: {p['unique_id'].nunique()} countries, {len(p)} quarterly observations")

pretrained = {}
for k, p in panels.items():
    for s in SEEDS:
        nf = NeuralForecast(models=[NBEATS(h=H, input_size=INPUT, max_steps=PRETRAIN_STEPS, scaler_type="robust",
                                           random_seed=s, alias=k)], freq=1)
        nf.fit(df=p, val_size=0)
        pretrained[(k, s)] = nf

err = {"NBEATS": [], "STRICT": [], "FULL": []}
for a, b in folds:
    train = ie.iloc[:a]
    ref = []
    for s in SEEDS:
        nf = NeuralForecast(models=[NBEATS(h=H, input_size=min(24, a - H), max_steps=200, random_seed=s)], freq=1)
        nf.fit(df=train, val_size=0)
        ref.append(nf.predict()["NBEATS"].values[:H])
    err["NBEATS"].append(y[a:b] - np.mean(ref, axis=0))
    for k in ["STRICT", "FULL"]:
        p = np.mean([pretrained[(k, s)].predict(df=train)[k].values[:H] for s in SEEDS], axis=0)
        err[k].append(y[a:b] - p)

print(pd.DataFrame([{"Model": k, **summary(v)} for k, v in err.items()]).round(1).to_string(index=False))
for k in ["STRICT", "FULL"]:
    print(k, "- NBEATS", {n: round(v, 3) for n, v in compare(err[k], err["NBEATS"]).items()})
