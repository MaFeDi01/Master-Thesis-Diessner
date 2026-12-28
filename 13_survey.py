"""13_survey.py - Expert survey: validation, conversion into model units and pooling (Section 4.4, Appendix A.5).

Input : data/survey_responses.xlsx (Microsoft Forms export, "Open in Excel") or .csv with the same columns.
Output: survey_estimates.csv  valid estimates per expert and input, in model units
        survey_summary.csv    per input: n valid, pooled median and 90% range, literature range, used yes/no
        survey_policy.csv     median likelihood per policy change and whether it triggers an extra scenario
        survey_drivers.csv    share of experts selecting each driver
        survey_participants.csv, survey_descriptive.csv, survey_loo.csv   tables for Section 5.7
        survey_tables.docx    the same tables, ready to paste into Word (08 adds the model-impact table)
Used by 08_simulation.py through pooled_draws(), SURVEY_USED and write_docx().

Rules fixed before the survey was sent (Section 4.4):
  - an estimate is valid only if low, high and best guess are all given and low <= best <= high;
  - an input is replaced by the pooled expert distribution only with at least MIN_VALID valid estimates;
  - each estimate is a triangular distribution (mode = best guess), pooled with equal weights (O'Hagan, 2019, p. 72);
  - a policy change is treated as relevant if at least MIN_VALID experts rate it and its median likelihood is at
    least 25%; relevant changes weight the existing scenarios they correspond to (POLICY_MAP), they do not create
    new model runs; private wires are not represented in the model and are reported as a limitation;
  - only responses with consent completed before CUTOFF are used; names and e-mail addresses are dropped;
  - water: the form asks for all on-site water per kWh, the model's literature range covers public supply only,
    so the expert value is reported next to it (role "check") and does not replace it;
  - sectors and experience groups with fewer than MIN_CELL responses are merged into "Other" (anonymity).
With few experts, results are reported as median and range (no significance tests, no means of categories);
stability is shown by leaving out one expert at a time.

Run "python 13_survey.py --demo" to test the pipeline with made-up answers.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MIN_VALID, POLICY_THRESHOLD = 4, 0.25
CUTOFF = pd.Timestamp("2026-12-18")   # responses completed on or after this date are not used
MIN_CELL = 3          # smallest group shown on its own in the participants table
INVITED = 42          # number of experts invited (contact sheet); set it to report the response rate
DATA = Path(__file__).parent / "data"

# Layout of the Microsoft Forms export (columns A-AF): A Id, B Start, C Completion, D Email, E Name, F consent,
# G sector, H years, then six blocks of Low / High / Best guess (I-Z), four policy questions (AA-AD),
# the three drivers (AE) and the missing driver (AF). Columns are matched by position, because Forms names the
# estimate columns only "Low (%)", "High (%)", ... without the question they belong to.
COL_SECTOR, COL_YEARS, COL_FIRST_ESTIMATE, COL_POLICY, COL_DRIVERS, COL_MISSING = 6, 7, 8, 26, 30, 31

# Six estimates in the order of the form: conversion into model units, the literature range used without
# survey data, whether the input replaces a model range or only checks it, and a warning test on the raw answer
# that points to a misunderstood question (flagged and reported, never removed).
RAW_UNIT = {"share": "% of pipeline", "add26": "MW in 2026", "tau": "months to half load", "Umax": "% of IT capacity",
            "eta": "% OCGT", "water": "L/kWh"}
INPUTS = {
    "share":   dict(words="Contracted capacity", unit="share of pipeline (0-1)", conv=lambda v: v / 100,
                    lit=(0.40, 0.70), role="replace",    # S2 range
                    warn=lambda b: b > 90 or abs(b - 40) < 1.5,
                    why="share of all contracted capacity instead of the unused part?"),
    "add26":   dict(words="New capacity in 2026", unit="MW per quarter in 2026", conv=lambda v: v / 4,
                    lit=None, role="replace",            # literature: 50-100% of a_post (S2)
                    warn=lambda b: b > 300, why="MVA, connection capacity or whole pipeline instead of IT MW in 2026?"),
    "tau":     dict(words="Ramp-up", unit="quarters", conv=lambda v: v / 3 / np.log(2),
                    lit=(4.0, 10.5), role="check",       # posterior 90% interval
                    warn=lambda b: b > 36, why="time to full load instead of half load?"),
    "Umax":    dict(words="IT utilisation", unit="share (0-1)", conv=lambda v: v / 100,
                    lit=(0.78, 0.99), role="check",      # posterior 90% interval; experts refer to nameplate capacity
                    warn=lambda b: b < 30, why="share of total grid capacity instead of IT load?"),
    "eta":     dict(words="Gas technology", unit="marginal gas efficiency (0-1)",
                    conv=lambda p: 1 / ((p / 100) / 0.385 + (1 - p / 100) / 0.56),
                    lit=(0.40, 0.55), role="replace",    # OCGT 38.5%, CCGT 56% (Seebregts, 2010)
                    warn=lambda b: b in (0, 100), why="read as 'gas yes or no'?"),
    "water":   dict(words="Water use", unit="ML per TWh", conv=lambda v: v * 1000,
                    lit=None, role="check",              # on-site water; literature: 2.3-5.6 ML/day of public supply only
                    warn=lambda b: b > 1.5, why="water for power generation included, or m3 instead of litres?"),
}
POLICY_MAP = {"relaxed_GDA": "S3 Open", "tightened": "S1 Restrictive", "rule_weakened": "80% rule: none",
              "private_wires": "not modelled (limitation)"}
POLICIES = {"relaxed_GDA": "Greater Dublin Area", "tightened": "tightened further",
            "rule_weakened": "80% renewable-matching", "private_wires": "outside the public grid"}
DRIVERS = ["Share of contracted connection capacity actually energised", "Ramp-up speed of newly connected sites",
           "Utilisation of existing sites", "Efficiency gains (cooling, PUE, hardware)", "Growth of AI workloads",
           "On-site generation and renewable requirements", "Electricity prices and other operating costs"]


def load(path=None):
    """Read the Forms export; returns the raw data frame."""
    path = Path(path) if path else next((DATA / f for f in ("survey_responses.xlsx", "survey_responses.csv")
                                         if (DATA / f).exists()), None)
    if path is None:
        return None
    df = pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if str(c).strip().lower() == "last modified time"])  # newer exports
    return clean(df)


def clean(df):
    """Keep responses with consent completed before CUTOFF; drop names and e-mail addresses (columns D and E)."""
    consent = df.iloc[:, 5].astype(str).str.strip().str.lower().str.startswith("yes")
    done = pd.to_datetime(df.iloc[:, 2], errors="coerce", format="mixed", dayfirst=False)
    late = done >= CUTOFF                                  # rows without a date (demo) are kept
    if late.sum():
        print(f"{late.sum()} response(s) completed on or after {CUTOFF:%d %b %Y} are not used.")
    df = df[consent & ~late].copy()
    for c in df.columns[3:5]:
        df[c] = pd.Series([None] * len(df), dtype=object, index=df.index)
    return df.reset_index(drop=True)


def _cols(df, key):
    """The Low, High and Best guess columns of one estimate, by position in the export (I-Z)."""
    first = COL_FIRST_ESTIMATE + 3 * list(INPUTS).index(key)
    return tuple(df.columns[first:first + 3])                # Forms order: Low, High, Best guess


def valid_estimates(df):
    """One row per expert and input with a valid estimate, converted into model units."""
    rows = []
    sector = df.columns[COL_SECTOR]
    for key, spec in INPUTS.items():
        lo_c, hi_c, be_c = _cols(df, key)
        for i, r in df.iterrows():
            v = pd.to_numeric(pd.Series([r[lo_c], r[be_c], r[hi_c]]), errors="coerce").values
            if np.isnan(v).any() or not (v[0] <= v[1] <= v[2]):
                continue
            lo, mode, hi = sorted(spec["conv"](x) for x in v)   # eta falls with p, so re-sort after conversion
            flag = spec["why"] if spec["warn"](v[1]) else ""
            rows.append(dict(expert=i, input=key, low=lo, mode=mode, high=hi,
                             sector=str(r[sector]).strip(), warning=flag))
    return pd.DataFrame(rows, columns=["expert", "input", "low", "mode", "high", "sector", "warning"])


def pooled_draws(est, key, n, rng):
    """Equal-weight linear pool of triangular distributions: pick an expert at random, then draw from his triangle."""
    e = est[est.input == key]
    pick = e.iloc[rng.integers(0, len(e), n)]
    lo, mo, hi = pick["low"].values, pick["mode"].values, pick["high"].values
    hi = np.where(hi > lo, hi, lo + 1e-9)                      # degenerate triangle (low = high)
    return rng.triangular(lo, np.clip(mo, lo, hi), hi)


def policy_table(df):
    out = []
    for j, key in enumerate(POLICIES):
        col = df.columns[COL_POLICY + j]
        p = pd.to_numeric(df[col], errors="coerce").dropna() / 10          # 0-10 scale -> probability
        out.append(dict(policy=key, corresponds_to=POLICY_MAP[key], n=len(p), median=p.median(), min=p.min(),
                        max=p.max(), relevant=len(p) >= MIN_VALID and p.median() >= POLICY_THRESHOLD))
    return pd.DataFrame(out)


def driver_table(df):
    col = df.columns[COL_DRIVERS]
    picks = df[col].dropna().astype(str).str.split(";")
    n = len(picks)
    share = {d: picks.apply(lambda s: d in [x.strip() for x in s]).sum() / max(n, 1) for d in DRIVERS}
    return pd.DataFrame({"driver": share.keys(), "share_selecting": share.values()}).sort_values(
        "share_selecting", ascending=False)


def participants(df):
    """Table 1 of Section 5.7: counts and shares by sector and experience (frequencies, not means of codes)."""
    rows = [dict(group="Responses", category="total", n=len(df),
                 pct=100 * len(df) / INVITED if INVITED else np.nan)]   # pct here = response rate
    for name, col in (("Sector", COL_SECTOR), ("Experience", COL_YEARS)):
        vc = df.iloc[:, col].astype(str).str.strip().value_counts()
        small = vc[vc < MIN_CELL]
        if len(small) > 1 or (len(small) == 1 and len(vc) > 1):        # merge small groups, never one group alone
            vc = pd.concat([vc[vc >= MIN_CELL], pd.Series({f"Other (groups < {MIN_CELL})": small.sum()})])
        rows += [dict(group=name, category=c, n=k, pct=100 * k / len(df)) for c, k in vc.items()]
    return pd.DataFrame(rows)


def descriptive(df, est):
    """Table 2: best guesses in the units of the form, valid n, spread across experts and position to the literature."""
    out = []
    for key, spec in INPUTS.items():
        e = est[est.input == key]
        best = pd.to_numeric(df.loc[e.expert, _cols(df, key)[2]], errors="coerce")
        lit = spec["lit"]
        outside = int(((e["mode"] < lit[0]) | (e["mode"] > lit[1])).sum()) if lit and len(e) else np.nan
        out.append(dict(input=key, unit_form=RAW_UNIT[key], answered=int(df[list(_cols(df, key))].notna().any(axis=1).sum()),
                        n_valid=len(e), best_min=best.min(), best_median=best.median(), best_max=best.max(),
                        n_outside_literature=outside, n_flagged=int((e.warning != "").sum())))
    return pd.DataFrame(out)


def leave_one_out(est, rng, n=20000):
    """Stability with few experts: pooled median with all experts and its range when each expert is left out.
    Computed only where the input would still meet the minimum after dropping one expert."""
    out = []
    for key in INPUTS:
        e = est[est.input == key]
        if len(e) < MIN_VALID + 1:
            out.append(dict(input=key, n_valid=len(e), median_all=np.nan, loo_min=np.nan, loo_max=np.nan))
            continue
        meds = [np.median(pooled_draws(e[e.expert != x], key, n, rng)) for x in e.expert]
        out.append(dict(input=key, n_valid=len(e), median_all=np.median(pooled_draws(e, key, n, rng)),
                        loo_min=min(meds), loo_max=max(meds)))
    return pd.DataFrame(out)


def write_docx(tables, path="survey_tables.docx"):
    """Write each table (title -> DataFrame) into one Word file; numbers rounded for the thesis."""
    from docx import Document
    doc = Document()
    for title, t in tables.items():
        doc.add_paragraph(title, style="Heading 2")
        t = t.copy()
        for c in t.select_dtypes("number"):
            t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:,.2f}".rstrip("0").rstrip("."))
        tab = doc.add_table(rows=1, cols=len(t.columns), style="Table Grid")
        for cell, c in zip(tab.rows[0].cells, t.columns):
            cell.text = str(c)
        for row in t.astype(str).replace({"nan": "", "None": ""}).values:
            for cell, v in zip(tab.add_row().cells, row):
                cell.text = v
    doc.save(path)


def summary(est, rng):
    out = []
    for key, spec in INPUTS.items():
        n = (est.input == key).sum()
        used = n >= MIN_VALID and spec["role"] == "replace"
        q = np.percentile(pooled_draws(est, key, 20000, rng), [5, 50, 95]) if n else [np.nan] * 3
        # p05 / p95: 90% range of the pooled distribution in model units
        out.append(dict(input=key, unit=spec["unit"], n_valid=n, p05=q[0], median=q[1], p95=q[2],
                        literature=spec["lit"], role=spec["role"], used_in_simulation=used))
    return pd.DataFrame(out)


def demo_frame(n=6, seed=3):
    """Made-up answers in the column layout of the Forms export (A-AF), to test the pipeline only."""
    r = np.random.default_rng(seed)
    cols = {c: [None] * n for c in ["Id", "Start time", "Completion time", "Email", "Name"]}
    cols["Consent"] = ["Yes"] * n
    cols["Sector"] = r.choice(["Academia or research", "Regulator or government",
                               "Data-centre operator or facilities staff"], n)
    cols["Years"] = r.choice(["Less than 3 years", "3 - 10 years", "more than 10 years"], n)
    for j, (a, b) in enumerate([(30, 70), (40, 200), (9, 24), (60, 90), (20, 70), (0.1, 1.0)]):
        lo, hi = r.uniform(a, (a + b) / 2, n), r.uniform((a + b) / 2, b, n)
        cols[f"Low {j}"], cols[f"High {j}"], cols[f"Best {j}"] = lo, hi, r.uniform(lo, hi)
    for key in POLICIES:
        cols[key] = r.integers(0, 11, n)
    cols["Drivers"] = [";".join(r.choice(DRIVERS, 3, replace=False)) + ";" for _ in range(n)]
    cols["Missing driver"] = [None] * n
    df = pd.DataFrame(cols)
    df.iloc[0, COL_FIRST_ESTIMATE] = np.nan                   # one incomplete block, to test the validity rule
    return clean(df)


def run(df, seed=42):
    rng = np.random.default_rng(seed)
    est = valid_estimates(df)
    est.drop(columns="sector").to_csv("survey_estimates.csv", index=False)   # no sector per expert (anonymity)
    summ, pol, drv = summary(est, rng), policy_table(df), driver_table(df)
    part, desc, loo = participants(df), descriptive(df, est), leave_one_out(est, rng)
    for name, t in (("summary", summ), ("policy", pol), ("drivers", drv), ("participants", part),
                    ("descriptive", desc), ("loo", loo)):
        t.to_csv(f"survey_{name}.csv", index=False)
    write_docx({"Table 5.x Participants (pct of responses; total row: response rate)": part,
                "Table 5.x Expert estimates in the units of the form": desc,
                "Table 5.x Pooled estimates in model units (90% range)": summ.drop(columns="literature"),
                "Table 5.x Stability: pooled median leaving out one expert": loo,
                "Table 5.x Policy changes (probability 0-1)": pol,
                "Table 5.x Drivers selected (share of experts)": drv})
    print(part.round(1).to_string(index=False), "\n")
    print(desc.to_string(index=False), "\n")
    flagged = est[est.warning != ""]
    if len(flagged):
        print("Possible misunderstandings (kept, but report them):")
        print(flagged[["expert", "input", "mode", "warning"]].to_string(index=False), "\n")
    print(summ.round(3).to_string(index=False), "\n")
    print(pol.round(2).to_string(index=False), "\n")
    print(drv.round(2).to_string(index=False), "\n")
    print(loo.round(3).to_string(index=False))
    return est, summ


# Loaded by 08_simulation.py: the valid estimates and the inputs that replace their literature range.
_df = load()
SURVEY_EST = valid_estimates(_df) if _df is not None else pd.DataFrame(columns=["input"])
SURVEY_USED = {k for k, s in INPUTS.items()
               if s["role"] == "replace" and (SURVEY_EST.input == k).sum() >= MIN_VALID}

if __name__ == "__main__":
    if "--demo" in sys.argv:
        print("DEMO with made-up answers - not for the thesis\n")
        run(demo_frame())
    elif _df is None:
        print("No data/survey_responses.xlsx yet. Export the responses from Microsoft Forms or run with --demo.")
    else:
        run(_df)
