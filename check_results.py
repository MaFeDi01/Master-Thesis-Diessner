"""Check that a fresh run reproduces the values reported in the thesis.

Run after the scripts (at least 08_simulation.py):  python check_results.py
Each value is compared at the precision the thesis reports it (e.g. 10.40 -> two decimals).
Simulation results (08, 13) must match exactly; neural and foundation-model results (01, 09)
may differ in the last digit across hardware and package versions and are flagged, not failed.
Exit code 1 if any exact check fails.
"""
import os
import sys
import pandas as pd

EXACT, FLEXIBLE = "exact", "may vary"
rows = []


def check(label, value, expected, decimals, kind=EXACT, scale=1.0):
    got = round(float(value) * scale, decimals)
    ok = abs(got - expected) < 10 ** (-decimals) / 2 + 1e-12
    rows.append((kind, label, expected, got, "ok" if ok else ("DIFFERS" if kind == EXACT else "differs")))


def load(name, **kw):
    if not os.path.exists(name):
        rows.append(("missing", name, "", "", "run the script that writes it"))
        return None
    return pd.read_csv(name, **kw)


# ---- Table 10: scenarios in 2030 (08) ----
sc = load("sim_scenarios_2030.csv")
if sc is not None:
    s = sc.set_index("Scenario")
    for name, p50 in [("S0 Counterfactual", 9.25), ("S1 Restrictive", 9.47), ("S2 Base", 10.40), ("S3 Open", 11.98)]:
        check(f"Table 10, {name}, median TWh", s.loc[name, "P50"], p50, 2)
    check("Table 10, S2 P10 TWh", s.loc["S2 Base", "P10"], 9.87, 2)
    check("Table 10, S2 P90 TWh", s.loc["S2 Base", "P90"], 11.05, 2)
    for name, eff in [("S1 Restrictive", 0.19), ("S2 Base", 1.14), ("S3 Open", 2.75)]:
        check(f"Table 10, {name}, effect TWh", s.loc[name, "effect_P50"], eff, 2)
    check("Table 10, S2 P(>10 TWh) %", s.loc["S2 Base", "P_gt_10"], 82, 0, scale=100)
    check("Table 10, S3 P(>12 TWh) %", s.loc["S3 Open", "P_gt_12"], 49, 0, scale=100)

# ---- Table 13: system outputs (08) ----
so = load("sim_system_outputs_2030.csv")
if so is not None:
    t = so.set_index(["Scenario", "80% rule"])
    for name, share, load_mw in [("S0 Counterfactual", 24.8, 1056), ("S1 Restrictive", 25.3, 1081),
                                 ("S2 Base", 27.1, 1188), ("S3 Open", 30.0, 1368)]:
        check(f"Table 13, {name}, share of national demand %", t.loc[(name, "none"), "DC_share_pct"], share, 1)
        check(f"Table 13, {name}, average load MW", t.loc[(name, "none"), "avg_load_MW"], load_mw, 0)
    for name, co2_a, co2_b in [("S1 Restrictive", 0.08, 0.07), ("S2 Base", 0.50, 0.31), ("S3 Open", 1.21, 0.45)]:
        check(f"Table 13, {name}, extra CO2 rule as in 2030 Mt", t.loc[(name, "CRU scope 2030"), "extra_CO2_vs_S0_Mt"], co2_a, 2)
        check(f"Table 13, {name}, extra CO2 rule in full Mt", t.loc[(name, "full (potential)"), "extra_CO2_vs_S0_Mt"], co2_b, 2)

# ---- Table 15: decision relevance (08) ----
dr = load("sim_decision_relevance.csv")
if dr is not None:
    r = dr.set_index(["from", "to", "instrument"])
    rv = "Renewable volume (TWh)"
    check("Table 15, renewable volume S2 TWh", r.loc[("S1 Restrictive", "S2 Base", rv), "median_B"], 0.44, 2)
    check("Table 15, renewable volume S3 TWh", r.loc[("S2 Base", "S3 Open", rv), "median_B"], 1.72, 2)
    check("Table 15, load S1->S2 draws >5% %", r.loc[("S1 Restrictive", "S2 Base", "Average load (MW)"), "P_gt_5pct"], 85, 0, scale=100)
    check("Table 15, load S1->S2 draws >10% %", r.loc[("S1 Restrictive", "S2 Base", "Average load (MW)"), "P_gt_10pct"], 49, 0, scale=100)

# ---- Table C6, C8, survey impact, B.4 (08) ----
sm = load("sim_structural_margin.csv")
if sm is not None:
    for i, (a, b) in enumerate([(0.50, 0.31), (0.33, 0.20), (0.16, 0.10)]):
        check(f"Table C6, row {i + 1}, rule as in 2030 Mt", sm.iloc[i, 2], a, 2)
        check(f"Table C6, row {i + 1}, rule in full Mt", sm.iloc[i, 3], b, 2)
cv = load("sim_cost_view.csv", index_col=0)
if cv is not None:
    for name, b25, b23 in [("S0 Counterfactual", 1.66, 2.12), ("S1 Restrictive", 1.69, 2.17),
                           ("S2 Base", 1.86, 2.38), ("S3 Open", 2.14, 2.74)]:
        check(f"Table C8, {name}, bill at 2025 price bn EUR", cv.loc[name].iloc[0], b25, 2)
        check(f"Table C8, {name}, bill at 2023 price bn EUR", cv.loc[name].iloc[1], b23, 2)
si = load("sim_survey_impact.csv", index_col=0)
if si is not None:
    check("Section 5.7, S2 with literature inputs TWh", si.loc["TWh_2030"].iloc[0], 10.51, 2)
    check("Section 5.7, leave-one-out low TWh", si.loc["TWh_2030"].iloc[3], 10.32, 2)
    check("Section 5.7, leave-one-out high TWh", si.loc["TWh_2030"].iloc[4], 10.51, 2)
pw = load("sim_policy_weighted.csv", index_col=0)
if pw is not None:
    check("Table B3, weighted median TWh", pw.loc["consumption median (TWh)"].iloc[1], 10.52, 2)
    check("Table B3, weighted P10 TWh", pw.loc["consumption P10 (TWh)"].iloc[1], 9.28, 2)
    check("Table B3, weighted P90 TWh", pw.loc["consumption P90 (TWh)"].iloc[1], 12.40, 2)

# ---- Table 8 and Table 9: calibration and backtest (08) ----
ca = load("sim_calibration.csv")
if ca is not None:
    c = ca.set_index("Parameter")
    for p, v, d in [("C0", 163.5, 1), ("a0", 8.51, 2), ("a_post", 23.13, 2), ("tau", 6.98, 2), ("Umax", 0.881, 3)]:
        check(f"Table 8, {p} least squares", c.loc[p, "LSQ"], v, d)
    check("Table 8, tau posterior median", c.loc["tau", "Post_median"], 7.5, 1)
bt = load("sim_backtest_folds.csv")
if bt is not None:
    check("Table 9, MAE simulation GWh", bt["MAE_sim"].mean(), 92.4, 1)
    check("Table 9, MAE ARIMA GWh", bt["MAE_arima"].mean(), 51.3, 1)

# ---- Table 5: benchmark (01 and 09) ----
acc = load("table5_1_accuracy.csv")
if acc is not None:
    a = acc.set_index("Model")
    for m, v, kind in [("ARIMA(2,2,2)", 51.3, EXACT), ("ETS", 52.7, EXACT), ("Auto-ARIMA", 63.1, EXACT),
                       ("Drift", 66.9, EXACT), ("Theta", 103.8, EXACT), ("ARIMAX(2,2,2)", 91.1, EXACT),
                       ("NBEATSx", 60.4, FLEXIBLE), ("NBEATS", 78.8, FLEXIBLE), ("N-HiTS", 80.4, FLEXIBLE),
                       ("LSTM", 264.6, FLEXIBLE)]:
        check(f"Table 5, {m}, MAE GWh", a.loc[m, "MAE"], v, 1, kind)
fm = load("table_foundation_models.csv")
if fm is not None:
    f = fm.set_index(fm.columns[0])
    for m, v in [("Chronos-2", 84.6), ("Chronos-2 + CapEx", 91.0), ("TimesFM 3.0", 62.9), ("TimesFM 3.0 + CapEx", 108.2)]:
        if m in f.index:
            check(f"Table 5, {m}, MAE GWh", f.loc[m, "MAE"], v, 1, FLEXIBLE)

out = pd.DataFrame(rows, columns=["check", "value", "thesis", "this run", "result"])
pd.set_option("display.width", 200)
print(out.to_string(index=False))
failed = (out["result"] == "DIFFERS").sum()
print(f"\n{(out['result'] == 'ok').sum()} ok, {failed} exact checks differ, "
      f"{(out['result'] == 'differs').sum()} hardware-dependent values differ, {(out['check'] == 'missing').sum()} files missing")
sys.exit(1 if failed else 0)
