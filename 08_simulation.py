"""Iteration 2: calibrated stock-flow simulation of Irish data-centre electricity demand (Sections 5.5-5.8).

Consumption = hours x (C0 * Umax + sum over cohorts of MW * Umax * (1 - exp(-age / tau))).
Additions grow at rate g until 2021 and are constant (a_post) from 2022Q1 after the CRU direction.
Steps: least-squares and Bayesian calibration, 17-fold backtest, 2030 scenarios with a counterfactual (S0)
and common random numbers, system outputs without the 80% additionality rule, within its CRU scope in 2030 and in full,
Spearman/PAWN sensitivity and PRIM scenario discovery.
Inputs marked ASSUMPTION are scenario parameters, not data.

Pipeline accounting (PIPE_MODE, default "net"): the survey and the scenario shares refer to the ~1,440 MVA
contracted but not drawing load in 2024 (1,153 MW). That share already contains the remaining ramp of existing
sites, the 2025 additions in the history and the 2026 additions. "net": new cohorts 2027-29 =
max(share x 1,153 MW - capacity in the model at end-2025 not drawing load in 2024 - 2026 additions, 0).
"gross" (upper variant): share x 1,153 MW added on top, as if the share referred to new sites only."""
import os
# Single-threaded linear algebra: the fold calibrations of the backtest are ill-conditioned before 2023, and
# multi-threaded BLAS changes their least-squares optimum by rounding (simulation MAE 92.4 vs 96.1 GWh).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import least_squares
from statsmodels.tsa.arima.model import ARIMA
from common import load_data, fixed_m_test, H, MIN_TRAIN
import importlib
SV = importlib.import_module("13_survey")   # expert estimates (Section 4.4, Appendix A.5)

warnings.filterwarnings("ignore")
SEED, H_Q = 42, 8760 / 4 / 1000            # MW -> GWh per quarter

df = load_data()
y, quarters = df["dc_gwh"].values.astype(float), list(df["quarter"])
N = len(y)
qidx = quarters.index
# Capacity anchors as installed IT capacity (MW). Host in Ireland/Bitpower report design (connected) power;
# where only design power is published it is converted with the ratio design/IT = 1.32 that the same series
# reports twice (834/630 MW, Nov 2020; 1,400/1,062 MW, Q4 2024).
DESIGN_TO_IT = float(os.environ.get("DESIGN_TO_IT", 1.32))   # Appendix B: 1.20 and 1.45
ANCHORS = {qidx("2019Q2"): 622 / DESIGN_TO_IT,   # 622 MW design, 53 DCs: Host in Ireland & Bitpower, Q2 2019 update (Sep 2019)
           qidx("2020Q1"): 540,                  # IT capacity (708 MW design): Bitpower, 2020 Q1 Update Report
           qidx("2020Q3"): 630,                  # IT capacity (834 MW design, 66 DCs): Host in Ireland, Biannual Report Nov 2020
           qidx("2021Q1"): 900 / DESIGN_TO_IT,   # 900 MW connected power, 70 DCs: Host in Ireland, Biannual Report May 2021, p. 6
           qidx("2023Q2"): 1261 / DESIGN_TO_IT,  # 1,261 MW, 82 DCs, June 2023: Bitpower dashboard, in Oireachtas L&RS (2024), Fig. 4
           qidx("2024Q4"): 1062}                 # IT capacity (1,400 MW design): Bitpower, Ireland Q4 2024 Market Update
# KPMG (2026, p. 41: 1,543 MW IT in 2025) is not used here and serves as the independent check in Section 5.5.
W_ANCHOR, T_POLICY = float(os.environ.get("W_ANCHOR", 1.0)), qidx("2022Q1")   # anchors weighted like a consumption quarter (one definition, Appendix B: 0.5 and 2.0)
DC_2025 = y[-4:].sum() / 1000

NAMES = ["C0", "a0", "g", "a_post", "tau", "Umax"]
X0 = [250, 15, 0.04, 20, 8, 0.8]
LB, UB = np.array([50, 0, -0.05, 0, 1, 0.4]), np.array([800, 100, 0.20, 150, 40, float(os.environ.get("UMAX_UB", 1.0))])   # U_max: facility load per MW of IT capacity; Appendix B: 1.5


def simulate(p, T, future=None, eff_new=1.0):
    C0, a0, g, a_post, tau, Umax = p
    t = np.arange(T)
    A = np.where(t < T_POLICY, a0 * np.exp(g * t), a_post)
    if future is not None:
        A[N:] = future
    ramp = Umax * (1 - np.exp(-(t + 0.5) / tau))
    eff = np.ones(T)
    eff[N:] = eff_new
    return H_Q * (C0 * Umax + np.convolve(A * eff, ramp)[:T]), C0 + np.cumsum(A)


def residuals(p, n, anchors):
    E, C = simulate(p, n)
    return np.r_[(E - y[:n]) / y[:n], [W_ANCHOR * (C[t] - mw) / mw for t, mw in anchors.items() if t < n]]


STARTS = [X0] + list(LB + (UB - LB) * np.random.default_rng(0).uniform(0.1, 0.9, (11, 6)))


def calibrate(n, anchors=ANCHORS):
    """Least squares from 12 fixed starting points; the best fit is kept, so the result
    does not depend on where a single optimisation run happens to stop."""
    f = min((least_squares(residuals, x0, bounds=(LB, UB), args=(n, anchors)) for x0 in STARTS),
            key=lambda r: r.cost)
    s2 = (f.fun ** 2).sum() / (len(f.fun) - len(f.x))
    return f.x, np.linalg.pinv(f.jac.T @ f.jac) * s2, np.sqrt(s2)


# ---- 5.5 Calibration: least squares, then adaptive Metropolis (Haario et al., 2001) ----
p_hat, cov_hat, sig_hat = calibrate(N)
E_fit, C_fit = simulate(p_hat, N)
print(f"In-sample MAE {np.mean(np.abs(E_fit - y)):.1f} GWh, mean abs. deviation {np.mean(np.abs(E_fit - y) / y):.1%}")


def log_post(p):
    if np.any(p < LB) or np.any(p > UB):
        return -np.inf
    return -0.5 * np.sum((residuals(p, N, ANCHORS) / sig_hat) ** 2)


def run_chain(seed, n_iter=20000, burn=8000, thin=4):
    rng, d = np.random.default_rng(seed), len(p_hat)
    prop = (2.38 ** 2 / d) * (cov_hat + 1e-8 * np.eye(d))
    x = np.clip(rng.multivariate_normal(p_hat, cov_hat), LB + 1e-6, UB - 1e-6)
    while not np.isfinite(log_post(x)):
        x = np.clip(rng.multivariate_normal(p_hat, cov_hat), LB + 1e-6, UB - 1e-6)
    lp, out, acc, hist = log_post(x), [], 0, []
    for i in range(n_iter):
        if i == 2000 or (i > 2000 and i % 1000 == 0):
            prop = 0.5 * (2.38 ** 2 / d) * (np.cov(np.array(hist).T) + 1e-8 * np.diag(np.diag(cov_hat)))
        xn = rng.multivariate_normal(x, prop)
        ln = log_post(xn)
        if np.log(rng.uniform()) < ln - lp:
            x, lp = xn, ln
            acc += i >= burn
        hist.append(x)
        if i >= burn and (i - burn) % thin == 0:
            out.append(x.copy())
    return np.array(out), acc / (n_iter - burn)


def r_hat(chains):
    n = chains[0].shape[0]
    W = np.mean([c.var(0, ddof=1) for c in chains], 0)
    B = n * np.array([c.mean(0) for c in chains]).var(0, ddof=1)
    return np.sqrt(((n - 1) / n * W + B / n) / W)


chains = [run_chain(SEED + k) for k in range(4)]
post = np.vstack([c[0] for c in chains])
calib = pd.DataFrame({"Parameter": NAMES, "LSQ": p_hat, "LSQ_SE": np.sqrt(np.diag(cov_hat)),
                      "Post_median": np.median(post, 0), "Post_P5": np.percentile(post, 5, 0),
                      "Post_P95": np.percentile(post, 95, 0), "R_hat": r_hat([c[0] for c in chains])})
print("Acceptance rates:", [round(c[1], 2) for c in chains])
print(calib.round(3).to_string(index=False))
C_post = np.array([simulate(p, N)[1][-1] for p in post])
U_post = y[-1] / (H_Q * C_post)
print(f"2025Q4 IT capacity: LSQ {C_fit[-1]:,.0f} MW, posterior median {np.median(C_post):,.0f} MW "
      f"[90%: {np.percentile(C_post, 5):,.0f}-{np.percentile(C_post, 95):,.0f}] vs KPMG (2026) 1,543 MW")
print(f"2025Q4 utilisation: LSQ {y[-1] / (H_Q * C_fit[-1]):.1%}, posterior median {np.median(U_post):.1%} "
      f"[90%: {np.percentile(U_post, 5):.1%}-{np.percentile(U_post, 95):.1%}]")
for t_a, mw in ANCHORS.items():
    print(f"  anchor {quarters[t_a]}: {mw:,.0f} MW, model {C_fit[t_a]:,.0f} MW")

# ---- 5.5 Backtest: same 17 folds as Iteration 1 ----
def crps_sample(x, obs):
    x, n = np.sort(x), len(x)
    return np.mean(np.abs(x - obs)) - np.sum((2 * np.arange(1, n + 1) - n - 1) * x) / n ** 2


def crps_normal(mu, sd, obs):
    z = (obs - mu) / sd
    return sd * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


rng_bt, z80 = np.random.default_rng(SEED), stats.norm.ppf(0.9)
rows, PTS = [], []
for te in range(MIN_TRAIN, N - H + 1):
    pf, cf, sf = calibrate(te, {t: v for t, v in ANCHORS.items() if t < te})
    jump = lambda e: e[te:te + H] * y[te - 1] / e[te - 1]          # start from last observed value
    sim = jump(simulate(pf, te + H)[0])
    S = np.array([jump(simulate(p, te + H)[0]) for p in np.clip(rng_bt.multivariate_normal(pf, cf, 500), LB, UB)])
    S = S * (1 + rng_bt.normal(0, sf, S.shape))
    ar = ARIMA(y[:te], order=(2, 2, 2)).fit().get_forecast(H)
    mu, sd, obs = np.asarray(ar.predicted_mean), np.asarray(ar.se_mean), y[te:te + H]
    lo, hi = np.percentile(S, [10, 90], 0)
    PTS.append((te, sim, mu, obs, lo, hi, mu - z80 * sd, mu + z80 * sd))
    rows.append({"fold_start": quarters[te], "MAE_sim": np.mean(np.abs(sim - obs)),
                 "MAE_arima": np.mean(np.abs(mu - obs)), "MAE_combo": np.mean(np.abs((sim + mu) / 2 - obs)),
                 "cov80_sim": np.mean((obs >= lo) & (obs <= hi)),
                 "cov80_arima": np.mean(np.abs(obs - mu) <= z80 * sd),
                 "CRPS_sim": np.mean([crps_sample(S[:, h], obs[h]) for h in range(H)]),
                 "CRPS_arima": np.mean(crps_normal(mu, sd, obs))})
bt = pd.DataFrame(rows)
pd.DataFrame([{"model": "Simulation", "fold": i, "h": h + 1, "actual": P[3][h], "q50": P[1][h],
               "q10": P[4][h], "q90": P[5][h]} for i, P in enumerate(PTS) for h in range(H)]
             ).to_csv("sim_backtest_forecasts.csv", index=False)  # used by 10_accuracy_details.py
print(bt.drop(columns="fold_start").mean().round(2).to_string())
for a, b in [("MAE_sim", "MAE_arima"), ("MAE_combo", "MAE_arima"), ("CRPS_sim", "CRPS_arima")]:
    dd, _, p = fixed_m_test(bt[a] - bt[b])
    print(f"{a} - {b}: {dd:+.1f}, fixed-m p = {p:.3f}")


def conformal(i_pred, alpha=0.2):
    """Rolling split-conformal 80% intervals from completed earlier folds (Angelopoulos & Bates, 2023).
    Score = |error| / level at origin / sqrt(horizon), pooled over horizons."""
    cov_c, cov_m, w_c, w_m = [], [], [], []
    for te, *_ in PTS:
        past = [P for P in PTS if P[0] + H <= te]
        if len(past) < 4:
            continue
        P0 = next(P for P in PTS if P[0] == te)
        lo_m, hi_m = (P0[4], P0[5]) if i_pred == 1 else (P0[6], P0[7])
        sc = np.sort([abs(P[3][j] - P[i_pred][j]) / y[P[0] - 1] / np.sqrt(j + 1) for P in past for j in range(H)])
        k = np.searchsorted(np.arange(1, len(sc) + 1) / (len(sc) + 1), 1 - alpha)
        q = sc[k] if k < len(sc) else sc[-1]
        for h in range(H):
            half = q * np.sqrt(h + 1) * y[te - 1]
            cov_c.append(abs(P0[3][h] - P0[i_pred][h]) <= half)
            w_c.append(2 * half)
            cov_m.append(lo_m[h] <= P0[3][h] <= hi_m[h])
            w_m.append(hi_m[h] - lo_m[h])
    return {"folds": len(cov_c) // H, "coverage_model": np.mean(cov_m), "coverage_conformal": np.mean(cov_c),
            "width_model": np.mean(w_m), "width_conformal": np.mean(w_c)}


conf = pd.DataFrame([{"Model": m, **conformal(i)} for m, i in [("Simulation", 1), ("ARIMA(2,2,2)", 2)]])
print(conf.round(2).to_string(index=False))

# ---- 5.6 Scenarios 2030 with counterfactual S0 and common random numbers ----
# Pipeline of contracted data-centre capacity not yet in use (MW):
# (2,100 MVA transmission + 300 MVA 110 kV contracted - 959 MVA 2024 demand) x 0.8 MW/MVA
# EirGrid & SONI (2026, pp. 14, 50, 52, Table 4.2); MW/MVA ratio from KPMG (2026, p. 41)
T, YEARS, PIPELINE, N_SIM = N + 20, np.arange(2026, 2031), (2100 + 300 - 959) * 0.8, 10000
# Unit of the pipeline: "grid" treats 1 MW of contracted import capacity as 1 MW of model capacity; "it" converts it
# to IT capacity with the design/IT ratio used for the anchors (connected power is treated as design power there).
# "mixed" (default): the factor is uncertain and drawn uniformly between the two (own generator, other draws unchanged).
PIPE_UNIT = os.environ.get("PIPE_UNIT", "mixed")
K_LO = 1 / DESIGN_TO_IT
print("Pipeline unit:", PIPE_UNIT)
SCEN = {"S0 Counterfactual": None,
        "S1 Restrictive": dict(share=(0.15, 0.40), add26=(0.0, 0.5)),
        "S2 Base": dict(share=(0.40, 0.70), add26=(0.5, 1.0), survey=True),   # expert view replaces ranges
        "S3 Open": dict(share=(0.70, 1.00), add26=(1.0, 1.0))}
rng = np.random.default_rng(SEED + 1)
CR = pd.DataFrame(post[rng.integers(0, len(post), N_SIM)], columns=NAMES)   # one draw set for all scenarios
CR["u_share"], CR["u_add26"] = rng.uniform(size=N_SIM), rng.uniform(size=N_SIM)
import os
MODE = os.environ.get("PIPE_MODE", "net")
def _headroom(p):
    E, C = simulate(p, N)
    load24 = E[N - 8:N - 4].mean() / H_Q            # average load 2024 (MW), the year of the EirGrid figures
    return C[N - 1] - load24 / p[5]                 # capacity in the model at end-2025 that was not drawing load in 2024
CR["headroom"] = [_headroom(p) for p in CR[NAMES].values] if MODE == "net" else 0.0
print("Pipeline accounting:", MODE)
print("Headroom of existing contracts (MW), median and 90% range:", np.percentile(CR["headroom"], [50, 5, 95]).round(0))
CR["eff_new"] = rng.uniform(0.90, 1.00, N_SIM)                  # ASSUMPTION: efficiency of new cohorts
CR["g_grid_2030"] = rng.uniform(100, 197, N_SIM)                # g CO2/kWh; lower bound: EPA (2026) 4.0-4.7 Mt in 2030 /
#   40.0-48.6 TWh demand (EirGrid & SONI, 2026, Data Workbook, Tables A2.1-A2.3) = 82-118; upper: no change from 2025
CR["eta_marginal"] = rng.uniform(0.40, 0.55, N_SIM)             # OCGT 35-42%, CCGT 52-60% (Seebregts, 2010, IEA-ETSAP E02);
#   new capacity to 2028 consists of gas turbines (SEAI, 2026, p. 47), which supports the lower half
CR["res_2030"] = rng.uniform(0.52, 0.59, N_SIM)                 # RES-E 2030, WEM 52% to WAM 59% (SEAI, 2026, p. 23)
CR["g_other"] = rng.uniform(0.01, 0.03, N_SIM)                  # ASSUMPTION: growth of other demand p.a.
# Water from the public supply, 57 sites (Uisce Eireann via O'Carroll, TheJournal.ie, Aug 2026): 276 ML in Jan-Apr
# and 514 ML in May-Jul 2026, i.e. 2.3-5.6 ML/day. The article's "9 and 17 ML per day" do not match its own
# totals and are not used. Public supply only (wells excluded), so the values are a lower bound.
CR["water_int"] = rng.uniform(2.3, 5.6, N_SIM) * 365 / DC_2025   # ML per TWh
#   via The Journal (Aug 2026); grey literature, metered sites only
CR["dummy"] = rng.uniform(size=N_SIM)                           # reference input for sensitivity
_k = {"grid": np.ones(N_SIM), "it": np.full(N_SIM, K_LO),
      "mixed": np.random.default_rng(SEED + 3).uniform(K_LO, 1.0, N_SIM)}[PIPE_UNIT]
CR["k_pipe"] = _k                                               # model MW per MW of contracted import capacity

# Expert survey: an input with at least four valid estimates replaces its literature range (Section 4.4).
# Own generator, so that the draws above stay identical with and without survey data.
LIT = CR[["eta_marginal", "water_int"]].copy()                  # literature draws, kept for the survey comparison


def survey_overrides(est, used):
    """Replace literature draws by pooled expert draws for the inputs in 'used' (same seed in every call)."""
    rng_sv = np.random.default_rng(SEED + 2)
    CR["eta_marginal"], CR["water_int"] = LIT["eta_marginal"], LIT["water_int"]
    CR.drop(columns=[c for c in ("share_sv", "add26_sv") if c in CR], inplace=True)
    for key, col in (("eta", "eta_marginal"), ("water", "water_int"), ("share", "share_sv"), ("add26", "add26_sv")):
        if key in used:
            CR[col] = SV.pooled_draws(est, key, N_SIM, rng_sv)     # add26_sv: MW per quarter in 2026


survey_overrides(SV.SURVEY_EST, SV.SURVEY_USED)
print("Inputs replaced by the expert survey:", sorted(SV.SURVEY_USED) or "none")


def scale(lohi, u):
    return lohi[0] + u * (lohi[1] - lohi[0])


def run_scenario(sc):
    """Annual consumption 2026-30 (TWh) and 2030 consumption of cohorts connected from 2027."""
    E_ann, E_new = np.empty((N_SIM, 5)), np.empty(N_SIM)
    for i, r in enumerate(CR.itertuples(index=False)):
        p = [r.C0, r.a0, r.g, r.a_post, r.tau, r.Umax]
        fut = np.zeros(T - N)
        if sc is not None:
            expert = sc.get("survey", False)
            fut[:4] = r.add26_sv if expert and "add26_sv" in CR else r.a_post * scale(sc["add26"], r.u_add26)
            share = r.share_sv if expert and "share_sv" in CR else scale(sc["share"], r.u_share)
            new_total = PIPELINE * r.k_pipe * share - r.headroom - (fut[:4].sum() if MODE == "net" else 0)
            fut[4:16] = max(new_total, 0) / 12
        old = fut.copy()
        old[4:] = 0
        E, E_old = simulate(p, T, fut, r.eff_new)[0], simulate(p, T, old, r.eff_new)[0]
        k = y[-1] / E[N - 1]
        E_ann[i] = k * E[N:].reshape(5, 4).sum(1) / 1000
        E_new[i] = k * (E[-4:].sum() - E_old[-4:].sum()) / 1000
    return E_ann, E_new


sims = {s: run_scenario(sc) for s, sc in SCEN.items()}
s0 = sims["S0 Counterfactual"][0][:, -1]
s0_independent = s0[np.random.default_rng(7).permutation(N_SIM)]
scen = []
for s, (Ea, _) in sims.items():
    x, d = Ea[:, -1], Ea[:, -1] - s0
    scen.append({"Scenario": s, "P10": np.percentile(x, 10), "P50": np.median(x), "P90": np.percentile(x, 90),
                 "effect_P10": np.percentile(d, 10), "effect_P50": np.median(d), "effect_P90": np.percentile(d, 90),
                 "SD_effect_CRN": d.std(), "SD_effect_independent": (x - s0_independent).std(),
                 "P_gt_10": np.mean(x > 10), "P_gt_12": np.mean(x > 12), "P_gt_14": np.mean(x > 14)})
scen = pd.DataFrame(scen)
print(scen.round(2).to_string(index=False))

# ---- 5.8 System outputs with and without the 80% additionality rule ----
# Share of the new 2030 demand that is bound by the 80% requirement. The rule applies only to connection
# applications made after December 2025, and each site has six years from energisation to reach 80%
# (CRU, 2025, pp. 3, 5). The contracted pipeline that drives demand to 2030 is processed under CRU/21/124,
# so in 2030 the rule binds (almost) none of it. "full (potential)" shows its effect once it applies to all
# new demand, which is after 2030.
RULES = {"none": 0.0, "CRU scope 2030": 0.0, "full (potential)": 1.0}
OTHER_2025 = 25.32     # TWh, metered consumption excluding data centres 2025 (CSO, 2026, Table 1: 25,324 GWh)
G_GRID_2025 = 197.0    # g CO2/kWh generated (EPA, Provisional GHG Emissions 1990-2025)
G_GAS = 202.9          # g CO2/kWh of natural gas, NCV (SEAI conversion factors)
CEILING = 20.0         # Mt CO2eq, electricity sector ceiling 2026-30 (Government of Ireland, July 2022)
other_2030 = OTHER_2025 * (1 + CR["g_other"].values) ** 5
R_2030 = CR["res_2030"].values * (other_2030 + s0)          # renewables sized for counterfactual demand
m_int = G_GAS / CR["eta_marginal"].values                   # marginal gas intensity
g_path = G_GRID_2025 + np.outer(CR["g_grid_2030"].values - G_GRID_2025, (YEARS - 2025) / 5)
system, extra_co2 = [], {}
for s, (Ea, En) in sims.items():
    x = Ea[:, -1]
    D = other_2030 + x
    for rule, bound in RULES.items():
        add_res = 0.8 * bound * En
        extra_co2[(s, rule)] = (x - s0 - add_res) * m_int / 1000
        system.append({"Scenario": s, "80% rule": rule, "DC_TWh": np.median(x), "DC_share_pct": np.median(x / D * 100),
                       "RES_pct": np.median((R_2030 + add_res) / D * 100),
                       "CO2_location_Mt": np.median(x * CR["g_grid_2030"].values / 1000),
                       "CO2_2026_30_pct_ceiling": np.median((Ea * g_path).sum(1) / 1000 / CEILING * 100),
                       "extra_CO2_vs_S0_Mt": np.median(extra_co2[(s, rule)]),
                       "avg_load_MW": np.median(x * 1e6 / 8760), "water_ML": np.median(x * CR["water_int"].values),
                       "P_share_gt_30": np.mean(x / D > 0.30)})
system = pd.DataFrame(system)
print(system.round(2).to_string(index=False))

# Structural sensitivity: how the additional demand is supplied at the margin. Base: gas at the marginal efficiency.
# Alternatives: the average grid mix of 2030 (renewables and imports grow with demand) and half of each.
# Applied to S2 against S0, with the rule as in 2030 and in full.
Ea2, En2 = sims["S2 Base"]
x2 = Ea2[:, -1]
MARGIN = {"gas (base)": m_int, "half gas, half grid average": 0.5 * (m_int + CR["g_grid_2030"].values),
          "grid average 2030": CR["g_grid_2030"].values}
struct = pd.DataFrame([{"marginal supply": k, "g CO2/kWh (median)": np.median(v),
                        "extra CO2 S2, rule as in 2030 (Mt)": np.median((x2 - s0) * v / 1000),
                        "extra CO2 S2, rule in full (Mt)": np.median((x2 - s0 - 0.8 * En2) * v / 1000)}
                       for k, v in MARGIN.items()])
struct.to_csv("sim_structural_margin.csv", index=False)
print(struct.round(2).to_string(index=False))

# Why the full rule removes less than 80% of the extra CO2: it binds only cohorts connected from 2027.
decomp = pd.Series({"extra demand S2 vs S0 (TWh)": np.median(x2 - s0),
                    "of which cohorts from 2027 (TWh)": np.median(En2),
                    "of which 2026 additions (TWh)": np.median(x2 - s0 - En2),
                    "share of extra demand covered by the full rule (%)": np.median(0.8 * En2 / np.maximum(x2 - s0, 1e-9)) * 100,
                    "CO2 reduction by the full rule (%)": (1 - np.median(extra_co2[("S2 Base", "full (potential)")])
                                                           / np.median(extra_co2[("S2 Base", "none")])) * 100})
decomp.to_csv("sim_emission_decomposition.csv", header=["S2"])
print(decomp.round(2).to_string())

# ---- 5.7 Sensitivity: Spearman and PAWN (Pianosi & Wagener, 2018) ----
def pawn(X, Y, n=10):
    out = {}
    for c in X.columns:
        edges = np.quantile(X[c], np.linspace(0, 1, n + 1))
        out[c] = np.median([stats.ks_2samp(Y[(X[c] >= lo) & (X[c] <= hi)], Y).statistic
                            for lo, hi in zip(edges[:-1], edges[1:])])
    return pd.Series(out)


# With survey data, S2 draws the pipeline share and the 2026 additions from the expert pool (share_sv, add26_sv);
# the uniform u_share / u_add26 then have no effect on S2, so the column that S2 actually uses is analysed.
SH = "share_sv" if "share_sv" in CR else "u_share"
AD = "add26_sv" if "add26_sv" in CR else "u_add26"
INPUTS = NAMES + [SH, AD, "k_pipe", "eff_new", "g_grid_2030", "eta_marginal", "res_2030", "g_other", "water_int", "dummy"]
targets = {"TWh 2030 (S2)": sims["S2 Base"][0][:, -1], "extra CO2 (S2, no rule)": extra_co2[("S2 Base", "none")],
           "extra CO2 (S2, full rule)": extra_co2[("S2 Base", "full (potential)")]}
sens = []
for name, Y in targets.items():
    rho, pw = CR[INPUTS].apply(lambda c: stats.spearmanr(c, Y)[0]), pawn(CR[INPUTS], pd.Series(Y))
    sens += [{"Output": name, "Input": c, "Spearman": rho[c], "PAWN": pw[c]} for c in INPUTS]
sens = pd.DataFrame(sens)
for name in targets:
    t = sens[sens.Output == name].reindex(sens[sens.Output == name].Spearman.abs().sort_values(ascending=False).index)
    print(name)
    print(t[["Input", "Spearman", "PAWN"]].round(3).head(8).to_string(index=False))

# ---- 5.7 Expert survey: drivers named by the experts against the PAWN ranking of the model ----
# Each driver of the form is matched to the model input that represents it; "Electricity prices" has none.
if SV._df is not None and len(SV._df):
    # PAWN depends on the input ranges set in this model, so a mismatch is not a verdict on either side.
    # A PAWN value at or below the dummy input's is read as "no influence within the model".
    DRIVER_INPUT = {SV.DRIVERS[0]: "share_sv" if "share_sv" in CR else "u_share", SV.DRIVERS[1]: "tau",
                    SV.DRIVERS[2]: "Umax", SV.DRIVERS[3]: "eff_new", SV.DRIVERS[4]: "a_post"}
    NOT_IN_TWH = {SV.DRIVERS[5]: "affects RES share and CO2 only", SV.DRIVERS[6]: "not in the model"}
    Y = pd.Series(sims["S2 Base"][0][:, -1])
    pw = pawn(CR[list(DRIVER_INPUT.values()) + ["dummy"]], Y)
    dvp = SV.driver_table(SV._df).assign(model_input=lambda d: d.driver.map(DRIVER_INPUT))
    dvp["PAWN_TWh_S2"] = dvp.model_input.map(pw)
    dvp["above_dummy"] = (dvp.PAWN_TWh_S2 > pw["dummy"]).astype(object)
    dvp["note"] = dvp.driver.map(NOT_IN_TWH).fillna("")
    dvp.loc[dvp.PAWN_TWh_S2.isna(), "above_dummy"] = np.nan
    dvp.to_csv("sim_drivers_vs_pawn.csv", index=False)
    print(dvp.round(3).to_string(index=False))
    top_exp = set(dvp.nlargest(3, "share_selecting").driver)
    top_mod = set(dvp.dropna(subset=["PAWN_TWh_S2"]).nlargest(3, "PAWN_TWh_S2").driver)
    print(f"PAWN of the dummy input: {pw['dummy']:.3f}; top-3 overlap experts/model: {len(top_exp & top_mod)} of 3")

# ---- 5.7 Expert survey: effect on the results, paired on the same random draws ----
# Literature against expert inputs for S2 in 2030, and the range when each expert is left out in turn.
if SV.SURVEY_USED:
    def s2_outputs(label):
        x = run_scenario(SCEN["S2 Base"])[0][:, -1]
        return dict(run=label, TWh_2030=np.median(x),
                    extra_CO2_Mt=np.median((x - s0) * G_GAS / CR["eta_marginal"].values / 1000))
    rows = [s2_outputs("expert inputs")]
    survey_overrides(SV.SURVEY_EST, set())
    rows.append(s2_outputs("literature only"))
    est = SV.SURVEY_EST
    for x in sorted(est.expert.unique()):
        e = est[est.expert != x]
        survey_overrides(e, {k for k in SV.SURVEY_USED if (e.input == k).sum() >= SV.MIN_VALID})
        rows.append(s2_outputs(f"without expert {x}"))
    survey_overrides(SV.SURVEY_EST, SV.SURVEY_USED)                 # restore the expert scenario
    runs = pd.DataFrame(rows).set_index("run")
    loo = runs.iloc[2:]
    impact = pd.DataFrame({"median, literature inputs": runs.loc["literature only"],
                           "median, expert inputs": runs.loc["expert inputs"],
                           "difference of medians (same draws)": runs.loc["expert inputs"] - runs.loc["literature only"],
                           "lowest median, one expert left out": loo.min(),
                           "highest median, one expert left out": loo.max()})
    impact.index.name = "S2 in 2030 (median)"
    impact.to_csv("sim_survey_impact.csv")
    print(impact.round(2).to_string())
    SV.write_docx({"Table 5.x Effect of the expert inputs on S2 in 2030": impact.reset_index()},
                  "survey_impact_table.docx")

# On-site water (expert estimate) next to the public-supply literature value: different system boundaries.
if (SV.SURVEY_EST.input == "water").sum() >= SV.MIN_VALID:
    x = sims["S2 Base"][0][:, -1]
    w_site = x * SV.pooled_draws(SV.SURVEY_EST, "water", N_SIM, np.random.default_rng(SEED + 3))
    water = pd.DataFrame({"S2 in 2030, ML": ["public supply (literature)", "all on-site water (experts)"],
                          "P10": [np.percentile(x * CR["water_int"], 10), np.percentile(w_site, 10)],
                          "P50": [np.median(x * CR["water_int"]), np.median(w_site)],
                          "P90": [np.percentile(x * CR["water_int"], 90), np.percentile(w_site, 90)]})
    water.to_csv("sim_water_boundaries.csv", index=False)
    print(water.round(0).to_string(index=False))

# ---- 5.7 Scenario discovery with PRIM (Friedman & Fisher, 1999; Bryant & Lempert, 2010) ----
def prim(X, yb, alpha=0.05, min_support=0.05):
    mask, box = np.ones(len(X), bool), {c: (X[c].min(), X[c].max()) for c in X.columns}
    trajectory = [(1.0, yb.mean(), dict(box))]
    while mask.mean() > min_support:
        best = None
        for c in X.columns:
            xc = X[c].values
            for side, q in (("lo", np.quantile(xc[mask], alpha)), ("hi", np.quantile(xc[mask], 1 - alpha))):
                m = mask & ((xc >= q) if side == "lo" else (xc <= q))
                if 0 < m.sum() < mask.sum() and (best is None or yb[m].mean() > best[0]):
                    best = (yb[m].mean(), m, c, side, q)
        if best is None:
            break
        _, mask, c, side, q = best
        box[c] = (q, box[c][1]) if side == "lo" else (box[c][0], q)
        trajectory.append((yb[mask].sum() / yb.sum(), yb[mask].mean(), dict(box)))
    return trajectory


def label(c, v):
    if c == "share_sv":
        return f"{v * 100:.0f}% of the 1,153 MW ({PIPELINE * v:.0f} MW)"
    if c == "u_share":
        return f"{(0.40 + 0.30 * v) * 100:.0f}% of pipeline ({PIPELINE * (0.40 + 0.30 * v):.0f} MW)"
    return f"{v:.3g}"


# Cases = the highest decile of each S2 outcome (defined before looking at the boxes), because thresholds that
# 86-90% of runs exceed leave PRIM nothing to separate.
UNCERTAIN = NAMES + [SH, AD, "k_pipe", "eff_new", "g_other", "eta_marginal"]
x2030 = sims["S2 Base"][0][:, -1]
co2_s2 = extra_co2[("S2 Base", "none")]
cases = {f"S2: TWh 2030 above its P90 ({np.percentile(x2030, 90):.2f})": x2030 > np.percentile(x2030, 90),
         f"S2: extra CO2 above its P90 ({np.percentile(co2_s2, 90):.2f} Mt)": co2_s2 > np.percentile(co2_s2, 90)}
for name, yb in cases.items():
    traj = prim(CR[UNCERTAIN], yb.astype(float))
    coverage, density, box = max([t for t in traj if t[1] >= 0.8] or [traj[-1]], key=lambda t: t[0])
    print(f"{name}: base rate {yb.mean():.0%}, coverage {coverage:.0%}, density {density:.0%}")
    for c, (lo, hi) in box.items():
        full_lo, full_hi = CR[c].min(), CR[c].max()
        if lo > full_lo + 0.01 * (full_hi - full_lo) or hi < full_hi - 0.01 * (full_hi - full_lo):
            print(f"  {c}: {label(c, lo)} to {label(c, hi)}")

# ---- 5.9 Decision relevance (P3): do policy differences change operator instruments by more than 10%? ----
# Instruments: renewable volume to contract for the new demand (80% of it, once the rule applies in full) and the
# average load that dispatchable on-site or nearby capacity has to cover. Relative difference between adjacent
# scenarios on the same draws; the share of draws above the threshold shows whether parameter uncertainty matters.
inst = {s: {"Renewable volume (TWh)": 0.8 * En, "Average load (MW)": Ea[:, -1] * 1e6 / 8760}
        for s, (Ea, En) in sims.items()}
rel = []
for a, b in [("S1 Restrictive", "S2 Base"), ("S2 Base", "S3 Open"), ("S1 Restrictive", "S3 Open")]:
    for k in inst[a]:
        d = inst[b][k] / inst[a][k] - 1
        rel.append({"from": a, "to": b, "instrument": k, "median_A": np.median(inst[a][k]),
                    "median_B": np.median(inst[b][k]), "rel_diff_median_pct": 100 * np.median(d),
                    **{f"P_gt_{q}pct": np.mean(d > q / 100) for q in (5, 10, 20)}})
rel = pd.DataFrame(rel)
rel.to_csv("sim_decision_relevance.csv", index=False)
print(rel.round(3).to_string(index=False))

# ---- Outputs and figures ----
for name, table in [("calibration", calib), ("backtest_folds", bt), ("conformal", conf),
                    ("scenarios_2030", scen), ("system_outputs_2030", system), ("sensitivity", sens)]:
    table.to_csv(f"sim_{name}.csv", index=False)

draws = post[np.random.default_rng(0).integers(0, len(post), 2000)]
EE, CC = np.array([simulate(p, N)[0] for p in draws]), np.array([simulate(p, N)[1] for p in draws])
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True, height_ratios=[2, 1.2])
t = np.arange(N)
a1.fill_between(t, *np.percentile(EE, [5, 95], 0), color="#2b6cb0", alpha=0.2, lw=0, label="Posterior 90% band")
a1.plot(t, E_fit, color="#2b6cb0", lw=2, label="Least-squares fit")
a1.scatter(t, y, s=14, color="k", zorder=3, label="CSO observed")
a1.axvline(T_POLICY - 0.5, color="grey", ls=":", lw=1)
a1.set_ylabel("GWh per quarter")
a2.fill_between(t, *np.percentile(CC, [5, 95], 0), color="#dd6b20", alpha=0.2, lw=0)
a2.plot(t, C_fit, color="#dd6b20", lw=2, label="Installed capacity (model)")
a2.scatter(list(ANCHORS), list(ANCHORS.values()), marker="D", s=36, color="k", zorder=3, label="Capacity anchors")
a2.set_ylabel("MW")
a2.set_xticks(range(0, N, 4))
a2.set_xticklabels(range(2015, 2026))
for ax in (a1, a2):
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("fig5_2_calibration.png", dpi=200)

COL = {"S0 Counterfactual": "#7a7a7a", "S1 Restrictive": "#2a78d6", "S2 Base": "#eb6834", "S3 Open": "#1baf7a"}
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.plot(range(2015, 2026), y.reshape(-1, 4).sum(1) / 1000, "ko-", ms=4, label="CSO observed")
for s, (Ea, _) in sims.items():
    q = np.percentile(Ea, [10, 50, 90], 0)
    xs = np.r_[2025, YEARS]
    ax.fill_between(xs, np.r_[DC_2025, q[0]], np.r_[DC_2025, q[2]], color=COL[s], alpha=0.15, lw=0)
    ax.plot(xs, np.r_[DC_2025, q[1]], color=COL[s], lw=2, label=s)
ax.set_ylabel("TWh per year")
ax.legend(frameon=False, loc="upper left")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("fig5_3_scenarios.png", dpi=200)

s2 = sens[sens.Output == "TWh 2030 (S2)"].assign(a=lambda d: d.Spearman.abs()).sort_values("a")
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.barh(s2.Input, s2.Spearman, color=["#bbbbbb" if i == "dummy" else "#2a78d6" for i in s2.Input])
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("Spearman rank correlation with 2030 consumption (S2)")
fig.tight_layout()
fig.savefig("fig5_4_sensitivity.png", dpi=200)

names = [s for s in SCEN if s != "S0 Counterfactual"]
fig, ax = plt.subplots(figsize=(8, 4.2))
for j, rule in enumerate(("none", "full (potential)")):
    ax.bar(np.arange(3) + (j - 0.5) * 0.38, [np.median(extra_co2[(s, rule)]) for s in names], 0.38,
           label="full 80% rule (potential, after 2030)" if j else "without rule (= CRU scope in 2030)",
           color="#1baf7a" if j else "#eb6834")
ax.set_xticks(range(3))
ax.set_xticklabels(names)
ax.set_ylabel("Additional CO2 vs S0 in 2030 (Mt)")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("fig5_5_additionality.png", dpi=200)

# ---- Table C8: scenario volumes valued at observed prices (no price model; sector totals) ----
# Eurostat non-household price, band IF, excluding taxes and levies: about 0.179 EUR/kWh in 2025, 0.229 in 2023.
PRICES = {"2025": 0.179, "2023": 0.229}
cost = pd.DataFrame({s: {**{f"bill at {y} price (bn EUR)": np.median(sims[s][0][:, -1]) * p for y, p in PRICES.items()},
                         "renewable volume at 2025 price (bn EUR)": np.median(inst[s]["Renewable volume (TWh)"]) * PRICES["2025"]
                         if s in inst else 0.0} for s in SCEN}).T
cost.to_csv("sim_cost_view.csv")
print(cost.round(2).to_string())

# ---- Appendix B.4: scenario distribution weighted by the experts' policy probabilities (rule of Appendix C.1) ----
# Relaxed connections -> S3, tighter connections -> S1, no change -> S2 (1 - both; the two are treated as mutually
# exclusive, normalised if they sum above 1). A weakened 80% rule -> the variant without the rule. Each draw takes
# its scenario at random with these weights (own generator), so the mixture keeps the common random numbers.
if SV.SURVEY_USED:
    pol = SV.policy_table(SV._df).set_index("policy")["median"]
    p1, p3 = pol["tightened"], pol["relaxed_GDA"]
    if p1 + p3 > 1:
        p1, p3 = p1 / (p1 + p3), p3 / (p1 + p3)
    p_weak = pol["rule_weakened"]
    W = {"S1 Restrictive": p1, "S2 Base": 1 - p1 - p3, "S3 Open": p3}
    rng_w = np.random.default_rng(SEED + 4)

    def mixture(weights):
        names = list(weights)
        pick = rng_w.choice(len(names), size=N_SIM, p=np.array(list(weights.values())))
        take = lambda arrs: np.choose(pick, arrs)
        x = take([sims[n][0][:, -1] for n in names])
        co2_2030 = take([extra_co2[(n, "CRU scope 2030")] for n in names])
        co2_full = take([extra_co2[(n, "full (potential)")] for n in names])
        weak = rng_w.random(N_SIM) < p_weak                     # rule weakened: no matching
        co2_full_w = np.where(weak, take([extra_co2[(n, "none")] for n in names]), co2_full)
        D = other_2030 + x
        rv = take([inst[n]["Renewable volume (TWh)"] for n in names])
        return {"consumption P10 (TWh)": np.percentile(x, 10), "consumption median (TWh)": np.median(x),
                "consumption P90 (TWh)": np.percentile(x, 90), "P(> 10 TWh)": np.mean(x > 10),
                "P(> 12 TWh)": np.mean(x > 12), "share of national demand (%)": np.median(x / D * 100),
                "extra CO2, rule as in 2030 (Mt)": np.median(co2_2030),
                "extra CO2, rule in full (Mt)": np.median(co2_full),
                "extra CO2, rule in full unless weakened (Mt)": np.median(co2_full_w),
                "renewable volume (TWh)": np.median(rv), "average load (MW)": np.median(x * 1e6 / 8760)}

    s2 = sims["S2 Base"][0][:, -1]
    ref = {"consumption P10 (TWh)": np.percentile(s2, 10), "consumption median (TWh)": np.median(s2),
           "consumption P90 (TWh)": np.percentile(s2, 90), "P(> 10 TWh)": np.mean(s2 > 10), "P(> 12 TWh)": np.mean(s2 > 12),
           "share of national demand (%)": np.median(s2 / (other_2030 + s2) * 100),
           "extra CO2, rule as in 2030 (Mt)": np.median(extra_co2[("S2 Base", "CRU scope 2030")]),
           "extra CO2, rule in full (Mt)": np.median(extra_co2[("S2 Base", "full (potential)")]),
           "extra CO2, rule in full unless weakened (Mt)": np.nan,
           "renewable volume (TWh)": np.median(inst["S2 Base"]["Renewable volume (TWh)"]),
           "average load (MW)": np.median(s2 * 1e6 / 8760)}
    wtab = pd.DataFrame({"S2 Base (unweighted)": ref,
                         f"weighted by expert medians (S1 {p1:.2f}, S2 {1 - p1 - p3:.2f}, S3 {p3:.2f})": mixture(W),
                         "equal weights (check)": mixture({k: 1 / 3 for k in W})})
    wtab.to_csv("sim_policy_weighted.csv")
    print("\nAppendix B.4: policy-weighted scenario distribution in 2030 (weakened rule p =", p_weak, ")")
    print(wtab.round(3).to_string())
