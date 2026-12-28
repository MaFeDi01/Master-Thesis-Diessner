# Online Appendix

to: *Forecasting Data-Centre Electricity Demand under Data Scarcity: A Calibrated Simulation for Ireland to 2030 and its Implications for Corporate Sustainability Strategy*

Maximilian Diessner, Master's Final Work, MSc in Management (Business Data Analytics), ISEG – Lisbon School of Economics and Management, January 2027. Supervisor: Prof. Carlos J. Costa.

Section and table numbers follow the thesis. Sections A.1–A.4, C.1 and C.3 and Table C5 are in the thesis itself. All values are produced by the scripts in this repository (see README).

## A.2 (continued): Augmentation and pretraining

Each training window is Box-Cox transformed and decomposed by STL, and its remainder is resampled by a moving-block bootstrap with a block length of eight quarters, which yields 100 synthetic series per fold from the training window only. Bagging combines the forecasts by the mean, not the median (Bergmeir et al., 2016, pp. 304–307). Pretraining applies NBEATS zero-shot, without fine-tuning, and the full variant includes quarters after the forecast origin. NBEATS results are averaged over five seeds for augmentation and ten for pretraining.

## Appendix B – Robustness Checks

### B.1 Weight and conversion of the capacity anchors

The calibration in Section 5.5 weights each capacity anchor like one consumption quarter. With half and double weight (script 08), a_post ranges from 34.6 to 20.1 MW per quarter and τ from 2.1 to 10.1 quarters, but S2 consumption in 2030 stays between 10.04 and 10.49 TWh, the 80% rule lowers the additional CO2 by 36–47%, and the backtest disadvantage against ARIMA is not significant in any variant (p = 0.09–0.36).

**Conversion ratio.** Three anchors (2019Q2, 2021Q1, 2023Q2) are converted from design power with the ratio of 1.32. With ratios of 1.20 and 1.45, S2 consumption in 2030 changes by less than 1% (10.33–10.47 TWh), the 80% rule lowers the additional CO2 by 38–40%, and the backtest disadvantage remains not significant (p = 0.15–0.26).

**Upper bound of U_max.** U_max relates facility consumption, including cooling, to IT capacity and could exceed 100% if IT utilisation and overhead are both high. The main run bounds it at 100%. With a bound of 150%, the least-squares estimate is unchanged (88%), but the posterior median of U_max rises to 96% [80–126], that of τ to 9.3 quarters [4.5–18.4], and the backtest MAE to 98.1 GWh (fixed-m p = 0.17 against ARIMA). In 2030, S0 rises to 9.48 TWh, S2 to 10.59 TWh (+1.8%), and S3 stays at 11.98 TWh; the additional CO2 of S2 falls to 0.41 Mt without and 0.29 Mt with the full rule, and its renewable volume to 0.27 TWh, so the step to S3 grows from four to more than five times. More of the growth is then already fixed, and the order of the scenarios and the conclusions on decision relevance hold.

### B.2 German national demand

Script 07 repeats the comparison of Section 5.2 on a longer series: monthly German grid load (SMARD), 142 months from December 2014 to September 2026, with the unemployment rate (Destatis) as a single exogenous input with realised values. In an expanding-window backtest (60 initial months, horizon and step of 12 months, six folds), the input raises the MAE of a SARIMA(2,1,2)(1,1,1)₁₂ model from 1,574.4 to 1,786.4 GWh per month (+13.5%). Even with more than three times as many observations, the exogenous input does not improve the forecast. With six folds, no significance test is reported.

### B.3 Regularisation and a single input

In the 17 folds of Section 5.2, a Lasso autoregression with the five inputs was 40% less accurate than the same model without them (MAE 111.4 versus 79.6 GWh), and it shrank only 4 of 85 fold-variable coefficients to zero, three of them for NVIDIA's revenue: the penalty did not identify the inputs as irrelevant, but it could not make them useful either. Employment in the Irish information and communication sector, far less correlated with the CapEx inputs (r = 0.69 to 0.84) than these are with each other (r = 0.89 to 0.97), still raised the ARIMA error by 4.5% (53.6 versus 51.3 GWh, not significant).

### B.4 Scenarios weighted by the experts’ policy probabilities

Appendix C.1 provides that relevant policy changes weight the scenarios they correspond to. Tighter connections (median 35%) weight S1, relaxed connections (40%) S3 and the remaining 25% S2; the two changes are treated as mutually exclusive. A weakened 80% rule (35%) removes the matching in that share of the draws. Each of the 10,000 draws takes its scenario at random with these weights, so the mixture keeps the common random numbers (script 08, sim_policy_weighted.csv).

| 2030 | S2, unweighted | Weighted (S1 0.35, S2 0.25, S3 0.40) | Equal weights (check) |
|---|---|---|---|
| Consumption, median (TWh) | 10.40 | 10.52 | 10.43 |
| 80% interval (TWh) | 9.87–11.05 | 9.28–12.40 | 9.30–12.31 |
| P(> 12 TWh) | 0% | 19% | 17% |
| Share of national demand | 27.1% | 27.4% | 27.2% |
| Additional CO2, rule as in 2030 (Mt) | 0.50 | 0.56 | 0.51 |
| Additional CO2, rule in full (Mt) | 0.31 | 0.32 | 0.30 |
| Additional CO2, rule in full unless weakened (Mt) | – | 0.35 | 0.33 |
| Renewable volume (TWh) | 0.44 | 0.55 | 0.48 |
| Average load (MW) | 1,188 | 1,200 | 1,190 |

*Table B1: 2030 outcomes of S2 and of the policy-weighted mixture of S1–S3; medians unless stated; 10,000 simulations with common random numbers*

Weighting moves the median by about 1% but widens the 80% interval from 1.2 to 3.1 TWh and raises the probability of exceeding 12 TWh from 0% to 19%: the policy uncertainty the experts express is larger than the uncertainty within S2. Equal weights give almost the same result, so this does not depend on the exact probabilities. Because a mixture of policies is not a state an operator can plan for, the main text keeps S1 to S3 as separate bounds.

## Appendix C – Supplementary Tables

| Study | Data | Main finding |
|---|---|---|
| Makridakis et al. (2018) | 1,045 monthly M3 series | Statistical methods more accurate than machine learning |
| Makridakis et al. (2020) | 100,000 series (M4) | Pure machine learning weak; best method a hybrid of exponential smoothing and a neural network |
| Cerqueira et al. (2022) | Learning curves over sample size | Machine learning catches up as samples grow |
| Makridakis et al. (2022) | 42,840 related series (M5) | Machine learning with cross-learning best |
| Olivares et al. (2023) | Several years of hourly prices | NBEATSx about 19% better than N-BEATS |
| Cerqueira et al. (2025) | 24 methods; monthly and quarterly M1, M3, M4 and Tourism series | Neural network best overall; classical methods best one step ahead, under anomalies and on hard series |
| Ansari et al. (2025) | Zero-shot benchmark (fev-bench) | Chronos-2 best pretrained model, also with covariates |

*Table C1: Evidence on statistical versus learning-based forecasting by data availability*

| Comparison (A − B) | ΔMAE (GWh) | p (fixed-m) | p (HLN) | p (bootstrap) |
|---|---|---|---|---|
| ETS − ARIMA | +1.4 | 0.737 | 0.791 | 0.702 |
| Auto-ARIMA − ARIMA | +11.9 | 0.120 | 0.101 | 0.016 |
| NBEATSx − ARIMA | +9.2 | 0.345 | 0.202 | 0.197 |
| TimesFM 3.0 − ARIMA | +11.6 | 0.571 | 0.692 | 0.302 |
| NBEATSx − ARIMAX | −30.7 | 0.158 | 0.221 | 0.066 |
| ARIMAX − ARIMA | +39.8 | 0.099 | 0.092 | 0.001 |
| NBEATS − ARIMA | +27.5 | 0.062 | 0.024 | < 0.001 |
| N-HiTS − ARIMA | +29.1 | 0.036 | 0.005 | < 0.001 |
| Chronos-2 − ARIMA | +33.3 | 0.030 | 0.005 | < 0.001 |
| LSTM − ARIMA | +213.4 | 0.103 | 0.181 | < 0.001 |
| Naive − ARIMA | +91.5 | 0.021 | 0.023 | < 0.001 |
| Seasonal naive − ARIMA | +184.3 | 0.005 | 0.001 | < 0.001 |

*Table C2: Pairwise differences in MAE and p-values. Negative values mean that model A has the lower error; two-sided tests, not adjusted for multiple comparisons; differences computed from unrounded values.*

| Strategy | Model | MAE (GWh) | RMSE (GWh) | MAE without strategy | p |
|---|---|---|---|---|---|
| Bagging | ARIMA | 49.3 | 64.1 | 51.3 | 0.82 |
| Bootstrap augmentation | NBEATS | 88.5 | 111.0 | 80.0 | 0.65 |
| Pretraining, full panel | NBEATS | 94.6 | 119.7 | 80.0 | 0.71 |
| Pretraining, strict panel | NBEATS | 123.4 | 147.1 | 80.0 | 0.35 |

*Table C3: Effect of augmentation and pretraining. 17 folds, horizon four quarters, p from the fixed-m DM test against the same model without the strategy. The NBEATS references are seed ensembles (80.0 GWh) and differ slightly from Table 4.*

| Input | Spearman, TWh 2030 | PAWN, TWh 2030 | PAWN, extra CO2 without rule | PAWN, extra CO2 with full rule |
|---|---|---|---|---|
| Energised share of the pipeline | 0.83 | 0.405 | 0.335 | 0.156 |
| Conversion factor of the pipeline | 0.39 | 0.153 | 0.148 | 0.080 |
| Ramp-up time τ | 0.24 | 0.115 | 0.105 | 0.078 |
| Steady-state utilisation U_max | 0.26 | 0.115 | 0.106 | 0.071 |
| Initial capacity C_0 | −0.25 | 0.101 | 0.111 | 0.087 |
| Additions in 2026 | 0.12 | 0.054 | 0.077 | 0.342 |
| Efficiency of new cohorts | 0.07 | 0.046 | 0.041 | 0.052 |
| Marginal gas efficiency | −0.01 | 0.024 | 0.034 | 0.054 |
| Dummy (reference) | 0.00 | 0.020 | 0.025 | 0.027 |

*Table C4: Sensitivity of S2 outcomes in 2030; 10,000 simulations; PAWN after Pianosi and Wagener (2018); inputs ordered by their PAWN index for consumption; growth parameters and all other inputs in sim_sensitivity.csv, written by script 08*

| Marginal supply of additional demand | Intensity (g CO2/kWh) | Additional CO2 in S2, rule as in 2030 (Mt) | Additional CO2 in S2, rule in full (Mt) |
|---|---|---|---|
| Gas (base) | 437 | 0.50 | 0.31 |
| Half gas, half grid average | 294 | 0.33 | 0.20 |
| Grid average 2030 | 148 | 0.16 | 0.10 |

*Table C6: Structural sensitivity of the additional emissions in S2 in 2030; medians of 10,000 simulations*

| Result (2030, median) | Base: net, factor 0.76–1 | Net, factor 1 | Net, factor 0.76 | Gross, factor 0.76–1 |
|---|---|---|---|---|
| S0 / S1 / S2 / S3 (TWh) | 9.25 / 9.47 / 10.40 / 11.98 | 9.25 / 9.55 / 10.75 / 12.58 | 9.25 / 9.40 / 10.15 / 11.45 | 9.25 / 10.73 / 12.33 / 13.94 |
| S2, 80% interval (TWh) | 9.87–11.05 | 10.12–11.39 | 9.68–10.58 | 11.68–13.04 |
| P(S2 > 12 TWh) | 0% | 0% | 0% | 73% |
| S2 share of national demand | 27.1% | 27.8% | 26.6% | 30.6% |
| Additional CO2 in S2, without rule / full rule (Mt) | 0.50 / 0.31 | 0.66 / 0.34 | 0.37 / 0.28 | 1.35 / 0.47 |
| Renewable volume S1 / S2 / S3 (TWh) | 0.00 / 0.44 / 1.72 | 0.00 / 0.72 / 2.18 | 0.00 / 0.17 / 1.28 | 1.06 / 1.99 / 3.27 |
| Average load S2 (MW) | 1,188 | 1,227 | 1,158 | 1,407 |

*Table C7: Booking and conversion of the energised share of the pipeline. Net: new cohorts 2027–2029 = share × factor × 1,153 MW minus the capacity the model holds at the end of 2025 without drawing load in 2024 (median 316 MW) and minus the 2026 additions, at least zero. Gross: share × factor × 1,153 MW. Factor 1: a ramped site draws about 90% (U_max) of its import capacity. Factor 0.76 = 1/1.32 converts import to IT capacity like the anchors (about 68%). Expert inputs; 10,000 simulations with common random numbers*

| 2030, all data centres (median) | S0 | S1 | S2 | S3 |
|---|---|---|---|---|
| Consumption (TWh) | 9.25 | 9.47 | 10.40 | 11.98 |
| Electricity bill at the 2025 price (€ billion) | 1.66 | 1.69 | 1.86 | 2.14 |
| Electricity bill at the 2023 price (€ billion) | 2.12 | 2.17 | 2.38 | 2.74 |
| Renewable volume under the full 80% rule at the 2025 price (€ billion) | – | 0.00 | 0.08 | 0.31 |

*Table C8: Scenario volumes valued at the Eurostat non-household price (band IF, excluding taxes, nrg_pc_205: 17.9 cents per kWh in 2025, 22.9 in 2023). Sector totals at fixed prices. The retail price is only a proxy for the cost of renewable contracts.*

## References

Ansari, A. F., Shchur, O., Küken, J., Auer, A., Han, B., Mercado, P., Rangapuram, S. S., Shen, H., Stella, L., Zhang, X., Goswami, M., Kapoor, S., Maddix, D. C., Guerron, P., Hu, T., Yin, J., Erickson, N., Desai, P. M., Wang, H., … Bohlke-Schneider, M. (2025). *Chronos-2: From Univariate to Universal Forecasting* (arXiv:2510.15821). arXiv. https://doi.org/10.48550/arXiv.2510.15821

Bergmeir, C., Hyndman, R. J., & Benítez, J. M. (2016). Bagging exponential smoothing methods using STL decomposition and Box–Cox transformation. *International Journal of Forecasting*, *32*(2), 303–312. https://doi.org/10.1016/j.ijforecast.2015.07.002

Cerqueira, V., Roque, L., & Soares, C. (2025). Modelradar: Aspect-based forecast evaluation. *Machine Learning*, *114*(10), 229. https://doi.org/10.1007/s10994-025-06877-z

Cerqueira, V., Torgo, L., & Soares, C. (2022). A case study comparing machine learning with statistical methods for time series forecasting: Size matters. *Journal of Intelligent Information Systems*, *59*(2), 415–433. https://doi.org/10.1007/s10844-022-00713-9

Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2018). Statistical and Machine Learning forecasting methods: Concerns and ways forward. *PLOS ONE*, *13*(3), e0194889. https://doi.org/10.1371/journal.pone.0194889

Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2020). The M4 Competition: 100,000 time series and 61 forecasting methods. *International Journal of Forecasting*, *36*(1), 54–74. https://doi.org/10.1016/j.ijforecast.2019.04.014

Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting*, *38*(4), 1346–1364. https://doi.org/10.1016/j.ijforecast.2021.11.013

Olivares, K. G., Challu, C., Marcjasz, G., Weron, R., & Dubrawski, A. (2023). Neural basis expansion analysis with exogenous variables: Forecasting electricity prices with NBEATSx. *International Journal of Forecasting*, *39*(2), 884–900. https://doi.org/10.1016/j.ijforecast.2022.03.001

Pianosi, F., & Wagener, T. (2018). Distribution-based sensitivity analysis from a generic input-output sample. *Environmental Modelling & Software*, *108*, 197–207. https://doi.org/10.1016/j.envsoft.2018.07.019
