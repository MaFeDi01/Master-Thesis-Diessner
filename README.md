# Forecasting and Simulating Data-Centre Electricity Demand in Ireland

Code for the Master's thesis (MiM, Business Data Analytics, ISEG Lisbon) by Maximilian Diessner, supervised by Prof. Carlos Costa.

The thesis follows Design Science Research with two iterations:

1. **Forecasting with scarce data:** statistical and deep-learning models on 44 quarters of metered data-centre consumption (CSO, MEC02, 2015Q1–2025Q4). Exogenous inputs, augmentation and transfer learning are tested as ways to compensate for the short sample.
2. **Calibrated stock-flow simulation:** installed capacity, ramp-up and utilisation, calibrated on the same series. It is used for grid-connection policy scenarios to 2030 and their system impacts with and without the 80% additionality requirement.

## Online appendix

[`ONLINE_APPENDIX.md`](ONLINE_APPENDIX.md) holds the parts of the thesis appendix that are not printed in the thesis: the augmentation and pretraining settings (A.2, continued), the robustness checks of Appendix B (B.1–B.4, Table B1) and the supplementary Tables C1–C4 and C6–C8, with their references. Section and table numbers follow the thesis.

## Scripts

| Script | Thesis section | Content |
|---|---|---|
| `01_forecasting_benchmark.py` | 5.1–5.2 | ARIMA, ETS, Auto-ARIMA, Drift, Theta, naive benchmarks, ARIMAX, NBEATSx, NBEATS, N-HiTS, LSTM; fixed-m Diebold-Mariano, HLN and fold-bootstrap tests |
| `02_lasso_check.py` | 5.2 | Lasso autoregression with and without CapEx inputs |
| `03_employment_exogenous.py` | 5.2 | ARIMA with NACE J employment |
| `04_price_exogenous.py` | 5.2 | ARIMAX and NBEATSx with the non-household electricity price |
| `05_bootstrap_augmentation.py` | 5.3 | Bagging and augmentation (Box-Cox, STL, moving-block bootstrap) |
| `06_panel_pretraining.py` | 5.3 | NBEATS pretrained on Eurostat national electricity supply, zero-shot |
| `07_germany_robustness.py` | 5.2 | SARIMA vs SARIMAX on German monthly grid load |
| `09_foundation_models.py` | 5.1–5.3 (extension) | Zero-shot Chronos-2 and TimesFM 3.0, with and without CapEx covariates |
| `10_accuracy_details.py` | 5.1–5.2 (extension) | MASE, skill, bias, accuracy by horizon and origin year, 8-quarter backtest, model confidence set, interval coverage and quantile loss; run after 01, 08 and 09 |
| `11_sections_6_7.py` | 5.4–5.5 | Simulation vs ARIMA by fold and 2030 extrapolations of the statistical models; run after 01 and 08 |
| `12_figure4.py` | 5.1 | Figure 4 (MAE by horizon) from the CSV files written by 10 |
| `08_simulation.py` | 5.5–5.8 | Bayesian calibration, backtest with CRPS and conformal intervals, scenarios with counterfactual and common random numbers, system outputs (80% rule: none, CRU scope 2030, full), emission decomposition, Spearman/PAWN sensitivity, PRIM. Pipeline booked net of capacity already in the model (`PIPE_MODE=net`, default); `PIPE_MODE=gross` gives the upper variant of Table C7 (`08_output_log_gross.txt`) |
| `13_survey.py` | 4.4, 5.7, C.1 | Consent and cut-off filter (18 Dec 2026), validation, conversion and pooling of the expert estimates; participant, descriptive, leave-one-out, policy and driver tables (`survey_tables.docx`); read by 08 from `data/survey_responses.xlsx`. 08 then adds the comparison with/without expert inputs (`survey_impact_table.docx`), drivers vs PAWN and the on-site water comparison |

`common.py` holds the data loader, the backtest design (expanding window, 24 initial quarters, horizon 4, step 1, 17 folds) and the significance tests.

## Data

`data/ireland_quarterly.csv`, 2015Q1–2025Q4:

- `dc_gwh`: metered electricity consumption of data centres, GWh (CSO, MEC02)
- `nvidia_dc_revenue`, `msft_capex`, `googl_capex`, `amzn_capex`, `meta_capex`: USD million (company filings)
- `employment_nace_j`: employment in information and communication, thousands (CSO, QLF07)
- `price_if`, `price_ie`: non-household electricity price excl. taxes, EUR/kWh, bands IF and IE (Eurostat, nrg_pc_205). These are semi-annual values, held for both quarters.

`06_panel_pretraining.py` reads the Eurostat snapshot `data/eurostat_nrg_cb_em.json` (retrieved 23 December 2026) and downloads only if the file is missing. `07_germany_robustness.py` still downloads SMARD and Destatis data at run time, so its result can change if the sources revise their data.

## Running

```bash
pip install -r requirements.txt
python 01_forecasting_benchmark.py
```

To run in Google Colab:

```python
!git clone https://github.com/MaFeDi01/Master-Thesis-Diessner.git
%cd Master-Thesis-Diessner
!pip install -q -r requirements.txt
!python 13_survey.py
!python 08_simulation.py
!python check_results.py
```

Neural models run on CPU or GPU and take about 10–20 minutes per script. The simulation takes about 30 seconds.

## Notes

- Neural models use default settings without tuning, because the short series leaves no separate validation window.
- Exogenous models use realised input values in the test windows, which gives them an information advantage.
- Scenario inputs marked `ASSUMPTION` in `08_simulation.py` are scenario parameters, not data.
- Capacity anchors in `08_simulation.py` are installed IT capacity from Host in Ireland and Bitpower market reports (2019Q2–2024Q4); design power is converted with the design/IT ratio of 1.32 reported in the same series. Every scenario input carries its source in a code comment (see Appendix A.4 of the thesis).
- `08_simulation.py` forces single-threaded linear algebra: with multi-threaded BLAS, or on another processor type, the ill-conditioned fold calibrations before 2023 can land on another optimum (backtest MAE of the simulation 96.1 instead of 92.4 GWh); scenarios are unaffected.
- Pipeline conversion (`PIPE_UNIT`): default `mixed` draws the factor (model MW per MW of contracted import capacity) uniformly between 1/1.32 and 1; `grid` fixes it at 1 and `it` at 1/1.32 (Table C7; `08_output_log_factor1.txt`, `08_output_log_it.txt`).
- Table C8: `sim_cost_view.csv` values the scenario volumes at the Eurostat band IF price (2025, 2023); no price model.
- Table C7 (upper variant): run `PIPE_MODE=gross python 08_simulation.py` in a copy of the folder, because it overwrites the CSV and figure outputs.
- Appendix B sensitivity runs: set the environment variable `W_ANCHOR` to 0.5 or 2.0 (Appendix B.1, anchor weight) or `DESIGN_TO_IT` to 1.20 or 1.45 (Appendix B.1, conversion ratio) and rerun in a copy of the folder; the main run uses 1.0 and 1.32 (logs `08_output_log_B1_*.txt`, `08_output_log_B2_*.txt`).

## U_max upper bound (Appendix B.1)
`UMAX_UB` (default 1.0) sets the upper bound of U_max in least squares and the posterior. `UMAX_UB=1.5 python 08_simulation.py` reproduces the sensitivity in Appendix B.1 (log: 08_output_log_umax15.txt).

## Policy-weighted scenarios (Appendix B.4)
The last block of 08 writes sim_policy_weighted.csv (own generator SEED+4; base results unchanged).

## Reproducibility
- `08_simulation.py` and `13_survey.py` are deterministic: every random step has its own fixed seed, and BLAS runs single-threaded. With `requirements-simulation.txt` they reproduce every value checked by `check_results.py`, with one exception that depends on the processor: the backtest MAE of the simulation is 92.4 GWh (reported) or 96.1 GWh. On x86 processors with AVX-512, `OPENBLAS_CORETYPE=SKYLAKEX python 08_simulation.py` gave the reported value. Other package versions can shift the last digit.
- The neural models (01, 05, 06) use fixed seeds (`random_seed`); `09_foundation_models.py` prints the Hugging Face commit of the weights it loads. The reported run used

```
export CHRONOS_REVISION=915ec4364a8c2ad819c5cbfaf17fb092943969b0
export TIMESFM_REVISION=297aa8f81ab7e152fa70c00de64e2da596d50572
```

(Google Colab, Python 3.13, T4 GPU, versions in `requirements.txt`, 23 December 2026). Set `FORCE_CPU=1` to run on the CPU. `06_panel_pretraining.py` reads the Eurostat snapshot `data/eurostat_nrg_cb_em.json` (retrieved 23 December 2026) and downloads only if it is missing. Results on a GPU, or with other versions, may differ in the last digit.
- `data/survey_responses.xlsx` holds the survey in anonymised form (no names or e-mail addresses, completion date only, groups with fewer than three respondents merged); it reproduces all results exactly.
- After a run, `python check_results.py` compares the outputs with the values reported in the thesis: simulation values must match exactly (see the exception above); neural and foundation-model values are flagged if they differ.
