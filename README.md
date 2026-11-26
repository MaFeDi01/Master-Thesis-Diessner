# Forecasting and Simulating Data-Centre Electricity Demand in Ireland

Code for the Master's thesis (MiM, Business Data Analytics, ISEG Lisbon) by Maximilian Diessner, supervised by Prof. Carlos Costa.

The thesis follows Design Science Research with two iterations:

1. **Forecasting with scarce data:** statistical and deep-learning models on 44 quarters of metered data-centre consumption (CSO, MEC02, 2015Q1–2025Q4). Exogenous inputs, augmentation and transfer learning are tested as ways to compensate for the short sample.
2. **Calibrated stock-flow simulation:** installed capacity, ramp-up and utilisation, calibrated on the same series. It is used for grid-connection policy scenarios to 2030 and their system impacts with and without the 80% additionality requirement.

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
| `08_simulation.py` | 5.5–5.8 | Bayesian calibration, backtest with CRPS and conformal intervals, scenarios with counterfactual and common random numbers, system outputs, Spearman/PAWN sensitivity, PRIM |

`common.py` holds the data loader, the backtest design (expanding window, 24 initial quarters, horizon 4, step 1, 17 folds) and the significance tests.

## Data

`data/ireland_quarterly.csv`, 2015Q1–2025Q4:

- `dc_gwh`: metered electricity consumption of data centres, GWh (CSO, MEC02)
- `nvidia_dc_revenue`, `msft_capex`, `googl_capex`, `amzn_capex`, `meta_capex`: USD million (company filings)
- `employment_nace_j`: employment in information and communication, thousands (CSO, QLF07)
- `price_if`, `price_ie`: non-household electricity price excl. taxes, EUR/kWh, bands IF and IE (Eurostat, nrg_pc_205). These are semi-annual values, held for both quarters.

Scripts 06 and 07 download Eurostat, SMARD and Destatis data at run time.

## Running

```bash
pip install -r requirements.txt
python 01_forecasting_benchmark.py
```

To run in Google Colab:

```python
!git clone <repository-url>
%cd <repository-name>
!pip install -q -r requirements.txt
!python 08_simulation.py
```

Neural models run on CPU or GPU and take about 10–20 minutes per script. The simulation takes about 30 seconds.

## Notes

- Neural models use default settings without tuning, because the short series leaves no separate validation window.
- Exogenous models use realised input values in the test windows, which gives them an information advantage.
- Scenario inputs marked `ASSUMPTION` in `08_simulation.py` are scenario parameters, not data.
- Capacity anchors in `08_simulation.py` are installed IT capacity from Host in Ireland and Bitpower market reports (2019Q2–2024Q4); design power is converted with the design/IT ratio of 1.32 reported in the same series. Every scenario input carries its source in a code comment (see Appendix A.4 of the thesis).
- Appendix B sensitivity runs: set `W_ANCHOR` to 0.5 or 2.0 (Table B1) or `DESIGN_TO_IT` to 1.20 or 1.45 (Table B2) at the top of `08_simulation.py` and rerun; the main run uses 1.0 and 1.32.
