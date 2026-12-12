# RNN480 — Forecasting Next-Lap Times in Formula 1

**Caden Kim, Harshvardhan Kaul** · University of Arizona, CSC 480

This project compares simple baselines, linear and ridge regression, and recurrent neural networks
(LSTM, GRU) for predicting a Formula 1 driver's **next lap time**. It uses 77,792 laps from 70 races in
2023–2025, collected from the [OpenF1](https://openf1.org) API.

We treat it as supervised time-series regression. The questions are whether recurrent networks beat
simpler forecasting methods, and which inputs actually help.

---

## Key findings

- **Previous-clean-lap persistence is the best overall method:** 0.482 s MAE and 1.228 s RMSE on the 2025 test season.
- **The best neural model is a GRU without previous-year references:** 0.569 s MAE and 1.341 s RMSE.
- **GRUs do much better after pit stops.** On the first lap after a pit out-lap, the full GRU cuts MAE
  from 2.154 s (persistence) to 1.269 s, which is 41.1% lower.
- **Multi-lap sequences matter most** among the three ablations. Previous-year circuit references show
  no reliable benefit.

---

## Results

Test season 2025, clean target laps after lap 10, in seconds. Neural results are means ± population
standard deviation over seeds 0, 1 and 2.

| Model | Val. MAE | Test MAE | Test RMSE |
|---|---|---|---|
| Previous clean lap | 0.563 | **0.482** | **1.228** |
| GRU, no reference | 0.577 | 0.569 ± 0.033 | 1.341 ± 0.041 |
| GRU | 0.591 | 0.586 ± 0.023 | 1.355 ± 0.043 |
| GRU, no direct context | 0.589 | 0.598 ± 0.012 | 1.381 ± 0.026 |
| Rolling clean mean | 0.660 | 0.600 | 1.427 |
| LSTM | 0.619 | 0.614 ± 0.002 | 1.449 ± 0.011 |
| LSTM, no reference | 0.625 | 0.614 ± 0.006 | 1.440 ± 0.009 |
| GRU, single recurrent lap | 0.650 | 0.620 ± 0.006 | 1.488 ± 0.010 |
| Ridge (α = 10) | 1.118 | 0.778 | 1.601 |
| Linear regression | 1.124 | 0.786 | 1.619 |

The regression scores come from the archived regression run; the neural scores come from the updated full experiment.

![Overall test error](outputs/fig1_overall_error.png)

### Error by race situation

Test MAE in seconds on clean target laps. Bold marks the lowest error in each column.

| Model | Steady | Late stint | Recent pit / SC | After pit out-lap | After SC / VSC |
|---|---|---|---|---|---|
| Previous clean lap | **0.343** | **0.417** | **0.500** | 2.154 | **2.095** |
| Rolling clean mean | 0.366 | 0.467 | 0.784 | 2.112 | 2.344 |
| LSTM | 0.435 | 0.484 | 0.883 | 1.387 | 2.320 |
| LSTM, no reference | 0.436 | 0.483 | 0.882 | 1.368 | 2.352 |
| GRU | 0.417 | 0.480 | 0.830 | 1.269 | 2.254 |
| GRU, no reference | 0.399 | 0.459 | 0.820 | **1.249** | 2.171 |
| GRU, no race context | 0.400 | 0.489 | 0.840 | 1.671 | 2.607 |
| GRU, single lap | 0.442 | 0.474 | 0.913 | 1.261 | 2.311 |
| *Target laps* | *8,454* | *3,617* | *6,664* | *521* | *258* |

Situations: *late stint* = tyres 25+ laps old; *recent pit / SC* = a pit stop or SC/VSC somewhere in the
input window; *after pit out-lap* = the first lap after the out-lap; *after SC / VSC* = the first lap after
an SC/VSC lap. The networks only beat persistence on the lap after a pit stop.

![Error by situation](outputs/fig2_error_by_situation.png)

### Ablations (relative to the full GRU)

Positive changes mean worse performance.

| Configuration | Test MAE | Change | Test RMSE | Change |
|---|---|---|---|---|
| Full GRU | 0.586 | – | 1.355 | – |
| No historical reference | 0.569 | −2.9% | 1.341 | −1.0% |
| No direct race context | 0.598 | +2.0% | 1.381 | +1.9% |
| Single recurrent lap | 0.620 | +5.8% | 1.488 | +9.8% |

Each ablation keeps the selected hyperparameters, eight-lap windows and seeds fixed. These are measured
differences, not tests of statistical significance. The additional ablation experiments are exploratory.

---

## Three novelties

1. **Direct race-context feature engineering.** There are 16 per-lap features: normalised lap time,
   missingness, tyre age, compound, race fraction, track status and pit flags. A next-lap context adds
   the projected race fraction and tyre age. Removing them raises GRU test MAE from 0.586 to 0.598 s.
   On the lap after a pit out-lap, error rises from 1.269 to 1.671 s.
2. **Condition-matched previous-year references.** Previous-year clean laps at the same circuit are
   matched by race fraction, tyre age and compound. The driver's own curve is used when they have ≥ 10
   clean laps, otherwise the field curve, otherwise a neutral fallback. A field-median difference within
   6% serves as the layout check. Removing the reference *improves* GRU MAE (0.586 → 0.569 s), so it may
   add noise rather than signal.
3. **Multi-lap recurrent forecasting.** We tested windows of 5, 8 and 10 laps and selected 8. Limiting
   the GRU's recurrent branch to the latest lap raises MAE from 0.586 to 0.620 s and RMSE from 1.355 to
   1.488 s, which is the largest drop in performance among the ablations.

---

## Data

- **Source:** six OpenF1 endpoints: `sessions`, `laps`, `drivers`, `stints`, `pit`, `race_control`.
- **Coverage:** 22 races from 2023, 24 from 2024 and 24 from 2025. Session 9086 (2023 round 6) is
  excluded because OpenF1 returned no laps for it.
- **Track status:** SC, VSC and red-flag intervals are rebuilt from race-control deployment and ending
  messages. After fixing an interval-closing bug, SC shares are 4.3% / 3.0% / 5.5% for 2023 / 2024 / 2025.
- **Target:** lap time ÷ the driver's median clean lap in that race, with a valid-lap median as fallback.
  Predictions are multiplied by that median to convert back to seconds.
- **Clean target:** timed, not lap 1, no pit entry or exit, no SC/VSC/red, and a ratio between 0.85 and
  1.30. The main evaluation uses clean targets after lap 10 (19,514 test laps).

Full cleaning rules and per-season statistics are in
[`data/processed/data_quality.md`](data/processed/data_quality.md).

### Split (by race, chronological)

| Split | Races selected | Races |
|---|---|---|
| Training | 2023 and the first 16 races of 2024 | 38 |
| Validation | Last 8 races of 2024 | 8 |
| Test | All 2025 races | 24 |

Splitting by race keeps neighbouring laps of the same race from appearing in both training and evaluation.

---

## Models

| Model | Description |
|---|---|
| Previous clean lap | Last eligible lap in a 10-lap window |
| Rolling clean mean | Mean of eligible laps among the last 5 |
| Linear regression | 5 lagged lap ratios + 23 features; median imputation and standardisation fitted on training data |
| Ridge | Same inputs with an L2 penalty; α chosen from {0.01, 0.1, 1, 10, 100, 1000} by validation MAE (selected: 10) |
| LSTM / GRU | Recurrent branch over recent laps + dense branch for context → dense output; predicts a correction to the rolling clean mean |

**Neural training:** Adam, Huber loss and early stopping (patience 4), up to 25 epochs, batch size 256.
Six configurations per architecture were searched on validation MAE, varying history length, hidden
units, layers, dropout, learning rate and prediction base.

**Selected configuration (both LSTM and GRU):** 8-lap window, 128 hidden units, 1 recurrent layer,
dropout 0.3, learning rate 0.003, rolling-mean prediction base.

---

## Repository layout

```
RNN480/
├── f1lap/
│   ├── data_pipeline.py      # download OpenF1 data, clean, normalise, build features and references
│   ├── linear_ridge.py       # linear regression + ridge baselines
│   ├── week3_lstm_gru.py     # LSTM / GRU search, multi-seed training, evaluation, naive baselines
│   └── make_charts.py        # report figures + combined results table
├── data/
│   ├── raw/openf1/           # one cached parquet per race (YYYY_RR.parquet)
│   └── processed/            # laps.parquet, races.parquet, data_quality.md / .csv
├── outputs/                  # results tables, tuned configs and figures
└── requirements.txt
```

### Output files

| File | Contents |
|---|---|
| `combined_results.csv` | Every model in one table (test MAE / RMSE ± std) |
| `week3_results.csv` | Naive, LSTM, GRU and ablations: validation and test metrics |
| `week3_by_situation.csv` | Test MAE by race situation |
| `week3_tuning_val.csv` | Every tuning trial and its validation score |
| `week3_best_configs.json` | Selected LSTM and GRU hyperparameters |
| `linear_ridge_metrics.csv` | Linear / ridge on validation and test, clean and all-lap sets |
| `fig1_overall_error.png` | Overall test error chart |
| `fig2_error_by_situation.png` | Error vs. persistence by race situation |

---

## Reproducing

```bash
pip install -r requirements.txt
pip install requests                      # used by data_pipeline.py for the OpenF1 API

python3 f1lap/data_pipeline.py            # 1. build the dataset (2023–2025; cached, resumable)
python3 f1lap/linear_ridge.py             # 2. linear + ridge baselines
python3 f1lap/week3_lstm_gru.py           # 3. full LSTM / GRU run (6 trials, 25 epochs, 3 seeds)
python3 f1lap/make_charts.py              # 4. figures + combined results table
```

The reported neural scores use the full training run. `week3_lstm_gru.py --quick` (2 trials, 6 epochs,
2 seeds, about 5 minutes) is only a check that everything runs. Use `tensorflow-cpu` if you have no GPU.

**Useful options**

- `data_pipeline.py --years FIRST LAST --force`. Requests are throttled to one every 2.2 s
  (`OPENF1_MIN_INTERVAL`). Set `OPENF1_TOKEN` to send an OpenF1 bearer token.
- `linear_ridge.py --data PATH --output PATH`
- `week3_lstm_gru.py --laps PATH --trials N --epochs N --seeds N`
- `make_charts.py --dir PATH`

The results in `outputs/` come from the updated full experiment reported in the paper.

---

## Limitations and future work

- **Retrospective normalisation:** the driver's median is computed over the completed race, so absolute
  errors are slightly optimistic compared with live forecasting. All models share the same targets, so
  the comparison is fair.
- The GRU does not beat persistence after SC/VSC laps in the updated run.
- **Next steps:**
  - switch between persistence in steady running and a GRU after pit exits, with the switching rule
    chosen on validation data;
  - add clean-lap summaries to the regression models;
  - compare MAE loss with Huber loss;
  - test a running normalisation that works live;
  - evaluate on more seasons.

---

## References

1. OpenF1. Historical Formula 1 data API. https://openf1.org/
2. A. E. Hoerl and R. W. Kennard. Ridge regression: biased estimation for nonorthogonal problems. *Technometrics*, 12(1):55–67, 1970.
3. S. Hochreiter and J. Schmidhuber. Long short-term memory. *Neural Computation*, 9(8):1735–1780, 1997.
4. K. Cho et al. Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP*, 2014.