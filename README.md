# F1 next-lap-time forecasting - Weeks 1-3

```
pip install -r requirements.txt
python -m f1lap.data_pipeline          # Week 1: pull 2018-2025 via FastF1, clean, align, data-quality report
python -m f1lap.train_stage1           # Weeks 2-3: baselines + LSTM/GRU, tune on 2024, test once on 2025
```
Add `--synthetic` to either command to run on a simulated dataset (offline smoke test only).
`train_stage1 --quick` uses a tiny budget (2 trials, 6 epochs) to check that everything runs.

The first pipeline run downloads ~170 races (FastF1 caches them in `data/fastf1_cache`, and the minimal lap
tables go to `data/raw/*.parquet`, so re-runs are fast and resumable; failed sessions are listed in the report).

| Week | What | Where |
|---|---|---|
| 1 | Load, clean, flag, normalise per driver-race, align with previous year's race, data-quality summary | `f1lap/data_pipeline.py` -> `data/processed/{laps.parquet, data_quality.md}` |
| 2 | k-lap windows, naive baselines, ARX/Ridge, LightGBM, time-aware validation | `f1lap/windows.py`, `baselines.py`, `metrics.py` |
| 3 | LSTM + GRU, hyper-parameter search, error analysis after pit stops / SC restarts | `f1lap/nn_models.py`, `train_stage1.py` -> `outputs/stage1_*.{md,csv,png}` |

## Design decisions worth knowing
* **Split**: train 2018-2023, tune/early-stop on 2024, 2025 is first loaded after every choice is made.
* **Target / metric**: next lap time divided by the driver's median clean lap in that race; all errors are reported
  in seconds. Primary scoring set = "clean" target laps (no pit in/out, SC/VSC, red, lap 1); a second number scores
  every timed lap. Every model is scored on the same rows (target lap > 10) whatever its window length.
* **Previous-year reference**: matched on lap fraction + tyre age + compound (same driver if possible, else the field
  median curve), restricted to a layout-compatible race at the same circuit. Row n describes lap n+1 assuming *no*
  pit stop, so whether the driver actually pits cannot leak in.
* **Naive baselines include "previous clean lap" and "rolling clean mean"**, because plain previous-lap is terrible
  after out-laps and SC laps and would flatter any model.
* **Learned models** can predict the ratio directly or the residual from the rolling clean mean (`base` in the NN
  search; `resid`/`direct` for LightGBM).
* **AR/ARIMA**: implemented as a pooled ARX ridge regression (lags + tyre age + track status + pit flags), not
  per-sequence ARIMA fits.
* **Known caveat**: the normaliser (driver median) uses the whole race, so it is not strictly causal. All models share it.
* **No previous-year history** (2018, new circuits, layout changes): reference = 1.0 plus availability flags. The
  proposal's "fall back to circuit average over earlier years" is not implemented separately.
* Framework is TensorFlow/Keras 3 (`pip install tensorflow-cpu` if you have no GPU).
