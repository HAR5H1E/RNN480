"""Next-lap linear and ridge baselines for RNN480.

Split (by race, same as the LSTM/GRU script): train = 2023 + first 2/3 of 2024, validation = last 1/3 of 2024,
test = 2025. Scored on clean target laps with lap > 10, in seconds.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
KEYS = ['year', 'round', 'driver']
BASE = ['tyre_age', 'lap_frac', 'next_age', 'next_frac', 'c_soft',
        'c_medium', 'c_hard', 'c_inter', 'c_wet', 'pit_in', 'pit_out',
        'st_yellow', 'st_sc', 'st_vsc', 'st_red', 'lt_missing',
        'ref_m2', 'ref_m1', 'ref_0', 'ref_p1', 'ref_p2',
        'ref_has_driver', 'ref_has_field']


def prepare(laps):
    d = laps.sort_values(KEYS + ['lap']).copy()
    g = d.groupby(KEYS, sort=False)
    features = BASE.copy()
    for lag in range(5):
        name = f'lap_ratio_lag_{lag}'
        d[name] = g['lt_norm'].shift(lag)
        features.append(name)
    for col in ['y_ratio', 'lap_time_s', 'ok_clean', 'ok_all', 'lap']:
        d['target_' + col] = g[col].shift(-1)
    d = d.loc[(d.target_lap == d.lap + 1) & (d.target_lap > 10)
              & d.target_y_ratio.notna() & (d.median_s > 0)].copy()
    return d, features


def model(estimator):
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), estimator)


def score(estimator, rows, features, mask):
    subset = rows.loc[rows[mask].eq(True)]
    if subset.empty:
        raise ValueError(f'No eligible rows for {mask}')
    pred = estimator.predict(subset[features]) * subset.median_s.to_numpy()
    actual = subset.target_lap_time_s.to_numpy()
    return dict(n=len(subset), mae_s=mean_absolute_error(actual, pred),
                rmse_s=np.sqrt(mean_squared_error(actual, pred)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=ROOT / 'data/processed/laps.parquet')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/linear_ridge_metrics.csv')
    args = parser.parse_args()
    d, features = prepare(pd.read_parquet(args.data))
    last = d.groupby('year')['round'].transform('max')
    is_val = (d.year == 2024) & (d['round'] > last * (1 - 1 / 3))   # last third of the 2024 races
    train = d.loc[(d.year <= 2024) & ~is_val & d.target_ok_clean.eq(True)]
    val = d.loc[is_val]
    if train.empty or val.empty:
        raise ValueError('Training or validation season is missing')
    print(f'Train: {len(train)} clean targets | Validation: {len(val)} candidates')
    linear = model(LinearRegression()).fit(train[features], train.target_y_ratio)
    candidates = []
    for alpha in [0.01, 0.1, 1, 10, 100, 1000]:
        ridge = model(Ridge(alpha=alpha)).fit(train[features], train.target_y_ratio)
        mae = score(ridge, val, features, 'target_ok_clean')['mae_s']
        candidates.append((mae, alpha, ridge))
    _, best_alpha, ridge = min(candidates, key=lambda x: x[0])
    print(f'Best alpha: {best_alpha}')
    test = d.loc[d.year == 2025]
    results = []
    for name, estimator in [('Linear', linear), ('Ridge', ridge)]:
        for split, rows in [('validation', val), ('test', test)]:
            for mask in ['target_ok_clean', 'target_ok_all']:
                results.append(dict(model=name, split=split, subset=mask,
                                    alpha=best_alpha if name == 'Ridge' else 0,
                                    **score(estimator, rows, features, mask)))
    output = pd.DataFrame(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(output.round(4).to_string(index=False))


if __name__ == '__main__':
    main()