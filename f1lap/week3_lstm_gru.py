"""WEEK 3 - LSTM and GRU (ONE self-contained file: needs only data/processed/laps.parquet).

    pip install tensorflow keras pandas numpy pyarrow
    python3 week3_lstm_gru.py --quick      # ~5 min, checks everything runs
    python3 week3_lstm_gru.py              # full run (default: 6 settings per network, 25 epochs, 3 seeds)

What it does
  1. random-searches LSTM and GRU settings, scoring each on the VALIDATION races only
  2. retrains the best LSTM and best GRU with 3 seeds, plus an LSTM with the previous-year reference switched off
  3. scores the TEST season (2025) once and saves tables to outputs/

TO COMPARE FAIRLY WITH OTHER MODELS (e.g. a teammate's ridge / linear), they must use the SAME:
  * split by race: train = 2023 + first 2/3 of 2024, val = last 1/3 of 2024, test = 2025   (assign_split below)
  * target: next lap's y_ratio (lap time / driver's median clean lap), scored in seconds
  * scored rows: 'clean' target laps (ok_clean) with lap number > 10   (evaluate below, K_MAX = 10)
"""
import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import keras                                   # noqa: E402
import numpy as np                             # noqa: E402
import pandas as pd                            # noqa: E402
import tensorflow as tf                        # noqa: E402
from keras import layers                       # noqa: E402
from numpy.lib.stride_tricks import sliding_window_view   # noqa: E402

# ---------------------------------------------------------------------------------------
# SETTINGS - edit here
# ---------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "f1lap" else HERE
LAPS_FILE = ROOT / "data" / "processed" / "laps.parquet"
OUT_DIR = ROOT / "outputs"
VAL_YEAR, VAL_FRACTION, TEST_YEAR = 2024, 1 / 3, 2025
K_MAX = 10          # every model is scored only on target laps > K_MAX so all window sizes see the same rows


def assign_split(laps):
    """train / val / test for each row, decided per race (a race is never split)."""
    split = pd.Series("train", index=laps.index)
    last_round = laps.groupby("year")["round"].transform("max")
    split[(laps["year"] == VAL_YEAR) & (laps["round"] > last_round * (1 - VAL_FRACTION))] = "val"
    split[laps["year"] == TEST_YEAR] = "test"
    return split


# ======================================================================================
# WINDOWS
# ======================================================================================



SEQ_FEATURES = ["lt_norm", "lt_missing", "tyre_age", "c_soft", "c_medium", "c_hard", "c_inter", "c_wet",
                "lap_frac", "st_yellow", "st_sc", "st_vsc", "st_red", "pit_in", "pit_out", "lap1"]
CTX_FEATURES = ["next_frac", "next_age", "ref_m2", "ref_m1", "ref_0", "ref_p1", "ref_p2",
                "ref_has_driver", "ref_has_field"]
REF_IDX = list(range(2, 9))                  # ctx columns that come from the previous-year reference
IDX = {n: i for i, n in enumerate(SEQ_FEATURES)}
BUCKETS = ["steady", "late_stint", "recent_event", "post_pit", "sc_restart"]


def clean_mask(X):
    """(N,k) True where a window lap is an ordinary racing lap (timed, no pit/SC/VSC/red, not lap 1)."""
    bad = sum(X[:, :, IDX[n]] for n in ("lt_missing", "pit_in", "pit_out", "st_sc", "st_vsc", "st_red", "lap1"))
    return bad == 0


def rolling_clean_mean(X, m=None):
    X = X if m is None else X[:, -m:]
    msk, lt = clean_mask(X), X[:, :, IDX["lt_norm"]]
    cnt = msk.sum(1)
    return np.where(cnt > 0, (lt * msk).sum(1) / np.maximum(cnt, 1), 1.0)


def last_clean(X, base):
    msk, lt = clean_mask(X), X[:, :, IDX["lt_norm"]]
    rev = msk[:, ::-1]
    pos = X.shape[1] - 1 - rev.argmax(1)
    return np.where(rev.any(1), lt[np.arange(len(X)), pos], base)


def make_buckets(X):
    """Error-analysis regimes (precedence: later overrides earlier)."""
    ev = (sum(X[:, :, IDX[n]] for n in ("pit_in", "pit_out", "st_sc", "st_vsc")) > 0).any(1)
    b = np.full(len(X), "steady", dtype=object)
    b[X[:, -1, IDX["tyre_age"]] >= 25] = "late_stint"          # old tyres: degradation / tyre cliff
    b[ev] = "recent_event"                                      # pit stop or SC/VSC somewhere in window
    b[X[:, -1, IDX["pit_out"]] > 0] = "post_pit"                # target = first lap after the out-lap
    b[(X[:, -1, IDX["st_sc"]] + X[:, -1, IDX["st_vsc"]]) > 0] = "sc_restart"   # target = first lap after SC/VSC lap
    return b


@dataclass
class WindowSet:
    k: int
    X: np.ndarray
    C: np.ndarray
    y: np.ndarray            # ratio (NaN if next lap untimed)
    med: np.ndarray          # driver-race median in seconds (ratio -> seconds)
    ok_clean: np.ndarray
    ok_all: np.ndarray
    meta: pd.DataFrame
    base: np.ndarray         # rolling mean of clean laps in the window (fallback 1.0)
    bucket: np.ndarray

    @property
    def eval_mask(self):
        """Common scoring rows for every k: target lap > K_MAX."""
        return self.meta["lap"].to_numpy() > K_MAX

    def __len__(self):
        return len(self.y)


def make_windows(laps, split, k):
    """split in {"train","val","test"}; `laps` must carry the `split` column (added by assign_split below)."""
    d = laps[laps["split"] == split]
    Xs, Cs, cols = [], [], {n: [] for n in ("y", "med", "ok_clean", "ok_all", "year", "round", "driver", "lap")}
    for (yr, rd, drv), g in d.groupby(["year", "round", "driver"], sort=False):
        n = len(g)
        if n < k + 1:
            continue
        A = g[SEQ_FEATURES].to_numpy(np.float32).astype(np.float32)
        W = sliding_window_view(A, k, axis=0)[:-1].transpose(0, 2, 1)       # (n-k, k, F): window ends at row t
        Xs.append(W)
        Cs.append(g[CTX_FEATURES].to_numpy(np.float32)[k - 1:n - 1])        # context of row t (describes lap t+1)
        cols["y"].append(g["y_ratio"].to_numpy()[k:]); cols["med"].append(g["median_s"].to_numpy()[k:])
        cols["ok_clean"].append(g["ok_clean"].to_numpy()[k:]); cols["ok_all"].append(g["ok_all"].to_numpy()[k:])
        cols["lap"].append(g["lap"].to_numpy()[k:])
        cols["year"].append(np.full(n - k, yr)); cols["round"].append(np.full(n - k, rd))
        cols["driver"].append(np.full(n - k, drv, dtype=object))
    X = np.ascontiguousarray(np.concatenate(Xs))
    cat = {n: np.concatenate(v) for n, v in cols.items()}
    base = rolling_clean_mean(X)
    return WindowSet(k=k, X=X, C=np.concatenate(Cs), y=cat["y"].astype(np.float64), med=cat["med"].astype(np.float64),
                     ok_clean=cat["ok_clean"].astype(bool), ok_all=cat["ok_all"].astype(bool),
                     meta=pd.DataFrame({n: cat[n] for n in ("year", "round", "driver", "lap")}),
                     base=base.astype(np.float64), bucket=make_buckets(X))

# ======================================================================================
# METRICS
# ======================================================================================



def _err(pred, ws, m):
    return (pred[m] - ws.y[m]) * ws.med[m]


def evaluate(pred, ws):
    """pred: ratio predictions for every row of ws. Scored on target laps > K_MAX (same rows for all k)."""
    em = ws.eval_mask
    out = {}
    for name, m in (("clean", ws.ok_clean & em), ("all", ws.ok_all & em)):
        e = _err(pred, ws, m)
        out[f"{name}_MAE"], out[f"{name}_RMSE"], out[f"{name}_n"] = float(np.abs(e).mean()), float(np.sqrt((e ** 2).mean())), int(m.sum())
    for b in BUCKETS:
        m = ws.ok_clean & em & (ws.bucket == b)
        out[f"{b}_n"] = int(m.sum())
        out[f"{b}_MAE"] = float(np.abs(_err(pred, ws, m)).mean()) if m.any() else float("nan")
    return out



# ======================================================================================
# Naive reference (for context only)
# ======================================================================================
def naive_predictions(ws, m):
    """m = number of most recent laps used by the rolling means (<= ws.k)."""
    lt = ws.X[:, :, IDX["lt_norm"]]
    return {
        "prev_lap": lt[:, -1],
        "prev_clean_lap": last_clean(ws.X, ws.base),
        f"rolling_mean_{m}": lt[:, -m:].mean(1),
        f"rolling_clean_mean_{m}": rolling_clean_mean(ws.X, m),
    }




# ======================================================================================
# LSTM / GRU
# ======================================================================================
tf.get_logger().setLevel("ERROR")
CONT = [IDX["lt_norm"], IDX["tyre_age"], IDX["lap_frac"]]           # window columns that need scaling
DEFAULT_CFG = dict(kind="lstm", k=10, hidden=64, layers=1, dropout=0.2, lr=2e-3, base="rolling", use_ref=True)
SPACE = dict(k=[5, 8, 10], hidden=[32, 64, 128], layers=[1, 2], dropout=[0.1, 0.3], lr=[1e-3, 3e-3], base=["rolling", "none"])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ======================================================================================
# Input / target preparation (statistics come from TRAINING windows only)
# ======================================================================================
class Prep:
    def __init__(self, train, cfg):
        self.cfg = cfg
        flat = train.X.reshape(-1, train.X.shape[2])
        self.mu, self.sd = flat[:, CONT].mean(0), flat[:, CONT].std(0) + 1e-6
        self.nf_mu, self.nf_sd = train.C[:, 1].mean(), train.C[:, 1].std() + 1e-6
        self.ys = float((train.y - self.b(train))[train.ok_clean].std())

    def b(self, ws):                                   # what the network predicts a correction to
        return ws.base if self.cfg["base"] == "rolling" else np.ones(len(ws.y))

    def inputs(self, ws):
        X = ws.X.copy()
        X[:, :, CONT] = (X[:, :, CONT] - self.mu) / self.sd
        c = ws.C.copy()
        c[:, 1] = (c[:, 1] - self.nf_mu) / self.nf_sd
        c[:, 2:7] = (c[:, 2:7] - self.mu[0]) / self.sd[0]

    # Ablation 1: Remove previous-year reference
        if not self.cfg["use_ref"]:
            c[:, REF_IDX] = 0.0

    # Ablation 2: Remove direct race-context features
        if not self.cfg.get("use_race_context", True):
            X[:, :, 2:] = 0.0
            c[:, :2] = 0.0

    # Ablation 3: Use only the most recent lap
        if self.cfg.get("last_lap_only", False):
            X = X[:, -1:, :]

        return X, c

    def target(self, ws):
        return ((ws.y - self.b(ws)) / self.ys).astype(np.float32)

    def to_ratio(self, out, ws):
        return out.ravel() * self.ys + self.b(ws)


# ======================================================================================
# The network
# ======================================================================================

# ======================================================================================
# The network
# ======================================================================================
def build_model(cfg, n_feat, n_ctx):
    seq, ctx = keras.Input((cfg["k"], n_feat)), keras.Input((n_ctx,))
    Rnn = layers.LSTM if cfg["kind"] == "lstm" else layers.GRU          # the ONLY difference between the two models
    x = seq
    for i in range(cfg["layers"]):
        x = Rnn(cfg["hidden"], return_sequences=i < cfg["layers"] - 1, dropout=cfg["dropout"])(x)
    c = layers.Dense(16, activation="relu")(ctx)                        # context branch (next-lap info + last year's reference)
    h = layers.Concatenate()([x, c])
    h = layers.Dense(cfg["hidden"], activation="relu")(h)
    h = layers.Dropout(cfg["dropout"])(h)
    model = keras.Model([seq, ctx], layers.Dense(1)(h))
    model.compile(optimizer=keras.optimizers.Adam(cfg["lr"], clipnorm=1.0), loss=keras.losses.Huber(1.0))
    return model


def train_nn(train, val, cfg, seed=0, epochs=25, batch=256, patience=4):
    keras.utils.set_random_seed(seed)
    prep = Prep(train, cfg)
    Xt, Ct = prep.inputs(train)
    Xv, Cv = prep.inputs(val)
    tm, vm = train.ok_clean, val.ok_clean & val.eval_mask               # learn from clean laps only
    model = build_model(
    dict(cfg, k=Xt.shape[1]),
    Xt.shape[2],
    Ct.shape[1])
    model.fit([Xt[tm], Ct[tm]], prep.target(train)[tm], validation_data=([Xv[vm], Cv[vm]], prep.target(val)[vm]),
              epochs=epochs, batch_size=batch, verbose=0, callbacks=[
                  keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True),
                  keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-5)])

    def predict(ws):
        X, c = prep.inputs(ws)
        return prep.to_ratio(model.predict([X, c], batch_size=2048, verbose=0), ws)
    return predict


def sample_cfgs(kind, n, seed=0):
    rng = np.random.default_rng(seed)
    cfgs, seen = [dict(DEFAULT_CFG, kind=kind)], {json.dumps(dict(DEFAULT_CFG, kind=kind), sort_keys=True)}
    for _ in range(500):
        if len(cfgs) >= n:
            break
        c = dict(DEFAULT_CFG, kind=kind, **{k: rng.choice(v).item() for k, v in SPACE.items()})
        if json.dumps(c, sort_keys=True) not in seen:
            seen.add(json.dumps(c, sort_keys=True)); cfgs.append(c)
    return cfgs


def mean_std(evals, key):
    v = [e[key] for e in evals]
    return float(np.mean(v)), float(np.std(v))


# ======================================================================================
# RUN
# ======================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--laps", default=str(LAPS_FILE))
    ap.add_argument("--trials", type=int, default=6, help="settings tried per network type (LSTM, GRU)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seeds", type=int, default=3, help="repeat runs of the final models")
    ap.add_argument("--quick", action="store_true", help="2 trials, 6 epochs, 2 seeds")
    a = ap.parse_args()
    if a.quick:
        a.trials, a.epochs, a.seeds = 2, 6, 2
    laps = pd.read_parquet(a.laps)
    laps["split"] = assign_split(laps)
    cache = {}

    def W(split, k):
        if (split, k) not in cache:
            cache[(split, k)] = make_windows(laps, split, k)
        return cache[(split, k)]

    # ---- 1. search (validation races only)
    best, tuning = {}, []
    for kind in ("lstm", "gru"):
        for i, cfg in enumerate(sample_cfgs(kind, a.trials)):
            t0 = time.time()
            fn = train_nn(W("train", cfg["k"]), W("val", cfg["k"]), cfg, seed=0, epochs=a.epochs)
            ev = evaluate(fn(W("val", cfg["k"])), W("val", cfg["k"]))
            log(f"{kind.upper()} {i + 1}/{a.trials} val MAE {ev['clean_MAE']:.4f} RMSE {ev['clean_RMSE']:.4f} "
                f"({time.time() - t0:.0f}s) {({k: v for k, v in cfg.items() if k != 'kind'})}")
            tuning.append(dict(model=kind.upper(), val_MAE=ev["clean_MAE"], val_RMSE=ev["clean_RMSE"],
                               config=json.dumps({k: v for k, v in cfg.items() if k != "kind"})))
            if kind not in best or ev["clean_MAE"] < best[kind][0]:
                best[kind] = (ev["clean_MAE"], cfg)

    # ---- 2. final models: several seeds, scored on test (first time test is touched)
    log("=== final models (test season scored now, after all choices are fixed) ===")
    finals = [
    ("LSTM", best["lstm"][1]),

    ("GRU", best["gru"][1]),

    ("LSTM without prev-year reference",
     dict(best["lstm"][1], use_ref=False)),

    ("GRU without prev-year reference",
     dict(best["gru"][1], use_ref=False)),

    ("GRU without race context",
     dict(best["gru"][1], use_race_context=False)),

    ("GRU single lap",
     dict(best["gru"][1], last_lap_only=True))
    ]
    results = {}
    for name, cfg in finals:
        tests, vals = [], []
        for seed in range(a.seeds):
            fn = train_nn(W("train", cfg["k"]), W("val", cfg["k"]), cfg, seed=seed, epochs=a.epochs)
            tests.append(evaluate(fn(W("test", cfg["k"])), W("test", cfg["k"])))
            vals.append(evaluate(fn(W("val", cfg["k"])), W("val", cfg["k"])))
            log(f"{name} seed {seed}: test MAE {tests[-1]['clean_MAE']:.4f}")
        results[name] = (cfg["k"], tests, vals)

    # ---- 3. tables (with naive baselines for reference)
    te10, va10 = W("test", 10), W("val", 10)
    rows, reg = [], []
    for nm, key in (("Naive: previous clean lap", "prev_clean_lap"), ("Naive: rolling clean mean (m=5)", "rolling_clean_mean_5")):
        t, v = evaluate(naive_predictions(te10, 5)[key], te10), evaluate(naive_predictions(va10, 5)[key], va10)
        rows.append({"model": nm, "val MAE (s)": f"{v['clean_MAE']:.3f}", "test MAE (s)": f"{t['clean_MAE']:.3f}",
                     "test RMSE (s)": f"{t['clean_RMSE']:.3f}"})
        reg.append({"model": nm, **{b: f"{t[b + '_MAE']:.3f}" for b in BUCKETS}})
    for name, (k, tests, vals) in results.items():
        m, s = mean_std(tests, "clean_MAE"); r, rs = mean_std(tests, "clean_RMSE")
        rows.append({"model": name, "val MAE (s)": f"{mean_std(vals, 'clean_MAE')[0]:.3f}",
                     "test MAE (s)": f"{m:.3f} ± {s:.3f}", "test RMSE (s)": f"{r:.3f} ± {rs:.3f}"})
        reg.append({"model": name, **{b: f"{mean_std(tests, b + '_MAE')[0]:.3f}" for b in BUCKETS}})
    n = evaluate(naive_predictions(te10, 5)["prev_clean_lap"], te10)
    reg.append({"model": "(number of target laps)", **{b: n[b + "_n"] for b in BUCKETS}})
    res, regdf = pd.DataFrame(rows), pd.DataFrame(reg)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT_DIR / "week3_results.csv", index=False)
    regdf.to_csv(OUT_DIR / "week3_by_situation.csv", index=False)
    pd.DataFrame(tuning).to_csv(OUT_DIR / "week3_tuning_val.csv", index=False)
    (OUT_DIR / "week3_best_configs.json").write_text(json.dumps({k: {kk: vv for kk, vv in v[1].items()} for k, v in best.items()}, indent=1))
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    print("\n=== RESULTS (seconds, clean target laps; networks = mean ± std over seeds) ===\n", res.to_string(index=False))
    print("\n=== TEST MAE by situation ===\n", regdf.to_string(index=False))
    print("\nBest settings found:", json.dumps({k: {kk: vv for kk, vv in v[1].items() if kk != 'kind'} for k, v in best.items()}))
    print(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
