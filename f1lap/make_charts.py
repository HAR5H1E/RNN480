"""Make the report figures + one combined results table from the files in outputs/.

Reads   outputs/week3_results.csv, outputs/week3_by_situation.csv, outputs/linear_ridge_metrics.csv
Writes  outputs/fig1_overall_error.png, outputs/fig2_error_by_situation.png, outputs/combined_results.csv

    pip install matplotlib pandas
    python3 f1lap/make_charts.py            # (run from anywhere; finds outputs/ next to the f1lap folder)
    python3 make_charts.py --dir path/to/outputs
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "f1lap" else HERE

# ---- palette (validated: blue/orange and blue/red pass colour-vision separation checks) ----
INK, INK2 = "#191919", "#666666"
GRID, BASELINE = "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
NEUTRAL = "#a8a8a8"                      # reference / baseline models
GROUP_COLOR = {"Neural network": BLUE, "Linear model": ORANGE, "Naive baseline": NEUTRAL}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
    "axes.edgecolor": BASELINE, "axes.linewidth": 0.8, "figure.facecolor": "white", "axes.facecolor": "white"})

NICE = {"Naive: previous clean lap": "Naive: previous clean lap",
        "Naive: rolling clean mean (m=5)": "Naive: rolling clean mean",
        "LSTM": "LSTM", "GRU": "GRU", "LSTM without prev-year reference": "LSTM, no reference",
        "GRU without prev-year reference": "GRU, no reference", "GRU without race context": "GRU, no race context",
        "GRU single lap": "GRU, single lap",
        "Ridge": "Ridge", "Linear": "Linear regression"}


def split_pm(x):
    """'0.592 ± 0.038' -> (0.592, 0.038);  '0.482' -> (0.482, 0.0)"""
    parts = str(x).split("±")
    return float(parts[0]), (float(parts[1]) if len(parts) > 1 else 0.0)


def load_overall(d):
    w3 = pd.read_csv(d / "week3_results.csv")
    rows = []
    for r in w3.itertuples(index=False):
        mae, mae_s = split_pm(r[2]); rmse, rmse_s = split_pm(r[3])
        group = "Naive baseline" if r[0].startswith("Naive") else "Neural network"
        rows.append(dict(model=NICE[r[0]], group=group, test_MAE=mae, MAE_std=mae_s, test_RMSE=rmse, RMSE_std=rmse_s))
    lin = pd.read_csv(d / "linear_ridge_metrics.csv")
    lin = lin[(lin.split == "test") & (lin.subset == "target_ok_clean")]
    for r in lin.itertuples(index=False):
        rows.append(dict(model=NICE[r.model], group="Linear model", test_MAE=r.mae_s, MAE_std=0.0, test_RMSE=r.rmse_s, RMSE_std=0.0))
    return pd.DataFrame(rows).sort_values("test_MAE").reset_index(drop=True)


def style(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", length=0)


def fig_overall(df, out, n_laps):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), sharey=True)
    y = np.arange(len(df))[::-1]
    for ax, col, std, title in ((axes[0], "test_MAE", "MAE_std", "Average error (MAE)"),
                                (axes[1], "test_RMSE", "RMSE_std", "Large-error penalty (RMSE)")):
        ax.barh(y, df[col], height=0.56, color=[GROUP_COLOR[g] for g in df.group], zorder=3)
        has = df[std] > 0
        ax.errorbar(df[col][has], y[has.to_numpy()], xerr=df[std][has], fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=4)
        for yi, v, s in zip(y, df[col], df[std]):
            ax.text(v + s + 0.02 * df[col].max(), yi, f"{v:.3f}", va="center", ha="left", fontsize=9.5, color=INK)
        style(ax)
        ax.set_xlim(0, df[col].max() * 1.22)
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
        ax.set_xlabel("seconds (lower is better)", fontsize=9)
    axes[0].set_yticks(y); axes[0].set_yticklabels(df.model, fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLOR.values()]
    fig.legend(handles, GROUP_COLOR.keys(), loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Persistence has the lowest error; the GRU variants are the best neural models", x=0.01, ha="left", fontsize=14, fontweight="bold", y=0.99)
    fig.text(0.01, 0.915, f"Next-lap time forecast error, 2025 test season, {n_laps:,} clean laps. Bars: error; thin lines: ±1 std over 3 training seeds "
             "(naive and linear models are deterministic).", fontsize=9.5, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    fig.savefig(out, dpi=200); plt.close(fig)


SITUATIONS = [("steady", "Steady running\n(nothing notable)"), ("late_stint", "Late in stint\n(tyres 25+ laps old)"), ("recent_event", "Pit or SC/VSC\nearlier in the window"),
              ("post_pit", "Right after\na pit stop"), ("sc_restart", "Right after\nan SC / VSC lap")]


def fig_situation(d, out):
    s = pd.read_csv(d / "week3_by_situation.csv").set_index("model")
    n = s.loc["(number of target laps)"]
    ref = s.loc["Naive: previous clean lap"].astype(float)
    models = ["Naive: rolling clean mean (m=5)", "LSTM", "LSTM without prev-year reference", "GRU", "GRU without prev-year reference",
              "GRU without race context", "GRU single lap"]
    fig, axes = plt.subplots(1, 5, figsize=(14, 5.6), sharey=True, sharex=True)
    y = np.arange(len(models))[::-1]
    xmin, xmax = -1.55, 0.75
    for ax, (key, label) in zip(axes, SITUATIONS):
        delta = np.array([float(s.loc[m, key]) - ref[key] for m in models])
        ax.barh(y, delta, height=0.56, color=[BLUE if v < 0 else RED for v in delta], zorder=3)
        ax.axvline(0, color=BASELINE, linewidth=1.2, zorder=2)
        for yi, v in zip(y, delta):
            ax.text(v + (0.04 if v >= 0 else -0.04), yi, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=9, color=INK)
        style(ax); ax.set_xlim(xmin, xmax)
        ax.set_title(f"{label}\n{int(float(n[key])):,} laps · naive {ref[key]:.2f} s", loc="left", fontsize=9.5, color=INK, pad=8, linespacing=1.35)
        ax.set_xticks([-1.5, -1, -0.5, 0, 0.5]); ax.tick_params(axis="x", labelsize=8.5)
    axes[0].set_yticks(y); axes[0].set_yticklabels([NICE[m] for m in models], fontsize=10)
    fig.supxlabel("Change in average error vs. the 'previous clean lap' baseline, seconds   (← better        worse →)", fontsize=9.5, color=INK2, y=0.02)
    fig.suptitle("The neural models beat persistence only right after pit stops",
                 x=0.01, ha="left", fontsize=14, fontweight="bold", y=0.99)
    fig.text(0.01, 0.905, "Test season 2025. Blue = lower error than the baseline in that situation, red = higher. Panel titles give the number of target laps "
             "and the baseline's own error.", fontsize=9.5, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    fig.savefig(out, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "outputs")
    a = ap.parse_args()
    df = load_overall(a.dir)
    lin = pd.read_csv(a.dir / "linear_ridge_metrics.csv")
    n_laps = int(lin[(lin.split == "test") & (lin.subset == "target_ok_clean")].n.iloc[0])
    df.round(3).to_csv(a.dir / "combined_results.csv", index=False)
    fig_overall(df, a.dir / "fig1_overall_error.png", n_laps)
    fig_situation(a.dir, a.dir / "fig2_error_by_situation.png")
    print(df.round(3).to_string(index=False))
    print("\nSaved fig1_overall_error.png, fig2_error_by_situation.png, combined_results.csv to", a.dir)


if __name__ == "__main__":
    main()