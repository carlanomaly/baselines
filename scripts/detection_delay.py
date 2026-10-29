"""Detection-delay curves: for each baseline, how long after an anomaly's
first onset does the detector's timestep score cross a threshold calibrated
to a target false-positive rate on normal data?

Motivated by a reviewer comment: the four-tier sampling design is not fully
exploited by AUROC/AUPR/FPR95, which are rank-based and pool every timestep
into one flat binary problem, discarding *when within a scenario* a positive
was scored. This reuses each baseline's already-cached ``scores_timestep*
.feather`` (scenario_id, timestep_id, score, label, anomaly_type) -- no
model rerun, no GPU.

Method, per baseline and per swept target FPR:
    1. theta = the score threshold such that this fraction of *normal*
       timesteps (this baseline's own score distribution) would exceed it --
       mirrors the devkit's own ``_fpr_at_tpr`` (used for the reported
       FPR95), but calibrated against the negative population instead of the
       positive one, since a delay metric needs an actual operating point,
       not a rank statistic.
    2. Per anomalous scenario: t_onset = first timestep with label=True (a
       handful of scenarios -- e.g. spawn-props -- have multiple disjoint
       anomalous episodes; this uses the first). t_det = first timestep
       >= t_onset with score >= theta, or "never" (censored) if none.
    3. delay = (t_det - t_onset) * 100ms (dataset is recorded at 10 FPS).
       Report detection rate (avoids silently dropping censored scenarios,
       which would bias delay optimistically low) and median/p90 delay
       among the detected, both overall and per anomaly type.

A baseline that doesn't score every timestep (frame_prediction/vjepa_prediction
leave each scenario's leading context frames unscored) can have its onset
estimate shifted later by a few hundred ms if the true onset falls in that
gap -- this is a real, small, documented limitation, not a bug (see the
coverage-gap check in evaluate.py's docstrings for the affected baselines).

Usage:
    python scripts/detection_delay.py [--out-csv OUT.csv] [--out-plot OUT.pdf]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
BASELINES_ROOT = _HERE.parent / "baselines"

# (label, feather path, color, linestyle) -- color/linestyle assigned from the
# dataviz skill's validated 8-slot categorical palette, in its fixed adjacent-
# CVD-safe order; V-JEPA2's two reductions share one hue (composite-encoded by
# linestyle) rather than spending a 9th hue slot.
METHODS = [
    ("DeepLabV3 (MaxLogit)",         "rgb_segmentation/scores_timestep.feather",                 "#2a78d6", "-"),
    ("Mask2Former (RbA)",            "rgb_mask2former/scores_timestep_swinl_full_rba.feather",   "#eb6834", "-"),
    ("FFP (U-Net)",                  "frame_prediction/scores_timestep.feather",                 "#1baf7a", "-"),
    ("V-JEPA2 (mean)",               "vjepa_prediction/scores_timestep_indomain_mean.feather",   "#eda100", "-"),
    ("V-JEPA2 (max)",                "vjepa_prediction/scores_timestep_indomain_max.feather",    "#eda100", "--"),
    ("LiDAR Segmentation",           "lidar_segmentation/scores_timestep.feather",               "#e87ba4", "-"),
    ("LiDAR Panoptic (Mask4Former)", "lidar_panoptic/scores_timestep.feather",                   "#008300", "-"),
    ("Weather Prediction",           "weather_prediction/scores_timestep.feather",               "#4a3aa7", "-"),
    ("Multimodal (fused)",           "multimodal/scores_timestep.feather",                       "#e34948", "-"),
]

#: Swept target FPRs (log-spaced, 0.05%-30%) -- dense enough for a smooth curve.
TARGET_FPRS = np.geomspace(0.0005, 0.30, 28)

FPS = 10.0  # carlanomaly is recorded at 10 FPS (paper.tex); 100ms/tick


def threshold_at_fpr(scores: np.ndarray, labels: np.ndarray, target_fpr: float) -> float:
    """Mirrors the devkit's own ``_fpr_at_tpr`` formula (evaluator.py), but
    calibrated against the negative (normal) population for a target FPR
    rather than the positive population for a target TPR."""
    neg = scores[~labels.astype(bool)]
    thresholds = np.sort(neg)[::-1]
    idx = max(0, int(target_fpr * len(neg)) - 1)
    return float(thresholds[min(idx, len(thresholds) - 1)])


def delay_curve(df: pd.DataFrame) -> pd.DataFrame:
    """One row per swept target FPR: threshold, detection rate, median/p90
    delay (ms) among detected scenarios, and how many scenarios that's over.

    Groups by scenario once and reuses that (onset tick, ticks-after-onset,
    scores-after-onset) precomputation across the whole FPR sweep -- only the
    threshold comparison changes per sweep point, so there's no need to
    re-split the dataframe by scenario 28 times.
    """
    scores_all, labels_all = df["score"].values, df["label"].values

    # Precompute once: for every anomalous scenario, the onset tick and the
    # (tick, score) arrays for everything from onset to the scenario's end.
    episodes = []  # list of (t_onset, ticks_after_onset, scores_after_onset)
    for sid, g in df.groupby("scenario_id", sort=False):
        if not g["label"].any():
            continue
        g = g.sort_values("timestep_id")
        t_onset = g.loc[g["label"], "timestep_id"].iloc[0]
        after = g[g["timestep_id"] >= t_onset]
        episodes.append((t_onset, after["timestep_id"].to_numpy(), after["score"].to_numpy()))

    rows = []
    for target_fpr in TARGET_FPRS:
        theta = threshold_at_fpr(scores_all, labels_all, target_fpr)
        delays = np.full(len(episodes), np.nan)
        for i, (t_onset, ticks, sc) in enumerate(episodes):
            hits = ticks[sc >= theta]
            if len(hits):
                delays[i] = (hits.min() - t_onset) / FPS * 1000
        detected = ~np.isnan(delays)
        rows.append({
            "target_fpr": target_fpr,
            "threshold": theta,
            "n_scenarios": len(episodes),
            "detected_pct": 100 * detected.mean(),
            "median_delay_ms": np.median(delays[detected]) if detected.any() else np.nan,
            "p90_delay_ms": np.quantile(delays[detected], 0.9) if detected.any() else np.nan,
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-csv", type=str, default=str(_HERE / "detection_delay.csv"))
    parser.add_argument("--out-plot", type=str, default=str(_HERE / "detection_delay.pdf"))
    args = parser.parse_args()

    all_curves = []
    for label, rel_path, color, ls in METHODS:
        path = BASELINES_ROOT / rel_path
        if not path.exists():
            print(f"  SKIP {label}: {path} not found")
            continue
        df = pd.read_feather(path)
        n_scenarios_total = df.loc[df["label"], "scenario_id"].nunique()
        print(f"Computing curve for {label} ({n_scenarios_total} anomalous scenarios, "
              f"{len(df)} scored timesteps) …")
        curve = delay_curve(df)
        curve.insert(0, "method", label)
        all_curves.append(curve)

    result = pd.concat(all_curves, ignore_index=True)
    result.to_csv(args.out_csv, index=False)
    print(f"\nSaved {len(result)} rows to {args.out_csv}")

    # --- Plot: single-panel Pareto tradeoff curve -----------------------
    # x=median delay, y=detection rate, one curve per method, target FPR
    # swept implicitly along each curve (encoded by marker size: larger =
    # more false alarms tolerated) rather than as a third axis. The good
    # corner is top-right (fast AND thorough); x is inverted so it reads
    # left (slow) -> right (fast), matching that convention.
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.linewidth": 0.6,
        "legend.frameon": False,
    })
    fig, ax = plt.subplots(1, 1, figsize=(4.4, 3.4))

    # Excluded from the plot only -- the CSV above still has all methods.
    PLOT_EXCLUDE = {"V-JEPA2 (mean)", "LiDAR Segmentation", "Weather Prediction"}

    ms_min, ms_max = 2.0, 7.0  # marker size range across the swept FPR
    fpr_lo, fpr_hi = np.log(TARGET_FPRS.min()), np.log(TARGET_FPRS.max())

    for label, rel_path, color, ls in METHODS:
        if label in PLOT_EXCLUDE:
            continue
        sub = result[result["method"] == label].dropna(subset=["median_delay_ms"])
        # Median delay is a volatile statistic when few scenarios are
        # detected (e.g. 5% detected ~ 26 scenarios) -- drop that noisy,
        # zig-zaggy low-count tail rather than let it clutter the curve.
        sub = sub[sub["detected_pct"] >= 10]
        if sub.empty:
            continue
        x = sub["median_delay_ms"].to_numpy() / 1000
        y = sub["detected_pct"].to_numpy()
        ax.plot(x, y, color=color, ls=ls, lw=1.1, zorder=2)
        sizes = ms_min + (ms_max - ms_min) * (
            (np.log(sub["target_fpr"]) - fpr_lo) / (fpr_hi - fpr_lo)
        )
        ax.scatter(x, y, s=sizes ** 1.7, color=color, zorder=3,
                   label=label, edgecolors="white", linewidths=0.3)

    ax.invert_xaxis()
    ax.set_xlabel("median delay (s) — slower ← → faster")
    ax.set_ylabel("scenarios detected (%)")
    ax.set_ylim(0, 102)
    ax.grid(True, lw=0.4, color="0.85", zorder=0)
    ax.set_axisbelow(True)

    # Marker-size legend for the FPR encoding (small inset, top-left where
    # the curves don't reach -- that corner is the "slow and unreliable" one).
    for fpr_pct, y0 in [(0.05, 0.94), (5.0, 0.82), (30.0, 0.68)]:
        s = ms_min + (ms_max - ms_min) * (
            (np.log(fpr_pct / 100) - fpr_lo) / (fpr_hi - fpr_lo)
        )
        ax.scatter([0.04], [y0], s=s ** 1.7, color="0.5", transform=ax.transAxes,
                   clip_on=False, edgecolors="white", linewidths=0.3)
        ax.text(0.09, y0, f"{fpr_pct:g}% FPR", transform=ax.transAxes,
               fontsize=6.5, va="center", color="0.4")

    fig.tight_layout()
    handles, labels_ = ax.get_legend_handles_labels()
    legend = fig.legend(handles, labels_, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                        ncol=2, columnspacing=1.0, handlelength=1.5, fontsize=7.5,
                        markerscale=0.6)

    fig.savefig(args.out_plot, dpi=300, bbox_inches="tight", bbox_extra_artists=(legend,))
    fig.savefig(str(args.out_plot).replace(".pdf", ".png"), dpi=300, bbox_inches="tight",
                bbox_extra_artists=(legend,))
    print(f"Saved plot to {args.out_plot} (+ .png)")


if __name__ == "__main__":
    main()
