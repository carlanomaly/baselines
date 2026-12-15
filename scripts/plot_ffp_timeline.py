"""FFP score vs. anomaly labels for one scenario.

Usage:
    python scripts/plot_ffp_timeline.py [--data-root ./data] [--scenario test/anomaly/...] [--out OUT.pdf]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# written by frame_prediction/evaluate.py
SCORES_PATH = Path(__file__).resolve().parents[1] / "baselines" / "frame_prediction" / "scores_timestep.feather"


def _rel(scenario_id: str) -> str:
    """Scenario path below the dataset root (``test/...``), whatever root it was scored under."""
    parts = Path(scenario_id).parts
    return "/".join(parts[parts.index("test") :])


def load_scenario(scenario_id: str) -> pd.DataFrame:
    df = pd.read_feather(SCORES_PATH)
    sc = df[df["scenario_id"].map(_rel) == _rel(scenario_id)].sort_values("timestep_id").copy()
    if sc.empty:
        raise ValueError(f"No scores found for scenario: {scenario_id!r}")
    return sc


def load_gt_labels(scenario_id: str) -> np.ndarray:
    label_path = Path(scenario_id) / "anomaly-observation.feather"
    df = pd.read_feather(label_path).sort_values("tick")
    return df["anomaly"].values.astype(bool)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="./data", help="dataset root (contains train/ and test/)")
    parser.add_argument(
        "--scenario",
        default="test/anomaly/Town01/street-light-flicker/scenario-1",
        help="scenario path below --data-root",
    )
    parser.add_argument("--out", default="ffp_timeline.pdf")
    args = parser.parse_args()

    sc_df = load_scenario(args.scenario)
    gt_labels = load_gt_labels(str(Path(args.data_root) / args.scenario))
    n_frames = len(gt_labels)

    frame_ids = sc_df["timestep_id"].values
    scores = sc_df["score"].values

    score_full = np.full(n_frames, np.nan)
    for fid, s in zip(frame_ids, scores):
        score_full[fid] = s

    fig, ax = plt.subplots(figsize=(7, 2.8))

    t = np.arange(n_frames)

    # Anomaly shading
    in_span = False
    start = 0
    for i, v in enumerate(gt_labels):
        if v and not in_span:
            start = i
            in_span = True
        elif not v and in_span:
            ax.axvspan(start, i, color="#d62728", alpha=0.18, linewidth=0)
            in_span = False
    if in_span:
        ax.axvspan(start, n_frames, color="#d62728", alpha=0.18, linewidth=0)

    ax.plot(t, score_full, color="#1f77b4", linewidth=0.9)

    ax.set_xlabel("Timestep", fontsize=11)
    ax.set_ylabel("Outlier Score (MSE)", fontsize=11)
    ax.set_xlim(0, n_frames - 1)
    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend
    import matplotlib.patches as mpatches
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], color="#1f77b4", linewidth=1.5, label="Outlier score"),
        mpatches.Patch(color="#d62728", alpha=0.35, label="Ground-truth anomaly"),
    ]
    ax.legend(
        handles=handles,
        fontsize=9,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        bbox_transform=ax.transAxes,
        ncol=2,
        borderaxespad=0,
    )

    fig.tight_layout()
    out_path = Path(args.out)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
