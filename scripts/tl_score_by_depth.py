"""Plot mean MaxLogit outlier score for TL pixels, binned by depth.

Reads the existing tl_pixel_scores.feather (no GPU needed).
For each frame in that feather, loads the depth-front PNG and segmentation-front
PNG to recover depth values at exactly the same TL pixel positions, then
accumulates per-bin (sum_score, count) split by is_anomalous.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

DATA_ROOT = Path("./carlanomaly")
OUT_DIR   = DATA_ROOT / "baselines" / "rgb_segmentation"
FEATHER   = OUT_DIR / "tl_pixel_scores.feather"

FILTER_TYPE   = "traffic-light-flicker"   # None = all TL anomaly types
EXCLUDE_TOWNS = {"Town10HD"}              # set of town names to exclude; empty set = include all

TL_CLASSES = {6, 7}
N_BINS     = 20          # depth bins in [0, 1]
BIN_EDGES  = np.linspace(0.0, 0.65, N_BINS + 1)  # empirical range from depth analysis
BIN_CENTERS = 0.5 * (BIN_EDGES[:-1] + BIN_EDGES[1:])


def load_seg(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGBA"))[:, :, 0]


def load_depth(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def main():
    print("Loading pixel score feather …")
    df = pd.read_feather(FEATHER)
    print(f"  {len(df):,} rows, columns: {list(df.columns)}")

    if FILTER_TYPE is not None:
        df = df[(df["scenario_type"] == "normal") | (df["scenario_type"] == FILTER_TYPE)]
        print(f"  Filtered to normal + {FILTER_TYPE}: {len(df):,} rows")

    if EXCLUDE_TOWNS:
        def _town_of(sc_id):
            # sc_id looks like "carlanomaly/test/anomaly/Town01/..."
            parts = sc_id.replace("\\", "/").split("/")
            for p in parts:
                if p.startswith("Town"):
                    return p
            return ""
        town_col = df["scenario_id"].map(_town_of)
        before = len(df)
        df = df[~town_col.isin(EXCLUDE_TOWNS)]
        print(f"  Excluded towns {EXCLUDE_TOWNS}: {before - len(df):,} rows removed, {len(df):,} remain")

    # accumulate per-bin sums/counts for three groups
    # groups: normal, anomaly-non-anom, anomaly-anom
    keys = ["normal", "anom_neg", "anom_pos"]
    sums   = {k: np.zeros(N_BINS) for k in keys}
    counts = {k: np.zeros(N_BINS, dtype=np.int64) for k in keys}

    # iterate frame by frame
    grouped = df.groupby(["scenario_id", "frame_id"], sort=False)
    skipped = 0

    for (sc_id, fid), grp in tqdm(grouped, desc="Frames", total=grouped.ngroups):
        sc_dir     = Path(sc_id)
        seg_path   = sc_dir / "segmentation-front" / f"{fid:06d}.png"
        depth_path = sc_dir / "depth-front"        / f"{fid:06d}.png"

        if not seg_path.exists() or not depth_path.exists():
            skipped += 1
            continue

        seg      = load_seg(seg_path)
        tl_mask  = np.isin(seg, list(TL_CLASSES))
        n_tl     = int(tl_mask.sum())

        if n_tl != len(grp):
            # shape mismatch — skip rather than assign wrong depths
            skipped += 1
            continue

        depth    = load_depth(depth_path)
        depths   = depth[tl_mask]                    # (n_tl,) — same order as feather rows
        scores   = grp["pixel_score"].to_numpy()
        is_anom  = grp["is_anomalous"].to_numpy()
        sc_type  = grp["scenario_type"].iloc[0]

        bin_idx = np.digitize(depths, BIN_EDGES) - 1
        bin_idx = np.clip(bin_idx, 0, N_BINS - 1)

        if sc_type == "normal":
            group_key = "normal"
            np.add.at(sums[group_key],   bin_idx, scores)
            np.add.at(counts[group_key], bin_idx, 1)
        else:
            # non-anomalous pixels
            mask_neg = ~is_anom
            if mask_neg.any():
                np.add.at(sums["anom_neg"],   bin_idx[mask_neg], scores[mask_neg])
                np.add.at(counts["anom_neg"], bin_idx[mask_neg], 1)
            # anomalous pixels
            mask_pos = is_anom
            if mask_pos.any():
                np.add.at(sums["anom_pos"],   bin_idx[mask_pos], scores[mask_pos])
                np.add.at(counts["anom_pos"], bin_idx[mask_pos], 1)

    print(f"Skipped frames: {skipped}")
    for k in keys:
        print(f"  {k}: {counts[k].sum():,} pixels across {N_BINS} bins")

    # mean score per bin
    mean_score = {}
    for k in keys:
        with np.errstate(invalid="ignore"):
            mean_score[k] = np.where(counts[k] > 0, sums[k] / counts[k], np.nan)

    # ── plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))

    styles = {
        "normal":   ("Normal scenario",                    "steelblue",  "-",  "o"),
        "anom_neg": ("Anomaly scenario — non-anom pixel",  "darkorange", "--", "s"),
        "anom_pos": ("Anomaly scenario — anomalous pixel", "crimson",    "-",  "^"),
    }

    for k, (label, color, ls, marker) in styles.items():
        y  = mean_score[k]
        n  = counts[k]
        # only plot bins with enough pixels for a stable estimate
        valid = n >= 500
        ax.plot(BIN_CENTERS[valid], y[valid],
                label=label, color=color, lw=2, ls=ls,
                marker=marker, markersize=5)

    ax.set_xlabel("Depth (log-encoded, 0 = close, 1 = far)", fontsize=12)
    ax.set_ylabel("Mean MaxLogit score  (higher = more anomalous)", fontsize=12)
    type_label = FILTER_TYPE if FILTER_TYPE else "all TL anomaly types"
    excl_label = f"; excl. {', '.join(sorted(EXCLUDE_TOWNS))}" if EXCLUDE_TOWNS else ""
    ax.set_title(f"MaxLogit outlier score vs. depth — traffic-light pixels\n"
                 f"({type_label}{excl_label}; CARLA class 6=Pole, 7=TrafficLight)", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # secondary x-axis: pixel count histogram
    ax2 = ax.twinx()
    width = BIN_EDGES[1] - BIN_EDGES[0]
    ax2.bar(BIN_CENTERS, counts["anom_neg"] + counts["anom_pos"],
            width=width * 0.8, alpha=0.12, color="gray", label="pixel count (anom scen.)")
    ax2.bar(BIN_CENTERS, counts["normal"],
            width=width * 0.8, alpha=0.12, color="steelblue")
    ax2.set_ylabel("Pixel count", fontsize=10, color="gray")
    ax2.tick_params(axis="y", colors="gray")
    ax2.set_ylim(0, ax2.get_ylim()[1] * 4)   # push bars to the bottom

    plt.tight_layout()
    suffix = f"_{FILTER_TYPE.replace('-', '_')}" if FILTER_TYPE else ""
    if EXCLUDE_TOWNS:
        excl = "_excl_" + "_".join(sorted(EXCLUDE_TOWNS))
        suffix += excl
    out_path = OUT_DIR / f"tl_score_by_depth{suffix}.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
