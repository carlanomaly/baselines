"""Compare depth of traffic-light pixels: anomalous vs non-anomalous frames.

Checks whether traffic lights in anomalous frames are closer to the camera than
in normal frames, which would confound pixel-level MaxLogit scores with depth.
No GPU needed: uses only segmentation masks, anomaly masks and depth maps.

Usage:
    python scripts/tl_depth_analysis.py [--data-root ./data]
"""

import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import gaussian_kde, mannwhitneyu
from tqdm import tqdm

OUT_DIR = Path(__file__).resolve().parent

TL_CLASS = 7
POLE_CLASS = 6
TL_CLASSES = {TL_CLASS, POLE_CLASS}

TL_ANOMALY_TYPES = {
    "traffic-light-flicker",
    "traffic-light-off",
    "traffic-light-yellow-blinking",
}


def load_seg(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGBA"))[:, :, 0]


def load_depth(path: Path) -> np.ndarray:
    """Return (H, W) float32 in [0, 1]; lower = closer."""
    return np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def load_anomaly_mask(path: Path):
    if not path.exists():
        return None
    return np.array(Image.open(path).convert("L")) > 0


def collect_frames(data_root: Path, n_per_type: int = 15, seed: int = 42):
    rng = random.Random(seed)
    frames = []

    def scan_normal(sc_dir):
        rgb_dir = sc_dir / "rgb-front"
        if not rgb_dir.exists():
            return
        fids = [int(p.stem) for p in sorted(rgb_dir.glob("*.jpg"))]
        for fid in rng.sample(fids, min(n_per_type, len(fids))):
            frames.append((sc_dir, fid, "normal"))

    def scan_anomaly(sc_dir, sc_type):
        mask_dir = sc_dir / "anomaly-front"
        rgb_dir = sc_dir / "rgb-front"
        if not mask_dir.exists() or not rgb_dir.exists():
            return
        all_fids = [int(p.stem) for p in sorted(rgb_dir.glob("*.jpg"))]
        pos_fids, neg_fids = [], []
        for fid in all_fids:
            mp = mask_dir / f"{fid:06d}.png"
            if mp.exists():
                arr = np.array(Image.open(mp).convert("L"))
                (pos_fids if (arr > 0).any() else neg_fids).append(fid)
            else:
                neg_fids.append(fid)
        chosen_neg = rng.sample(neg_fids, min(len(pos_fids) + n_per_type, len(neg_fids)))
        for fid in pos_fids + chosen_neg:
            frames.append((sc_dir, fid, sc_type))

    normal_root = data_root / "test" / "normal"
    normal_scenarios = [
        sc for town in sorted(normal_root.iterdir()) if town.is_dir() for sc in sorted(town.iterdir()) if sc.is_dir()
    ]
    for sc in rng.sample(normal_scenarios, min(15, len(normal_scenarios))):
        scan_normal(sc)

    anomaly_root = data_root / "test" / "anomaly"
    for town in sorted(anomaly_root.iterdir()):
        if not town.is_dir():
            continue
        for atype_dir in sorted(town.iterdir()):
            if not atype_dir.is_dir() or atype_dir.name not in TL_ANOMALY_TYPES:
                continue
            scenarios = [sc for sc in sorted(atype_dir.iterdir()) if sc.is_dir()]
            for sc in rng.sample(scenarios, min(5, len(scenarios))):
                scan_anomaly(sc, atype_dir.name)

    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="./data", help="dataset root (contains train/ and test/)")
    args = parser.parse_args()
    frames = collect_frames(Path(args.data_root))
    print(f"Collected {len(frames)} frames")

    rows = []
    skipped_no_depth = 0
    skipped_no_tl = 0

    for sc_dir, fid, sc_type in tqdm(frames, desc="Extracting depth"):
        seg_path = sc_dir / "segmentation-front" / f"{fid:06d}.png"
        depth_path = sc_dir / "depth-front" / f"{fid:06d}.png"
        mask_path = sc_dir / "anomaly-front" / f"{fid:06d}.png"

        if not seg_path.exists() or not depth_path.exists():
            skipped_no_depth += 1
            continue

        seg = load_seg(seg_path)
        depth = load_depth(depth_path)
        tl_mask = np.isin(seg, list(TL_CLASSES))

        if not tl_mask.any():
            skipped_no_tl += 1
            continue

        anomaly_arr = load_anomaly_mask(mask_path)
        if anomaly_arr is None:
            anomaly_arr = np.zeros(seg.shape, dtype=bool)

        # per-pixel depth at TL/Pole positions
        depths = depth[tl_mask]
        is_anom = anomaly_arr[tl_mask]

        # also record mean depth of the TL region for this frame
        rows.append(
            {
                "scenario_id": str(sc_dir),
                "frame_id": fid,
                "scenario_type": sc_type,
                "mean_tl_depth": float(depths.mean()),
                "mean_anom_depth": float(depths[is_anom].mean()) if is_anom.any() else np.nan,
                "n_tl_pixels": int(tl_mask.sum()),
                "n_anom_pixels": int(is_anom.sum()),
                "has_anomaly": bool(is_anom.any()),
            }
        )

    print(f"Skipped (no depth map): {skipped_no_depth}")
    print(f"Skipped (no TL pixels): {skipped_no_tl}")
    print(f"Frames with data: {len(rows)}")

    df = pd.DataFrame(rows)
    print("\nMean TL depth by scenario type and anomaly presence:")
    print(df.groupby(["scenario_type", "has_anomaly"])["mean_tl_depth"].describe().to_string())

    # ── separate anomaly frames from normal frames ───────────────────────────
    normal_depths = df[df.scenario_type == "normal"]["mean_tl_depth"].dropna()
    anom_neg_depths = df[(df.scenario_type != "normal") & (~df.has_anomaly)]["mean_tl_depth"].dropna()
    anom_pos_depths = df[(df.scenario_type != "normal") & df.has_anomaly]["mean_anom_depth"].dropna()

    print(f"\nNormal frames:              n={len(normal_depths)}, mean depth={normal_depths.mean():.4f}")
    print(f"Anomaly frames (neg TL px): n={len(anom_neg_depths)}, mean depth={anom_neg_depths.mean():.4f}")
    print(f"Anomaly frames (anom TL px):n={len(anom_pos_depths)}, mean depth={anom_pos_depths.mean():.4f}")

    # Mann-Whitney U test: do anomalous frames have closer TLs than non-anomalous frames?
    # Use mean_tl_depth (all TL pixels) for both groups, within anomaly scenarios
    anom_tl_depths_pos = df[(df.scenario_type != "normal") & df.has_anomaly]["mean_tl_depth"].dropna()
    anom_tl_depths_neg = df[(df.scenario_type != "normal") & ~df.has_anomaly]["mean_tl_depth"].dropna()
    if len(anom_tl_depths_pos) > 1 and len(anom_tl_depths_neg) > 1:
        stat, p = mannwhitneyu(anom_tl_depths_pos, anom_tl_depths_neg, alternative="less")
        print(f"\nMann-Whitney U (anomalous frames closer than non-anomalous): stat={stat:.1f}, p={p:.4f}")
        print(f"  anomalous frames mean TL depth: {anom_tl_depths_pos.mean():.4f}")
        print(f"  non-anomalous frames mean TL depth: {anom_tl_depths_neg.mean():.4f}")

    # ── plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: KDE of mean TL depth per frame
    ax = axes[0]
    groups = [
        ("Normal scenario", normal_depths, "steelblue", "-"),
        ("Anomaly scenario — non-anomalous frame", anom_neg_depths, "darkorange", "--"),
        ("Anomaly scenario — anomalous frame", anom_pos_depths, "crimson", "-"),
    ]
    all_vals = pd.concat([normal_depths, anom_neg_depths, anom_pos_depths])
    x = np.linspace(all_vals.min() - 0.02, all_vals.max() + 0.02, 600)
    for label, vals, color, ls in groups:
        if len(vals) < 5:
            continue
        kde = gaussian_kde(vals, bw_method=0.2)
        ax.plot(x, kde(x), label=f"{label}\n(n={len(vals)})", color=color, lw=2, ls=ls)
    ax.set_xlabel("Mean depth of TL pixels (0=close, 1=far)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Depth distribution — per frame\n(mean depth of class 6/7 pixels)", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Right: box plot per scenario type
    ax = axes[1]
    plot_data = {}
    for atype in ["normal", *sorted(TL_ANOMALY_TYPES)]:
        sub = df[df.scenario_type == atype]
        pos = sub[sub.has_anomaly]["mean_anom_depth"].dropna()
        neg = sub[~sub.has_anomaly]["mean_tl_depth"].dropna()
        if len(neg) > 0:
            plot_data[f"{atype}\n(non-anom)"] = neg.values
        if len(pos) > 0:
            plot_data[f"{atype}\n(ANOM)"] = pos.values

    labels = list(plot_data.keys())
    data = list(plot_data.values())
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.6)
    colors = []
    for lbl in labels:
        if "normal" in lbl.lower() and "ANOM" not in lbl:
            colors.append("steelblue")
        elif "ANOM" in lbl:
            colors.append("crimson")
        else:
            colors.append("darkorange")
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel("Mean TL pixel depth (0=close, 1=far)", fontsize=11)
    ax.set_title("Depth by scenario type\n(red = anomalous frames)", fontsize=11)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out_path = OUT_DIR / "tl_depth_distributions.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved plot → {out_path}")

    df.to_feather(OUT_DIR / "tl_depth_per_frame.feather")
    print(f"Saved frame-level depth data → {OUT_DIR / 'tl_depth_per_frame.feather'}")


if __name__ == "__main__":
    main()
