"""Extract MaxLogit scores for traffic-light pixels across test scenarios.

For each sampled frame:
  - runs DeepLabV3 to get per-pixel MaxLogit scores
  - uses ground-truth semantic mask to identify traffic-light pixels (CARLA class 18)
  - uses anomaly mask to label each pixel as anomalous or not
  - records scenario type ('normal' or the anomaly type string)

Saves a feather DataFrame and a KDE comparison plot next to this script.

Usage:
    python scripts/tl_pixel_scores.py [--data-root ./data] [--gpu 0]
"""

import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models.segmentation import deeplabv3_resnet50
from tqdm import tqdm

CKPT_PATH = Path(__file__).resolve().parents[1] / "baselines" / "rgb_deeplabv3" / "checkpoints" / "deeplabv3_r50_msp.pt"
OUT_DIR = Path(__file__).resolve().parent
TL_CLASS = 7  # TrafficLight
POLE_CLASS = 6  # Pole (attached to traffic light)
TL_CLASSES = {TL_CLASS, POLE_CLASS}
TARGET_H, TARGET_W = 540, 960
ORIG_H, ORIG_W = 1080, 1920

TL_ANOMALY_TYPES = {"traffic-light-flicker", "traffic-light-off", "traffic-light-yellow-blinking"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def build_model(num_classes: int) -> torch.nn.Module:
    m = deeplabv3_resnet50(weights=None, aux_loss=True)
    m.classifier[4] = torch.nn.Conv2d(256, num_classes, kernel_size=1)
    m.aux_classifier[4] = torch.nn.Conv2d(256, num_classes, kernel_size=1)
    return m


def load_rgb(path: Path) -> torch.Tensor:
    """Return (3, H, W) float32 in [0,1]."""
    img = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(img).permute(2, 0, 1)


def load_seg(path: Path) -> np.ndarray:
    """Return (H, W) uint8 with CARLA class IDs (R channel of RGBA PNG)."""
    arr = np.array(Image.open(path).convert("RGBA"))
    return arr[:, :, 0]


def load_anomaly_mask(path: Path) -> np.ndarray | None:
    """Return (H, W) bool, or None if file missing."""
    if not path.exists():
        return None
    arr = np.array(Image.open(path).convert("L"))
    return arr > 0


def collect_frames(data_root: Path, n_per_type: int, seed: int = 42):
    """Return list of (scenario_dir, frame_id, scenario_type) tuples.

    For anomaly scenarios: collects ALL frames with positive anomaly masks
    (anomalous state) plus an equal number of frames without (normal state
    within the same scenario), to give both is_anomalous=True and False rows.
    """
    rng = random.Random(seed)
    frames = []

    def scan_normal_scenario(sc_dir: Path, sc_type: str):
        rgb_dir = sc_dir / "rgb-front"
        if not rgb_dir.exists():
            return
        fids = [int(p.stem) for p in sorted(rgb_dir.glob("*.jpg"))]
        chosen = rng.sample(fids, min(n_per_type, len(fids)))
        for fid in chosen:
            frames.append((sc_dir, fid, sc_type))

    def scan_anomaly_scenario(sc_dir: Path, sc_type: str):
        mask_dir = sc_dir / "anomaly-front"
        rgb_dir = sc_dir / "rgb-front"
        if not mask_dir.exists() or not rgb_dir.exists():
            return
        all_fids = [int(p.stem) for p in sorted(rgb_dir.glob("*.jpg"))]
        # split into frames with / without positive anomaly mask
        pos_fids, neg_fids = [], []
        for fid in all_fids:
            mp = mask_dir / f"{fid:06d}.png"
            if mp.exists():
                arr = np.array(Image.open(mp).convert("L"))
                (pos_fids if (arr > 0).any() else neg_fids).append(fid)
            else:
                neg_fids.append(fid)
        # take all positive frames + an equal sample of negatives
        chosen_pos = pos_fids  # keep all anomalous frames
        chosen_neg = rng.sample(neg_fids, min(len(chosen_pos) + n_per_type, len(neg_fids)))
        for fid in chosen_pos + chosen_neg:
            frames.append((sc_dir, fid, sc_type))

    # normal scenarios — sample a handful
    normal_root = data_root / "test" / "normal"
    normal_scenarios = [
        sc for town in sorted(normal_root.iterdir()) if town.is_dir() for sc in sorted(town.iterdir()) if sc.is_dir()
    ]
    chosen_normal = rng.sample(normal_scenarios, min(15, len(normal_scenarios)))
    for sc in chosen_normal:
        scan_normal_scenario(sc, "normal")

    # traffic-light anomaly scenarios
    anomaly_root = data_root / "test" / "anomaly"
    for town in sorted(anomaly_root.iterdir()):
        if not town.is_dir():
            continue
        for atype_dir in sorted(town.iterdir()):
            if not atype_dir.is_dir() or atype_dir.name not in TL_ANOMALY_TYPES:
                continue
            scenarios = [sc for sc in sorted(atype_dir.iterdir()) if sc.is_dir()]
            chosen = rng.sample(scenarios, min(5, len(scenarios)))
            for sc in chosen:
                scan_anomaly_scenario(sc, atype_dir.name)

    return frames


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="./data", help="dataset root (contains train/ and test/)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--n-per-type", type=int, default=10, help="frames to sample per scenario (randomly chosen)")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    print("Loading checkpoint …")
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    num_classes = ckpt["num_classes"]
    model = build_model(num_classes)
    sd = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(sd)
    model = model.to(device).eval()

    frames = collect_frames(Path(args.data_root), args.n_per_type)
    print(f"Sampled {len(frames)} frames")

    rows = []
    with torch.no_grad():
        for sc_dir, fid, sc_type in tqdm(frames, desc="Scoring frames"):
            rgb_path = sc_dir / "rgb-front" / f"{fid:06d}.jpg"
            seg_path = sc_dir / "segmentation-front" / f"{fid:06d}.png"
            mask_path = sc_dir / "anomaly-front" / f"{fid:06d}.png"

            if not rgb_path.exists() or not seg_path.exists():
                continue

            # inference
            rgb = load_rgb(rgb_path)
            rgb_small = F.interpolate(
                rgb.unsqueeze(0), size=(TARGET_H, TARGET_W), mode="bilinear", align_corners=False
            ).to(device)
            logits = model(rgb_small)["out"]  # (1, C, H_s, W_s)
            logits_full = F.interpolate(logits, size=(ORIG_H, ORIG_W), mode="bilinear", align_corners=False)
            maxlogit = -logits_full.amax(dim=1).squeeze(0).cpu().numpy()  # (H, W)

            # traffic-light + pole pixels
            seg = load_seg(seg_path)  # (H, W) CARLA class IDs
            tl_mask = np.isin(seg, list(TL_CLASSES))  # bool (H, W)

            if not tl_mask.any():
                continue

            # anomaly labels
            anomaly_arr = load_anomaly_mask(mask_path)
            if anomaly_arr is None:
                anomaly_arr = np.zeros((ORIG_H, ORIG_W), dtype=bool)

            # extract scores for TL pixels
            scores = maxlogit[tl_mask]
            is_anom = anomaly_arr[tl_mask]

            for score, anom in zip(scores, is_anom):
                rows.append(
                    {
                        "scenario_id": str(sc_dir),
                        "frame_id": fid,
                        "scenario_type": sc_type,
                        "pixel_score": float(score),
                        "is_anomalous": bool(anom),
                    }
                )

    df = pd.DataFrame(rows)
    print(f"\nCollected {len(df):,} traffic-light pixels")
    print(df.groupby(["scenario_type", "is_anomalous"]).size().to_string())

    out_feather = OUT_DIR / "tl_pixel_scores.feather"
    df.to_feather(out_feather)
    print(f"\nSaved dataframe → {out_feather}")

    # ── plot ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))

    groups = {
        "Normal scenario (no anomaly)": df[df.scenario_type == "normal"],
        "Anomaly scenario — non-anomalous pixel": df[(df.scenario_type != "normal") & (~df.is_anomalous)],
        "Anomaly scenario — anomalous pixel": df[(df.scenario_type != "normal") & (df.is_anomalous)],
    }
    colors = ["steelblue", "darkorange", "crimson"]
    linestyles = ["-", "--", "-"]

    from scipy.stats import gaussian_kde

    x = np.linspace(df.pixel_score.min() - 0.5, df.pixel_score.max() + 0.5, 800)
    for (label, sub), color, ls in zip(groups.items(), colors, linestyles):
        if len(sub) < 10:
            continue
        kde = gaussian_kde(sub.pixel_score, bw_method=0.15)
        ax.plot(x, kde(x), label=f"{label} (n={len(sub):,})", color=color, lw=2, ls=ls)

    ax.set_xlabel("MaxLogit anomaly score  (higher = more anomalous)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(
        "MaxLogit score distribution for traffic-light pixels\n(CARLA class 7=TrafficLight, 6=Pole)", fontsize=12
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    out_plot = OUT_DIR / "tl_pixel_score_distributions.png"
    fig.savefig(out_plot, dpi=150)
    print(f"Saved plot → {out_plot}")


if __name__ == "__main__":
    main()
