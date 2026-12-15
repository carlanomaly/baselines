"""3-row grid for steer-driver: observed / FFP prediction / per-pixel error.

Usage:
    python scripts/plot_ffp_steer.py [--data-root ./data] [--key KEY] [--out OUT.pdf]
    python scripts/plot_ffp_steer.py --all            # generate all configs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from baselines.frame_prediction.model import UNetFFP

_FFP = Path(__file__).resolve().parents[1] / "baselines" / "frame_prediction"
CHECKPOINT = _FFP / "checkpoints" / "unet_ffp.pt"
SCORES_PATH = _FFP / "scores_timestep.feather"  # written by frame_prediction/evaluate.py
TARGET_H, TARGET_W = 540, 960
CONTEXT_FRAMES = 4

CONFIGS = {
    "Town01-scenario-3": {
        "scenario": "test/anomaly/Town01/steer-driver/scenario-3",
        "frames": [107, 112, 118, 125, 130, 134],
    },
    "Town02-scenario-1": {
        "scenario": "test/anomaly/Town02/steer-driver/scenario-1",
        "frames": [33, 40, 48, 51, 57, 60],
    },
    "Town05-scenario-1": {
        "scenario": "test/anomaly/Town05/steer-driver/scenario-1",
        "frames": [246, 249, 254, 261, 267, 274],
    },
    "Town10HD-scenario-3": {
        "scenario": "test/anomaly/Town10HD/steer-driver/scenario-3",
        "frames": [246, 249, 255, 262, 268, 272],
    },
}


def _rel(scenario_id: str) -> str:
    """Scenario path below the dataset root (``test/...``), whatever root it was scored under."""
    parts = Path(scenario_id).parts
    return "/".join(parts[parts.index("test") :])


def load_rgb(scenario: Path, frame_id: int) -> torch.Tensor:
    path = scenario / "rgb-front" / f"{frame_id:06d}.jpg"
    img = Image.open(path).convert("RGB")
    arr = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
    return F.interpolate(arr.unsqueeze(0), size=(TARGET_H, TARGET_W), mode="bilinear", align_corners=False).squeeze(0)


def to_np(t: torch.Tensor) -> np.ndarray:
    return t.permute(1, 2, 0).clamp(0, 1).cpu().numpy()


def make_plot(scenario: Path, display_frames: list, out_path: Path, model: UNetFFP, feather_score: dict) -> None:
    n_cols = len(display_frames)
    row_labels = ["Observed", "FFP prediction", "Per-pixel error"]

    targets, preds, error_maps, scores = [], [], [], []
    with torch.no_grad():
        for fid in display_frames:
            ctx = torch.stack([load_rgb(scenario, fid - CONTEXT_FRAMES + i) for i in range(CONTEXT_FRAMES)])
            context = ctx.reshape(-1, TARGET_H, TARGET_W).unsqueeze(0)
            target = load_rgb(scenario, fid)
            pred = model(context).squeeze(0)
            err = (pred - target).pow(2).mean(dim=0)
            targets.append(target)
            preds.append(pred)
            error_maps.append(err)
            scores.append(feather_score[fid])

    vmin = max(1e-5, min(e[e > 0].min().item() for e in error_maps))
    vmax = max(e.max().item() for e in error_maps)
    norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)

    fig = plt.figure(figsize=(2.2 * n_cols + 0.4, 5.8))
    gs = gridspec.GridSpec(
        3,
        n_cols + 1,
        figure=fig,
        hspace=0.03,
        wspace=0.04,
        width_ratios=[1] * n_cols + [0.04],
        left=0.04,
        right=0.97,
        top=0.92,
        bottom=0.09,
    )

    first_ax = [None, None, None]
    err_ims = []

    for col, (fid, target, pred, err, score) in enumerate(zip(display_frames, targets, preds, error_maps, scores)):
        ax_obs = fig.add_subplot(gs[0, col])
        ax_pred = fig.add_subplot(gs[1, col])
        ax_err = fig.add_subplot(gs[2, col])
        if col == 0:
            first_ax = [ax_obs, ax_pred, ax_err]

        ax_obs.imshow(to_np(target))
        ax_pred.imshow(to_np(pred))
        im = ax_err.imshow(err.numpy(), cmap="inferno", norm=norm)
        err_ims.append(im)

        for ax in (ax_obs, ax_pred, ax_err):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

        ax_obs.set_title(f"$t={fid}$", fontsize=9, pad=3)
        ax_err.set_xlabel(f"score = {score:.3f}", fontsize=8, labelpad=7, ha="center")

    cbar_ax = fig.add_subplot(gs[2, n_cols])
    fig.colorbar(err_ims[-1], cax=cbar_ax)
    cbar_ax.tick_params(labelsize=7)

    fig.canvas.draw()
    for ax, label in zip(first_ax, row_labels):
        pos = ax.get_position()
        y_center = (pos.y0 + pos.y1) / 2
        fig.text(0.005, y_center, label, va="center", ha="right", fontsize=9, rotation=90, transform=fig.transFigure)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved → {out_path}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", choices=list(CONFIGS), default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--data-root", default="./data", help="dataset root (contains train/ and test/)")
    parser.add_argument("--out", default=None, help="output PDF (single --key only); default ffp_steer_<key>.pdf")
    args = parser.parse_args()

    scores_df = pd.read_feather(SCORES_PATH)

    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = UNetFFP(context_frames=CONTEXT_FRAMES)
    sd = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(sd)
    model.eval()

    keys = list(CONFIGS) if args.all else [args.key or "Town01-scenario-3"]
    for key in keys:
        cfg = CONFIGS[key]
        scenario = Path(args.data_root) / cfg["scenario"]
        sc_scores = scores_df[scores_df["scenario_id"].map(_rel) == cfg["scenario"]]
        feather_score = dict(zip(sc_scores["timestep_id"].values, sc_scores["score"].values))
        out_path = Path(args.out) if (args.out and len(keys) == 1) else Path(f"ffp_steer_{key}.pdf")
        make_plot(scenario, cfg["frames"], out_path, model, feather_score)
        # also save PNG for preview
        png_path = out_path.with_suffix(".png")
        make_plot(scenario, cfg["frames"], png_path, model, feather_score)


if __name__ == "__main__":
    main()
