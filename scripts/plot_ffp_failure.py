"""2-row grid: observed vs. FFP-predicted frames with outlier scores.

Usage:
    python scripts/plot_ffp_failure.py [--data-root ./data] [--out OUT.pdf]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from baselines.frame_prediction.model import UNetFFP

_FFP = Path(__file__).resolve().parents[1] / "baselines" / "frame_prediction"
SCENARIO_REL = "test/anomaly/Town01/street-light-flicker/scenario-1"
CHECKPOINT = _FFP / "checkpoints" / "unet_ffp.pt"
SCORES_PATH = _FFP / "scores_timestep.feather"  # written by frame_prediction/evaluate.py
TARGET_H, TARGET_W = 540, 960
ORIG_H, ORIG_W = 1080, 1920

# Frames to display: 2 normal, onset, adapting×2, recovery
DISPLAY_FRAMES = [189, 190, 191, 192, 194, 196]
CONTEXT_FRAMES = 4


def _rel(scenario_id: str) -> str:
    """Scenario path below the dataset root (``test/...``), whatever root it was scored under."""
    parts = Path(scenario_id).parts
    return "/".join(parts[parts.index("test") :])


def load_rgb(scenario: Path, frame_id: int) -> torch.Tensor:
    """Return (3, H, W) float32 tensor in [0, 1] at TARGET_H×TARGET_W."""
    path = scenario / "rgb-front" / f"{frame_id:06d}.jpg"
    img = Image.open(path).convert("RGB")
    arr = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
    return F.interpolate(arr.unsqueeze(0), size=(TARGET_H, TARGET_W), mode="bilinear", align_corners=False).squeeze(0)


def to_np(t: torch.Tensor) -> np.ndarray:
    return t.permute(1, 2, 0).clamp(0, 1).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="./data", help="dataset root (contains train/ and test/)")
    parser.add_argument("--out", default="ffp_failure.pdf")
    args = parser.parse_args()
    scenario = Path(args.data_root) / SCENARIO_REL

    import pandas as pd

    scores_df = pd.read_feather(SCORES_PATH)
    sc_scores = scores_df[scores_df["scenario_id"].map(_rel) == SCENARIO_REL]
    feather_score = dict(zip(sc_scores["timestep_id"].values, sc_scores["score"].values))

    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = UNetFFP(context_frames=CONTEXT_FRAMES)
    sd = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(sd)
    model.eval()

    n_cols = len(DISPLAY_FRAMES)

    fig = plt.figure(figsize=(2.2 * n_cols, 4.2))
    gs = gridspec.GridSpec(
        2,
        n_cols,
        figure=fig,
        hspace=0.08,
        wspace=0.04,
        left=0.01,
        right=0.99,
        top=0.88,
        bottom=0.10,
    )

    row_labels = ["Observed", "FFP prediction"]
    first_ax = [None, None]  # leftmost axes per row

    with torch.no_grad():
        for col, fid in enumerate(DISPLAY_FRAMES):
            context_frames = torch.stack(
                [load_rgb(scenario, fid - CONTEXT_FRAMES + i) for i in range(CONTEXT_FRAMES)]
            )  # (T, 3, H, W)
            context = context_frames.reshape(-1, TARGET_H, TARGET_W).unsqueeze(0)  # (1, 3T, H, W)
            target = load_rgb(scenario, fid)  # (3, H, W)

            pred = model(context).squeeze(0)  # (3, H, W)

            mse = feather_score[fid]

            ax_top = fig.add_subplot(gs[0, col])
            ax_bot = fig.add_subplot(gs[1, col])
            if col == 0:
                first_ax[0] = ax_top
                first_ax[1] = ax_bot

            ax_top.imshow(to_np(target))
            ax_bot.imshow(to_np(pred))

            for ax in (ax_top, ax_bot):
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)

            # Timestep label above top row
            ax_top.set_title(f"$t={fid}$", fontsize=9, pad=3)

            # Outlier score below bottom row
            ax_bot.set_xlabel(f"score = {mse:.3f}", fontsize=8, labelpad=7, ha="center")

    # Row labels: centred vertically on each row's axes, pushed left of the figure
    fig.canvas.draw()
    for ax, label in zip(first_ax, row_labels):
        pos = ax.get_position()
        y_center = (pos.y0 + pos.y1) / 2
        fig.text(
            -0.01,
            y_center,
            label,
            va="center",
            ha="right",
            fontsize=9,
            rotation=90,
            transform=fig.transFigure,
        )

    out_path = Path(args.out)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
