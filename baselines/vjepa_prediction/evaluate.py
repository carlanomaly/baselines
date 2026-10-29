"""Evaluate the V-JEPA 2 latent-prediction baseline on CarlAnomaly (front camera).

The anomaly score for a frame is the L2 error between V-JEPA 2's *predicted*
latent for that frame's temporal slice and the frozen encoder's actual latent for
it — the model's own training objective, so it works with no fine-tuning at all.

Reported at the sensor, timestep and scenario tiers only. There is deliberately
no pixel tier: one V-JEPA 2 token covers ~8,040 px of a 1080x1920 frame while the
median anomaly region here is 600-4,450 px, so the anomalies are sub-token and a
per-token map upsampled to full resolution would be a blur at the wrong scale
rather than a localization. See the module docstring of ``model.py``.

Usage:
    python baselines/vjepa_prediction/evaluate.py --gpu 0 --data-root carlanomaly --zero-shot
"""

from __future__ import annotations

import argparse
import json
import pprint
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import normalize
from tqdm import tqdm

from carlanomaly.index import ScenarioIndex
from carlanomaly.datasets.rgb import RGBDataset
from carlanomaly.datasets import WithIdentifiers, carlanomaly_collate_fn
from carlanomaly.evaluator import SensorEvaluator, TimestepEvaluator, ScenarioEvaluator
from baselines.vjepa_prediction.model import (
    DEFAULT_PRETRAINED,
    REDUCTIONS,
    build_model,
    latent_prediction_error,
    n_slices_for,
    slice_masks,
)

DEFAULT_DATA_ROOT = Path("./data")
_HERE = Path(__file__).resolve().parent
CHECKPOINT_DIR = _HERE / "checkpoints"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ClipDataset(Dataset):
    """Clips of ``clip_len`` frames at V-JEPA 2's required 256x256 input size.

    The frames are resized directly to a square rather than the processor's
    shortest-edge-resize-then-centre-crop. That default would crop a 1080x1920
    frame down to its middle 1080x1080, discarding roughly half the horizontal
    field of view — including wherever a spawned prop or crossing pedestrian
    happens to be. Squashing the aspect ratio distorts geometry but keeps the
    whole scene, which matters more for detecting anomalies anywhere in frame.
    """

    def __init__(self, rgb_ds: RGBDataset, size: int) -> None:
        self._index = rgb_ds.index
        self._rgb = rgb_ds
        self._size = size

    @property
    def index(self) -> ScenarioIndex:
        return self._index

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        clip = self._rgb[idx]                                   # (T, 3, H, W) in [0,1]
        clip = F.interpolate(clip, size=(self._size, self._size),
                             mode="bilinear", align_corners=False)
        return {"video": normalize(clip, IMAGENET_MEAN, IMAGENET_STD)}


@torch.no_grad()
def clip_slice_scores(
    model, videos: torch.Tensor, context_slices: int, reduction: str,
) -> tuple[torch.Tensor, list[int]]:
    """Per-slice anomaly scores ``(n_targets, B)`` and the slice indices scored.

    The encoder — by far the expensive part — runs **once** per clip; its output
    is then repeated across target slices so the small predictor scores all of
    them in one call. See ``model.slice_masks`` for why the masks are stacked
    into one tensor instead of using the library's (broken) multi-mask list.
    """
    b, t = videos.shape[0], videos.shape[1]
    cfg = model.config
    tokens_per_slice = (cfg.crop_size // cfg.patch_size) ** 2
    n_sl = n_slices_for(t, cfg.tubelet_size)

    hidden = model(pixel_values_videos=videos, skip_predictor=True).last_hidden_state
    ctx_mask, tgt_mask, targets = slice_masks(
        n_sl, context_slices, b, tokens_per_slice, videos.device,
    )
    # row k*B + b of the repeat corresponds to row k*B + b of the stacked masks
    hidden = hidden.repeat(len(targets), 1, 1)                       # (K*B, N, D)
    predicted = model.predictor(
        encoder_hidden_states=hidden, context_mask=[ctx_mask], target_mask=[tgt_mask],
    ).last_hidden_state                                              # (K*B, tps, D)
    target = hidden.gather(
        1, tgt_mask.unsqueeze(-1).expand(-1, -1, hidden.size(-1)),
    )                                                                # (K*B, tps, D)

    scores = latent_prediction_error(
        predicted, target, n_targets=len(targets), batch_size=b, reduction=reduction,
    )
    return scores, targets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=2, help="clips per batch")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--clip-len", type=int, default=64)
    parser.add_argument("--clip-stride", type=int, default=32,
                        help="frames between clip starts; < clip-len gives overlap")
    parser.add_argument("--context-slices", type=int, default=8,
                        help="temporal slices of context per prediction (1 slice = 2 frames)")
    parser.add_argument("--reduction", type=str, default="mean", choices=REDUCTIONS,
                        help="how to reduce per-token error over a slice's 256 tokens")
    parser.add_argument("--zero-shot", action="store_true",
                        help="use V-JEPA 2's own pretrained predictor; no checkpoint needed")
    parser.add_argument("--checkpoint", type=str, default=str(CHECKPOINT_DIR / "vjepa2_predictor.pt"))
    parser.add_argument("--pretrained", type=str, default=DEFAULT_PRETRAINED)
    parser.add_argument("--limit", type=int, default=None, help="first N clips (smoke test)")
    parser.add_argument("--out-suffix", type=str, default="")
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--download", action="store_true",
                        help="download missing dataset parts into --data-root first")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    pretrained = args.pretrained
    if not args.zero_shot:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            raise SystemExit(
                f"Checkpoint not found: {ckpt_path}\n"
                f"The vjepa_prediction baseline has no published checkpoint — train "
                f"it with train.py, or pass --zero-shot to use V-JEPA 2's own predictor."
            )
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        pretrained = ckpt.get("pretrained", pretrained)

    print(f"Loading {pretrained}"
          f"{' (zero-shot predictor)' if args.zero_shot else ''}", flush=True)
    model = build_model(pretrained)
    if not args.zero_shot:
        state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model_state_dict"].items()}
        model.predictor.load_state_dict(state)
        print(f"Loaded fine-tuned predictor from {args.checkpoint}", flush=True)
    model = model.to(device).eval()

    size = model.config.crop_size
    print("Building dataset index …", flush=True)
    rgb_ds = RGBDataset(root=args.data_root, split="test", direction="front",
                        clip_len=args.clip_len, stride=args.clip_stride,
                        download=args.download)
    eval_ds = WithIdentifiers(ClipDataset(rgb_ds, size))
    if args.limit is not None:
        eval_ds = torch.utils.data.Subset(eval_ds, range(min(args.limit, len(eval_ds))))
    print(f"Evaluating on {len(eval_ds)} clips of {args.clip_len} frames", flush=True)

    loader = DataLoader(
        eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=True, collate_fn=carlanomaly_collate_fn,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0,
    )

    # Overlapping clips score some frames more than once. Every prediction uses the
    # same fixed context length, so duplicates are equally trustworthy — average them.
    acc: dict[tuple[str, int], list[float]] = defaultdict(list)

    for batch in tqdm(loader, desc=f"Scoring ({args.reduction})", unit="batch"):
        videos = batch["data"]["video"].to(device, non_blocking=True)
        sids = batch["scenario_id"]
        starts = batch["timesteps"][:, 0].tolist()

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            scores, targets = clip_slice_scores(
                model, videos, args.context_slices, args.reduction,
            )
        scores = scores.float().cpu()                       # (n_targets, B)

        tubelet = model.config.tubelet_size
        for j, k in enumerate(targets):
            for b, (sid, start) in enumerate(zip(sids, starts)):
                s = float(scores[j, b])
                for f in range(start + k * tubelet, start + (k + 1) * tubelet):
                    acc[(sid, f)].append(s)

    frame_sids = [k[0] for k in acc]
    frame_fids = [k[1] for k in acc]
    frame_scores = [sum(v) / len(v) for v in acc.values()]
    print(f"Scored {len(frame_scores):,} distinct timesteps", flush=True)

    sensor_eval = SensorEvaluator(sensor="front")
    timestep_eval = TimestepEvaluator()
    scenario_eval = ScenarioEvaluator()
    sensor_eval.update(frame_scores, frame_sids, frame_fids)
    timestep_eval.update(frame_scores, frame_sids, frame_fids)
    for sid, score in sensor_eval.max_per_scenario().items():
        scenario_eval.update(score, sid)

    results = {
        "sensor": sensor_eval.compute(),
        "timestep": timestep_eval.compute(),
        "scenario": scenario_eval.compute(),
        "_config": {
            "pretrained": pretrained,
            "zero_shot": args.zero_shot,
            "clip_len": args.clip_len,
            "clip_stride": args.clip_stride,
            "context_slices": args.context_slices,
            "reduction": args.reduction,
            "input_size": size,
            "n_clips": len(eval_ds),
            "n_timesteps_scored": len(frame_scores),
            "note": "no pixel tier: anomalies are sub-token for V-JEPA 2 "
                    "(~8040 px/token vs 600-4450 px median anomaly)",
        },
    }

    print("\n" + "=" * 60)
    print(f"V-JEPA 2 Latent-Prediction-Error Results"
          f"{' — zero-shot' if args.zero_shot else ''}")
    print("=" * 60)
    pprint.pprint(results, width=80)

    out_path = _HERE / f"results{args.out_suffix}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}", flush=True)

    sfx = args.out_suffix
    sensor_eval.to_dataframe().to_feather(_HERE / f"scores_sensor{sfx}.feather")
    timestep_eval.to_dataframe().to_feather(_HERE / f"scores_timestep{sfx}.feather")
    scenario_eval.to_dataframe().to_feather(_HERE / f"scores_scenario{sfx}.feather")
    print(f"Score DataFrames saved to {_HERE}", flush=True)


if __name__ == "__main__":
    main()
