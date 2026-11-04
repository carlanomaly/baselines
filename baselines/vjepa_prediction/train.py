"""Fine-tune V-JEPA 2's predictor on CarlAnomaly (front camera), encoder frozen.

Self-supervised: the target is the frozen encoder's own output at the predicted
positions, so this needs no labels at all, and the training objective is exactly
V-JEPA's own (smooth-L1 between predicted and actual latents) — only the data
distribution changes, from V-JEPA 2's pretraining corpus to CarlAnomaly's normal
driving. The train split is scenario-disjoint from every other baseline's
validation carve-out (see ``_split_by_scenario``).

Usage:
    python baselines/vjepa_prediction/train.py --gpu 0 --data-root carlanomaly
"""

from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from carlanomaly.datasets.rgb import RGBDataset
from carlanomaly.index import ScenarioIndex
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from baselines.vjepa_prediction.evaluate import ClipDataset
from baselines.vjepa_prediction.model import DEFAULT_PRETRAINED, build_model, n_slices_for, slice_masks

DEFAULT_DATA_ROOT = Path("./data")
_HERE = Path(__file__).resolve().parent
CHECKPOINT_DIR = _HERE / "checkpoints"


def _split_by_scenario(index: ScenarioIndex, val_fraction: float, seed: int = 42) -> tuple[list[int], list[int]]:
    """Scenario-level split, identical in shape/seed to every other baseline's
    (e.g. ``rgb_mask2former/train.py:_split_by_scenario``) — same convention,
    kept local since this baseline scores clips, not single frames."""
    n_val = max(1, int(len(index.records) * val_fraction))
    rng = random.Random(seed)
    val_rec_idxs = set(rng.sample(range(len(index.records)), n_val))
    train_items, val_items = [], []
    for i, (rec_idx, _) in enumerate(index._index):
        (val_items if rec_idx in val_rec_idxs else train_items).append(i)
    return train_items, val_items


def predict_and_target(model, videos: torch.Tensor, context_slices: int, targets_per_clip: int | None):
    """One forward pass' predicted and target latents, for training (grad-enabled
    for the predictor; the encoder stays frozen and contributes no gradient).

    Mirrors ``evaluate.clip_slice_scores`` but returns raw latents rather than a
    reduced score, and optionally scores only a random subset of target slices
    per clip per step — training on all ~24 target slices of a 64-frame clip
    every step is unnecessary; a few random offsets per step still covers every
    temporal position over an epoch while cutting predictor compute per step.
    """
    b, t = videos.shape[0], videos.shape[1]
    cfg = model.config
    tokens_per_slice = (cfg.crop_size // cfg.patch_size) ** 2
    n_sl = n_slices_for(t, cfg.tubelet_size)

    with torch.no_grad():
        hidden = model(pixel_values_videos=videos, skip_predictor=True).last_hidden_state

    ctx_mask, tgt_mask, targets = slice_masks(n_sl, context_slices, b, tokens_per_slice, videos.device)
    if targets_per_clip is not None and targets_per_clip < len(targets):
        keep = sorted(random.sample(range(len(targets)), targets_per_clip))
        keep_t = torch.tensor(keep, device=videos.device)
        rows = (keep_t.unsqueeze(1) * b + torch.arange(b, device=videos.device)).reshape(-1)
        ctx_mask, tgt_mask = ctx_mask[rows], tgt_mask[rows]
        targets = [targets[i] for i in keep]

    hidden_rep = hidden.repeat(len(targets), 1, 1)
    predicted = model.predictor(
        encoder_hidden_states=hidden_rep,
        context_mask=[ctx_mask],
        target_mask=[tgt_mask],
    ).last_hidden_state
    target = hidden_rep.gather(1, tgt_mask.unsqueeze(-1).expand(-1, -1, hidden_rep.size(-1)))
    return predicted, target


@torch.no_grad()
def validate(model, loader: DataLoader, device: torch.device, context_slices: int) -> float:
    model.predictor.eval()
    total, n = 0.0, 0
    for batch in loader:
        videos = batch["video"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred, tgt = predict_and_target(model, videos, context_slices, targets_per_clip=None)
            loss = F.smooth_l1_loss(pred.float(), tgt.float())
        total += loss.item()
        n += 1
    model.predictor.train()
    return total / max(n, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--clip-len", type=int, default=64)
    parser.add_argument(
        "--clip-stride",
        type=int,
        default=64,
        help="non-overlapping by default for training throughput; evaluate.py uses 32 (overlapping) for score coverage",
    )
    parser.add_argument("--context-slices", type=int, default=8)
    parser.add_argument(
        "--targets-per-clip",
        type=int,
        default=6,
        help="random target slices scored per clip per step; None scores all (~24) — expensive, rarely worth it",
    )
    parser.add_argument("--pretrained", type=str, default=DEFAULT_PRETRAINED)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="extra multiplier on --clip-stride, for cheaply subsampling "
        "the train split (e.g. --stride 4 keeps 1 clip start in 4)",
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--checkpoint-name", type=str, default="vjepa2_predictor.pt")
    parser.add_argument("--log-dir", type=str, default=str(_HERE / "runs"))
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--download", action="store_true", help="download missing dataset parts into --data-root first")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    print(f"Loading {args.pretrained} (encoder frozen) …", flush=True)
    model = build_model(args.pretrained).to(device)
    model.encoder.eval()  # frozen: no dropout/BN drift, no grad either way
    model.predictor.train()

    print("Building dataset index …", flush=True)
    rgb_ds = RGBDataset(
        root=args.data_root,
        split="train",
        direction="front",
        clip_len=args.clip_len,
        stride=args.clip_stride * args.stride,
        download=args.download,
    )
    index = rgb_ds.index
    train_items, val_items = _split_by_scenario(index, args.val_fraction)
    print(
        f"Train: {len(train_items)} clips, Val: {len(val_items)} clips "
        f"(clip_len={args.clip_len}, clip_stride={args.clip_stride})",
        flush=True,
    )

    full_ds = ClipDataset(rgb_ds, model.config.crop_size)
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0,
    )
    train_loader = DataLoader(Subset(full_ds, train_items), shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(Subset(full_ds, val_items), shuffle=False, **loader_kwargs)

    optimizer = torch.optim.AdamW(
        model.predictor.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    total_steps = len(train_loader) * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    print(f"Total optimizer steps: {total_steps}", flush=True)

    run_dir = Path(args.log_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(log_dir=str(run_dir))
    global_step, stop = 0, False

    for epoch in range(args.epochs):
        if stop:
            break
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}", unit="batch")
        running = 0.0
        for step, batch in enumerate(pbar):
            videos = batch["video"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred, tgt = predict_and_target(model, videos, args.context_slices, args.targets_per_clip)
                loss = F.smooth_l1_loss(pred.float(), tgt.float())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            global_step += 1
            running = 0.95 * running + 0.05 * loss.item() if step > 0 else loss.item()
            pbar.set_postfix(loss=f"{running:.5f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
            writer.add_scalar("train/loss", loss.item(), global_step)
            writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)

            if global_step % args.val_every == 0:
                vloss = validate(model, val_loader, device, args.context_slices)
                writer.add_scalar("val/loss", vloss, global_step)
                tqdm.write(f"  [step {global_step}] val loss={vloss:.5f}")
                sys.stdout.flush()

            if args.max_steps is not None and global_step >= args.max_steps:
                stop = True
                break

    vloss = validate(model, val_loader, device, args.context_slices)
    print(f"Final val loss={vloss:.5f}", flush=True)
    writer.close()

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINT_DIR / args.checkpoint_name
    torch.save(
        {
            "model_state_dict": model.predictor.state_dict(),
            "pretrained": args.pretrained,
            "context_slices": args.context_slices,
            "clip_len": args.clip_len,
            "target_size": model.config.crop_size,
        },
        ckpt_path,
    )
    print(f"Checkpoint saved to {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
