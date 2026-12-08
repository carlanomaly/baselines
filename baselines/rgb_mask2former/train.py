"""Train Mask2Former for semantic segmentation on CarlAnomaly (front camera).

This is ordinary closed-set supervised training — the same task the
``rgb_deeplabv3`` baseline solves with DeepLabV3. No anomaly data and no
outlier exposure are involved: RbA (see ``model.py`` and ``evaluate.py``) is an
inference-time score applied afterwards.

Training in-domain rather than scoring a Cityscapes checkpoint zero-shot is
deliberate. Closed-set mIoU is invariant to monotone rescaling of the logits,
but RbA and MaxLogit are functions of logit magnitude, so a good zero-shot mIoU
would not establish that the anomaly scores transfer. Training here removes the
sim-to-real question from the anomaly result instead of arguing about it.

Usage:
    python baselines/rgb_mask2former/train.py --gpu 0 --data-root carlanomaly

The defaults reproduce the paper checkpoint ``mask2former_swin_l_full.pt``
(Swin-L, all training frames, one epoch; ~72k steps, about 11 h on one GPU), which
``evaluate.py`` loads by default. ``--stride 10`` trains on every 10th frame for
a ~10x faster run; give it another ``--checkpoint-name`` so it does not
overwrite the full-set checkpoint.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from carlanomaly.datasets.rgb import RGBDataset
from carlanomaly.datasets.segmentation import SegmentationDataset
from carlanomaly.index import ScenarioIndex
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms.functional import normalize
from tqdm import tqdm

from baselines.rgb_mask2former.model import DEFAULT_PRETRAINED, build_model, semantic_map

DEFAULT_DATA_ROOT = Path("./data")
_HERE = Path(__file__).resolve().parent
# Shared with rgb_deeplabv3 so all segmentation baselines score the
# same class set (29 contiguous classes, 0 = void/ignore).
CLASS_MAP_PATH = _HERE.parent / "rgb_deeplabv3" / "class_map.json"
CHECKPOINT_DIR = _HERE / "checkpoints"

TARGET_H, TARGET_W = 540, 960
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IGNORE_INDEX = 0


class SegTrainDataset(Dataset):
    """RGB + semantic pairs, resized and class-remapped.

    Same as ``rgb_deeplabv3``'s, plus the ImageNet normalization Mask2Former
    expects (``RGBDataset`` already yields ``[0, 1]`` floats).
    """

    def __init__(self, rgb_ds: RGBDataset, seg_ds: SegmentationDataset, class_map: dict[int, int]) -> None:
        self._rgb = rgb_ds
        self._seg = seg_ds
        lut = torch.zeros(256, dtype=torch.long)
        for orig, contiguous in class_map.items():
            lut[int(orig)] = contiguous
        self._map_tensor = lut

    def __len__(self) -> int:
        return len(self._rgb)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = self._rgb[idx].squeeze(0)
        rgb = F.interpolate(
            rgb.unsqueeze(0),
            size=(TARGET_H, TARGET_W),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        rgb = normalize(rgb, IMAGENET_MEAN, IMAGENET_STD)

        semantic = self._seg[idx]["semantic"].squeeze(0)
        semantic = (
            F.interpolate(
                semantic.float().unsqueeze(0).unsqueeze(0),
                size=(TARGET_H, TARGET_W),
                mode="nearest",
            )
            .squeeze(0)
            .squeeze(0)
            .long()
        )
        return rgb, self._map_tensor[semantic]


def mask2former_collate(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> dict:
    """Turn semantic maps into the per-instance targets Mask2Former's loss wants.

    Mask2Former is a *mask-classification* model: it matches predicted queries to
    ground-truth (binary mask, class) pairs via Hungarian matching rather than
    scoring a per-pixel softmax. So each semantic map becomes one binary mask per
    class actually present in it, with ``0`` (void) dropped. The lists are ragged
    — frames contain different numbers of classes — which is why this cannot use
    the default collate.
    """
    images = torch.stack([b[0] for b in batch])
    mask_labels, class_labels = [], []
    for _, semantic in batch:
        classes = torch.unique(semantic)
        classes = classes[classes != IGNORE_INDEX]
        if len(classes) == 0:
            # Degenerate all-void frame: keep shapes valid with an empty target.
            mask_labels.append(torch.zeros(0, *semantic.shape))
            class_labels.append(torch.zeros(0, dtype=torch.long))
            continue
        masks = (semantic.unsqueeze(0) == classes.view(-1, 1, 1)).float()
        mask_labels.append(masks)
        class_labels.append(classes)
    return {
        "images": images,
        "mask_labels": mask_labels,
        "class_labels": class_labels,
        "semantic": torch.stack([b[1] for b in batch]),
    }


def _confusion_matrix(
    pred: torch.Tensor, target: torch.Tensor, num_classes: int, ignore_index: int = IGNORE_INDEX
) -> torch.Tensor:
    mask = target != ignore_index
    idx = num_classes * target[mask] + pred[mask]
    return torch.bincount(idx, minlength=num_classes**2).reshape(num_classes, num_classes)


def _split_by_scenario(index: ScenarioIndex, val_fraction: float, seed: int = 42) -> tuple[list[int], list[int]]:
    """Scenario-level split, identical to ``rgb_deeplabv3/train.py``.

    ``multimodal/evaluate.py`` rebuilds this same split to calibrate its
    normalization bounds, so the fraction and seed must not drift from the
    defaults or those bounds are computed on scenarios the model trained on.
    """
    n_val = max(1, int(len(index.records) * val_fraction))
    rng = random.Random(seed)
    val_rec_idxs = set(rng.sample(range(len(index.records)), n_val))
    train_items, val_items = [], []
    for i, (rec_idx, _) in enumerate(index._index):
        (val_items if rec_idx in val_rec_idxs else train_items).append(i)
    return train_items, val_items


@torch.no_grad()
def validate(
    model, val_loader: DataLoader, device: torch.device, num_classes: int, max_batches: int | None = None
) -> dict[str, float]:
    """Validate, optionally on only the first ``max_batches`` batches.

    The val split scales with ``--stride``: at stride 1 it is ~15k frames, so an
    unbounded pass costs ~9 minutes and would dominate a long run's wall clock.
    Capping it keeps the mIoU curve informative at negligible cost; the final
    number to quote is the test-split mIoU from ``evaluate.py`` regardless.
    """
    model.eval()
    total_loss, n_batches = 0.0, 0
    conf = torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)

    for batch in val_loader:
        if max_batches is not None and n_batches >= max_batches:
            break
        images = batch["images"].to(device, non_blocking=True)
        mask_labels = [m.to(device, non_blocking=True) for m in batch["mask_labels"]]
        class_labels = [c.to(device, non_blocking=True) for c in batch["class_labels"]]

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(pixel_values=images, mask_labels=mask_labels, class_labels=class_labels)
        total_loss += out.loss.item()
        n_batches += 1

        out.class_queries_logits = out.class_queries_logits.float()
        out.masks_queries_logits = out.masks_queries_logits.float()
        pred = semantic_map(out, (TARGET_H, TARGET_W)).argmax(dim=1)
        conf += _confusion_matrix(
            pred.reshape(-1),
            batch["semantic"].to(device).reshape(-1),
            num_classes,
        )

    model.train()
    tp = conf.diag()
    iou = tp.float() / (conf.sum(1) + conf.sum(0) - tp + 1e-9).float()
    valid = conf.sum(1) > 0
    return {
        "loss": total_loss / max(n_batches, 1),
        "oa": tp.sum().item() / (conf.sum().item() + 1e-9),
        "miou": iou[valid].mean().item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    # Defaults reproduce the paper checkpoint (mask2former_swin_l_full.pt): Swin-L,
    # every training frame (stride 1), one epoch at batch size 4.
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--backbone-lr-mult", type=float, default=0.1, help="Mask2Former's standard recipe trains the backbone slower"
    )
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="frame stride within each scenario; ~3000 frames per scenario are "
        "heavily redundant temporally, so e.g. 10 trains ~10x faster",
    )
    parser.add_argument("--pretrained", type=str, default=DEFAULT_PRETRAINED)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--val-every", type=int, default=8000)
    parser.add_argument(
        "--val-max-batches",
        type=int,
        default=100,
        help="cap validation to N batches (0: no cap); the val split is ~15k frames at stride 1",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="stop early after N optimizer steps (smoke test)")
    parser.add_argument("--checkpoint-name", type=str, default="mask2former_swin_l_full.pt")
    parser.add_argument("--log-dir", type=str, default=str(_HERE / "runs"))
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(DEFAULT_DATA_ROOT),
        help="dataset root (contains train/ and test/); created on download",
    )
    parser.add_argument("--download", action="store_true", help="download missing dataset parts into --data-root first")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    with open(CLASS_MAP_PATH) as f:
        class_map = {int(k): v for k, v in json.load(f).items()}
    num_classes = max(class_map.values()) + 1
    print(f"Class map: {len(class_map)} original IDs → {num_classes} contiguous classes", flush=True)

    print("Building dataset index …", flush=True)
    rgb_ds = RGBDataset(
        root=args.data_root, split="train", direction="front", clip_len=1, stride=args.stride, download=args.download
    )
    index = rgb_ds.index
    seg_ds = SegmentationDataset(index=index, direction="front", download=False)

    train_items, val_items = _split_by_scenario(index, args.val_fraction)
    print(f"Train: {len(train_items)} frames, Val: {len(val_items)} frames (stride {args.stride})", flush=True)

    full_ds = SegTrainDataset(rgb_ds, seg_ds, class_map)
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=mask2former_collate,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0,
    )
    train_loader = DataLoader(Subset(full_ds, train_items), shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(Subset(full_ds, val_items), shuffle=False, **loader_kwargs)

    print(f"Loading pretrained weights: {args.pretrained}", flush=True)
    model = build_model(num_classes, pretrained=args.pretrained).to(device)
    model.train()

    # Backbone (the Swin encoder) is already well-initialized from ImageNet/
    # Cityscapes; the decoder and the re-headed class predictor are not.
    backbone_prefix = "model.pixel_level_module.encoder"
    backbone = [p for n, p in model.named_parameters() if n.startswith(backbone_prefix)]
    rest = [p for n, p in model.named_parameters() if not n.startswith(backbone_prefix)]
    print(
        f"Param groups: backbone {len(backbone)} tensors @ lr×{args.backbone_lr_mult}, rest {len(rest)} tensors @ lr",
        flush=True,
    )
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": args.lr * args.backbone_lr_mult}, {"params": rest, "lr": args.lr}],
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
    global_step = 0
    stop = False

    for epoch in range(args.epochs):
        if stop:
            break
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}", unit="batch")
        running_loss = 0.0
        for step, batch in enumerate(pbar):
            images = batch["images"].to(device, non_blocking=True)
            mask_labels = [m.to(device, non_blocking=True) for m in batch["mask_labels"]]
            class_labels = [c.to(device, non_blocking=True) for c in batch["class_labels"]]

            # Mask2Former computes its own Hungarian-matched mask + class loss.
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(pixel_values=images, mask_labels=mask_labels, class_labels=class_labels).loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            global_step += 1
            running_loss = 0.95 * running_loss + 0.05 * loss.item() if step > 0 else loss.item()
            pbar.set_postfix(loss=f"{running_loss:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
            writer.add_scalar("train/loss", loss.item(), global_step)
            writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)

            if global_step % args.val_every == 0:
                metrics = validate(model, val_loader, device, num_classes, max_batches=args.val_max_batches or None)
                for k, v in metrics.items():
                    writer.add_scalar(f"val/{k}", v, global_step)
                tqdm.write(
                    f"  [step {global_step}] val loss={metrics['loss']:.4f} "
                    f"OA={metrics['oa']:.4f} mIoU={metrics['miou']:.4f}"
                )
                # tqdm.write goes to stdout, which is block-buffered when the run
                # is redirected to a log file — without this, validation results
                # only surface when the process exits.
                sys.stdout.flush()

            if args.max_steps is not None and global_step >= args.max_steps:
                stop = True
                break

    metrics = validate(model, val_loader, device, num_classes, max_batches=args.val_max_batches or None)
    print(f"Final val: loss={metrics['loss']:.4f} OA={metrics['oa']:.4f} mIoU={metrics['miou']:.4f}", flush=True)
    writer.close()

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINT_DIR / args.checkpoint_name
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_classes": num_classes,
            "class_map": class_map,
            "target_size": (TARGET_H, TARGET_W),
            "pretrained": args.pretrained,
        },
        ckpt_path,
    )
    print(f"Checkpoint saved to {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
