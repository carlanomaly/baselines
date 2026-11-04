"""Mask2Former semantic segmentation with RbA anomaly scoring.

Mask2Former (Cheng et al., 2022) is a mask-classification architecture: it
predicts ``Q`` object queries, each carrying a class distribution over the
``K`` known classes plus a "no object" slot, and a binary mask. A per-pixel
semantic map is recovered by weighting each query's mask by its class
probabilities.

**RbA** ("Rejected by All", Nayal et al., ICCV 2023) reads that map as ``K``
one-vs-all classifiers and calls a pixel anomalous when *every* known class
rejects it. Unlike most SMIYC leaderboard entries, the variant used here needs
no outlier supervision — it is an inference-time score on top of an ordinary
closed-set segmentation model, so training is exactly the same supervised task
the ``rgb_segmentation`` baseline solves.

``maxlogit_score`` applies the older MaxLogit rule to the same semantic map, so
one trained model fills both columns of a backbone × scoring-rule comparison
against ``rgb_segmentation``'s DeepLabV3.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import Mask2FormerForUniversalSegmentation

# Cityscapes-pretrained Mask2Former. Swin-T is ~ResNet-50 scale (the closest
# available match to rgb_segmentation's DeepLabV3-ResNet50, since HuggingFace
# publishes no ResNet-50 Mask2Former); Swin-L is the headline backbone.
#
# NOTE: swin-base-IN21k is deliberately NOT used despite being RbA's own choice.
# Its checkpoint key naming is incompatible with transformers 5.x, which loads
# it with a fully random backbone (see build_model's guard). swin-small and
# swin-large load cleanly.
DEFAULT_PRETRAINED = "facebook/mask2former-swin-large-cityscapes-semantic"
SMOKE_PRETRAINED = "facebook/mask2former-swin-tiny-cityscapes-semantic"


_BACKBONE_PREFIX = "model.pixel_level_module.encoder"


def build_model(
    num_classes: int,
    pretrained: str = DEFAULT_PRETRAINED,
    zero_shot: bool = False,
) -> Mask2FormerForUniversalSegmentation:
    """Load Mask2Former, re-heading it for ``num_classes`` CarlAnomaly classes.

    With ``zero_shot=True`` the checkpoint is left exactly as published (19
    Cityscapes classes). RbA sums over whatever known classes a model has, so a
    Cityscapes model scores CarlAnomaly anomalies without any taxonomy mapping —
    only closed-set mIoU would need one.

    Raises if the backbone did not actually load. ``transformers`` reports keys
    it cannot map as MISSING in a log line and then *silently random-initializes
    them*, so a checkpoint whose naming it does not understand yields a model
    that runs, trains, and reports plausible-looking numbers with a completely
    random encoder. ``mask2former-swin-base-IN21k-cityscapes-semantic`` does
    exactly this under transformers 5.x (431/431 backbone tensors reinitialized,
    versus 2/431 for the swin-small/large checkpoints).
    """
    kwargs = {} if zero_shot else {"num_labels": num_classes, "ignore_mismatched_sizes": True}
    model, info = Mask2FormerForUniversalSegmentation.from_pretrained(
        pretrained,
        output_loading_info=True,
        **kwargs,
    )

    missing = set(info.get("missing_keys", []))
    backbone = [n for n, _ in model.named_parameters() if n.startswith(_BACKBONE_PREFIX)]
    lost = [n for n in backbone if n in missing]
    if backbone and len(lost) / len(backbone) > 0.02:
        raise RuntimeError(
            f"{pretrained}: {len(lost)}/{len(backbone)} backbone tensors were not "
            f"found in the checkpoint and have been randomly initialized — the "
            f"pretrained encoder did NOT load. This is a checkpoint/transformers "
            f"key-naming mismatch, not a config choice. Pick a checkpoint that "
            f"loads cleanly (swin-tiny, swin-small and swin-large all do)."
        )
    return model


def semantic_map(outputs, size: tuple[int, int]) -> torch.Tensor:
    """Per-pixel class scores ``(B, K, H, W)`` in ``[0, 1]``.

    Mask logits are upsampled to ``size`` *before* the sigmoid, matching the
    reference implementation — sigmoid is non-linear, so upsampling afterwards
    would give a different map.
    """
    mask_cls = outputs.class_queries_logits.softmax(dim=-1)[..., :-1]  # (B, Q, K)
    mask_logits = F.interpolate(
        outputs.masks_queries_logits,
        size=size,
        mode="bilinear",
        align_corners=False,
    )
    return torch.einsum("bqk,bqhw->bkhw", mask_cls, mask_logits.sigmoid())


def rba_from_map(sem: torch.Tensor) -> torch.Tensor:
    """RbA anomaly score ``(B, H, W)``; higher = more anomalous.

    ``-Σ_k tanh f_k(x)``: near 0 when some class claims the pixel confidently,
    approaching ``K`` when every class rejects it.
    """
    return -sem.tanh().sum(dim=1)


def maxlogit_from_map(sem: torch.Tensor) -> torch.Tensor:
    """MaxLogit anomaly score ``(B, H, W)``; higher = more anomalous.

    The rule ``rgb_segmentation`` applies to DeepLabV3, transplanted onto
    Mask2Former's semantic map. Note the map is a probability-like quantity in
    ``[0, 1]`` rather than an unbounded logit; AUROC/AUPR/FPR95 are rank-based,
    so the bounded range is immaterial to the metrics.
    """
    return -sem.amax(dim=1)


# Keyed on the semantic map rather than on raw outputs so that evaluation can
# derive the anomaly score and the closed-set argmax from a single forward pass.
SCORE_FNS = {"rba": rba_from_map, "maxlogit": maxlogit_from_map}


def rba_score(outputs, size: tuple[int, int]) -> torch.Tensor:
    """Convenience: :func:`semantic_map` followed by :func:`rba_from_map`."""
    return rba_from_map(semantic_map(outputs, size))


def maxlogit_score(outputs, size: tuple[int, int]) -> torch.Tensor:
    """Convenience: :func:`semantic_map` followed by :func:`maxlogit_from_map`."""
    return maxlogit_from_map(semantic_map(outputs, size))
