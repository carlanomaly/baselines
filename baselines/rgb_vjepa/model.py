"""Frozen V-JEPA 2 encoder + latent predictor, scored by latent prediction error.

V-JEPA 2 (Assran et al., 2025) is a joint-embedding predictive architecture: it
predicts *representations* of masked spatiotemporal regions rather than pixels.
Its predictor and encoder are trained jointly, so the pair
``(predictor_output.last_hidden_state, predictor_output.target_hidden_state)``
is exactly the model's own training objective — which makes ``‖ẑ − z‖₂`` a
usable anomaly score with **no training at all**.

Why latent rather than pixel error: pixel MSE (what ``frame_prediction`` uses) is
dominated by texture and lighting noise and is nearly blind to semantic events
like an actor disappearing. Predicting in representation space discards exactly
the detail that makes pixel prediction hard and uninformative.

This baseline reports sensor/timestep/scenario tiers only — never pixel. One
V-JEPA 2 token covers ~8,040 px of a 1080x1920 frame (~89 px on a side), while
the median anomaly region in this benchmark is 600-4,450 px (25-67 px) for five
of the six localizable types. The anomalies are *sub-token*, so a per-token score
map upsampled to full resolution would be a blur at the wrong scale rather than a
localization.
"""

from __future__ import annotations

import torch
from transformers import VJEPA2Model

# ViT-L is the default: the encoder is frozen, so its cost is pure inference, and
# the Mask2Former work showed the larger backbone did not pay for itself.
DEFAULT_PRETRAINED = "facebook/vjepa2-vitl-fpc64-256"
LARGE_PRETRAINED = "facebook/vjepa2-vitg-fpc64-256"

_ENCODER_PREFIX = "encoder"


def build_model(pretrained: str = DEFAULT_PRETRAINED) -> VJEPA2Model:
    """Load V-JEPA 2 with the encoder frozen.

    Raises if encoder weights were not actually found in the checkpoint.
    ``transformers`` reports unmappable keys as MISSING in a log line and then
    silently random-initializes them, which yields a model that runs and produces
    plausible numbers with a random backbone — the exact failure that cost hours
    on the Mask2Former baseline.
    """
    model, info = VJEPA2Model.from_pretrained(pretrained, output_loading_info=True)

    missing = set(info.get("missing_keys", []))
    enc = [n for n, _ in model.named_parameters() if n.startswith(_ENCODER_PREFIX)]
    lost = [n for n in enc if n in missing]
    if enc and len(lost) / len(enc) > 0.02:
        raise RuntimeError(
            f"{pretrained}: {len(lost)}/{len(enc)} encoder tensors were not found in "
            f"the checkpoint and have been randomly initialized — the pretrained "
            f"encoder did NOT load."
        )

    model.encoder.requires_grad_(False)
    return model


def n_slices_for(clip_len: int, tubelet: int = 2) -> int:
    """Temporal slices a clip collapses to. Each slice spans ``tubelet`` frames."""
    return clip_len // tubelet


def slice_masks(
    n_slices: int,
    context_slices: int,
    batch_size: int,
    tokens_per_slice: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Sliding (context, target) token-index masks, one pair per predicted slice.

    Token order is time-major (verified against the checkpoint), so slice ``t``
    owns flat indices ``[t * tokens_per_slice, (t + 1) * tokens_per_slice)``.

    For each target slice ``k``, the context is the ``context_slices`` slices
    immediately preceding it. The horizon is therefore fixed at one slice, so
    scores are comparable across positions within a clip — a variable horizon
    would make later slices score higher purely for being predicted further
    ahead.

    Both masks are returned **stacked into a single tensor** of shape
    ``(n_targets * B, ·)``, with row ``k * B + b``, rather than as the list of
    per-slice masks the HF signature suggests. The library's multi-mask path is
    broken: ``VJEPA2Predictor.forward`` calls ``apply_masks`` on the encoder
    output and then ``VJEPA2PredictorEmbeddings`` does
    ``context.repeat(len(context_mask), 1, 1)`` on the already-masked tensor,
    expanding the batch twice, while the target branch's ``torch.gather``
    silently returns only the first ``B`` rows (gather permits an index smaller
    than the input along non-gathered dims). Passing one stacked mask keeps
    ``len(mask) == 1`` and sidesteps both. The caller must repeat the encoder
    output to match — see ``evaluate.clip_slice_scores``.
    """
    if context_slices < 1:
        raise ValueError("context_slices must be >= 1")
    if n_slices <= context_slices:
        raise ValueError(
            f"clip too short: {n_slices} slices with context_slices={context_slices} leaves nothing to predict"
        )

    ctx_rows, tgt_rows, targets = [], [], []
    for k in range(context_slices, n_slices):
        ctx = torch.arange(
            (k - context_slices) * tokens_per_slice,
            k * tokens_per_slice,
            device=device,
        )
        tgt = torch.arange(k * tokens_per_slice, (k + 1) * tokens_per_slice, device=device)
        ctx_rows.append(ctx.unsqueeze(0).expand(batch_size, -1))
        tgt_rows.append(tgt.unsqueeze(0).expand(batch_size, -1))
        targets.append(k)
    # cat along batch -> row k*B + b, matching a caller-side ``h.repeat(K, 1, 1)``
    return torch.cat(ctx_rows, dim=0), torch.cat(tgt_rows, dim=0), targets


def latent_prediction_error(
    predicted: torch.Tensor,
    target: torch.Tensor,
    n_targets: int,
    batch_size: int,
    reduction: str = "mean",
) -> torch.Tensor:
    """Per-slice anomaly score ``(n_targets, B)``; higher = less predictable.

    ``predicted``/``target`` arrive as ``(n_targets * B, tokens_per_slice, D)``
    because the mask list is concatenated along the batch axis. The L2 norm is
    taken per token, then reduced over the slice's spatial tokens: ``max`` matches
    how every other baseline reduces to a frame score, ``mean`` is better suited
    to anomalies that shift the whole scene.
    """
    err = torch.linalg.vector_norm(predicted.float() - target.float(), dim=-1)
    err = err.reshape(n_targets, batch_size, -1)
    if reduction == "mean":
        return err.mean(dim=-1)
    if reduction == "max":
        return err.amax(dim=-1)
    raise ValueError(f"unknown reduction {reduction!r}")


REDUCTIONS = ("mean", "max")
