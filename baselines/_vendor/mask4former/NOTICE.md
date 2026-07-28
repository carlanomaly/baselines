# Vendored from Mask4Former

This directory contains a subset of the model code from
[Mask4Former](https://github.com/YilmazKadir/Mask4Former) (Yilmaz et al.,
"Mask4Former: Mask Transformer for 4D Panoptic Segmentation"), used here for
inference only (the `lidar_panoptic` baseline and `multimodal`'s point-cloud
detector).

- **Source**: https://github.com/YilmazKadir/Mask4Former
- **Vendored at commit**: `e21a48328b45b08b169cda89a627943a0c5264a5` (2026-07-23)
- **License**: MIT (see `LICENSE` in this directory)
- **Files taken** (unmodified from upstream, verified byte-identical at
  vendoring time): `models/__init__.py`, `models/res16unet.py`,
  `models/mask4former.py`, `models/modules/__init__.py`,
  `models/modules/attention.py`, `models/position_embedding.py`,
  `datasets/collate.py`. No training, loss, matcher, or dataset-loading code
  is included — only what's needed to construct the model and run inference.

Not covered here: the pretrained checkpoint (`mask4former_carla.ckpt`,
fetched via `download_checkpoints.sh`) was trained on a CARLA-converted
dataset separately from this benchmark; see `baselines/lidar_panoptic/` and
`baselines/multimodal/` for how it's used.
