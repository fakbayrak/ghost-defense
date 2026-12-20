"""PnLCalib yerel çıkarım paketi (`mguti97/PnLCalib` v1.0.0).

Lisanslar:
- PnLCalib kalibrasyon ve ısı haritası yardımcıları: GPL-2.0-or-later
  (Telif hakkı (C) 2024-2026 Marc Gutiérrez-Pérez)
- `cls_hrnet.py`, `cls_hrnet_l.py`: Microsoft HRNet-Image-Classification (MIT) + PnLCalib uyarlaması
- Önceden eğitilmiş `SV_kp` / `SV_lines` ağırlıkları: CC BY 4.0
"""
from .cls_hrnet import get_cls_net
from .cls_hrnet_l import get_cls_net as get_cls_net_l
from .utils_calib import (
    FramebyFrameCalib,
    pan_tilt_roll_to_orientation,
    rotation_matrix_to_pan_tilt_roll,
)
from .utils_heatmap import (
    complete_keypoints,
    coords_to_dict,
    get_keypoints_from_heatmap_batch_maxpool,
    get_keypoints_from_heatmap_batch_maxpool_l,
)

__all__ = [
    "FramebyFrameCalib",
    "complete_keypoints",
    "coords_to_dict",
    "get_cls_net",
    "get_cls_net_l",
    "get_keypoints_from_heatmap_batch_maxpool",
    "get_keypoints_from_heatmap_batch_maxpool_l",
    "pan_tilt_roll_to_orientation",
    "rotation_matrix_to_pan_tilt_roll",
]
