"""
Directly generate 3D point clouds by demo_colmap.py is deprecated,
 so I create this script to generate point clouds using the output of VGGT model.
"""

import torch

# 将predictions中的pts3d_in_other_view转为ply文件
from plyfile import PlyData, PlyElement
import numpy as np


def point_map_to_pointcloud(point_map, mask=None):
    """
    Args:
        point_map: torch.Tensor [B, H, W, 3]
        mask: optional torch.Tensor [B, H, W] (bool or 0/1)
    Returns:
        points: torch.Tensor [N, 3]  (N = 有效点数)
    """
    assert point_map.ndim == 4 and point_map.shape[-1] == 3

    pts = point_map.reshape(-1, 3)  # [B*H*W, 3]

    if mask is not None:
        assert mask.shape == point_map.shape[:3]
        mask = mask.reshape(-1).bool()
        pts = pts[mask]

    # 去掉 NaN / Inf
    valid = torch.isfinite(pts).all(dim=1)
    pts = pts[valid]

    return pts


def save_pointcloud_ply(points, filename):
    """
    Args:
        points: torch.Tensor or np.ndarray [N,3]
        filename: str, e.g. "frame_000.ply"
    """
    if torch.is_tensor(points):
        points = points.detach().cpu().numpy()

    assert points.ndim == 2 and points.shape[1] == 3

    N = points.shape[0]

    header = f"""ply
format ascii 1.0
element vertex {N}
property float x
property float y
property float z
end_header
"""

    with open(filename, "w") as f:
        f.write(header)
        np.savetxt(f, points, fmt="%.6f %.6f %.6f")
