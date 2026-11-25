"""Fisheye projection and the virtual pinhole rig cut from each lens.

Working directly on the two lens images avoids the frame-varying seam of a stitched panorama.
Lens frame convention: X right, Y down, Z along the optical axis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .insv import LensCalibration


@dataclass(frozen=True)
class VirtualView:
    name: str
    yaw_deg: float
    pitch_deg: float


def default_views(tilt_deg: float = 55.0) -> tuple[VirtualView, ...]:
    return (
        VirtualView("center", 0.0, 0.0),
        VirtualView("left", -tilt_deg, 0.0),
        VirtualView("right", tilt_deg, 0.0),
        VirtualView("up", 0.0, -tilt_deg),  # Y points down, so negative pitch looks up.
        VirtualView("down", 0.0, tilt_deg),
    )


def lens_from_view(view: VirtualView) -> np.ndarray:
    """Rotation taking view-frame rays into the lens frame."""
    yaw, pitch = np.deg2rad(view.yaw_deg), np.deg2rad(view.pitch_deg)
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    r_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    r_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]])
    return r_yaw @ r_pitch


def project_lens(rays: np.ndarray, lens: LensCalibration, video_size: int, crop: int) -> np.ndarray:
    """Project lens-frame rays (..., 3) to video pixels with the unified camera model.

    ``crop`` is the centered sensor region that was scaled to ``video_size``.
    """
    rays = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    denom = rays[..., 2] + lens.xi
    x, y = rays[..., 0] / denom, rays[..., 1] / denom
    r2 = x * x + y * y
    radial = 1.0 + r2 * (lens.k1 + r2 * (lens.k2 + r2 * lens.k3))
    xd = x * radial + 2.0 * lens.p1 * x * y + lens.p2 * (r2 + 2.0 * x * x)
    yd = y * radial + lens.p1 * (r2 + 2.0 * y * y) + 2.0 * lens.p2 * x * y
    scale = video_size / crop
    offset = (lens.sensor_size - crop) / 2.0
    u = (lens.fx * xd + lens.cx - offset) * scale
    v = (lens.fy * yd + lens.cy - offset) * scale
    return np.stack([u, v], axis=-1)


def pinhole_focal(size: int, fov_deg: float) -> float:
    return 0.5 * size / np.tan(np.deg2rad(fov_deg) / 2.0)


def build_remap(
    lens: LensCalibration,
    view: VirtualView,
    size: int,
    fov_deg: float,
    video_size: int,
    crop: int,
    max_theta_deg: float = 95.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (map_x, map_y, valid) for cv2.remap from the lens image to a pinhole view."""
    focal = pinhole_focal(size, fov_deg)
    c = (size - 1) / 2.0
    xs, ys = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    rays = np.stack([(xs - c) / focal, (ys - c) / focal, np.ones_like(xs)], axis=-1)
    rays = rays @ lens_from_view(view).T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    uv = project_lens(rays, lens, video_size, crop)
    theta = np.degrees(np.arccos(np.clip(rays[..., 2], -1.0, 1.0)))
    valid = (
        (theta <= max_theta_deg)
        & (uv[..., 0] >= 0.0) & (uv[..., 0] <= video_size - 1.0)
        & (uv[..., 1] >= 0.0) & (uv[..., 1] <= video_size - 1.0)
    )
    return uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32), valid
