"""Render several runs of the same room from identical low viewpoints, after aligning them.

Each run has its own SfM frame. Every run is metric and gravity aligned (recon.imu_align), so only a
rotation about the vertical and a translation separate two runs:
  1. top-down occupancy maps of the SfM points (15 cm to 2.3 m above the floor), 5 cm cells,
  2. for each yaw in 2 degree steps, FFT cross-correlation finds the best horizontal shift,
  3. the 8 best (yaw, shift) start a rigid point-to-point ICP on the sparse points (30, 12, 5 cm),
  4. the best ICP fit wins; a second ICP with scale reports the relative scale as a check.
The low viewpoints and open-floor aisles are defined in the reference run's frame (lab_015).

    python -m experiments.compare_runs --runs runs/lab_016 runs/lab_016_floor runs/lab_016_v2 \
        --out runs/lab_016_v2/low_view_compare
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import pycolmap
import torch

from experiments.floor_prior import (AISLES, LOW_H, LOW_HALF_FOV_DEG, LOW_VIEWS, LOW_W, floor_peak,
                                     floor_ray_heights, load_params, look_at, rasterize, sfm_points)
from recon.train_gs import DEVICE, SH_DEGREE

REFERENCE = Path("runs/lab_015")


def occupancy(xy: np.ndarray, origin: np.ndarray, res: float = 0.05, size: int = 320) -> np.ndarray:
    ij = ((xy - origin) / res).astype(int)
    ij = ij[(ij >= 0).all(1) & (ij < size).all(1)]
    grid = np.zeros((size, size), np.float32)
    np.add.at(grid, (ij[:, 0], ij[:, 1]), 1)
    return np.log1p(grid)


def align(reference: np.ndarray, moving: np.ndarray) -> tuple[np.ndarray, dict]:
    """Rigid transform taking `moving` points onto `reference` points (both metric, gravity along -Z)."""
    floor_a, floor_b = floor_peak(reference[:, 2]), floor_peak(moving[:, 2])
    band_a = reference[(reference[:, 2] > floor_a + 0.15) & (reference[:, 2] < floor_a + 2.3)]
    band_b = moving[(moving[:, 2] > floor_b + 0.15) & (moving[:, 2] < floor_b + 2.3)]
    center_a, center_b = np.median(band_a[:, :2], 0), np.median(band_b[:, :2], 0)
    origin = np.array([-8.0, -8.0])
    spectrum = np.fft.rfft2(occupancy(band_a[:, :2] - center_a, origin))
    candidates = []
    for yaw in np.arange(0, 360, 2.0):
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        turned = (band_b[:, :2] - center_b) @ np.array([[c, -s], [s, c]]).T
        corr = np.fft.irfft2(spectrum * np.conj(np.fft.rfft2(occupancy(turned, origin))), s=(320, 320))
        peak = np.unravel_index(corr.argmax(), corr.shape)
        shift = np.array([(p + 160) % 320 - 160 for p in peak]) * 0.05
        candidates.append((float(corr[peak]), yaw, shift))
    candidates.sort(key=lambda item: -item[0])

    cloud_a = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(reference)).voxel_down_sample(0.03)
    cloud_b = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(moving)).voxel_down_sample(0.03)
    rigid = o3d.pipelines.registration.TransformationEstimationPointToPoint(False)
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60)
    best = None
    for _, yaw, shift in candidates[:8]:
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        T = np.eye(4)
        T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        T[:2, 3] = center_a + shift - T[:2, :2] @ center_b
        T[2, 3] = floor_a - floor_b
        for distance in (0.3, 0.12, 0.05):
            result = o3d.pipelines.registration.registration_icp(cloud_b, cloud_a, distance, T, rigid, criteria)
            T = result.transformation
        if best is None or result.fitness > best[0]:
            best = (result.fitness, result.inlier_rmse, np.array(T), yaw)
    scaled = o3d.pipelines.registration.registration_icp(
        cloud_b, cloud_a, 0.05, best[2], o3d.pipelines.registration.TransformationEstimationPointToPoint(True),
        criteria)
    moved_floor = floor_peak((moving @ best[2][:3, :3].T + best[2][:3, 3])[:, 2])
    return best[2], {"yaw_deg": float(best[3]), "fitness_5cm": float(best[0]), "rmse_cm": float(best[1] * 100),
                     "relative_scale": float(np.cbrt(np.linalg.det(scaled.transformation[:3, :3]))),
                     "floor_difference_cm": float((moved_floor - floor_a) * 100)}


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    reference_points = sfm_points(pycolmap.Reconstruction(args.reference / "sfm/metric"))
    floor = floor_peak(reference_points[:, 2])
    world = [look_at(np.array([x, y, floor + h]), np.array([tx, ty, floor + th]))
             for _, x, y, h, tx, ty, th in LOW_VIEWS]
    focal = 0.5 * LOW_W / math.tan(math.radians(LOW_HALF_FOV_DEG))
    K = torch.tensor([[focal, 0, LOW_W / 2], [0, focal, LOW_H / 2], [0, 0, 1]], dtype=torch.float32, device=DEVICE)

    transforms = {args.reference: np.eye(4)}
    alignment = {}
    for run in args.runs:
        if run.resolve() == args.reference.resolve():
            continue
        T, stats = align(reference_points, sfm_points(pycolmap.Reconstruction(run / "sfm/metric")))
        transforms[run] = T
        alignment[str(run)] = stats
        np.save(args.out / f"T_{args.reference.name}_from_{run.name}.npy", T)
        print(f"{run.name}: {json.dumps({k: round(v, 3) for k, v in stats.items()})}", flush=True)

    renders, haze = {}, {}
    for run, T in transforms.items():
        params = load_params(run)
        images, heights = [], []
        for matrix in world:
            viewmat = torch.tensor(matrix @ T, dtype=torch.float32, device=DEVICE)
            image, alpha, _ = rasterize(params, viewmat, K, LOW_W, LOW_H, SH_DEGREE, mode="RGB+ED")
            image = image.cpu().numpy()
            heights.append(floor_ray_heights(image[..., 3], alpha.cpu().numpy(), matrix, floor, focal))
            images.append((np.clip(image[..., :3], 0, 1)[..., ::-1] * 255).astype(np.uint8))
        heights = np.concatenate(heights)
        haze[run.name] = {"median_cm": round(float(np.median(heights)) * 100, 1),
                          "p90_cm": round(float(np.percentile(heights, 90)) * 100, 1),
                          "above_15cm": round(float(np.mean(heights > 0.15)), 3)}
        print(f"{run.name:16s} open-floor rays from 30 cm stop at {haze[run.name]}", flush=True)
        renders[run.name] = images
        del params
        torch.cuda.empty_cache()

    rows = []
    for index, view in enumerate(LOW_VIEWS):
        tiles = []
        for label, images in renders.items():
            tile = images[index].copy()
            cv2.putText(tile, f"{label}: {view[0]}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    for part, start in enumerate(range(0, len(rows), 4)):
        sheet = np.vstack(rows[start:start + 4])
        sheet = cv2.resize(sheet, None, fx=min(1.0, 1800 / sheet.shape[1]), fy=min(1.0, 1800 / sheet.shape[1]),
                           interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(args.out / f"low_sheet_{part}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    (args.out / "summary.json").write_text(json.dumps({"reference": str(args.reference), "aisles": AISLES,
                                                       "alignment": alignment, "haze": haze}, indent=1))


if __name__ == "__main__":
    main()
