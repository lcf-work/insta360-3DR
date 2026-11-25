"""Stage 5b: fit the floor, desk and ceiling planes to the metric SfM points.

Writes sfm/metric_checks.json, used by the floor constraint, the simulation export and the report.
The metric model has gravity along -Z, so horizontal surfaces are peaks in the height histogram:
  floor    the lowest strong layer below every camera with almost no points under it
  ceiling  the highest strong layer above every camera with almost no points over it
  desk     the strongest layer 0.55 to 1.0 m above the floor (optional, used by the collision export)
Each layer is then refit as a plane with outlier trimming, so a slightly tilted floor is handled.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap
from scipy.signal import find_peaks

BIN_M = 0.01
LAYER_BAND_M = 0.04
MIN_PEAK_SHARE = 0.03  # of the tallest histogram peak
MAX_BEYOND_SHARE = 0.02  # points allowed under the floor or over the ceiling (reflections, noise)
BEYOND_MARGIN_M = 0.10
CAMERA_CLEARANCE_M = 0.20
DESK_RANGE_M = (0.55, 1.0)
MIN_PLANE_POINTS = 200


def fit_plane(points: np.ndarray) -> dict:
    """Plane through points, trimming outliers; normal points up."""
    normal, offset = np.array([0.0, 0.0, 1.0]), float(np.median(points[:, 2]))
    inliers = points
    for _ in range(6):
        residual = points @ normal - offset
        limit = max(0.01, 2.5 * 1.4826 * np.median(np.abs(residual)))
        inliers = points[np.abs(residual) < limit]
        centroid = inliers.mean(axis=0)
        normal = np.linalg.svd(inliers - centroid, full_matrices=False)[2][2]
        normal *= np.sign(normal[2])
        offset = float(normal @ centroid)
    residual = inliers @ normal - offset
    return {
        "z": float(np.median(inliers[:, 2])),
        "inliers": int(len(inliers)),
        "tilt_deg": float(np.degrees(np.arccos(min(1.0, normal[2])))),
        "noise_mm": float(1.4826 * np.median(np.abs(residual)) * 1000),
        "normal": normal.tolist(),
        "offset": offset,
    }


def find_layers(z: np.ndarray, camera_z: np.ndarray) -> dict:
    edges = np.arange(np.percentile(z, 0.05) - 0.2, np.percentile(z, 99.95) + 0.2, BIN_M)
    hist, edges = np.histogram(z, bins=edges)
    smooth = np.convolve(hist, np.ones(5) / 5, mode="same")
    centers = edges[:-1] + BIN_M / 2
    peaks, _ = find_peaks(smooth, prominence=MIN_PEAK_SHARE * smooth.max(), distance=int(0.1 / BIN_M))
    strong = [p for p in peaks if smooth[p] >= MIN_PEAK_SHARE * smooth.max()]
    low_camera, high_camera = np.percentile(camera_z, [1, 99])

    floor = next((centers[p] for p in sorted(strong, key=lambda p: centers[p])
                  if centers[p] < low_camera - CAMERA_CLEARANCE_M
                  and np.mean(z < centers[p] - BEYOND_MARGIN_M) <= MAX_BEYOND_SHARE), None)
    ceiling = next((centers[p] for p in sorted(strong, key=lambda p: -centers[p])
                    if centers[p] > high_camera + CAMERA_CLEARANCE_M
                    and np.mean(z > centers[p] + BEYOND_MARGIN_M) <= MAX_BEYOND_SHARE), None)
    desk = None
    if floor is not None:
        in_range = [p for p in strong if DESK_RANGE_M[0] < centers[p] - floor < DESK_RANGE_M[1]]
        if in_range:
            desk = centers[max(in_range, key=lambda p: smooth[p])]
    return {"floor": floor, "desk": desk, "ceiling": ceiling,
            "peaks_z": [round(float(centers[p]), 3) for p in strong]}


def run(run_dir: Path) -> None:
    model = pycolmap.Reconstruction(run_dir / "sfm" / "metric")
    xyz = np.array([p.xyz for p in model.points3D.values() if p.track.length() >= 3 and p.error < 2.0])
    camera_z = np.array([im.projection_center()[2] for im in model.images.values() if im.has_pose])
    layers = find_layers(xyz[:, 2], camera_z)
    print(f"histogram peaks: {layers['peaks_z']}", flush=True)
    if layers["floor"] is None:
        raise SystemExit("no floor layer found below the cameras")

    result: dict = {}
    for name in ("floor", "desk", "ceiling"):
        if layers[name] is None:
            result[name] = None
            continue
        band = xyz[np.abs(xyz[:, 2] - layers[name]) < LAYER_BAND_M]
        result[name] = fit_plane(band) if len(band) >= MIN_PLANE_POINTS else None
    floor_z = result["floor"]["z"]
    result["desk_height_m"] = result["desk"]["z"] - floor_z if result["desk"] else None
    result["room_height_m"] = result["ceiling"]["z"] - floor_z if result["ceiling"] else None
    result["camera_height_median_m"] = float(np.median(camera_z) - floor_z)
    result["camera_height_min_m"] = float(np.min(camera_z) - floor_z)
    result["histogram_peaks_z"] = layers["peaks_z"]
    (run_dir / "sfm" / "metric_checks.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "histogram_peaks_z"}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    run(parser.parse_args().run)


if __name__ == "__main__":
    main()
