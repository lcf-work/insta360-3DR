"""Stage 6c: find the pixels of each training image that see the floor, for the floor constraint.

Why: the floor is weakly textured and is mostly seen from above, so plain 3DGS leaves floor-coloured
Gaussians floating up to ~40 cm over it. From a low camera they add up to a white haze.
recon.train_gs --floor then pulls the rendered depth of these pixels onto the floor plane and
keeps Gaussians centred above the floor from covering them.

A pixel is floor when its ray meets the floor plane (sfm/metric_checks.json) and either
  * plane parallax: neighbouring keyframes warped through the floor plane reproduce its texture
    (anything above the floor misaligns), and the prior model renders it within 30 cm of the floor, or
  * it is untextured, floor coloured, the prior renders it within 8 cm of the floor, and the
    parallax test does not contradict it.
Gaps between these pixels are closed where the parallax test does not object.
Image colour alone does not separate floor from white walls under warm light, and the prior's
rendered height alone misses exactly the hazy floor, which is why parallax leads.

Writes floor/<image>.png at half resolution, floor/summary.json and floor/check.jpg.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch

from recon.train_gs import DEVICE, SH_DEGREE, View, load_views, pixel_rays, plane_depth, render

SCALE = 2
UNTEXTURED_MAX_HEIGHT_M = 0.08
PARALLAX_MAX_HEIGHT_M = 0.30
MAX_FLOOR_DISTANCE_M = 12.0
FLOOR_A_TOL, FLOOR_B_TOL, FLOOR_MIN_L = 5.0, 7.0, 12.0
NEIGHBOUR_OFFSETS = (-4, -2, 2, 4)  # keyframes in the same virtual view folder
NCC_PATCH = 7
TEXTURE_STD = 3.0  # grey levels; flatter patches cannot show parallax
NCC_CONSISTENT = 0.7
NCC_INCONSISTENT = 0.3
MIN_NEIGHBOURS = 2
CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
MIN_VIEWS_WITH_FLOOR = 50
MIN_FLOOR_PIXELS = 200


def plane_homography(target: View, source: View, K: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    """Pixel map from `target` to `source` for points on the plane, in OpenCV pixel coordinates."""
    R_t, t_t = target.viewmat[:3, :3], target.viewmat[:3, 3]
    R_s, t_s = source.viewmat[:3, :3], source.viewmat[:3, 3]
    R_st = R_s @ R_t.T
    t_st = t_s - R_st @ t_t
    n_t = R_t @ normal
    d_t = offset + n_t @ t_t
    H = K @ (R_st + np.outer(t_st, n_t) / d_t) @ np.linalg.inv(K)
    shift = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])  # gsplat pixel centres sit at +0.5
    return np.linalg.inv(shift) @ H @ shift


def box(x: np.ndarray) -> np.ndarray:
    return cv2.boxFilter(x, -1, (NCC_PATCH, NCC_PATCH), normalize=True, borderType=cv2.BORDER_REFLECT)


class Images:
    """Small grey images and kept-pixel masks, cached because neighbours are reused."""

    def __init__(self, run: Path, masks: str, size: int):
        self.run, self.masks, self.size, self.items = run, masks, size, {}

    def __call__(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if name not in self.items:
            if len(self.items) > 24:
                self.items.pop(next(iter(self.items)))
            photo = cv2.resize(cv2.imread(str(self.run / "images" / name)), (self.size, self.size),
                               interpolation=cv2.INTER_AREA)
            keep = cv2.resize(cv2.imread(str(self.run / self.masks / f"{name}.png"), cv2.IMREAD_GRAYSCALE),
                              (self.size, self.size), interpolation=cv2.INTER_NEAREST)
            grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32)
            self.items[name] = (grey, keep, photo)
        return self.items[name]


def plane_parallax(view: View, neighbours: list[View], images: Images, K: np.ndarray, normal: np.ndarray,
                   offset: float, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median NCC between the view and its neighbours warped through the plane, valid counts, texture."""
    image = images(view.name)[0]
    mean = box(image)
    std = np.sqrt(np.maximum(box(image * image) - mean * mean, 0.0))
    us, vs = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    scores = []
    for other in neighbours:
        H = plane_homography(view, other, K, normal, offset)
        in_front = H[2, 0] * us + H[2, 1] * vs + H[2, 2] > 0
        other_image, other_keep, _ = images(other.name)
        warped = cv2.warpPerspective(other_image, H, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        valid = cv2.warpPerspective(other_keep, H, (size, size), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        valid = cv2.erode((valid & in_front).astype(np.uint8), np.ones((NCC_PATCH, NCC_PATCH), np.uint8)) > 0
        other_mean = box(warped)
        other_var = np.maximum(box(warped * warped) - other_mean * other_mean, 0.0)
        cov = box(image * warped) - mean * other_mean
        ncc = cov / np.sqrt(np.maximum(std * std * other_var, 1e-6))
        scores.append(np.where(valid, ncc, np.nan))
    scores = np.stack(scores)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(scores, axis=0)
    return median, np.isfinite(scores).sum(axis=0), std


def sfm_labels(model: pycolmap.Reconstruction, names: set[str], normal: np.ndarray, offset: float) -> dict:
    """Image positions of SfM points on the floor (label 1) and clearly above it (label 0), for scoring."""
    labelled: dict[str, tuple[list, list]] = {}
    for point in model.points3D.values():
        if point.track.length() < 3 or point.error >= 2:
            continue
        h = point.xyz @ normal - offset
        label = 1 if abs(h) < 0.03 else (0 if 0.05 < h < 0.8 else -1)
        if label < 0:
            continue
        for element in point.track.elements:
            image = model.images[element.image_id]
            if image.name in names:
                labelled.setdefault(image.name, ([], []))[label].append(image.points2D[element.point2D_idx].xy)
    return labelled


@torch.no_grad()
def run(run_dir: Path, masks: str) -> None:
    out = run_dir / "floor"
    out.mkdir(exist_ok=True)
    plane = json.loads((run_dir / "sfm" / "metric_checks.json").read_text()).get("floor")
    if plane is None or "normal" not in plane:
        (out / "summary.json").write_text(json.dumps({"enabled": False, "reason": "no floor plane"}, indent=1))
        print("no floor plane, floor constraint disabled")
        return
    normal_np, offset = np.array(plane["normal"]), float(plane["offset"])
    normal = torch.tensor(normal_np, dtype=torch.float32, device=DEVICE)
    model = pycolmap.Reconstruction(run_dir / "sfm" / "metric")
    train_views, *_ = load_views(run_dir, model, 3.0, 8)
    state = torch.load(run_dir / "gs_prior" / "checkpoint.pt", map_location=DEVICE, weights_only=False)["params"]
    keep_prior = torch.sigmoid(state["opacities"]) > 0.01
    params = {k: v[keep_prior] for k, v in state.items()}
    size = json.loads((run_dir / "keyframes.json").read_text())["image_size"] // SCALE
    K = torch.tensor(train_views[0].K, dtype=torch.float32, device=DEVICE)
    K[:2] /= SCALE
    K_np = K.cpu().numpy().astype(np.float64)
    rays = pixel_rays(K, size, size)
    images = Images(run_dir, masks, size)

    folders: dict[str, list[View]] = {}
    for view in sorted(train_views, key=lambda v: v.name):
        folders.setdefault(view.name.split("/")[0], []).append(view)
    position = {v.name: i for views in folders.values() for i, v in enumerate(views)}
    ordered = [v for views in folders.values() for v in views]

    def rendered_height(view: View):
        viewmat = torch.tensor(view.viewmat, dtype=torch.float32, device=DEVICE)
        image, alpha, _ = render(params, viewmat, K, size, size, SH_DEGREE, mode="RGB+ED")
        target, center, world = plane_depth(viewmat, rays, normal, offset)
        height = (center + world * image[..., 3:4]) @ normal - offset
        hits = torch.isfinite(target) & (target < MAX_FLOOR_DISTANCE_M) & (alpha > 0.9)
        return hits.cpu().numpy(), height.cpu().numpy()

    def lab(photo: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(photo.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)

    samples = []
    for view in ordered[::20]:
        hits, height = rendered_height(view)
        samples.append(lab(images(view.name)[2])[hits & (np.abs(height) < 0.03)])
    reference = np.median(np.concatenate(samples), axis=0)
    print(f"floor colour (Lab): {np.round(reference, 1).tolist()}", flush=True)

    labelled = sfm_labels(model, set(position), normal_np, offset)
    counts = np.zeros((2, 2), int)  # [label][outside, inside]
    fractions, sheet, started = [], [], time.time()
    for index, view in enumerate(ordered):
        hits, height = rendered_height(view)
        _, keep, photo = images(view.name)
        folder = folders[view.name.split("/")[0]]
        here = position[view.name]
        neighbours = [folder[here + o] for o in NEIGHBOUR_OFFSETS if 0 <= here + o < len(folder)]
        ncc, valid_count, std = plane_parallax(view, neighbours, images, K_np, normal_np, offset, size)
        colours = lab(photo)
        colour = ((np.abs(colours[..., 1] - reference[1]) < FLOOR_A_TOL)
                  & (np.abs(colours[..., 2] - reference[2]) < FLOOR_B_TOL) & (colours[..., 0] > FLOOR_MIN_L))
        textured = (std > TEXTURE_STD) & (valid_count >= MIN_NEIGHBOURS)
        base = hits & (keep > 0)
        parallax = base & textured & (ncc > NCC_CONSISTENT) & (np.abs(height) < PARALLAX_MAX_HEIGHT_M)
        contradicted = textured & (ncc < NCC_INCONSISTENT)
        untextured = base & colour & (np.abs(height) < UNTEXTURED_MAX_HEIGHT_M) & ~contradicted
        allowed = base & ~contradicted & (np.abs(height) < PARALLAX_MAX_HEIGHT_M)
        floor = cv2.morphologyEx((parallax | untextured).astype(np.uint8), cv2.MORPH_CLOSE, CLOSE_KERNEL) > 0
        floor = (floor & allowed) | parallax | untextured
        floor = cv2.erode(floor.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        path = out / f"{view.name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), floor.astype(np.uint8) * 255):
            raise OSError(f"failed to write {path}")
        for label, pixels in enumerate(labelled.get(view.name, ([], []))):
            if pixels:
                xy = (np.array(pixels) / SCALE).astype(int).clip(0, size - 1)
                inside = floor[xy[:, 1], xy[:, 0]]
                counts[label] += [int((~inside).sum()), int(inside.sum())]
        fractions.append(floor.mean())
        if index % max(1, len(ordered) // 12) == 0 and len(sheet) < 12:
            overlay = photo.copy()
            overlay[floor] = (overlay[floor] * 0.35 + np.array([255, 120, 0]) * 0.65).astype(np.uint8)
            cv2.putText(overlay, view.name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            sheet.append(cv2.resize(overlay, (400, 400), interpolation=cv2.INTER_AREA))
        if (index + 1) % 500 == 0:
            print(f"floor masks: {index + 1}/{len(ordered)} ({(time.time() - started) / 60:.1f} min)", flush=True)

    fractions = np.array(fractions)
    views_with_floor = int(np.sum(fractions * size * size >= MIN_FLOOR_PIXELS))
    summary = {
        "enabled": views_with_floor >= MIN_VIEWS_WITH_FLOOR,
        "reason": None if views_with_floor >= MIN_VIEWS_WITH_FLOOR else f"only {views_with_floor} views see floor",
        "plane": {"normal": normal_np.tolist(), "offset": offset},
        "views": len(ordered),
        "views_with_floor": views_with_floor,
        "mean_floor_fraction": float(fractions.mean()),
        "sfm_floor_points_in_mask": float(counts[1, 1] / max(counts[1].sum(), 1)),
        "sfm_points_above_floor_in_mask": float(counts[0, 1] / max(counts[0].sum(), 1)),
        "floor_colour_lab": reference.tolist(),
        "minutes": (time.time() - started) / 60,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    rows = [np.hstack(sheet[i:i + 4]) for i in range(0, len(sheet) - len(sheet) % 4, 4)]
    if rows:
        cv2.imwrite(str(out / "check.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--masks", default="masks_gs", help="mask folder under the run")
    args = parser.parse_args()
    run(args.run, args.masks)


if __name__ == "__main__":
    main()
