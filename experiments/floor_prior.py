"""Retrain capture4 (lab_016) with a floor constraint, to remove the white haze seen from low viewpoints.

This is the original experiment behind runs/lab_016_floor. The pipeline now does the same thing in
recon.floor and recon.train_gs --floor; this file is kept for the controlled comparison and for the
low viewpoints and aisles that experiments.compare_runs uses.

Diagnosis (2026-11-24): the floor is weakly textured and the capture only saw it from above (median
45 degrees, 0.1% of rays below 10 degrees), so 3DGS left floor-coloured Gaussians floating above it.
From a 30 cm camera, rays that should reach open floor stopped at a median 21.5 cm above it. The
haze shows in the captured views too: at SfM floor points the lab_016 render sits a median 5.7 cm
above the floor, and more on distant floor.

Two extra losses act on the pixels of a training image that see the floor:
  * depth: the rendered expected depth should equal the depth of the floor plane fitted to SfM points,
  * free space: Gaussians centred more than FREE_MARGIN_M above the floor must not cover those pixels.

A pixel is floor when its ray meets the plane and either
  * plane parallax: warping neighbouring keyframes through the floor plane reproduces its texture
    (anything above the floor misaligns), and lab_016 renders it within 30 cm of the floor, or
  * it is untextured, floor coloured and lab_016 renders it within 8 cm of the floor, and the
    parallax test does not contradict it.
Gaps between these pixels are closed where the parallax test does not object and lab_016 renders
within 30 cm of the floor.
The colour of the photo alone does not separate floor from walls under this lighting.

Run from the project root:
    python -m experiments.floor_prior masks    # fit the plane, write floor masks, print statistics
    python -m experiments.floor_prior train
    python -m experiments.floor_prior eval     # haze metric and low-view renders against lab_015 and lab_016
"""
from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from gsplat import DefaultStrategy, rasterization
from torch.utils.data import DataLoader

from recon.train_gs import (DEVICE, EXPOSURE_START_STEP, FAR_PLANE, MAX_ANISOTROPY, NEAR_PLANE, SH_DEGREE,
                            View, ViewDataset, evaluate, export, init_gaussians, load_views, masked_loss)

SOURCE = Path("runs/lab_016")
RUN = Path("runs/lab_016_floor")
BASELINE = Path("runs/lab_015")
LINKED = ("images", "masks", "sfm", "keyframes.json")

MASK_SCALE = 2  # floor masks and the free-space pass run at half resolution
FLOOR_BAND_M = 0.05
UNTEXTURED_MAX_HEIGHT_M = 0.08
PARALLAX_MAX_HEIGHT_M = 0.30
FLOOR_A_TOL, FLOOR_B_TOL, FLOOR_MIN_L = 5.0, 7.0, 12.0
NEIGHBOUR_OFFSETS = (-4, -2, 2, 4)  # keyframes in the same virtual view folder
NCC_PATCH = 7
TEXTURE_STD = 3.0  # grey levels; below this a patch cannot show parallax
NCC_CONSISTENT = 0.7
NCC_INCONSISTENT = 0.3
MIN_NEIGHBOURS = 2
CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
MASK_ERODE_ITERATIONS = 1

FREE_MARGIN_M = 0.04
DEPTH_WEIGHT = 0.1
FREE_WEIGHT = 0.1
FLOOR_LOSS_START = 500
MIN_FLOOR_PIXELS = 200

# Low viewpoints in the lab_015 frame: name, camera x, y, height above floor, target x, y, height.
LOW_VIEWS = [
    ("center aisle, under left desk", 0.0, 1.5, 0.30, -2.0, 1.5, 0.25),
    ("center aisle, under right desk", 0.1, 1.5, 0.30, 2.0, 1.5, 0.25),
    ("front, under left desk", -1.8, -2.1, 0.30, -1.7, 1.0, 0.25),
    ("front, under right desk", 0.6, -1.7, 0.30, 1.8, 1.0, 0.25),
    ("right aisle, under right desk", 3.4, 1.0, 0.30, 1.7, 1.0, 0.25),
    ("left aisle, under left desk", -3.7, 1.0, 0.30, -1.8, 1.0, 0.25),
    ("center aisle floor", 0.0, -1.8, 0.35, 0.0, 2.0, 0.00),
    ("left aisle floor", -3.6, -1.5, 0.35, -3.6, 3.0, 0.00),
]
# Open floor in the lab_015 frame (x0, x1, y0, y1), read from a top-down render.
AISLES = [(-0.6, 0.5, -1.4, 3.8), (-4.6, -3.1, -1.8, 3.6), (2.9, 3.7, -1.4, 3.6), (-4.0, 3.0, -2.0, -1.3)]
FLAT_SEGMENTS_S = [(37, 70), (96, 110), (147, 170)]
LOW_W, LOW_H, LOW_HALF_FOV_DEG = 960, 640, 42.0


def setup() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    for name in LINKED:
        link = RUN / name
        if not link.exists():
            link.symlink_to(Path("..") / SOURCE.name / name)
    if not (RUN / "T_015_from_016.npy").exists():
        raise FileNotFoundError("T_015_from_016.npy (lab_016 to lab_015 alignment) is missing from the run")


def sfm_points(model: pycolmap.Reconstruction) -> np.ndarray:
    return np.array([p.xyz for p in model.points3D.values() if p.track.length() >= 3 and p.error < 2])


def floor_peak(z: np.ndarray) -> float:
    """Height of the floor: the strongest layer at least 40 cm below the strongest one (the desktops)."""
    low = z[z < np.median(z)]
    hist, edges = np.histogram(low, bins=np.arange(low.min(), low.max(), 0.01))
    smooth = np.convolve(hist, np.ones(3) / 3, mode="same")
    centers = edges[:-1] + 0.005
    desktop = centers[smooth.argmax()]
    below = np.flatnonzero(centers < desktop - 0.4)
    return float(centers[below[smooth[below].argmax()]]) if len(below) else float(desktop)


def fit_floor(model: pycolmap.Reconstruction) -> dict:
    xyz = sfm_points(model)
    peak = floor_peak(xyz[:, 2])
    candidates = xyz[np.abs(xyz[:, 2] - peak) < FLOOR_BAND_M]
    normal, offset = np.array([0.0, 0.0, 1.0]), peak
    for _ in range(6):
        residual = candidates @ normal - offset
        inliers = candidates[np.abs(residual) < max(0.01, 2.5 * 1.4826 * np.median(np.abs(residual)))]
        centroid = inliers.mean(axis=0)
        normal = np.linalg.svd(inliers - centroid, full_matrices=False)[2][2]
        normal *= np.sign(normal[2])
        offset = float(normal @ centroid)
    residual = inliers @ normal - offset
    return {"normal": normal.tolist(), "offset": offset, "peak_z": peak, "inliers": int(len(inliers)),
            "tilt_deg": float(np.degrees(np.arccos(normal[2]))), "rms_cm": float(np.sqrt(np.mean(residual ** 2)) * 100)}


def load_params(run: Path) -> dict:
    state = torch.load(run / "gs/checkpoint.pt", map_location=DEVICE, weights_only=False)["params"]
    keep = torch.sigmoid(state["opacities"]) > 0.01
    return {k: v[keep].detach() for k, v in state.items()}


def rasterize(params, viewmat, K, width, height, sh_degree, mode="RGB", subset=None):
    p = params if subset is None else {k: params[k][subset] for k in ("means", "quats", "scales", "opacities", "sh0", "shN")}
    colors = torch.cat([p["sh0"], p["shN"]], dim=1) if sh_degree > 0 or mode != "RGB" else p["sh0"]
    image, alpha, info = rasterization(
        means=p["means"], quats=p["quats"], scales=torch.exp(p["scales"]), opacities=torch.sigmoid(p["opacities"]),
        colors=colors, viewmats=viewmat[None], Ks=K[None], width=width, height=height, sh_degree=sh_degree,
        near_plane=NEAR_PLANE, far_plane=FAR_PLANE, packed=False, render_mode=mode)
    return image[0], alpha[0, ..., 0], info


def pixel_rays(K: torch.Tensor, width: int, height: int) -> torch.Tensor:
    xs = (torch.arange(width, device=DEVICE) + 0.5 - K[0, 2]) / K[0, 0]
    ys = (torch.arange(height, device=DEVICE) + 0.5 - K[1, 2]) / K[1, 1]
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1)


def plane_depth(viewmat, rays_cam, normal, offset):
    """Camera z-depth at which each pixel's ray meets the floor plane; inf where it never does."""
    R, t = viewmat[:3, :3], viewmat[:3, 3]
    center = -R.T @ t
    world = rays_cam @ R
    denom = world @ normal
    depth = (offset - normal @ center) / denom
    return torch.where((denom < -1e-6) & (depth > 0), depth, torch.full_like(depth, math.inf)), center, world


def half_K(K: torch.Tensor) -> torch.Tensor:
    small = K.clone()
    small[:2] /= MASK_SCALE
    return small


def plane_homography(target: View, source: View, K: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    """Pixel map from `target` to `source` for points on the floor plane, in OpenCV pixel coordinates."""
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


class GreyCache:
    def __init__(self, size: int):
        self.size, self.items = size, {}

    def __call__(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        if name not in self.items:
            if len(self.items) > 24:
                self.items.pop(next(iter(self.items)))
            grey = cv2.resize(cv2.imread(str(RUN / "images" / name), cv2.IMREAD_GRAYSCALE), (self.size, self.size),
                              interpolation=cv2.INTER_AREA).astype(np.float32)
            keep = cv2.resize(cv2.imread(str(RUN / "masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE), (self.size, self.size),
                              interpolation=cv2.INTER_NEAREST)
            self.items[name] = (grey, keep)
        return self.items[name]


def plane_parallax(view: View, neighbours: list[View], grey: GreyCache, K: np.ndarray, normal: np.ndarray,
                   offset: float, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median NCC between the view and its neighbours warped through the floor plane, and the view's texture."""
    image, _ = grey(view.name)
    mean = box(image)
    std = np.sqrt(np.maximum(box(image * image) - mean * mean, 0.0))
    us, vs = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    scores = []
    for other in neighbours:
        H = plane_homography(view, other, K, normal, offset)
        in_front = H[2, 0] * us + H[2, 1] * vs + H[2, 2] > 0
        other_image, other_keep = grey(other.name)
        flags = cv2.WARP_INVERSE_MAP
        warped = cv2.warpPerspective(other_image, H, (size, size), flags=cv2.INTER_LINEAR | flags)
        valid = cv2.warpPerspective(other_keep, H, (size, size), flags=cv2.INTER_NEAREST | flags) > 0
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


@torch.no_grad()
def make_masks() -> None:
    setup()
    model = pycolmap.Reconstruction(RUN / "sfm/metric")
    plane = fit_floor(model)
    (RUN / "floor_plane.json").write_text(json.dumps(plane, indent=1))
    print("floor plane:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in plane.items() if k != "normal"},
          flush=True)
    normal_np, offset = np.array(plane["normal"]), plane["offset"]
    normal = torch.tensor(normal_np, dtype=torch.float32, device=DEVICE)
    train_views, *_ = load_views(RUN, model, 3.0, 8)
    params = load_params(SOURCE)
    size = json.loads((RUN / "keyframes.json").read_text())["image_size"] // MASK_SCALE
    K = half_K(torch.tensor(train_views[0].K, dtype=torch.float32, device=DEVICE))
    K_np = K.cpu().numpy().astype(np.float64)
    rays = pixel_rays(K, size, size)
    grey = GreyCache(size)

    folders: dict[str, list[View]] = {}
    for view in sorted(train_views, key=lambda v: v.name):
        folders.setdefault(view.name.split("/")[0], []).append(view)
    position = {v.name: i for views in folders.values() for i, v in enumerate(views)}

    def rendered_height(view):
        viewmat = torch.tensor(view.viewmat, dtype=torch.float32, device=DEVICE)
        image, alpha, _ = rasterize(params, viewmat, K, size, size, 3, mode="RGB+ED")
        target, center, world = plane_depth(viewmat, rays, normal, offset)
        height = (center + world * image[..., 3:4]) @ normal - offset
        hits = torch.isfinite(target) & (target < 12.0) & (alpha > 0.9)
        return hits.cpu().numpy(), height.cpu().numpy()

    samples = []
    for view in train_views[::20]:
        hits, height = rendered_height(view)
        photo = cv2.resize(cv2.imread(str(RUN / "images" / view.name)), (size, size), interpolation=cv2.INTER_AREA)
        samples.append(cv2.cvtColor(photo.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)[hits & (np.abs(height) < 0.03)])
    reference = np.median(np.concatenate(samples), axis=0)
    print("floor colour (Lab):", np.round(reference, 1).tolist(), flush=True)

    # SfM points label pixels for scoring: on the floor (within 3 cm) or clearly above it (5 to 80 cm).
    names = set(position)
    labelled: dict[str, tuple[list, list]] = {}
    for point in model.points3D.values():
        if point.track.length() < 3 or point.error >= 2:
            continue
        h = point.xyz @ normal_np - offset
        label = 1 if abs(h) < 0.03 else (0 if 0.05 < h < 0.8 else -1)
        if label < 0:
            continue
        for element in point.track.elements:
            image = model.images[element.image_id]
            if image.name in names:
                labelled.setdefault(image.name, ([], []))[label].append(image.points2D[element.point2D_idx].xy)
    counts = {key: np.zeros((2, 2), int) for key in ("parallax", "untextured", "final")}

    fractions, sheet, started = [], [], time.time()
    ordered = [v for views in folders.values() for v in views]
    for index, view in enumerate(ordered):
        hits, height = rendered_height(view)
        keep = grey(view.name)[1] > 0
        folder = folders[view.name.split("/")[0]]
        here = position[view.name]
        neighbours = [folder[here + o] for o in NEIGHBOUR_OFFSETS if 0 <= here + o < len(folder)]
        ncc, valid_count, std = plane_parallax(view, neighbours, grey, K_np, normal_np, offset, size)
        photo = cv2.resize(cv2.imread(str(RUN / "images" / view.name)), (size, size), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(photo.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
        colour = ((np.abs(lab[..., 1] - reference[1]) < FLOOR_A_TOL) & (np.abs(lab[..., 2] - reference[2]) < FLOOR_B_TOL)
                  & (lab[..., 0] > FLOOR_MIN_L))
        textured = (std > TEXTURE_STD) & (valid_count >= MIN_NEIGHBOURS)
        base = hits & keep
        parallax = base & textured & (ncc > NCC_CONSISTENT) & (np.abs(height) < PARALLAX_MAX_HEIGHT_M)
        contradicted = textured & (ncc < NCC_INCONSISTENT)
        untextured = base & colour & (np.abs(height) < UNTEXTURED_MAX_HEIGHT_M) & ~contradicted
        # Parallax only fires on grain and edges, so close the gaps between hits, but never across
        # pixels the parallax test rejects or that lab_016 renders well above the floor.
        allowed = base & ~contradicted & (np.abs(height) < PARALLAX_MAX_HEIGHT_M)
        floor = cv2.morphologyEx((parallax | untextured).astype(np.uint8), cv2.MORPH_CLOSE, CLOSE_KERNEL) > 0
        floor = (floor & allowed) | parallax | untextured
        floor = cv2.erode(floor.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=MASK_ERODE_ITERATIONS) > 0
        path = RUN / "floor_masks" / f"{view.name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), floor.astype(np.uint8) * 255):
            raise OSError(f"failed to write {path}")
        for label, pixels in enumerate(labelled.get(view.name, ([], []))):
            if pixels:
                xy = (np.array(pixels) / MASK_SCALE).astype(int).clip(0, size - 1)
                for key, mask in (("parallax", parallax), ("untextured", untextured), ("final", floor)):
                    inside = mask[xy[:, 1], xy[:, 0]]
                    counts[key][label] += [int((~inside).sum()), int(inside.sum())]
        fractions.append(floor.mean())
        if index % (len(ordered) // 12) == 0 and len(sheet) < 12:
            overlay = photo.copy()
            overlay[parallax] = (overlay[parallax] * 0.35 + np.array([255, 120, 0]) * 0.65).astype(np.uint8)
            only_untextured = untextured & ~parallax
            overlay[only_untextured] = (overlay[only_untextured] * 0.35 + np.array([0, 200, 255]) * 0.65).astype(np.uint8)
            overlay[base & contradicted] = (overlay[base & contradicted] * 0.5 + np.array([0, 0, 255]) * 0.5).astype(np.uint8)
            cv2.putText(overlay, view.name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            sheet.append(cv2.resize(overlay, (400, 400), interpolation=cv2.INTER_AREA))
        if index % 500 == 0:
            print(f"masks: {index}/{len(ordered)} ({(time.time() - started) / 60:.1f} min)", flush=True)

    fractions = np.array(fractions)
    summary = {
        "thresholds": {"untextured_max_height_m": UNTEXTURED_MAX_HEIGHT_M, "parallax_max_height_m": PARALLAX_MAX_HEIGHT_M,
                       "texture_std": TEXTURE_STD, "ncc_consistent": NCC_CONSISTENT, "ncc_inconsistent": NCC_INCONSISTENT},
        **{f"sfm_floor_pixels_in_{k}": float(c[1, 1] / c[1].sum()) for k, c in counts.items()},
        **{f"sfm_nonfloor_pixels_in_{k}": float(c[0, 1] / c[0].sum()) for k, c in counts.items()},
        "views": len(ordered),
        "views_with_floor": int(np.sum(fractions * size * size >= MIN_FLOOR_PIXELS)),
        "mean_floor_fraction": float(fractions.mean()),
    }
    (RUN / "floor_masks_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    rows = [np.hstack(sheet[i:i + 4]) for i in range(0, len(sheet) - len(sheet) % 4, 4)]
    cv2.imwrite(str(RUN / "floor_mask_check.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


class FloorDataset(ViewDataset):
    def __getitem__(self, index: int) -> dict:
        item = super().__getitem__(index)
        floor = cv2.imread(str(self.run / "floor_masks" / f"{self.views[index].name}.png"), cv2.IMREAD_GRAYSCALE)
        if floor is None:
            raise FileNotFoundError(self.views[index].name)
        item["floor"] = torch.from_numpy(floor > 0)
        return item


def train(steps: int, depth_weight: float, free_weight: float, eval_every: int, max_gaussians: int) -> None:
    """recon.train_gs.train with the two floor losses added; keep the rest in step with it."""
    torch.manual_seed(0)
    model = pycolmap.Reconstruction(RUN / "sfm/metric")
    plane = json.loads((RUN / "floor_plane.json").read_text())
    normal = torch.tensor(plane["normal"], dtype=torch.float32, device=DEVICE)
    offset = plane["offset"]
    train_views, test_views, n_exposures, n_keyframes, n_usable = load_views(RUN, model, 3.0, 8)
    print(f"keyframes: {n_keyframes}, sharp and registered: {n_usable}, "
          f"train views: {len(train_views)}, test views: {len(test_views)}", flush=True)

    centers = np.array([-v.viewmat[:3, :3].T @ v.viewmat[:3, 3] for v in train_views])
    scene_scale = 1.1 * float(np.linalg.norm(centers - centers.mean(0), axis=1).max())
    params = init_gaussians(model)
    print(f"initial gaussians: {len(params['means'])}, scene scale: {scene_scale:.2f} m", flush=True)

    rates = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
             "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([params[k]], lr=lr, eps=1e-15) for k, lr in rates.items()}
    means_decay = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], 0.01 ** (1.0 / steps))
    gain = torch.nn.Parameter(torch.zeros(n_exposures, 3, device=DEVICE))
    bias = torch.nn.Parameter(torch.zeros(n_exposures, 3, device=DEVICE))
    exposure_optimizer = torch.optim.Adam([gain, bias], lr=1e-3)

    strategy = DefaultStrategy(refine_stop_iter=min(15_000, steps // 2), verbose=False)
    strategy.check_sanity(params, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    viewmats = torch.tensor(np.array([v.viewmat for v in train_views]), dtype=torch.float32, device=DEVICE)
    Ks = torch.tensor(np.array([v.K for v in train_views]), dtype=torch.float32, device=DEVICE)
    exposures = torch.tensor([v.exposure_id for v in train_views], device=DEVICE)
    loader = DataLoader(FloorDataset(RUN, train_views), batch_size=1, shuffle=True, num_workers=6,
                        persistent_workers=True, pin_memory=True, prefetch_factor=2)
    batches = iter(loader)
    rays_full = None

    output = RUN / "gs"
    output.mkdir(exist_ok=True)
    history, running = [], {"depth": [], "free": []}
    started = time.time()
    for step in range(steps):
        try:
            batch = next(batches)
        except StopIteration:
            batches = iter(loader)
            batch = next(batches)
        index = int(batch["index"][0])
        gt = batch["image"][0].to(DEVICE, non_blocking=True).float() / 255.0
        mask = batch["mask"][0].to(DEVICE, non_blocking=True)
        floor_small = batch["floor"][0].to(DEVICE, non_blocking=True)
        height, width = gt.shape[:2]
        if rays_full is None:
            rays_full = pixel_rays(Ks[0], width, height)

        image, _, info = rasterize(params, viewmats[index], Ks[index], width, height,
                                   min(step // 1000, SH_DEGREE), mode="RGB+ED")
        pred, depth = image[..., :3], image[..., 3]
        exposure = exposures[index]
        pred = pred * torch.exp(gain[exposure]) + bias[exposure]
        loss = masked_loss(pred, gt, mask)
        scales = torch.exp(params["scales"])
        loss = loss + 0.01 * F.relu(scales.max(-1).values / scales.min(-1).values - MAX_ANISOTROPY).mean()
        loss = loss + 1e-3 * (gain[exposure].square().mean() + bias[exposure].square().mean())

        if step >= FLOOR_LOSS_START and int(floor_small.sum()) >= MIN_FLOOR_PIXELS:
            floor_full = floor_small.repeat_interleave(MASK_SCALE, 0).repeat_interleave(MASK_SCALE, 1)
            target, _, _ = plane_depth(viewmats[index], rays_full, normal, offset)
            selected = floor_full & torch.isfinite(target)
            depth_loss = (torch.abs(depth[selected] - target[selected]) / target[selected]).mean()
            with torch.no_grad():
                above = params["means"] @ normal - offset > FREE_MARGIN_M
            _, alpha_above, _ = rasterize(params, viewmats[index], half_K(Ks[index]), width // MASK_SCALE,
                                          height // MASK_SCALE, 0, subset=above)
            free_loss = alpha_above[floor_small].mean()
            loss = loss + depth_weight * depth_loss + free_weight * free_loss
            running["depth"].append(depth_loss.item())
            running["free"].append(free_loss.item())
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"loss became non-finite at step {step}")

        strategy.step_pre_backward(params, optimizers, strategy_state, step, info)
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if step >= EXPOSURE_START_STEP:
            exposure_optimizer.step()
        exposure_optimizer.zero_grad(set_to_none=True)
        means_decay.step()
        strategy.step_post_backward(params, optimizers, strategy_state, step, info, packed=False)

        count = len(params["means"])
        if count >= max_gaussians and strategy.refine_stop_iter > step:
            strategy.refine_stop_iter = step
            print(f"step {step}: reached {count} gaussians, densification stopped", flush=True)
        done = step + 1
        if done % 200 == 0:
            elapsed = time.time() - started
            floor_terms = (f" depth={np.mean(running['depth']):.4f} free={np.mean(running['free']):.4f}"
                           if running["depth"] else "")
            running = {"depth": [], "free": []}
            print(f"step {done}/{steps} loss={loss.item():.4f}{floor_terms} gaussians={count} "
                  f"vram={torch.cuda.max_memory_allocated() / 2**30:.1f}GB "
                  f"eta={(steps - done) * elapsed / done / 60:.0f}min", flush=True)
        if done % eval_every == 0 or done == steps:
            metrics = evaluate(params, RUN, test_views, output / "renders" / f"step_{done:06d}")
            metrics.update(step=done, gaussians=count, minutes=(time.time() - started) / 60)
            history.append(metrics)
            (output / "metrics.json").write_text(json.dumps(history, indent=1))
            torch.save({"step": done, "params": {k: v.detach().cpu() for k, v in params.items()}},
                       output / "checkpoint.pt")
            print(f"eval step {done}: PSNR={metrics['psnr']:.2f} SSIM={metrics['ssim']:.4f} "
                  f"on {metrics['views']} held-out views", flush=True)

    kept = export(params, output)
    print(f"exported {kept} gaussians to {output}", flush=True)


def in_aisle(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    inside = np.zeros(x.shape, bool)
    for x0, x1, y0, y1 in AISLES:
        inside |= (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    return inside


def look_at(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    matrix = np.eye(4)
    matrix[:3, :3] = np.stack([right, np.cross(forward, right), forward])
    matrix[:3, 3] = -matrix[:3, :3] @ position
    return matrix


def floor_ray_heights(depth: np.ndarray, alpha: np.ndarray, world: np.ndarray, floor: float, focal: float) -> np.ndarray:
    """Height above the floor where the render stops, on rays that should reach open floor."""
    R, t = world[:3, :3], world[:3, 3]
    center = -R.T @ t
    xs, ys = np.meshgrid(np.arange(LOW_W) + 0.5, np.arange(LOW_H) + 0.5)
    rays = np.stack([(xs - LOW_W / 2) / focal, (ys - LOW_H / 2) / focal, np.ones_like(xs)], axis=-1) @ R
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = (floor - center[2]) / rays[..., 2]
    hit_x, hit_y = center[0] + rays[..., 0] * expected, center[1] + rays[..., 1] * expected
    usable = (rays[..., 2] < 0) & (expected > 0.2) & (expected < 6.0) & in_aisle(hit_x, hit_y) & (alpha > 0.5)
    return (center[2] + rays[..., 2] * depth - floor)[usable]


@torch.no_grad()
def compare() -> None:
    T = np.load(RUN / "T_015_from_016.npy")
    moved = sfm_points(pycolmap.Reconstruction(SOURCE / "sfm/metric")) @ T[:3, :3].T + T[:3, 3]
    floor = floor_peak(moved[:, 2])
    world = [look_at(np.array([x, y, floor + h]), np.array([tx, ty, floor + th])) for _, x, y, h, tx, ty, th in LOW_VIEWS]
    focal = 0.5 * LOW_W / math.tan(math.radians(LOW_HALF_FOV_DEG))
    K = torch.tensor([[focal, 0, LOW_W / 2], [0, focal, LOW_H / 2], [0, 0, 1]], dtype=torch.float32, device=DEVICE)
    runs = {"015": (BASELINE, np.eye(4)), "016": (SOURCE, T), "016_floor": (RUN, T)}
    renders = {}
    for label, (run, transform) in runs.items():
        params = load_params(run)
        images, heights = [], []
        for matrix in world:
            viewmat = torch.tensor(matrix @ transform, dtype=torch.float32, device=DEVICE)
            image, alpha, _ = rasterize(params, viewmat, K, LOW_W, LOW_H, SH_DEGREE, mode="RGB+ED")
            image = image.cpu().numpy()
            heights.append(floor_ray_heights(image[..., 3], alpha.cpu().numpy(), matrix, floor, focal))
            images.append((np.clip(image[..., :3], 0, 1)[..., ::-1] * 255).astype(np.uint8))
        heights = np.concatenate(heights)
        print(f"{label:10s} surface on open-floor rays at 30 cm: median={np.median(heights) * 100:.1f}cm "
              f"p90={np.percentile(heights, 90) * 100:.1f}cm above_5cm={np.mean(heights > 0.05):.2f} "
              f"above_15cm={np.mean(heights > 0.15):.2f}", flush=True)
        renders[label] = images
        del params
        torch.cuda.empty_cache()

    out = RUN / "low_view_compare"
    out.mkdir(exist_ok=True)
    rows = []
    for index, view in enumerate(LOW_VIEWS):
        tiles = []
        for label, images in renders.items():
            tile = images[index].copy()
            cv2.putText(tile, f"{label}: {view[0]}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    for part, start in enumerate(range(0, len(rows), 4)):
        sheet = cv2.resize(np.vstack(rows[start:start + 4]), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"low_sheet_{part}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])

    model = pycolmap.Reconstruction(RUN / "sfm/metric")
    _, test, *_ = load_views(RUN, model, 3.0, 8)
    keys = json.loads((RUN / "keyframes.json").read_text())["keyframes"]
    time_of = {k["frame"]: k["t"] - keys[0]["t"] for k in keys}
    floor_side = [v for v in test if v.name.startswith("lens0")
                  and any(a <= time_of[int(Path(v.name).stem)] < b for a, b in FLAT_SEGMENTS_S)]
    for label, run in (("016", SOURCE), ("016_floor", RUN)):
        params = load_params(run)
        overall = evaluate(params, run, test, None)
        floor_views = evaluate(params, run, floor_side, None)
        print(f"{label:10s} held-out PSNR all={overall['psnr']:.2f} SSIM={overall['ssim']:.4f} | "
              f"flat-held lens0 (floor side) PSNR={floor_views['psnr']:.2f} SSIM={floor_views['ssim']:.4f}", flush=True)
        del params
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["masks", "train", "eval"])
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--depth-weight", type=float, default=DEPTH_WEIGHT)
    parser.add_argument("--free-weight", type=float, default=FREE_WEIGHT)
    parser.add_argument("--eval-every", type=int, default=5_000)
    parser.add_argument("--max-gaussians", type=int, default=3_500_000)
    args = parser.parse_args()
    if args.command == "masks":
        make_masks()
    elif args.command == "train":
        train(args.steps, args.depth_weight, args.free_weight, args.eval_every, args.max_gaussians)
    else:
        compare()


if __name__ == "__main__":
    main()
