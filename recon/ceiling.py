"""Stage 6e: find the pixels of each image that see the ceiling, for the ceiling constraint.

Why: the ceiling is white and untextured and is only seen from about 1 m below, so like the floor it
gets no depth from multi-view matching. On capture5 018 the final model rendered most of the ceiling
30 to 80 cm below its plane, and next to the walls it hung down over the curtain tops as a white bulge.
recon.train_gs --ceiling pulls the rendered depth of these pixels onto the ceiling plane and keeps
Gaussians centred below the ceiling from covering them, as --floor does for the floor.

The floor stage's parallax test needs texture, which the ceiling lacks, so this mask is geometric.
A pixel sees the ceiling when
  * its ray meets the ceiling plane (sfm/metric_checks.json) inside the ceiling footprint: the area
    under the SfM and MVS points that lie on the plane (lights, vents, edges), with gaps of up to
    2 * CLOSE_M closed and the edge pulled in by MARGIN_M. Inside it the ray cannot have crossed a wall;
  * nothing more than OCCLUDER_BELOW_M below the ceiling (cabinets, curtains, boxes on cabinets) lies in
    front of the plane at that pixel. With the mvs stage, "something" is a 5 cm voxel holding at least
    OCCLUDER_MIN_POINTS MVS points: under a white ceiling MVS also leaves a thin scatter of wrong points
    (1 to 3 per voxel) and streaks below the downlights, and single points punched holes all over the
    mask. Without MVS every SfM point counts;
  * it is not masked.
Masks are written for the training and the held-out views; recon.report scores the held-out ones.

Writes ceiling/<image>.png at half resolution, ceiling/summary.json, ceiling/check.jpg and
ceiling/footprint.png (top view: footprint in white, points on the ceiling in red).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F

from recon.train_gs import DEVICE, load_views, pixel_rays, plane_depth

SCALE = 2  # masks at half resolution, like the floor masks
CELL_M = 0.10
ON_PLANE_M = 0.05  # points this close to the plane outline the footprint
CLOSE_M = 1.0
MARGIN_M = 0.30
OCCLUDER_BELOW_M = 0.10
OCCLUDER_VOXEL_M = 0.05
OCCLUDER_MIN_POINTS = 10  # MVS points per voxel; real surfaces reach this in most voxels, the scatter rarely
OCCLUDER_GRID = 4  # occluders are splatted on a grid 4x coarser than the mask
IN_FRONT_M = 0.05
MIN_VIEWS_WITH_CEILING = 50
MIN_CEILING_PIXELS = 200


def disk(radius_cells: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius_cells + 1, 2 * radius_cells + 1))


def plane_basis(normal: np.ndarray) -> np.ndarray:
    helper = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, helper)
    u /= np.linalg.norm(u)
    return np.stack([u, np.cross(normal, u)])  # [2, 3]


def footprint(points: np.ndarray, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean grid of the ceiling area in plane coordinates, its origin, and the raw occupancy."""
    uv = points @ basis.T
    pad = CLOSE_M + 2 * CELL_M
    origin = uv.min(axis=0) - pad
    shape = np.ceil((uv.max(axis=0) + pad - origin) / CELL_M).astype(int) + 1
    cells = np.floor((uv - origin) / CELL_M).astype(int)
    counts = np.zeros(shape[::-1], np.int32)  # rows = v, cols = u
    np.add.at(counts, (cells[:, 1], cells[:, 0]), 1)
    occupied = (counts >= 2).astype(np.uint8)
    close = int(round(CLOSE_M / CELL_M))
    grown = cv2.dilate(occupied, disk(close))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    if count < 2:
        return np.zeros_like(occupied, bool), origin, occupied
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))  # drops stray points seen through windows
    grown = (labels == largest).astype(np.uint8)
    flood = grown.copy()
    cv2.floodFill(flood, np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), np.uint8), (0, 0), 1)
    filled = grown | (1 - flood)  # holes inside the outline belong to the ceiling too
    inner = cv2.erode(filled, disk(close + int(round(MARGIN_M / CELL_M))))
    return inner > 0, origin, occupied


def load_points(run: Path, model: pycolmap.Reconstruction) -> tuple[np.ndarray, np.ndarray | None]:
    """SfM points, and the MVS points if the mvs stage ran."""
    sfm = np.array([p.xyz for p in model.points3D.values() if p.error < 2.0 and p.track.length() >= 3])
    fused = run / "mvs" / "fused.ply"
    if not fused.exists():
        return sfm, None
    import open3d as o3d

    return sfm, np.asarray(o3d.io.read_point_cloud(str(fused)).points)


def dense_voxels(points: np.ndarray, min_points: int) -> np.ndarray:
    """Centres of the OCCLUDER_VOXEL_M voxels holding at least `min_points` points."""
    cells = np.floor(points / OCCLUDER_VOXEL_M).astype(np.int64)
    cells -= cells.min(axis=0)
    keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
    unique, first, counts = np.unique(keys, return_index=True, return_counts=True)
    chosen = first[counts >= min_points]
    return (np.floor(points[chosen] / OCCLUDER_VOXEL_M) + 0.5) * OCCLUDER_VOXEL_M


def nearest_occluder(occluders: torch.Tensor, viewmat: torch.Tensor, K: torch.Tensor, size: int) -> torch.Tensor:
    """Camera depth of the nearest occluder voxel at each mask pixel (inf where none).

    Each voxel is drawn as a square about as wide as it appears, so near ones leave no gaps.
    """
    coarse = size // OCCLUDER_GRID
    camera = occluders @ viewmat[:3, :3].T + viewmat[:3, 3]
    camera = camera[camera[:, 2] > 0.05]
    z = camera[:, 2]
    u = torch.floor((camera[:, 0] / z * K[0, 0] + K[0, 2]) / OCCLUDER_GRID).long()
    v = torch.floor((camera[:, 1] / z * K[1, 1] + K[1, 2]) / OCCLUDER_GRID).long()
    radius = torch.ceil(K[0, 0] / OCCLUDER_GRID * OCCLUDER_VOXEL_M / z / 2).clamp(1, 12).long()
    nearest = torch.full((coarse, coarse), float("inf"), device=occluders.device)
    margin = 12
    seen = (u >= -margin) & (u < coarse + margin) & (v >= -margin) & (v < coarse + margin)
    for r in radius[seen].unique().tolist():
        pick = seen & (radius == r)
        uu, vv, zz = u[pick] + margin, v[pick] + margin, z[pick]
        side = coarse + 2 * margin
        grid = torch.full((side * side,), float("inf"), device=occluders.device)
        grid.scatter_reduce_(0, vv * side + uu, zz, reduce="amin")
        grid = -F.max_pool2d(-grid.view(1, 1, side, side), 2 * r + 1, stride=1, padding=r)[0, 0]
        nearest = torch.minimum(nearest, grid[margin:margin + coarse, margin:margin + coarse])
    return nearest.repeat_interleave(OCCLUDER_GRID, 0).repeat_interleave(OCCLUDER_GRID, 1)


def sfm_labels(model: pycolmap.Reconstruction, names: set[str], normal: np.ndarray, offset: float) -> dict:
    """Image positions of SfM points on the ceiling (label 1) and clearly below it (label 0), for scoring."""
    labelled: dict[str, tuple[list, list]] = {}
    for point in model.points3D.values():
        if point.track.length() < 3 or point.error >= 2:
            continue
        below = offset - point.xyz @ normal
        label = 1 if abs(below) < 0.03 else (0 if 0.10 < below < 1.5 else -1)
        if label < 0:
            continue
        for element in point.track.elements:
            image = model.images[element.image_id]
            if image.name in names:
                labelled.setdefault(image.name, ([], []))[label].append(image.points2D[element.point2D_idx].xy)
    return labelled


@torch.no_grad()
def run(run_dir: Path, masks: str) -> None:
    out = run_dir / "ceiling"
    out.mkdir(exist_ok=True)
    plane = json.loads((run_dir / "sfm" / "metric_checks.json").read_text()).get("ceiling")
    if plane is None or "normal" not in plane:
        (out / "summary.json").write_text(json.dumps({"enabled": False, "reason": "no ceiling plane"}, indent=1))
        print("no ceiling plane, ceiling constraint disabled")
        return
    normal_np, offset = np.array(plane["normal"]), float(plane["offset"])
    model = pycolmap.Reconstruction(run_dir / "sfm" / "metric")
    train_views, test_views, *_ = load_views(run_dir, model, 3.0, 8)
    views = sorted(train_views + test_views, key=lambda v: v.name)
    started = time.time()

    sfm, dense = load_points(run_dir, model)
    points = sfm if dense is None else np.vstack([dense, sfm])
    basis = plane_basis(normal_np)
    area, origin, occupied = footprint(points[np.abs(offset - points @ normal_np) < ON_PLANE_M], basis)
    centers = np.array([-v.viewmat[:3, :3].T @ v.viewmat[:3, 3] for v in views])
    lowest_camera = float((offset - centers @ normal_np).max())
    # Only points above the lowest camera can block a ray that goes up to the ceiling.
    source = sfm if dense is None else dense
    below = offset - source @ normal_np
    occluders = dense_voxels(source[(below > OCCLUDER_BELOW_M) & (below < lowest_camera)],
                             1 if dense is None else OCCLUDER_MIN_POINTS)
    source_name = "sfm" if dense is None else "mvs"
    print(f"footprint {area.sum() * CELL_M ** 2:.1f} m2; {len(occluders)} occluder voxels from {source_name}",
          flush=True)
    sheet = cv2.cvtColor(area.astype(np.uint8) * 200, cv2.COLOR_GRAY2BGR)
    sheet[occupied > 0] = (0, 0, 255)
    cv2.imwrite(str(out / "footprint.png"), sheet[::-1])

    size = json.loads((run_dir / "keyframes.json").read_text())["image_size"] // SCALE
    K = torch.tensor(views[0].K, dtype=torch.float32, device=DEVICE)
    K[:2] /= SCALE
    rays = pixel_rays(K, size, size)
    # The plane with its normal turned down, so that rays going up count as hits (see plane_depth).
    down, down_offset = torch.tensor(-normal_np, dtype=torch.float32, device=DEVICE), -offset
    area_t = torch.tensor(area, device=DEVICE)
    basis_t = torch.tensor(basis, dtype=torch.float32, device=DEVICE)
    origin_t = torch.tensor(origin, dtype=torch.float32, device=DEVICE)
    occluders_t = torch.tensor(occluders, dtype=torch.float32, device=DEVICE)

    labelled = sfm_labels(model, {v.name for v in views}, normal_np, offset)
    counts = np.zeros((2, 2), int)  # [label][outside, inside]
    fractions, candidates_px, kept_px = {}, 0, 0
    for index, view in enumerate(views):
        viewmat = torch.tensor(view.viewmat, dtype=torch.float32, device=DEVICE)
        target, center, world = plane_depth(viewmat, rays, down, down_offset)
        hits = torch.isfinite(target)
        hit_points = center + world * torch.where(hits, target, torch.zeros_like(target))[..., None]
        cells = torch.floor((hit_points @ basis_t.T - origin_t) / CELL_M).long()
        inside = (cells[..., 0] >= 0) & (cells[..., 0] < area_t.shape[1]) & (cells[..., 1] >= 0) & (
            cells[..., 1] < area_t.shape[0])
        cells = cells.clamp_min(0)
        ceiling = hits & inside & area_t[cells[..., 1].clamp_max(area_t.shape[0] - 1),
                                         cells[..., 0].clamp_max(area_t.shape[1] - 1)]
        keep = cv2.resize(cv2.imread(str(run_dir / masks / f"{view.name}.png"), cv2.IMREAD_GRAYSCALE),
                          (size, size), interpolation=cv2.INTER_NEAREST) > 0
        candidates_px += int((ceiling.cpu().numpy() & keep).sum())
        ceiling &= ~(nearest_occluder(occluders_t, viewmat, K, size) < target - IN_FRONT_M)
        mask = ceiling.cpu().numpy() & keep
        mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        path = out / f"{view.name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), mask.astype(np.uint8) * 255):
            raise OSError(f"failed to write {path}")
        for label, pixels in enumerate(labelled.get(view.name, ([], []))):
            if pixels:
                xy = (np.array(pixels) / SCALE).astype(int).clip(0, size - 1)
                hit = mask[xy[:, 1], xy[:, 0]]
                counts[label] += [int((~hit).sum()), int(hit.sum())]
        fractions[view.name] = float(mask.mean())
        kept_px += int(mask.sum())
        if (index + 1) % 1000 == 0:
            print(f"ceiling masks: {index + 1}/{len(views)} ({(time.time() - started) / 60:.1f} min)", flush=True)

    train_names = {v.name for v in train_views}
    train_fractions = np.array([f for name, f in fractions.items() if name in train_names])
    views_with_ceiling = int(np.sum(train_fractions * size * size >= MIN_CEILING_PIXELS))
    enabled = views_with_ceiling >= MIN_VIEWS_WITH_CEILING
    summary = {
        "enabled": enabled,
        "reason": None if enabled else f"only {views_with_ceiling} views see the ceiling",
        "plane": {"normal": normal_np.tolist(), "offset": offset},
        "occluders": source_name,
        "occluder_voxels": len(occluders),
        "footprint_m2": float(area.sum() * CELL_M ** 2),
        "views": len(views),
        "views_with_ceiling": views_with_ceiling,
        "mean_ceiling_fraction": float(train_fractions.mean()),
        # of the pixels whose ray meets the plane inside the footprint, the share no occluder blocks
        "footprint_pixels_kept": float(kept_px / max(candidates_px, 1)),
        "sfm_ceiling_points_in_mask": float(counts[1, 1] / max(counts[1].sum(), 1)),
        "sfm_points_below_ceiling_in_mask": float(counts[0, 1] / max(counts[0].sum(), 1)),
        "minutes": (time.time() - started) / 60,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    tiles = []
    candidates = [name for name, f in fractions.items() if f > 0.15]
    for i in np.linspace(0, len(candidates) - 1, min(12, len(candidates))).astype(int):
        name = candidates[i]
        mask = cv2.imread(str(out / f"{name}.png"), cv2.IMREAD_GRAYSCALE) > 0
        photo = cv2.resize(cv2.imread(str(run_dir / "images" / name)), (size, size), interpolation=cv2.INTER_AREA)
        photo[mask] = (photo[mask] * 0.4 + np.array([255, 90, 0]) * 0.6).astype(np.uint8)
        cv2.putText(photo, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        tiles.append(cv2.resize(photo, (400, 400), interpolation=cv2.INTER_AREA))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles) - len(tiles) % 4, 4)]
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
