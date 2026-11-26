"""Render the comparison figures of docs/recon_pipeline.html from the 015 runs (capture3) and 018 (capture5).

    PYTHONPATH=. .venv/bin/python docs/src/recon_pipeline/make_figures.py [hero heldout lowview points ceiling]

ceiling is cut from the held-out renders that training saves (gs*/renders/step_030000), so it needs no model:
runs/lab_018/gs_no_ceiling keeps only those renders and metrics of the model trained without the ceiling
constraint.

Models: the old pipeline (runs/lab_015_v2/gs_prior), the floor constraint alone (runs/lab_015_v2/gs_floor_only),
free gaussian aligned to our frame (runs/lab_015_quality/free_gaussian_aligned) and the new pipeline
(runs/lab_015_v2/gs). Renders are raw, without the per-view colour fit used for scoring.

The floor-only and free gaussian models were deleted on 2026-11-26 to free disk space (the floor-only one
was runs/lab_015_quality/floor, 27.49 dB). heldout and lowview need them rebuilt first; hero and points
do not. To rebuild them (the floor-only model took 33 min to train):
    PYTHONPATH=. .venv/bin/python experiments/quality.py convert
    PYTHONPATH=. .venv/bin/python experiments/quality.py align
    .venv/bin/python -m recon.train_gs --run runs/lab_015_v2 --out gs_floor_only --floor floor
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from experiments.quality import BASE, DEVICE, floor_plane, load_model, rasterize, test_views
from recon.report import look_at, low_view_probes

FIG = Path(__file__).parent / "fig"
HERO_VIEW = "lens0_down/000999.jpg"
QUALITY = [cv2.IMWRITE_JPEG_QUALITY, 84]
NEW = os.environ.get("NEW_MODEL", "lab_015_v2/gs")  # override to preview before that run exists
FLOOR_ONLY = "lab_015_v2/gs_floor_only"  # SfM start plus the floor constraint; rebuild as the docstring says
CEILING_RUN = Path("runs/lab_018")
CEILING_VIEWS = ("000_lens0_center_000011.jpg", "020_lens0_right_002040.jpg")  # held out, nobody in view


def render_view(name: str, view, size: int) -> np.ndarray:
    params = load_model(name)
    with torch.no_grad():
        image, _ = rasterize(params, torch.tensor(view.viewmat, dtype=torch.float32, device=DEVICE),
                             torch.tensor(view.K, dtype=torch.float32, device=DEVICE), size, size)
    del params
    torch.cuda.empty_cache()
    return (image.clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8)


def row(tiles: list[np.ndarray], gap: int = 10) -> np.ndarray:
    spacer = np.full((tiles[0].shape[0], gap, 3), 255, np.uint8)
    out = [tiles[0]]
    for tile in tiles[1:]:
        out += [spacer, tile]
    return np.hstack(out)


def hero_and_heldout(which: set[str]) -> None:
    view = next(v for v in test_views() if v.name == HERO_VIEW)
    gt = cv2.imread(str(BASE / "images" / view.name))
    renders = {name: render_view(name, view, 1600)
               for name in ("baseline", "free_gaussian_aligned", NEW)}
    if "hero" in which:
        # top 72% only: the bottom of this view holds the operator's hand and stick (masked in training)
        small = [cv2.resize(t[:1150], (800, 575), interpolation=cv2.INTER_AREA) for t in (gt, renders[NEW])]
        cv2.imwrite(str(FIG / "hero.jpg"), row(small, 12), QUALITY)
    if "heldout" in which:
        crop = (slice(620, 1140), slice(420, 940))  # floor between the two chairs, at full resolution
        tiles = [t[crop] for t in (gt, renders["baseline"], renders["free_gaussian_aligned"], renders[NEW])]
        cv2.imwrite(str(FIG / "heldout.jpg"), row([cv2.resize(t, (480, 480), interpolation=cv2.INTER_AREA)
                                                   for t in tiles]), QUALITY)


def lowview() -> None:
    normal, offset = floor_plane()
    probes, _ = low_view_probes(BASE, {"normal": normal.tolist(), "offset": offset})
    positions = np.array([p[0] for p in probes])
    chosen = [0]
    while len(chosen) < 3:  # spread out over the room, as experiments.quality look does
        distance = np.min(np.linalg.norm(positions[:, None] - positions[chosen][None], axis=-1), axis=1)
        chosen.append(int(np.argmax(distance)))
    names = ("baseline", FLOOR_ONLY, "free_gaussian_aligned", NEW)
    rows = {index: [] for index in chosen[:2]}
    focal = 0.5 * 600 / math.tan(math.radians(80) / 2)
    K = torch.tensor([[focal, 0, 300], [0, focal, 300], [0, 0, 1]], dtype=torch.float32, device=DEVICE)
    for name in names:
        params = load_model(name)
        for index in rows:
            camera, target = probes[index]
            direction = target - camera
            direction -= (direction @ normal) * normal
            viewmat = look_at(camera, camera + direction / np.linalg.norm(direction) - 0.12 * normal, normal)
            with torch.no_grad():
                image, _ = rasterize(params, torch.tensor(viewmat, dtype=torch.float32, device=DEVICE), K, 600, 600)
            rows[index].append((image.clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8))
        del params
        torch.cuda.empty_cache()
    blocks = [row([cv2.resize(t, (480, 480), interpolation=cv2.INTER_AREA) for t in tiles]) for tiles in rows.values()]
    spacer = np.full((10, blocks[0].shape[1], 3), 255, np.uint8)
    cv2.imwrite(str(FIG / "lowview.jpg"), np.vstack([blocks[0], spacer, blocks[1]]), QUALITY)


def splat(xyz: np.ndarray, rgb: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray, size: int) -> np.ndarray:
    """Points drawn as 2x2 pixel squares, nearest point wins."""
    cam = xyz @ R.T + t
    front = cam[:, 2] > 0.05
    cam, rgb = cam[front], rgb[front]
    u = np.floor(cam[:, 0] / cam[:, 2] * K[0, 0] + K[0, 2]).astype(np.int64)
    v = np.floor(cam[:, 1] / cam[:, 2] * K[1, 1] + K[1, 2]).astype(np.int64)
    image = np.full((size, size, 3), 0.12)
    depth = np.full((size, size), np.inf)
    for du in (0, 1):
        for dv in (0, 1):
            uu, vv = u + du, v + dv
            inside = (uu >= 0) & (uu < size) & (vv >= 0) & (vv < size)
            uu, vv, z, colour = uu[inside], vv[inside], cam[inside, 2], rgb[inside]
            order = np.argsort(-z)  # far first, so the nearest point is written last
            layer = np.full((size, size), np.inf)
            layer_rgb = np.zeros((size, size, 3))
            layer[vv[order], uu[order]] = z[order]
            layer_rgb[vv[order], uu[order]] = colour[order]
            closer = layer < depth
            image[closer], depth[closer] = layer_rgb[closer], layer[closer]
    return (np.clip(image, 0, 1)[..., ::-1] * 255).astype(np.uint8)


def points(size: int = 560) -> None:
    import open3d as o3d
    import pycolmap

    model = pycolmap.Reconstruction(Path("runs/lab_015_v2/sfm/metric"))
    image = next(im for im in model.images.values() if im.name == HERO_VIEW)
    pose = image.cam_from_world().matrix()
    camera = model.cameras[image.camera_id]
    K = camera.calibration_matrix().copy()
    K[:2] *= size / camera.width
    sfm = np.array([p.xyz for p in model.points3D.values()])
    sfm_rgb = np.array([p.color for p in model.points3D.values()]) / 255.0
    cloud = o3d.io.read_point_cloud("runs/lab_015_v2/mvs/fused.ply")
    photo = cv2.resize(cv2.imread(str(BASE / "images" / HERO_VIEW)), (size, size), interpolation=cv2.INTER_AREA)
    tiles = [photo, splat(sfm, sfm_rgb, pose[:, :3], pose[:, 3], K, size),
             splat(np.asarray(cloud.points), np.asarray(cloud.colors), pose[:, :3], pose[:, 3], K, size)]
    tiles = [t[: int(size * 0.72)] for t in tiles]  # same crop as the hero: no hand and stick
    cv2.imwrite(str(FIG / "points.jpg"), row(tiles, 12), QUALITY)


def ceiling() -> None:
    """Photo, without and with the ceiling constraint; the upper half of each view, where ceiling meets curtains."""
    rows = []
    for name in CEILING_VIEWS:
        saved = [cv2.imread(str(CEILING_RUN / model / "renders" / "step_030000" / name))
                 for model in ("gs_no_ceiling", "gs")]  # each is photo | render
        size = saved[0].shape[0]
        tiles = [saved[0][:, :size], saved[0][:, size:], saved[1][:, size:]]
        rows.append(row([cv2.resize(t[200:1000], (480, 240), interpolation=cv2.INTER_AREA) for t in tiles]))
    spacer = np.full((10, rows[0].shape[1], 3), 255, np.uint8)
    cv2.imwrite(str(FIG / "ceiling.jpg"), np.vstack([rows[0], spacer, rows[1]]), QUALITY)


def main() -> None:
    which = set(sys.argv[1:]) or {"hero", "heldout", "lowview", "points", "ceiling"}
    if which & {"hero", "heldout"}:
        hero_and_heldout(which)
    if "lowview" in which:
        lowview()
    if "points" in which:
        points()
    if "ceiling" in which:
        ceiling()
    print("wrote", ", ".join(sorted(which)))


if __name__ == "__main__":
    main()
