"""Stage 6: fuse the trained Gaussians into a colored triangle mesh.

Depth is rendered from every sharp registered view. A depth pixel is kept only when it is
opaque, away from depth edges, outside the person and hand masks, and agrees with at least
two views from other moments in the capture. The surviving depth goes into a TSDF volume.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import open3d.core as o3c
import pycolmap
import torch
import torch.nn.functional as F
from gsplat import rasterization
from plyfile import PlyData

from recon.train_gs import load_views

DEVICE = "cuda"
RENDER_SIZE = 800
SOURCE_SIZE = 1600
MIN_OPACITY = 0.05
MIN_ALPHA = 0.9
MIN_DEPTH_M = 0.15
MAX_DEPTH_M = 5.0
NEIGHBORS = 6
MIN_AGREEING = 2
MAX_NEIGHBOR_ANGLE_DEG = 50.0
MAX_NEIGHBOR_DISTANCE_M = 2.0
TARGET_BASELINE_M = 0.4
BLOCK_COUNT = 80_000
TRUNCATION_VOXELS = 4.0
MIN_TSDF_WEIGHT = 3.0
MIN_FUSED_PIXELS = 100


def load_splats(path: Path) -> dict[str, torch.Tensor]:
    vertex = PlyData.read(str(path))["vertex"].data
    rest = sorted((n for n in vertex.dtype.names if n.startswith("f_rest_")), key=lambda n: int(n.split("_")[-1]))

    def stack(names):
        return torch.tensor(np.stack([np.asarray(vertex[n], np.float32) for n in names], axis=-1), device=DEVICE)

    opacity = torch.sigmoid(stack(["opacity"])[:, 0])
    keep = opacity > MIN_OPACITY
    sh0 = stack(["f_dc_0", "f_dc_1", "f_dc_2"])[:, None]
    shn = stack(rest)
    shn = shn.reshape(len(shn), 3, -1).permute(0, 2, 1)
    return {
        "means": stack(["x", "y", "z"])[keep],
        "scales": torch.exp(stack(["scale_0", "scale_1", "scale_2"]))[keep],
        "quats": F.normalize(stack(["rot_0", "rot_1", "rot_2", "rot_3"]), dim=-1)[keep],
        "opacities": opacity[keep],
        "colors": torch.cat([sh0, shn], dim=1)[keep],
    }


@torch.no_grad()
def render_rgbd(splats, viewmat: torch.Tensor, K: torch.Tensor):
    output, alpha, _ = rasterization(
        splats["means"], splats["quats"], splats["scales"], splats["opacities"], splats["colors"],
        viewmat[None], K[None], RENDER_SIZE, RENDER_SIZE, sh_degree=3,
        near_plane=0.02, far_plane=100.0, packed=False, render_mode="RGB+ED",
    )
    return output[0, ..., :3].clamp(0, 1), output[0, ..., 3], alpha[0, ..., 0]


def base_mask(run: Path, name: str, masks: str = "masks") -> torch.Tensor:
    mask = cv2.imread(str(run / masks / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(name)
    mask = cv2.resize(mask, (RENDER_SIZE, RENDER_SIZE), interpolation=cv2.INTER_NEAREST)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    return torch.from_numpy(mask > 0).to(DEVICE)


def clean_depth(depth: torch.Tensor, alpha: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Return a boolean map of depth pixels that are opaque, in range and away from edges."""
    d = depth[None, None]
    spread = F.max_pool2d(d, 5, 1, 2) + F.max_pool2d(-d, 5, 1, 2)
    smooth = spread[0, 0] < 0.04 * depth + 0.02
    return mask & smooth & (alpha > MIN_ALPHA) & (depth > MIN_DEPTH_M) & (depth < MAX_DEPTH_M)


def pick_neighbors(views) -> list[list[int]]:
    rotations = np.array([v.viewmat[:3, :3] for v in views])
    centers = np.array([-v.viewmat[:3, :3].T @ v.viewmat[:3, 3] for v in views])
    forward = rotations[:, 2, :]
    frames = np.array([int(Path(v.name).stem) for v in views])
    min_cos = np.cos(np.deg2rad(MAX_NEIGHBOR_ANGLE_DEG))
    result = []
    for i in range(len(views)):
        distance = np.linalg.norm(centers - centers[i], axis=1)
        cosine = forward @ forward[i]
        candidates = np.flatnonzero((frames != frames[i]) & (cosine > min_cos) & (distance < MAX_NEIGHBOR_DISTANCE_M))
        score = np.abs(distance[candidates] - TARGET_BASELINE_M) + 0.3 * (1.0 - cosine[candidates])
        result.append(candidates[np.argsort(score)[:NEIGHBORS]].tolist())
    return result


@torch.no_grad()
def agreement(depth, viewmat, K, others, other_views, pixels) -> torch.Tensor:
    """Count how many neighbor views see the same surface at each pixel."""
    rays = torch.linalg.solve(K, pixels.reshape(-1, 3).T).T
    camera = rays * depth.reshape(-1, 1)
    world = (camera - viewmat[:3, 3]) @ viewmat[:3, :3]
    count = torch.zeros(RENDER_SIZE * RENDER_SIZE, device=DEVICE, dtype=torch.int16)
    for other, other_view in zip(others, other_views):
        R = torch.tensor(other_view.viewmat[:3, :3], dtype=torch.float32, device=DEVICE)
        t = torch.tensor(other_view.viewmat[:3, 3], dtype=torch.float32, device=DEVICE)
        points = world @ R.T + t
        z = points[:, 2].clamp_min(1e-3)
        u = K[0, 0] * points[:, 0] / z + K[0, 2]
        v = K[1, 1] * points[:, 1] / z + K[1, 2]
        grid = torch.stack([2 * u / RENDER_SIZE - 1, 2 * v / RENDER_SIZE - 1], dim=-1)[None, None]
        sampled = F.grid_sample(other[None, None], grid, mode="nearest", padding_mode="zeros",
                                align_corners=False)[0, 0, 0]
        inside = (points[:, 2] > MIN_DEPTH_M) & (grid[0, 0].abs() < 1).all(dim=-1) & (sampled > 0)
        count += (inside & ((sampled - points[:, 2]).abs() < 0.015 * points[:, 2] + 0.01)).short()
    return count.reshape(RENDER_SIZE, RENDER_SIZE)


def run(run_dir: Path, voxel_m: float, min_component: int, masks: str = "masks") -> None:
    started = time.time()
    model = pycolmap.Reconstruction(run_dir / "sfm" / "metric")
    train, test, *_ = load_views(run_dir, model, max_blur=3.0, test_every=8)
    views = train + test
    splats = load_splats(run_dir / "gs" / "lab.ply")
    print(f"views: {len(views)}, gaussians used for depth: {len(splats['means'])}", flush=True)

    scale = RENDER_SIZE / SOURCE_SIZE
    K = views[0].K.copy()
    K[:2] *= scale
    K_tensor = torch.tensor(K, dtype=torch.float32, device=DEVICE)

    depths = np.zeros((len(views), RENDER_SIZE, RENDER_SIZE), np.uint16)
    for index, view in enumerate(views):
        viewmat = torch.tensor(view.viewmat, dtype=torch.float32, device=DEVICE)
        _, depth, alpha = render_rgbd(splats, viewmat, K_tensor)
        valid = clean_depth(depth, alpha, base_mask(run_dir, view.name, masks))
        depths[index] = (depth * valid * 1000).round().clamp(0, 65535).cpu().numpy().astype(np.uint16)
        if (index + 1) % 250 == 0:
            print(f"depth {index + 1}/{len(views)} ({(time.time() - started) / 60:.1f} min)", flush=True)

    neighbors = pick_neighbors(views)
    print(f"median neighbors per view: {int(np.median([len(n) for n in neighbors]))}", flush=True)
    axis = torch.arange(RENDER_SIZE, device=DEVICE, dtype=torch.float32) + 0.5
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    pixels = torch.stack([xx, yy, torch.ones_like(xx)], dim=-1)

    # Open3D places pixel centers at integers, COLMAP and gsplat at half-integers.
    K_o3d = K.copy()
    K_o3d[:2, 2] -= 0.5
    device = o3c.Device("CPU:0")
    intrinsic = o3c.Tensor(K_o3d, o3c.float64)
    volume = o3d.t.geometry.VoxelBlockGrid(
        ("tsdf", "weight", "color"), (o3c.float32, o3c.float32, o3c.float32), ((1), (1), (3)),
        voxel_size=voxel_m, block_resolution=16, block_count=BLOCK_COUNT, device=device)
    kept_total, candidate_total, skipped = 0, 0, 0
    for index, view in enumerate(views):
        viewmat = torch.tensor(view.viewmat, dtype=torch.float32, device=DEVICE)
        color, _, _ = render_rgbd(splats, viewmat, K_tensor)
        depth = torch.from_numpy(depths[index].astype(np.float32)).to(DEVICE) / 1000.0
        others = [torch.from_numpy(depths[j].astype(np.float32)).to(DEVICE) / 1000.0 for j in neighbors[index]]
        count = agreement(depth, viewmat, K_tensor, others, [views[j] for j in neighbors[index]], pixels)
        keep = (depth > 0) & (count >= MIN_AGREEING)
        candidate_total += int((depth > 0).sum())
        kept_total += int(keep.sum())
        if int(keep.sum()) < MIN_FUSED_PIXELS:
            # Open3D aborts on a depth image that touches no voxel block (e.g. a view of bare ceiling).
            skipped += 1
            continue
        depth_image = o3d.t.geometry.Image(o3c.Tensor((depth * keep).cpu().numpy().astype(np.float32)))
        color_image = o3d.t.geometry.Image(o3c.Tensor(color.cpu().numpy().astype(np.float32)))
        extrinsic = o3c.Tensor(view.viewmat, o3c.float64)
        blocks = volume.compute_unique_block_coordinates(depth_image, intrinsic, extrinsic, 1.0, MAX_DEPTH_M,
                                                         TRUNCATION_VOXELS)
        volume.integrate(blocks, depth_image, color_image, intrinsic, intrinsic, extrinsic, 1.0, MAX_DEPTH_M,
                         TRUNCATION_VOXELS)
        if (index + 1) % 250 == 0:
            print(f"fused {index + 1}/{len(views)}, depth kept {kept_total / max(candidate_total, 1):.1%} "
                  f"({(time.time() - started) / 60:.1f} min)", flush=True)
    del depths, splats
    torch.cuda.empty_cache()

    mesh = volume.extract_triangle_mesh(weight_threshold=MIN_TSDF_WEIGHT).to_legacy()
    del volume
    raw_faces = len(mesh.triangles)
    clusters, counts, _ = mesh.cluster_connected_triangles()
    clusters, counts = np.asarray(clusters), np.asarray(counts)
    mesh.remove_triangles_by_mask(counts[clusters] < min_component)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()

    output = run_dir / "mesh"
    output.mkdir(exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(output / "fused.ply"), mesh):
        raise RuntimeError("could not write fused mesh")
    summary = {
        "views": len(views), "views_without_fused_depth": skipped, "voxel_m": voxel_m, "masks": masks,
        "depth_kept_fraction": kept_total / max(candidate_total, 1),
        "raw_faces": raw_faces, "faces": len(mesh.triangles), "vertices": len(mesh.vertices),
        "minutes": (time.time() - started) / 60,
    }
    (output / "fusion_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--voxel", type=float, default=0.015, help="TSDF voxel size in meters")
    parser.add_argument("--min-component", type=int, default=3000, help="drop mesh islands with fewer faces")
    parser.add_argument("--masks", default="masks", help="mask folder under the run")
    args = parser.parse_args()
    run(args.run, args.voxel, args.min_component, args.masks)


if __name__ == "__main__":
    main()
