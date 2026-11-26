"""Stage 5: train 3D Gaussian Splatting on the metric SfM model with gsplat.

Masked pixels never contribute to the loss. Each lens of each keyframe gets a small learned
color gain and offset, because the camera changes exposure and the two lenses differ.
Every 8th usable keyframe is held out, and those views are only used for evaluation.

With --floor, pixels that see the floor (from recon.floor) get two extra losses: the rendered
depth must match the floor plane, and Gaussians centred above the floor must not cover them.
Without it the floor is only seen from above, and from a low camera it turns into white haze.
--ceiling does the same for pixels that see the ceiling (from recon.ceiling), with "above" meaning on
the room side: untextured and seen only from below, the ceiling otherwise renders tens of cm too low.

With --init mvs/fused.ply the Gaussians start on the dense MVS point cloud (recon.mvs), thinned to
--init-points on a voxel grid, instead of on the sparse SfM points. On capture3 015 this gave sharper
floor grain and +0.2 dB held-out PSNR, and together with --floor the least floor haze.

With --strategy mcmc, gsplat's MCMC strategy replaces clone/split/prune: the model is filled to exactly
--max-gaussians, Gaussians that fade out are moved to where opacity is high, and faint ones get a little
position noise. Two changes were needed for these captures. Only Gaussians visible in the current view
are updated (SelectiveAdam): with 2000+ views a Gaussian is out of view ~90% of the time, and plain Adam
turned MCMC's tiny opacity regularizer into full steps there, so every opacity sank, the noise (which
grows with size squared) hit all Gaussians and they drifted out of the room. The noise is also 10x below
gsplat's default. On 015 from the MVS start: 28.01 dB on 320 held-out views against 27.74 with the
default strategy, at the same floor haze and training time.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

# Must be set before CUDA starts. With a dense start the model holds up to 6 M Gaussians, and without
# expandable segments the allocator fragments enough to run out of memory on a 16 GB card.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from gsplat import DefaultStrategy, MCMCStrategy, export_splats, rasterization
from gsplat.optimizers import SelectiveAdam
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader, Dataset

DEVICE = "cuda"
SH_DEGREE = 3
NEAR_PLANE = 0.02
FAR_PLANE = 100.0
RANDOM_INIT_POINTS = 20_000
MAX_ANISOTROPY = 10.0
EXPOSURE_START_STEP = 1000
EVAL_VIEWS = 60

MCMC_NOISE_LR = 5e4  # gsplat's default 5e5 moved faint Gaussians tens of cm per step here
MCMC_REGULARIZER = 0.01  # weight of the mean opacity and the mean scale (gsplat's MCMC setting)

# Plane constraints (floor, ceiling): weights tuned on the floor and reused for the ceiling.
FLOOR_FREE_MARGIN_M = 0.04  # Gaussians centred further than this from the plane, room side, must not hide it
FLOOR_DEPTH_WEIGHT = 0.1
FLOOR_FREE_WEIGHT = 0.1
FLOOR_LOSS_START = 500
FLOOR_MIN_PIXELS = 200


@dataclass(frozen=True)
class View:
    name: str
    viewmat: np.ndarray
    K: np.ndarray
    exposure_id: int


class ViewDataset(Dataset):
    def __init__(self, run: Path, views: list[View], masks: str = "masks", planes: dict[str, str] | None = None):
        """`planes` maps a constraint name (floor, ceiling) to its mask folder under the run."""
        self.run, self.views, self.masks, self.planes = run, views, masks, planes or {}

    def __len__(self) -> int:
        return len(self.views)

    def __getitem__(self, index: int) -> dict:
        name = self.views[index].name
        image = cv2.imread(str(self.run / "images" / name))
        mask = cv2.imread(str(self.run / self.masks / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(name)
        item = {"image": torch.from_numpy(image[..., ::-1].copy()), "mask": torch.from_numpy(mask > 0),
                "index": index}
        for plane, folder in self.planes.items():
            pixels = cv2.imread(str(self.run / folder / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
            if pixels is None:
                raise FileNotFoundError(f"{folder}/{name}.png")
            item[plane] = torch.from_numpy(pixels > 0)
        return item


def load_views(run: Path, model: pycolmap.Reconstruction, max_blur: float, test_every: int):
    manifest = json.loads((run / "keyframes.json").read_text())
    sharp = [k["frame"] for k in manifest["keyframes"] if k["blur_px"] <= max_blur]
    registered = {int(Path(im.name).stem) for im in model.images.values() if im.has_pose}
    usable = [f for f in sharp if f in registered]
    test_frames = set(usable[::test_every])
    usable_set = set(usable)
    exposure_ids: dict[tuple[int, str], int] = {}
    train, test = [], []
    for image in sorted(model.images.values(), key=lambda im: im.name):
        frame = int(Path(image.name).stem)
        if not image.has_pose or frame not in usable_set:
            continue
        key = (frame, image.name[:5])
        exposure = exposure_ids.setdefault(key, len(exposure_ids))
        viewmat = np.eye(4)
        viewmat[:3, :4] = image.cam_from_world().matrix()
        view = View(image.name, viewmat, model.cameras[image.camera_id].calibration_matrix(), exposure)
        (test if frame in test_frames else train).append(view)
    return train, test, len(exposure_ids), len(manifest["keyframes"]), len(usable)


def init_gaussians(model: pycolmap.Reconstruction) -> torch.nn.ParameterDict:
    points = [p for p in model.points3D.values() if p.error < 2.0 and p.track.length() >= 3]
    xyz = np.array([p.xyz for p in points])
    rgb = np.array([p.color for p in points]) / 255.0

    # Blank walls and ceiling yield few SfM points, so seed the room volume sparsely as well.
    low, high = np.percentile(xyz, [1, 99], axis=0)
    rng = np.random.default_rng(0)
    xyz = np.vstack([xyz, rng.uniform(low, high, (RANDOM_INIT_POINTS, 3))])
    rgb = np.vstack([rgb, np.full((RANDOM_INIT_POINTS, 3), 0.5)])
    return gaussians_from_points(xyz, rgb, min_spacing=1e-3)


def voxel_downsample(xyz: np.ndarray, rgb: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Keep one point per voxel, with the voxel size searched so that about `target` points remain."""
    if len(xyz) <= target:
        return xyz, rgb, 0.0
    shifted = xyz - xyz.min(axis=0)

    def first_per_voxel(size: float) -> np.ndarray:
        cells = np.floor(shifted / size).astype(np.int64)  # < 2^21 cells per axis for rooms under 200 m
        keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
        return np.unique(keys, return_index=True)[1]

    low, high = 1e-4, 0.2
    for _ in range(18):
        size = math.sqrt(low * high)
        if len(first_per_voxel(size)) > target:
            low = size
        else:
            high = size
    first = first_per_voxel(high)
    return xyz[first], rgb[first], high


def init_from_point_cloud(path: Path, target: int) -> torch.nn.ParameterDict:
    import open3d as o3d

    cloud = o3d.io.read_point_cloud(str(path))
    xyz, rgb = np.asarray(cloud.points), np.asarray(cloud.colors)
    if len(xyz) == 0:
        raise ValueError(f"{path} has no points")
    if len(rgb) != len(xyz):
        rgb = np.full_like(xyz, 0.5)
    total = len(xyz)
    xyz, rgb, voxel = voxel_downsample(xyz, rgb, target)
    print(f"dense init: {total} points in {path.name}, {len(xyz)} kept on a {voxel * 1000:.1f} mm grid", flush=True)
    return gaussians_from_points(xyz, rgb, min_spacing=1e-4)


def gaussians_from_points(xyz: np.ndarray, rgb: np.ndarray, min_spacing: float) -> torch.nn.ParameterDict:
    """Isotropic Gaussians at the points, sized by the mean distance to the 3 nearest neighbours."""
    distances, _ = cKDTree(xyz).query(xyz, k=4, workers=-1)
    spacing = np.clip(distances[:, 1:].mean(axis=1), min_spacing, 0.5)
    n = len(xyz)
    quats = F.normalize(torch.randn(n, 4), dim=-1)
    tensors = {
        "means": torch.tensor(xyz, dtype=torch.float32),
        "scales": torch.log(torch.tensor(spacing, dtype=torch.float32)).unsqueeze(-1).repeat(1, 3),
        "quats": quats,
        "opacities": torch.logit(torch.full((n,), 0.1)),
        "sh0": ((torch.tensor(rgb, dtype=torch.float32) - 0.5) / 0.28209479).unsqueeze(1),
        "shN": torch.zeros(n, (SH_DEGREE + 1) ** 2 - 1, 3),
    }
    return torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(DEVICE)) for k, v in tensors.items()})


def render(params, viewmat: torch.Tensor, K: torch.Tensor, width: int, height: int, sh_degree: int,
           mode: str = "RGB"):
    colors = torch.cat([params["sh0"], params["shN"]], dim=1)
    image, alpha, info = rasterization(
        means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]), colors=colors,
        viewmats=viewmat[None], Ks=K[None], width=width, height=height, sh_degree=sh_degree,
        near_plane=NEAR_PLANE, far_plane=FAR_PLANE, packed=False, render_mode=mode,
    )
    if mode == "RGB":
        return image[0], info
    return image[0], alpha[0, ..., 0], info


def render_alpha(params, subset: torch.Tensor, viewmat: torch.Tensor, K: torch.Tensor, width: int, height: int):
    """Accumulated opacity of a subset of the Gaussians."""
    _, alpha, _ = rasterization(
        means=params["means"][subset], quats=params["quats"][subset], scales=torch.exp(params["scales"][subset]),
        opacities=torch.sigmoid(params["opacities"][subset]), colors=params["sh0"][subset],
        viewmats=viewmat[None], Ks=K[None], width=width, height=height, sh_degree=0,
        near_plane=NEAR_PLANE, far_plane=FAR_PLANE, packed=False, render_mode="RGB",
    )
    return alpha[0, ..., 0]


def pixel_rays(K: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Camera-frame rays with z = 1 through pixel centres (gsplat and COLMAP put them at +0.5)."""
    xs = (torch.arange(width, device=K.device) + 0.5 - K[0, 2]) / K[0, 0]
    ys = (torch.arange(height, device=K.device) + 0.5 - K[1, 2]) / K[1, 1]
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1)


def plane_depth(viewmat: torch.Tensor, rays: torch.Tensor, normal: torch.Tensor, offset: float):
    """Camera z-depth where each pixel's ray meets the plane normal . x = offset (inf if never).

    Also returns the camera centre and the world-frame rays, for computing heights above the plane.
    """
    R, t = viewmat[:3, :3], viewmat[:3, 3]
    center = -R.T @ t
    world = rays @ R
    denom = world @ normal
    depth = (offset - normal @ center) / denom
    hit = (denom < -1e-6) & (depth > 0)
    return torch.where(hit, depth, torch.full_like(depth, math.inf)), center, world


def ssim_map(a: torch.Tensor, b: torch.Tensor, window: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Per-pixel SSIM of two HWC images, averaged over channels."""
    coords = torch.arange(window, device=a.device, dtype=a.dtype) - window // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = (g[None] * g[:, None])[None, None].repeat(3, 1, 1, 1)
    x, y = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]

    def blur(t: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(t, [window // 2] * 4, mode="replicate"), kernel, groups=3)

    mx, my = blur(x), blur(y)
    vx, vy = blur(x * x) - mx * mx, blur(y * y) - my * my
    cov = blur(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    value = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return value[0].mean(dim=0)


def masked_loss(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask.float()
    denominator = weight.sum().clamp_min(1.0)
    l1 = (torch.abs(pred - gt).mean(dim=-1) * weight).sum() / denominator
    filled = gt * weight[..., None] + pred.detach() * (1.0 - weight[..., None])
    dssim = ((1.0 - ssim_map(pred, filled)) * weight).sum() / denominator
    return 0.8 * l1 + 0.2 * dssim


@torch.no_grad()
def evaluate(params, run: Path, views: list[View], out: Path | None, masks: str = "masks") -> dict:
    """Fit color on the left half of each held-out view and score the unseen right half."""
    picks = np.linspace(0, len(views) - 1, min(EVAL_VIEWS, len(views))).astype(int)
    dataset = ViewDataset(run, views, masks)
    psnrs, ssims = [], []
    for order, index in enumerate(picks):
        sample = dataset[int(index)]
        view = views[int(index)]
        gt = sample["image"].to(DEVICE).float() / 255.0
        mask = sample["mask"].to(DEVICE)
        height, width = gt.shape[:2]
        pred, _ = render(params, torch.tensor(view.viewmat, dtype=torch.float32, device=DEVICE),
                         torch.tensor(view.K, dtype=torch.float32, device=DEVICE), width, height, SH_DEGREE)
        left = mask.clone()
        left[:, width // 2 :] = False
        right = mask.clone()
        right[:, : width // 2] = False
        if left.sum() < 1000 or right.sum() < 1000:
            continue
        corrected = pred.clone()
        for c in range(3):
            x, y = pred[..., c][left], gt[..., c][left]
            design = torch.stack([x, torch.ones_like(x)], dim=1)
            solution = torch.linalg.lstsq(design, y[:, None]).solution[:, 0]
            corrected[..., c] = pred[..., c] * solution[0] + solution[1]
        corrected = corrected.clamp(0, 1)
        mse = ((corrected - gt) ** 2).mean(dim=-1)[right].mean()
        psnrs.append(float(-10.0 * torch.log10(mse)))
        filled = gt * mask[..., None] + corrected * (~mask)[..., None]
        ssims.append(float(ssim_map(corrected, filled)[right].mean()))
        if out is not None and order % 10 == 0:
            out.mkdir(parents=True, exist_ok=True)
            panel = torch.cat([gt, corrected], dim=1).cpu().numpy()
            cv2.imwrite(str(out / f"{order:03d}_{view.name.replace('/', '_')}"),
                        (panel[..., ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {"views": len(psnrs), "psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims))}


def export(params, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        # Filter by opacity only: a spatial crop would delete real content seen through open doors.
        keep = torch.sigmoid(params["opacities"]) > 0.01
        args = dict(
            means=params["means"][keep], scales=params["scales"][keep],
            quats=F.normalize(params["quats"][keep], dim=-1),
            opacities=params["opacities"][keep], sh0=params["sh0"][keep], shN=params["shN"][keep],
        )
        export_splats(**args, format="ply", save_to=str(out / "lab.ply"))
        export_splats(**args, format="ply_compressed", save_to=str(out / "lab.compressed.ply"))
    return int(keep.sum())


def plane_setup(run: Path, name: str, folder: str | None):
    """(normal, offset) of the floor or ceiling plane when its constraint is enabled, otherwise None.

    The normal points into the room, so normal . x - offset > 0 on the cameras' side, and plane_depth
    treats rays going towards the plane as hits.
    """
    if folder is None:
        return None
    summary = json.loads((run / folder / "summary.json").read_text())
    if not summary.get("enabled", False):
        print(f"{name} constraint disabled by {folder}/summary.json: {summary.get('reason')}", flush=True)
        return None
    plane = json.loads((run / "sfm" / "metric_checks.json").read_text())[name]
    sign = -1.0 if name == "ceiling" else 1.0  # stored normals point up
    return torch.tensor(plane["normal"], dtype=torch.float32, device=DEVICE) * sign, float(plane["offset"]) * sign


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(0)
    model = pycolmap.Reconstruction(args.run / "sfm" / args.model)
    train_views, test_views, n_exposures, n_keyframes, n_usable = load_views(
        args.run, model, args.max_blur, args.test_every)
    print(f"keyframes: {n_keyframes}, sharp and registered: {n_usable}, "
          f"train views: {len(train_views)}, test views: {len(test_views)}, masks: {args.masks}", flush=True)
    folders = {"floor": args.floor, "ceiling": args.ceiling}
    planes = {name: plane for name in folders if (plane := plane_setup(args.run, name, folders[name])) is not None}
    print(f"plane constraints: {', '.join(planes) or 'none'}", flush=True)

    centers = np.array([-v.viewmat[:3, :3].T @ v.viewmat[:3, 3] for v in train_views])
    scene_scale = 1.1 * float(np.linalg.norm(centers - centers.mean(0), axis=1).max())
    params = init_gaussians(model) if args.init == "sfm" else init_from_point_cloud(args.run / args.init,
                                                                                     args.init_points)
    print(f"initial gaussians: {len(params['means'])} from {args.init}, budget {args.max_gaussians}, "
          f"scene scale: {scene_scale:.2f} m", flush=True)

    rates = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
             "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    mcmc = args.strategy == "mcmc"
    if mcmc:  # update only the Gaussians seen in the current view, see the module docstring
        optimizers = {k: SelectiveAdam([{"params": [params[k]], "lr": lr}], eps=1e-15, betas=(0.9, 0.999))
                      for k, lr in rates.items()}
    else:
        optimizers = {k: torch.optim.Adam([params[k]], lr=lr, eps=1e-15) for k, lr in rates.items()}
    means_decay = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], 0.01 ** (1.0 / args.steps))
    gain = torch.nn.Parameter(torch.zeros(n_exposures, 3, device=DEVICE))
    offset = torch.nn.Parameter(torch.zeros(n_exposures, 3, device=DEVICE))
    exposure_optimizer = torch.optim.Adam([gain, offset], lr=1e-3)

    if mcmc:
        strategy = MCMCStrategy(cap_max=args.max_gaussians, noise_lr=MCMC_NOISE_LR,
                                refine_stop_iter=min(25_000, int(args.steps * 0.83)))
        strategy.check_sanity(params, optimizers)
        strategy_state = strategy.initialize_state()
    else:
        strategy = DefaultStrategy(refine_stop_iter=min(15_000, args.steps // 2), verbose=False)
        strategy.check_sanity(params, optimizers)
        strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    viewmats = torch.tensor(np.array([v.viewmat for v in train_views]), dtype=torch.float32, device=DEVICE)
    Ks = torch.tensor(np.array([v.K for v in train_views]), dtype=torch.float32, device=DEVICE)
    exposures = torch.tensor([v.exposure_id for v in train_views], device=DEVICE)
    dataset = ViewDataset(args.run, train_views, args.masks, {name: folders[name] for name in planes})
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=6,
                        persistent_workers=True, pin_memory=True, prefetch_factor=2)
    batches = iter(loader)
    rays = None

    output = args.run / args.out
    output.mkdir(exist_ok=True)
    history, plane_terms = [], {f"{name}_{term}": [] for name in planes for term in ("depth", "free")}
    started = time.time()
    for step in range(args.steps):
        try:
            batch = next(batches)
        except StopIteration:
            batches = iter(loader)
            batch = next(batches)
        index = int(batch["index"][0])
        gt = batch["image"][0].to(DEVICE, non_blocking=True).float() / 255.0
        mask = batch["mask"][0].to(DEVICE, non_blocking=True)
        height, width = gt.shape[:2]
        sh_degree = min(step // 1000, SH_DEGREE)

        if not planes:
            pred, info = render(params, viewmats[index], Ks[index], width, height, sh_degree)
        else:
            image, _, info = render(params, viewmats[index], Ks[index], width, height, sh_degree, mode="RGB+ED")
            pred, depth = image[..., :3], image[..., 3]
        exposure = exposures[index]
        pred = pred * torch.exp(gain[exposure]) + offset[exposure]
        loss = masked_loss(pred, gt, mask)
        scales = torch.exp(params["scales"])
        loss = loss + 0.01 * F.relu(scales.max(-1).values / scales.min(-1).values - MAX_ANISOTROPY).mean()
        loss = loss + 1e-3 * (gain[exposure].square().mean() + offset[exposure].square().mean())
        if mcmc:
            loss = loss + MCMC_REGULARIZER * (torch.sigmoid(params["opacities"]).mean() + scales.mean())

        for name, (normal, plane_offset) in planes.items():
            if step < FLOOR_LOSS_START:
                break
            small = batch[name][0].to(DEVICE, non_blocking=True)
            if int(small.sum()) < FLOOR_MIN_PIXELS:
                continue
            factor = height // small.shape[0]
            if rays is None:
                rays = pixel_rays(Ks[0], width, height)
            full = small.repeat_interleave(factor, 0).repeat_interleave(factor, 1)
            target, _, _ = plane_depth(viewmats[index], rays, normal, plane_offset)
            selected = full & torch.isfinite(target)
            depth_loss = (torch.abs(depth[selected] - target[selected]) / target[selected]).mean()
            with torch.no_grad():
                room_side = params["means"] @ normal - plane_offset > FLOOR_FREE_MARGIN_M
            small_K = Ks[index].clone()
            small_K[:2] /= factor
            alpha = render_alpha(params, room_side, viewmats[index], small_K, width // factor, height // factor)
            free_loss = alpha[small].mean()
            loss = loss + FLOOR_DEPTH_WEIGHT * depth_loss + FLOOR_FREE_WEIGHT * free_loss
            plane_terms[f"{name}_depth"].append(depth_loss.item())
            plane_terms[f"{name}_free"].append(free_loss.item())
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"loss became non-finite at step {step}")

        strategy.step_pre_backward(params, optimizers, strategy_state, step, info)
        loss.backward()
        visible = (info["radii"] > 0).all(-1).any(0) if mcmc else None  # Gaussians drawn in this view
        for optimizer in optimizers.values():
            optimizer.step(visible) if mcmc else optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if step >= EXPOSURE_START_STEP:
            exposure_optimizer.step()
        exposure_optimizer.zero_grad(set_to_none=True)
        if mcmc:
            strategy.step_post_backward(params, optimizers, strategy_state, step, info,
                                        lr=means_decay.get_last_lr()[0])
        else:
            strategy.step_post_backward(params, optimizers, strategy_state, step, info, packed=False)
        means_decay.step()

        count = len(params["means"])
        if not mcmc and count >= args.max_gaussians and strategy.refine_stop_iter > step:
            strategy.refine_stop_iter = step
            print(f"step {step}: reached {count} gaussians, densification stopped", flush=True)
        done = step + 1
        if done % 200 == 0:
            elapsed = time.time() - started
            extra = "".join(f" {key}={np.mean(values):.4f}" for key, values in plane_terms.items() if values)
            plane_terms = {key: [] for key in plane_terms}
            print(f"step {done}/{args.steps} loss={loss.item():.4f}{extra} gaussians={count} "
                  f"vram={torch.cuda.max_memory_allocated() / 2**30:.1f}GB "
                  f"eta={(args.steps - done) * elapsed / done / 60:.0f}min", flush=True)
        if done % args.eval_every == 0 or done == args.steps:
            metrics = evaluate(params, args.run, test_views, output / "renders" / f"step_{done:06d}", args.masks)
            metrics.update(step=done, gaussians=count, minutes=(time.time() - started) / 60,
                           masks=args.masks, floor_constraint="floor" in planes,
                           ceiling_constraint="ceiling" in planes, init=args.init,
                           strategy=args.strategy)
            history.append(metrics)
            (output / "metrics.json").write_text(json.dumps(history, indent=1))
            torch.save({"step": done, "params": {k: v.detach().cpu() for k, v in params.items()}},
                       output / "checkpoint.pt")
            print(f"eval step {done}: PSNR={metrics['psnr']:.2f} SSIM={metrics['ssim']:.4f} "
                  f"on {metrics['views']} held-out views", flush=True)

    kept = export(params, output)
    print(f"exported {kept} gaussians to {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", default="metric", help="reconstruction folder under sfm/")
    parser.add_argument("--out", default="gs", help="output folder under the run")
    parser.add_argument("--masks", default="masks", help="mask folder under the run")
    parser.add_argument("--floor", default=None, help="floor mask folder under the run (enables the floor constraint)")
    parser.add_argument("--ceiling", default=None,
                        help="ceiling mask folder under the run (enables the ceiling constraint)")
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--eval-every", type=int, default=5_000)
    parser.add_argument("--max-blur", type=float, default=3.0)
    parser.add_argument("--test-every", type=int, default=8)
    parser.add_argument("--max-gaussians", type=int, default=3_500_000)
    parser.add_argument("--init", default="sfm",
                        help="'sfm', or a dense point cloud under the run such as mvs/fused.ply")
    parser.add_argument("--strategy", choices=["default", "mcmc"], default="default",
                        help="gsplat densification: clone/split/prune, or MCMC filled to --max-gaussians")
    parser.add_argument("--init-points", type=int, default=4_500_000,
                        help="thin a dense point cloud to about this many points")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
