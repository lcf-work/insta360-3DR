"""Training variants for closing the gap to the free gaussian model (see experiments/quality.py).

The loop is recon.train_gs's (same data, masks, exposure model, loss, held-out split and floor
constraint), with switches for what free gaussian may do differently:
  --init sfm | ply:<path>[:sim3]   SfM points (+ random fill), or a dense point cloud. ":sim3" maps a
                                    free gaussian file into our frame with its fitted Sim3.
  --init-points N                   voxel-downsample a dense cloud to about N points
  --max-gaussians N                 Gaussian budget
  --strategy default | mcmc         gsplat's densification (as now), or MCMC with its opacity/scale regularizers
  --floor <folder>                  the floor constraint of the new pipeline (needs <run>/<folder>)

    python -m experiments.quality_train --run runs/lab_015_v2 --name cap5m --max-gaussians 5000000
Writes runs/lab_015_quality/<name>/checkpoint.pt, metrics.json and train.json.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from gsplat import DefaultStrategy, MCMCStrategy
from gsplat.optimizers import SelectiveAdam
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader

from recon.train_gs import (DEVICE, EXPOSURE_START_STEP, FLOOR_DEPTH_WEIGHT, FLOOR_FREE_MARGIN_M, FLOOR_FREE_WEIGHT,
                            FLOOR_LOSS_START, FLOOR_MIN_PIXELS, MAX_ANISOTROPY, SH_DEGREE, ViewDataset, evaluate,
                            floor_setup, init_gaussians, load_views, masked_loss, pixel_rays, plane_depth, render,
                            render_alpha)

OUT = Path("runs/lab_015_quality")
SIM3 = OUT / "free_gaussian_sim3.npz"


def read_colmap_depth(path: Path) -> np.ndarray | None:
    """A COLMAP .bin depth map (text header 'w&h&c&', then column-major float32)."""
    if not path.exists():
        return None
    with path.open("rb") as stream:
        header = b""
        while header.count(b"&") < 3:
            header += stream.read(1)
        width, height, channels = (int(v) for v in header.decode().split("&")[:3])
        data = np.fromfile(stream, np.float32)
    return data.reshape((width, height, channels), order="F").transpose(1, 0, 2)[..., 0]


class DepthViewDataset(ViewDataset):
    """recon.train_gs's dataset plus the MVS geometric depth map of each view (0 where unknown)."""

    def __init__(self, run: Path, views, masks: str, floor: str | None, depth_dir: Path | None):
        super().__init__(run, views, masks, floor)
        self.depth_dir = depth_dir

    def __getitem__(self, index: int) -> dict:
        item = super().__getitem__(index)
        if self.depth_dir is not None:
            name = self.views[index].name
            depth = read_colmap_depth(self.depth_dir / f"{name}.geometric.bin")
            if depth is None:  # the MVS fast mode (recon/mvs.py) only writes photometric maps
                depth = read_colmap_depth(self.depth_dir / f"{name}.photometric.bin")
            item["depth"] = torch.from_numpy(depth if depth is not None else np.zeros((800, 800), np.float32))
        return item


def read_points(spec: str) -> tuple[np.ndarray, np.ndarray]:
    """xyz and rgb (0..1) of a PLY point cloud, optionally mapped with the free gaussian Sim3."""
    import open3d as o3d

    path, _, transform = spec.partition(":")
    cloud = o3d.io.read_point_cloud(path)
    xyz, rgb = np.asarray(cloud.points), np.asarray(cloud.colors)
    if transform == "sim3":
        sim3 = np.load(SIM3)
        xyz = float(sim3["s"]) * xyz @ sim3["R"].T + sim3["t"]
    if len(rgb) != len(xyz):
        rgb = np.full_like(xyz, 0.5)
    return xyz, rgb


def voxel_downsample(xyz: np.ndarray, rgb: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep one point per voxel, with the voxel size searched so that about `target` points remain."""
    if len(xyz) <= target:
        return xyz, rgb
    shifted = xyz - xyz.min(axis=0)

    def first_per_voxel(size: float) -> np.ndarray:
        cells = np.floor(shifted / size).astype(np.int64)  # < 2^21 per axis for rooms under 200 m at 0.1 mm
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
    print(f"voxel downsample: {len(xyz)} -> {len(first)} points at {high * 1000:.1f} mm", flush=True)
    return xyz[first], rgb[first]


def init_from_points(xyz: np.ndarray, rgb: np.ndarray, opacity: float) -> torch.nn.ParameterDict:
    distances, _ = cKDTree(xyz).query(xyz, k=4, workers=-1)
    spacing = np.clip(distances[:, 1:].mean(axis=1), 1e-4, 0.5)
    n = len(xyz)
    tensors = {
        "means": torch.tensor(xyz, dtype=torch.float32),
        "scales": torch.log(torch.tensor(spacing, dtype=torch.float32)).unsqueeze(-1).repeat(1, 3),
        "quats": F.normalize(torch.randn(n, 4), dim=-1),
        "opacities": torch.logit(torch.full((n,), opacity)),
        "sh0": ((torch.tensor(rgb, dtype=torch.float32) - 0.5) / 0.28209479).unsqueeze(1),
        "shN": torch.zeros(n, (SH_DEGREE + 1) ** 2 - 1, 3),
    }
    return torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(DEVICE)) for k, v in tensors.items()})


@torch.no_grad()
def diagnose(step: int, params, loss, rgb_loss: float, scene_scale: float, center: torch.Tensor) -> None:
    """One line of model statistics, for finding where a run goes wrong."""
    opacity = torch.sigmoid(params["opacities"].flatten())
    size = torch.exp(params["scales"]).max(-1).values
    far = (params["means"] - center).norm(dim=-1) > 3 * scene_scale
    q = torch.quantile(size[torch.randperm(len(size), device=size.device)[:200_000]], torch.tensor([0.5, 0.99], device=size.device))
    print(f"diag {step}: loss {loss.item():.4f} rgb_avg {rgb_loss:.4f} n {len(opacity)} "
          f"dead {(opacity <= 0.005).float().mean().item():.3f} opa_mean {opacity.mean().item():.3f} "
          f"opa>0.5 {(opacity > 0.5).float().mean().item():.3f} size_p50 {q[0].item()*1000:.1f}mm "
          f"size_p99 {q[1].item()*1000:.0f}mm size>0.3m {(size > 0.3).sum().item()} far {far.sum().item()}", flush=True)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
    model = pycolmap.Reconstruction(args.run / "sfm" / "metric")
    train_views, test_views, n_exposures, _, _ = load_views(args.run, model, args.max_blur, args.test_every)
    floor_plane = floor_setup(args.run, args.floor)
    centers = np.array([-v.viewmat[:3, :3].T @ v.viewmat[:3, 3] for v in train_views])
    scene_scale = 1.1 * float(np.linalg.norm(centers - centers.mean(0), axis=1).max())

    mcmc = args.strategy == "mcmc"
    init_opacity = args.init_opacity or (0.5 if mcmc else 0.1)
    if args.init == "sfm":
        params = init_gaussians(model)
        if mcmc:
            with torch.no_grad():
                params["opacities"].fill_(math.log(init_opacity / (1 - init_opacity)))
    else:
        xyz, rgb = read_points(args.init.removeprefix("ply:"))
        if args.init_points:
            xyz, rgb = voxel_downsample(xyz, rgb, args.init_points)
        params = init_from_points(xyz, rgb, init_opacity)
    print(f"{args.name}: {len(train_views)} train views, init {args.init} -> {len(params['means'])} gaussians, "
          f"strategy {args.strategy}, budget {args.max_gaussians}, floor {'on' if floor_plane else 'off'}", flush=True)

    rates = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
             "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    # With --visible-adam only the Gaussians seen in the current view are updated. Without it, a Gaussian
    # outside the view still gets the (tiny, one-signed) MCMC regularizer gradient, which Adam rescales to a
    # full step: with 2230 views each Gaussian is out of view ~90% of the time, so its opacity is pulled to
    # zero, MCMC's position noise then acts on nearly all Gaussians and they drift out of the room.
    if args.visible_adam:
        optimizers = {k: SelectiveAdam([{"params": [params[k]], "lr": lr}], eps=1e-15, betas=(0.9, 0.999))
                      for k, lr in rates.items()}
    else:
        optimizers = {k: torch.optim.Adam([params[k]], lr=lr, eps=1e-15) for k, lr in rates.items()}
    means_decay = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], 0.01 ** (1.0 / args.steps))
    gain = torch.nn.Parameter(torch.zeros(n_exposures, 3, device=DEVICE))
    offset = torch.nn.Parameter(torch.zeros(n_exposures, 3, device=DEVICE))
    exposure_optimizer = torch.optim.Adam([gain, offset], lr=1e-3)

    if mcmc:
        strategy = MCMCStrategy(cap_max=args.max_gaussians, noise_lr=args.noise_lr,
                                refine_stop_iter=min(25_000, int(args.steps * 0.83)))
    else:
        strategy = DefaultStrategy(refine_stop_iter=min(15_000, args.steps // 2), absgrad=args.absgrad,
                                   grow_grad2d=args.grow_grad2d, verbose=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state() if mcmc else strategy.initialize_state(scene_scale=scene_scale)

    viewmats = torch.tensor(np.array([v.viewmat for v in train_views]), dtype=torch.float32, device=DEVICE)
    Ks = torch.tensor(np.array([v.K for v in train_views]), dtype=torch.float32, device=DEVICE)
    exposures = torch.tensor([v.exposure_id for v in train_views], device=DEVICE)
    depth_dir = args.run / "mvs" / "stereo" / "depth_maps" if args.depth_weight > 0 else None
    loader = DataLoader(DepthViewDataset(args.run, train_views, args.masks, args.floor if floor_plane else None,
                                         depth_dir),
                        batch_size=1, shuffle=True, num_workers=6, persistent_workers=True, pin_memory=True,
                        prefetch_factor=2)
    need_depth = floor_plane is not None or depth_dir is not None
    batches = iter(loader)
    rays, history, started = None, [], time.time()
    centers_mean = torch.tensor(centers.mean(0), dtype=torch.float32, device=DEVICE)
    recent_rgb: list[float] = []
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
        if not need_depth:
            pred, info = render(params, viewmats[index], Ks[index], width, height, sh_degree)
        else:
            image, _, info = render(params, viewmats[index], Ks[index], width, height, sh_degree, mode="RGB+ED")
            pred, depth = image[..., :3], image[..., 3]
        exposure = exposures[index]
        pred = pred * torch.exp(gain[exposure]) + offset[exposure]
        loss = masked_loss(pred, gt, mask)
        if args.diag_every:
            recent_rgb.append(loss.item())
        scales = torch.exp(params["scales"])
        loss = loss + 0.01 * F.relu(scales.max(-1).values / scales.min(-1).values - MAX_ANISOTROPY).mean()
        loss = loss + 1e-3 * (gain[exposure].square().mean() + offset[exposure].square().mean())
        if mcmc:
            loss = loss + 0.01 * torch.sigmoid(params["opacities"]).mean() + 0.01 * scales.mean()
        if depth_dir is not None:
            mvs = batch["depth"][0].to(DEVICE, non_blocking=True)
            factor = height // mvs.shape[0]
            mvs = mvs.repeat_interleave(factor, 0).repeat_interleave(factor, 1)
            valid = (mvs > 0) & mask
            if int(valid.sum()) > 1000:
                weight = args.depth_weight * (1.0 if step < args.steps // 2 else 0.5 * (1 + math.cos(
                    math.pi * (step - args.steps // 2) / (args.steps - args.steps // 2))))
                loss = loss + weight * (torch.abs(depth[valid] - mvs[valid]) / mvs[valid]).mean()
        if floor_plane is not None and step >= FLOOR_LOSS_START:
            floor_small = batch["floor"][0].to(DEVICE, non_blocking=True)
            if int(floor_small.sum()) >= FLOOR_MIN_PIXELS:
                normal, plane_offset = floor_plane
                factor = height // floor_small.shape[0]
                if rays is None:
                    rays = pixel_rays(Ks[0], width, height)
                floor_full = floor_small.repeat_interleave(factor, 0).repeat_interleave(factor, 1)
                target, _, _ = plane_depth(viewmats[index], rays, normal, plane_offset)
                selected = floor_full & torch.isfinite(target)
                depth_loss = (torch.abs(depth[selected] - target[selected]) / target[selected]).mean()
                with torch.no_grad():
                    above = params["means"] @ normal - plane_offset > FLOOR_FREE_MARGIN_M
                small_K = Ks[index].clone()
                small_K[:2] /= factor
                alpha_above = render_alpha(params, above, viewmats[index], small_K, width // factor, height // factor)
                loss = loss + FLOOR_DEPTH_WEIGHT * depth_loss + FLOOR_FREE_WEIGHT * alpha_above[floor_small].mean()
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"loss became non-finite at step {step}")

        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss.backward()
        visible = (info["radii"] > 0).all(-1).any(0) if args.visible_adam else None
        for optimizer in optimizers.values():
            optimizer.step(visible) if args.visible_adam else optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if step >= EXPOSURE_START_STEP:
            exposure_optimizer.step()
        exposure_optimizer.zero_grad(set_to_none=True)
        if mcmc:
            strategy.step_post_backward(params, optimizers, state, step, info, lr=means_decay.get_last_lr()[0])
        else:
            strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
            if len(params["means"]) >= args.max_gaussians and strategy.refine_stop_iter > step:
                strategy.refine_stop_iter = step
                print(f"step {step}: reached {len(params['means'])} gaussians, densification stopped", flush=True)
        means_decay.step()
        if args.diag_every and step % args.diag_every == 0:
            diagnose(step, params, loss, float(np.mean(recent_rgb[-args.diag_every:] or [0.0])), scene_scale, centers_mean)
        done = step + 1
        if done % 500 == 0:
            elapsed = time.time() - started
            print(f"step {done}/{args.steps} loss={loss.item():.4f} gaussians={len(params['means'])} "
                  f"vram={torch.cuda.max_memory_allocated() / 2**30:.1f}GB "
                  f"eta={(args.steps - done) * elapsed / done / 60:.0f}min", flush=True)
        if done % args.eval_every == 0 or done == args.steps:
            metrics = evaluate(params, args.run, test_views, None, args.masks)
            metrics.update(step=done, gaussians=len(params["means"]), minutes=(time.time() - started) / 60)
            history.append(metrics)
            (out / "metrics.json").write_text(json.dumps(history, indent=1))
            print(f"eval step {done}: PSNR={metrics['psnr']:.2f} SSIM={metrics['ssim']:.4f}", flush=True)
    if not args.no_save:
        torch.save({"step": args.steps, "params": {k: v.detach().cpu() for k, v in params.items()}}, out / "checkpoint.pt")
    (out / "train.json").write_text(json.dumps({"gaussians": len(params["means"]), "minutes": (time.time() - started) / 60,
                                                "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30}, indent=1))
    print(f"{args.name}: done in {(time.time() - started) / 60:.1f} min, {len(params['means'])} gaussians", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=Path("runs/lab_015_v2"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--init", default="sfm")
    parser.add_argument("--init-points", type=int, default=0)
    parser.add_argument("--max-gaussians", type=int, default=3_500_000)
    parser.add_argument("--strategy", choices=["default", "mcmc"], default="default")
    parser.add_argument("--absgrad", action="store_true")
    parser.add_argument("--grow-grad2d", type=float, default=0.0002)
    parser.add_argument("--floor", default=None)
    parser.add_argument("--depth-weight", type=float, default=0.0,
                        help="weight of an MVS depth loss (<run>/mvs geometric depth maps), 0 = off")
    parser.add_argument("--masks", default="masks")
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--max-blur", type=float, default=3.0)
    parser.add_argument("--test-every", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--diag-every", type=int, default=0, help="print model statistics every N steps")
    parser.add_argument("--visible-adam", action="store_true", help="update only Gaussians visible in the view")
    parser.add_argument("--noise-lr", type=float, default=5e5, help="MCMC position noise (gsplat default 5e5)")
    parser.add_argument("--init-opacity", type=float, default=0.0, help="0 = 0.5 for MCMC, 0.1 otherwise")
    parser.add_argument("--no-save", action="store_true", help="skip the checkpoint (for short diagnostic runs)")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
