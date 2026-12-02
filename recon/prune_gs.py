"""Prune and fine-tune an existing 3DGS checkpoint for lightweight interactive viewing.

New runs already prune during the final phase of recon.train_gs; this standalone script
handles existing checkpoints (such as older runs) or further reduces a model to a smaller
budget without rerunning full training.

    .venv/bin/python -m recon.prune_gs --run runs/lab_capture6 --out gs_light
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from gsplat.optimizers import SelectiveAdam
from torch.utils.data import DataLoader

from recon.train_gs import (
    DEVICE,
    FLOOR_DEPTH_WEIGHT,
    FLOOR_FREE_MARGIN_M,
    FLOOR_FREE_WEIGHT,
    FLOOR_MIN_PIXELS,
    MAX_ANISOTROPY,
    MAX_TARGET_GAUSSIANS,
    MIN_TARGET_GAUSSIANS,
    SH_DEGREE,
    SURFACE_VOXEL_M,
    View,
    ViewDataset,
    auto_or_int,
    count_voxels,
    evaluate,
    export,
    load_views,
    masked_loss,
    pixel_rays,
    plane_depth,
    plane_setup,
    prune_gaussians,
    render,
    render_alpha,
)

EXPOSURE_FIT_SIZE = 400


@torch.no_grad()
def fit_exposures(params: dict, run: Path, views: list[View], n_exposures: int, masks: str):
    """Estimate per-(frame, lens) exposure gain and offset for legacy checkpoints without them."""
    gain = torch.zeros(n_exposures, 3, device=DEVICE)
    offset = torch.zeros(n_exposures, 3, device=DEVICE)
    chosen: dict[int, View] = {}
    for v in views:
        if v.exposure_id not in chosen or "_center/" in v.name:
            chosen[v.exposure_id] = v

    reg = 2e-3
    for exp_id, view in chosen.items():
        img_bgr = cv2.imread(str(run / "images" / view.name))
        mask_gray = cv2.imread(str(run / masks / f"{view.name}.png"), cv2.IMREAD_GRAYSCALE)
        if img_bgr is None or mask_gray is None:
            continue
        h, w = img_bgr.shape[:2]
        scale = EXPOSURE_FIT_SIZE / w
        sh, sw = int(round(h * scale)), EXPOSURE_FIT_SIZE
        gt = torch.from_numpy(cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)[..., ::-1].copy())
        gt = gt.to(DEVICE, dtype=torch.float32) / 255.0
        mask = torch.from_numpy(
            cv2.resize(mask_gray, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        ).to(DEVICE)
        if int(mask.sum()) < 500:
            continue
        viewmat = torch.tensor(view.viewmat, dtype=torch.float32, device=DEVICE)
        K = torch.tensor(view.K, dtype=torch.float32, device=DEVICE)
        K[:2] *= scale
        pred, _ = render(params, viewmat, K, sw, sh, SH_DEGREE)
        for c in range(3):
            x = pred[..., c][mask]
            r = gt[..., c][mask] - x
            a00 = (x * x).mean() + reg
            a01 = x.mean()
            a11 = 1.0 + reg
            rhs0 = (x * r).mean()
            rhs1 = r.mean()
            det = a00 * a11 - a01 * a01
            da = (a11 * rhs0 - a01 * rhs1) / det
            b = (a00 * rhs1 - a01 * rhs0) / det
            gain[exp_id, c] = torch.log((1.0 + da).clamp(0.5, 2.0))
            offset[exp_id, c] = b.clamp(-0.3, 0.3)
    return gain, offset


def prune_and_finetune(args: argparse.Namespace) -> None:
    torch.manual_seed(0)
    model = pycolmap.Reconstruction(args.run / "sfm" / args.model)
    masks_folder = args.masks or ("masks_gs" if (args.run / "masks_gs").exists() else "masks")
    train_views, test_views, n_exposures, n_keyframes, n_usable = load_views(
        args.run, model, args.max_blur, args.test_every
    )
    print(f"keyframes: {n_keyframes}, usable: {n_usable}, train views: {len(train_views)}, "
          f"test views: {len(test_views)}, masks: {masks_folder}", flush=True)

    floor_folder = args.floor if args.floor is not None else ("floor" if (args.run / "floor" / "summary.json").exists() else None)
    ceil_folder = args.ceiling if args.ceiling is not None else ("ceiling" if (args.run / "ceiling" / "summary.json").exists() else None)
    folders = {"floor": floor_folder, "ceiling": ceil_folder}
    planes = {name: plane for name in folders if (plane := plane_setup(args.run, name, folders[name])) is not None}
    print(f"plane constraints: {', '.join(planes) or 'none'}", flush=True)

    ckpt_path = args.run / args.src / "checkpoint.pt"
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    raw_state = ckpt["params"]
    print(f"loaded {ckpt_path}: {len(raw_state['means'])} gaussians", flush=True)

    if "gain" in ckpt and "offset" in ckpt and len(ckpt["gain"]) == n_exposures:
        init_gain = ckpt["gain"].to(DEVICE, dtype=torch.float32)
        init_offset = ckpt["offset"].to(DEVICE, dtype=torch.float32)
        print("reused saved lens exposures from checkpoint", flush=True)
    else:
        t0 = time.time()
        valid_raw = torch.sigmoid(raw_state["opacities"]) > 0.01
        unpruned = {k: v[valid_raw] for k, v in raw_state.items()}
        init_gain, init_offset = fit_exposures(unpruned, args.run, train_views, n_exposures, masks_folder)
        print(f"fitted {n_exposures} lens exposures on unpruned model in {time.time() - t0:.1f}s", flush=True)
        del unpruned

    if args.target is None:
        op_mask = torch.sigmoid(raw_state["opacities"]) > args.min_opacity
        est = int(round(count_voxels(raw_state["means"][op_mask].detach().cpu().numpy(), SURFACE_VOXEL_M) * 1.7))
        target = int(np.clip(est, MIN_TARGET_GAUSSIANS, MAX_TARGET_GAUSSIANS))
        print(f"auto target from metric checkpoint occupancy: {target} gaussians", flush=True)
    else:
        target = args.target
    steps = int(np.clip(round(len(train_views) * 0.8, -2), 3_000, 10_000)) if args.steps is None else args.steps

    params = prune_gaussians(raw_state, args.run, train_views, masks_folder,
                             args.min_opacity, target, stride=args.score_stride)
    del raw_state, ckpt
    torch.cuda.empty_cache()

    output = args.run / args.out
    output.mkdir(parents=True, exist_ok=True)
    pre_metrics = evaluate(params, args.run, test_views, None, masks_folder)
    print(f"before fine-tune ({len(params['means'])} gaussians): "
          f"PSNR={pre_metrics['psnr']:.2f} SSIM={pre_metrics['ssim']:.4f}", flush=True)

    if steps > 0:
        centers = np.array([-v.viewmat[:3, :3].T @ v.viewmat[:3, 3] for v in train_views])
        scene_scale = 1.1 * float(np.linalg.norm(centers - centers.mean(0), axis=1).max())
        rates = {"means": 1.6e-5 * scene_scale, "scales": 2.5e-3, "quats": 5e-4,
                 "opacities": 2.5e-2, "sh0": 1.5e-3, "shN": 1.5e-3 / 20}
        optimizers = {k: SelectiveAdam([{"params": [params[k]], "lr": lr}], eps=1e-15, betas=(0.9, 0.999))
                      for k, lr in rates.items()}
        schedulers = {
            "means": torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], 0.1 ** (1.0 / steps)),
            "scales": torch.optim.lr_scheduler.ExponentialLR(optimizers["scales"], 0.25 ** (1.0 / steps)),
        }
        gain = torch.nn.Parameter(init_gain)
        offset = torch.nn.Parameter(init_offset)
        exposure_optimizer = torch.optim.Adam([gain, offset], lr=5e-4)

        viewmats = torch.tensor(np.array([v.viewmat for v in train_views]), dtype=torch.float32, device=DEVICE)
        Ks = torch.tensor(np.array([v.K for v in train_views]), dtype=torch.float32, device=DEVICE)
        exposures = torch.tensor([v.exposure_id for v in train_views], device=DEVICE)
        dataset = ViewDataset(args.run, train_views, masks_folder, {name: folders[name] for name in planes})
        loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=6,
                            persistent_workers=True, pin_memory=True, prefetch_factor=2)
        batches = iter(loader)
        rays = None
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
            height, width = gt.shape[:2]

            if not planes:
                pred, info = render(params, viewmats[index], Ks[index], width, height, SH_DEGREE)
            else:
                image, _, info = render(params, viewmats[index], Ks[index], width, height, SH_DEGREE, mode="RGB+ED")
                pred, depth = image[..., :3], image[..., 3]

            exposure = exposures[index]
            pred = pred * torch.exp(gain[exposure]) + offset[exposure]
            loss = masked_loss(pred, gt, mask)
            scales = torch.exp(params["scales"])
            loss = loss + 0.01 * F.relu(scales.max(-1).values / scales.min(-1).values - MAX_ANISOTROPY).mean()
            loss = loss + 1e-3 * (gain[exposure].square().mean() + offset[exposure].square().mean())

            for name, (normal, plane_offset) in planes.items():
                small = batch[name][0].to(DEVICE, non_blocking=True)
                if int(small.sum()) < FLOOR_MIN_PIXELS:
                    continue
                factor = height // small.shape[0]
                if rays is None:
                    rays = pixel_rays(Ks[0], width, height)
                full = small.repeat_interleave(factor, 0).repeat_interleave(factor, 1)
                target_d, _, _ = plane_depth(viewmats[index], rays, normal, plane_offset)
                selected = full & torch.isfinite(target_d)
                depth_loss = (torch.abs(depth[selected] - target_d[selected]) / target_d[selected]).mean()
                with torch.no_grad():
                    room_side = params["means"] @ normal - plane_offset > FLOOR_FREE_MARGIN_M
                small_K = Ks[index].clone()
                small_K[:2] /= factor
                alpha = render_alpha(params, room_side, viewmats[index], small_K, width // factor, height // factor)
                free_loss = alpha[small].mean()
                loss = loss + FLOOR_DEPTH_WEIGHT * depth_loss + FLOOR_FREE_WEIGHT * free_loss

            loss.backward()
            visible = (info["radii"] > 0).all(-1).any(0)
            for optimizer in optimizers.values():
                optimizer.step(visible)
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers.values():
                scheduler.step()
            exposure_optimizer.step()
            exposure_optimizer.zero_grad(set_to_none=True)

            done = step + 1
            if done % 500 == 0 or done == steps:
                elapsed = time.time() - started
                print(f"finetune {done}/{steps} loss={loss.item():.4f} "
                      f"elapsed={elapsed:.1f}s eta={(steps - done) * elapsed / done:.0f}s", flush=True)
    else:
        gain, offset = init_gain, init_offset

    kept = export(params, output, min_opacity=args.min_opacity)
    with torch.no_grad():
        keep_mask = torch.sigmoid(params["opacities"]) > args.min_opacity
        final_params = {k: v.detach()[keep_mask] for k, v in params.items()}
    post_metrics = evaluate(final_params, args.run, test_views, output / "renders", masks_folder)
    summary = {
        "source": args.src,
        "min_opacity": args.min_opacity,
        "target_gaussians": target,
        "gaussians": kept,
        "steps": steps,
        "pre_finetune_psnr": pre_metrics["psnr"],
        "pre_finetune_ssim": pre_metrics["ssim"],
        "psnr": post_metrics["psnr"],
        "ssim": post_metrics["ssim"],
        "views": post_metrics["views"],
        "pruned": True,
    }
    (output / "metrics.json").write_text(json.dumps([summary], indent=1))
    torch.save({"step": steps, "params": {k: v.cpu() for k, v in final_params.items()},
                "gain": gain.detach().cpu(), "offset": offset.detach().cpu()},
               output / "checkpoint.pt")
    print(f"exported {kept} gaussians to {output}: PSNR={post_metrics['psnr']:.2f} SSIM={post_metrics['ssim']:.4f}",
          flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", default="metric", help="reconstruction folder under sfm/")
    parser.add_argument("--src", default="gs", help="source model folder under the run (with checkpoint.pt)")
    parser.add_argument("--out", default="gs_light", help="output folder under the run")
    parser.add_argument("--masks", default=None, help="mask folder under the run (default: masks_gs if present)")
    parser.add_argument("--floor", default=None, help="floor mask folder under the run")
    parser.add_argument("--ceiling", default=None, help="ceiling mask folder under the run")
    parser.add_argument("--min-opacity", type=float, default=0.05,
                        help="drop Gaussians with sigmoid(opacity) <= this threshold before and after fine-tuning")
    parser.add_argument("--target", type=auto_or_int, default=None,
                        help="target Gaussian count ('auto' scales by metric surface area, 0 disables)")
    parser.add_argument("--score-stride", type=int, default=2,
                        help="stride over training views when accumulating blending-weight importance")
    parser.add_argument("--steps", type=auto_or_int, default=None,
                        help="fine-tuning steps after pruning ('auto' scales with view count, 3k-10k)")
    parser.add_argument("--max-blur", type=float, default=3.0)
    parser.add_argument("--test-every", type=int, default=8)
    prune_and_finetune(parser.parse_args())


if __name__ == "__main__":
    main()
