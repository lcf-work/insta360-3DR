"""Compare three ways of feeding the same capture to 3DGS.

Variants share the poses, keyframes, held-out frames, masks, step count and Gaussian limit:
  * pinhole1600        the existing baseline checkpoint (5 views per lens, 1600 px)
  * pinhole1600_seed1  the baseline retrained with another seed, which measures training noise
  * pinhole2060        5 views per lens at 2060 px
  * fisheye            whole lens images, trained with gsplat's fisheye camera

gsplat can only differentiate its plain equidistant fisheye (image radius = f * angle), so each
lens image is first resampled onto that grid at 20 px/deg, about the lens's own peak density.
The projection stops at 90 degrees off axis, so pixels are used up to 88 degrees.
Every model is scored on the same held-out pinhole views.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from gsplat import DefaultStrategy, rasterization
from torch.utils.data import DataLoader, Dataset

from recon.camera import default_views, lens_from_view, project_lens
from recon.extract import _extract_lens
from recon.insv import read_insv
from recon.train_gs import (DEVICE, EXPOSURE_START_STEP, FAR_PLANE, MAX_ANISOTROPY, NEAR_PLANE, SH_DEGREE,
                            View, init_gaussians, load_views, masked_loss, ssim_map)

VIDEO = Path("insta360/capture3/VID_20261123_152941_00_015.insv")
BASE = Path("runs/lab_015")
OUT = Path("runs/lab_015_view_compare")
BASE_SIZE = 1600
HIGH_SIZE = 2060
FISHEYE_SIZE = 3600
FISHEYE_FOCAL = 20.0 * 180.0 / math.pi  # 20 px/deg.
FISHEYE_MAX_THETA_DEG = 88.0
FISHEYE_CROP = HIGH_SIZE  # The same pixels per step as the 2060 px pinhole run.
MIN_CROP_KEPT = 0.2
MASK_WORK_SIZE = FISHEYE_SIZE // 2
STEPS = 30_000
MAX_GAUSSIANS = 3_500_000
MAX_BLUR = 3.0
TEST_EVERY = 8
JPEG_QUALITY = 95
VARIANTS = {
    "pinhole1600_seed1": {"seed": 1, "size": BASE_SIZE},
    "pinhole2060": {"seed": 0, "size": HIGH_SIZE},
    # First fisheye run: one crop per step around a random point of the lens circle, clamped to
    # the image. Those crops covered the lens centre about 3.6 times as often as the rim.
    "fisheye": {"seed": 0, "size": None, "windows": 0},
    # Two windows per step, placed so that every fisheye pixel is covered equally often.
    # FAILED (16.4 dB): the loss was divided by the kept pixels of each step, and about 3% of steps
    # keep under 1% of the mean, so those few pixels got 100x to 10^6x the usual weight.
    "fisheye_uniform": {"seed": 0, "size": None, "windows": 2},
    # The same windows, with the loss divided by the expected kept pixels per step instead.
    # FAILED (18.3 dB): gsplat scales screen gradients by width/2 and by the number of cameras, so
    # densification was 2.47x as eager as the baseline's. The cap was hit at step 6.1k (baseline
    # 14k), and tens of thousands of opaque Gaussians grew within 25 cm of the training cameras.
    "fisheye_uniform_v2": {"seed": 0, "size": None, "windows": 2, "fixed_norm": True},
    # v2 with the densification threshold raised so that it is as eager as the baseline's.
    # STOPPED at step 10.4k: densification matched the baseline, yet opaque Gaussians within 25 cm
    # of the cameras still grew from 654 to 12126. They form a ceiling-coloured dome around each camera.
    "fisheye_uniform_v3": {"seed": 0, "size": None, "windows": 2, "fixed_norm": True, "match_densify": True},
    # The first run's crops, with each pixel's loss weighted by 1 / (how often crops cover it), so
    # every kept pixel gets the same expected weight while each step still sees one whole crop.
    # Result: no dome (32 near-camera Gaussians), but -3.4 dB against pinhole1600, so the centre
    # bias was not what held the first fisheye run back.
    "fisheye_weighted": {"seed": 0, "size": None, "windows": 0, "coverage_weight": True},
}
MAX_COVERAGE_WEIGHT = 6.0


def video_data():
    with av.open(str(VIDEO)) as container:
        frames = container.streams.video[0].frames
    return read_insv(VIDEO, frames)


def fisheye_camera() -> dict:
    """Equidistant camera. The principal point uses gsplat's convention, with pixel centers at +0.5."""
    return {"f": FISHEYE_FOCAL, "cx": FISHEYE_SIZE / 2.0, "cy": FISHEYE_SIZE / 2.0}


def fisheye_rays(camera: dict, size: int, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Unit lens-frame rays for a size x size equidistant grid, plus the angle off axis in degrees."""
    xs, ys = np.meshgrid((np.arange(size) + 0.5) * scale, (np.arange(size) + 0.5) * scale)
    x, y = (xs - camera["cx"]) / camera["f"], (ys - camera["cy"]) / camera["f"]
    theta = np.maximum(np.hypot(x, y), 1e-9)
    sine = np.sin(theta) / theta
    return np.stack([x * sine, y * sine, np.cos(theta)], axis=-1), np.degrees(theta)


def prepare_pinhole(size: int) -> None:
    out = OUT / f"pinhole{size}"
    manifest = json.loads((BASE / "keyframes.json").read_text())
    frames = [k["frame"] for k in manifest["keyframes"]]
    data = video_data()
    (out / "valid").mkdir(parents=True, exist_ok=True)
    jobs = [{"video": VIDEO, "run": out, "lens_index": i, "lens": lens, "keyframes": frames, "size": size,
             "fov": manifest["fov_deg"], "video_size": data.width, "crop": data.sensor_crop}
            for i, lens in enumerate(data.lenses)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        counts = list(pool.map(_extract_lens, jobs))
    if counts != [len(frames) * 5] * 2:
        raise RuntimeError(f"wrote {counts} images per lens")

    valid = {p.stem: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0 for p in (out / "valid").glob("*.png")}
    names = sorted(str(p.relative_to(BASE / "masks"))[:-4] for p in (BASE / "masks").glob("*/*.png"))

    def write(name: str) -> None:
        mask = cv2.imread(str(BASE / "masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST) > 0
        path = out / "masks" / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), (mask & valid[name.split("/")[0]]).astype(np.uint8) * 255):
            raise OSError(f"failed to write {path}")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(write, names))
    print(f"prepared {sum(counts)} images at {size} px", flush=True)


def _prepare_fisheye_lens(job: dict) -> int:
    cv2.setNumThreads(4)
    index, camera, lens, out = job["index"], job["camera"], job["lens"], job["out"]
    rays, theta = fisheye_rays(camera, FISHEYE_SIZE, 1.0)
    uv = project_lens(rays, lens, job["video_size"], job["crop"]).astype(np.float32)
    del rays
    circle = theta <= FISHEYE_MAX_THETA_DEG

    work_rays, work_theta = fisheye_rays(camera, MASK_WORK_SIZE, FISHEYE_SIZE / MASK_WORK_SIZE)
    work_circle = work_theta <= FISHEYE_MAX_THETA_DEG
    lookups = {}
    focal, center = BASE_SIZE / 2.0, (BASE_SIZE - 1) / 2.0
    for view in default_views():
        in_view = work_rays @ lens_from_view(view)  # Row vectors: same as R.T @ ray.
        z = np.where(in_view[..., 2] > 1e-6, in_view[..., 2], np.nan)
        u, v = focal * in_view[..., 0] / z + center, focal * in_view[..., 1] / z + center
        inside = np.isfinite(u) & (u >= -0.5) & (u < BASE_SIZE - 0.5) & (v >= -0.5) & (v < BASE_SIZE - 0.5)
        lookups[view.name] = (inside, np.rint(np.nan_to_num(u)).astype(np.int16).clip(0, BASE_SIZE - 1),
                              np.rint(np.nan_to_num(v)).astype(np.int16).clip(0, BASE_SIZE - 1))
    del work_rays
    valid = {name: cv2.imread(str(BASE / "valid" / f"lens{index}_{name}.png"), cv2.IMREAD_GRAYSCALE) > 0
             for name in lookups}

    (out / "images" / f"lens{index}").mkdir(parents=True, exist_ok=True)
    (out / "masks" / f"lens{index}").mkdir(parents=True, exist_ok=True)
    wanted, last, written = set(job["frames"]), max(job["frames"]), 0
    with av.open(str(VIDEO)) as container:
        stream = container.streams.video[index]
        stream.thread_type = "AUTO"
        for number, frame in enumerate(container.decode(stream)):
            if number in wanted:
                image = cv2.remap(frame.to_ndarray(format="bgr24"), uv[..., 0], uv[..., 1], cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_CONSTANT)
                covered, excluded = np.zeros_like(work_circle), np.zeros_like(work_circle)
                for name, (inside, u, v) in lookups.items():
                    mask = cv2.imread(str(BASE / "masks" / f"lens{index}_{name}" / f"{number:06d}.jpg.png"),
                                      cv2.IMREAD_GRAYSCALE) > 0
                    usable = inside & valid[name][v, u]
                    covered |= usable
                    excluded |= usable & ~mask[v, u]
                keep = (work_circle & covered & ~excluded).astype(np.uint8)
                keep = cv2.resize(keep, (FISHEYE_SIZE, FISHEYE_SIZE), interpolation=cv2.INTER_NEAREST).astype(bool)
                stem = f"lens{index}/{number:06d}.jpg"
                if not cv2.imwrite(str(out / "images" / stem), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                    raise OSError(f"failed to write {stem}")
                if not cv2.imwrite(str(out / "masks" / f"{stem}.png"), (keep & circle).astype(np.uint8) * 255):
                    raise OSError(f"failed to write mask {stem}")
                written += 1
                if written % 25 == 0:
                    print(f"fisheye lens{index}: {written}/{len(wanted)}", flush=True)
            if number >= last:
                break
    return written


def prepare_fisheye() -> None:
    out = OUT / "fisheye"
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((BASE / "keyframes.json").read_text())
    frames = [k["frame"] for k in manifest["keyframes"]]
    data = video_data()
    cameras = [fisheye_camera() for _ in data.lenses]
    (out / "cameras.json").write_text(json.dumps(cameras, indent=1))
    jobs = [{"index": i, "camera": cameras[i], "lens": lens, "out": out, "frames": frames,
             "video_size": data.width, "crop": data.sensor_crop} for i, lens in enumerate(data.lenses)]
    # Forking after OpenCV has started its thread pool deadlocks the children.
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        counts = list(pool.map(_prepare_fisheye_lens, jobs))
    if counts != [len(frames)] * 2:
        raise RuntimeError(f"wrote {counts} images per lens")
    print(f"prepared {sum(counts)} fisheye images", flush=True)


def base_views() -> tuple[list[View], list[View], int]:
    model = pycolmap.Reconstruction(BASE / "sfm" / "metric")
    train, test, n_exposures, _, _ = load_views(BASE, model, MAX_BLUR, TEST_EVERY)
    return train, test, n_exposures


def fisheye_views(views: list[View], cameras: list[dict]) -> list[View]:
    result = []
    for view in views:
        folder, file = view.name.split("/")
        if folder.endswith("_center"):
            camera = cameras[int(folder[4])]
            K = np.array([[camera["f"], 0, camera["cx"]], [0, camera["f"], camera["cy"]], [0, 0, 1]])
            result.append(View(f"{folder[:5]}/{file}", view.viewmat, K, view.exposure_id))
    return result


def scaled_views(views: list[View], size: int) -> list[View]:
    scale = np.diag([size / BASE_SIZE, size / BASE_SIZE, 1.0])
    return [View(v.name, v.viewmat, scale @ v.K, v.exposure_id) for v in views]


def render_batch(params, viewmats: torch.Tensor, Ks: torch.Tensor, width: int, height: int, sh_degree: int,
                 fisheye: bool = False):
    """Render B cameras of the same size. Returns images [B, H, W, 3] and the rasterization info."""
    colors = torch.cat([params["sh0"], params["shN"]], dim=1)
    images, _, info = rasterization(
        means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]), colors=colors, viewmats=viewmats, Ks=Ks,
        width=width, height=height, sh_degree=sh_degree, near_plane=NEAR_PLANE, far_plane=FAR_PLANE,
        packed=False, render_mode="RGB", camera_model="fisheye" if fisheye else "pinhole",
    )
    return images, info


def render(params, viewmat: torch.Tensor, K: torch.Tensor, width: int, height: int, sh_degree: int,
           fisheye: bool = False):
    images, info = render_batch(params, viewmat[None], K[None], width, height, sh_degree, fisheye)
    return images[0], info


def _window(array: np.ndarray, x0: int, y0: int, size: int) -> np.ndarray:
    """A size x size window whose corner may lie outside the array. Pixels outside it are zero."""
    out = np.zeros((size, size) + array.shape[2:], array.dtype)
    xa, ya = max(x0, 0), max(y0, 0)
    xb, yb = min(x0 + size, array.shape[1]), min(y0 + size, array.shape[0])
    if xa < xb and ya < yb:
        out[ya - y0 : yb - y0, xa - x0 : xb - x0] = array[ya:yb, xa:xb]
    return out


class TrainImages(Dataset):
    """Whole pinhole images, or windows of a whole fisheye image. Items are stacked as [B, H, W, ...]."""

    def __init__(self, root: Path, views: list[View], cameras: list[dict] | None, windows: int = 0):
        self.root, self.views, self.cameras, self.windows = root, views, cameras, windows

    def __len__(self) -> int:
        return len(self.views)

    def __getitem__(self, index: int) -> dict:
        name = self.views[index].name
        image = cv2.imread(str(self.root / "images" / name))
        mask = cv2.imread(str(self.root / "masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(name)
        corners = [(0, 0)]
        if self.cameras is not None and self.windows:
            # Corners range over every position that overlaps the image, so each pixel is covered
            # with the same probability. The parts off the image are masked out.
            corners = [tuple(int(v) for v in torch.randint(1 - FISHEYE_CROP, FISHEYE_SIZE, (2,)))
                       for _ in range(self.windows)]
            image = np.stack([_window(image, x, y, FISHEYE_CROP) for x, y in corners])
            mask = np.stack([_window(mask, x, y, FISHEYE_CROP) for x, y in corners])
        elif self.cameras is not None:
            camera = self.cameras[int(name[4])]
            radius = camera["f"] * math.radians(FISHEYE_MAX_THETA_DEG)
            limit = FISHEYE_SIZE - FISHEYE_CROP
            for _ in range(8):
                r, a = radius * math.sqrt(torch.rand(1).item()), 2 * math.pi * torch.rand(1).item()
                x0 = int(np.clip(camera["cx"] + r * math.cos(a) - FISHEYE_CROP / 2, 0, limit))
                y0 = int(np.clip(camera["cy"] + r * math.sin(a) - FISHEYE_CROP / 2, 0, limit))
                if (mask[y0 : y0 + FISHEYE_CROP, x0 : x0 + FISHEYE_CROP] > 0).mean() >= MIN_CROP_KEPT:
                    break
            corners = [(x0, y0)]
            image = image[None, y0 : y0 + FISHEYE_CROP, x0 : x0 + FISHEYE_CROP]
            mask = mask[None, y0 : y0 + FISHEYE_CROP, x0 : x0 + FISHEYE_CROP]
        else:
            image, mask = image[None], mask[None]
        return {"image": torch.from_numpy(image[..., ::-1].copy()), "mask": torch.from_numpy(mask > 0),
                "index": index, "corners": torch.tensor(corners)}


def _worker_init(_: int) -> None:
    cv2.setNumThreads(1)


def expected_kept_per_step(root: Path, views: list[View], windows: int, sample: int = 48) -> float:
    """Mean kept pixels per step when window corners are uniform over every overlapping position."""
    picks = np.linspace(0, len(views) - 1, min(sample, len(views))).astype(int)
    kept = [(cv2.imread(str(root / "masks" / f"{views[i].name}.png"), cv2.IMREAD_GRAYSCALE) > 0).sum() for i in picks]
    coverage = (FISHEYE_CROP / (FISHEYE_SIZE + FISHEYE_CROP - 1)) ** 2
    return float(np.mean(kept)) * coverage * windows


def densify_ratio(views: list[View], norm: float, windows: int, sample: int = 200) -> float:
    """How much larger gsplat's screen gradients are than the baseline's for the same per-pixel error.

    gsplat multiplies the means2d gradient by width / 2 * n_cameras. The loss gives each pixel a
    weight of 1 / (kept pixels per step), so the product is the densification signal per pixel.
    """
    picks = np.linspace(0, len(views) - 1, min(sample, len(views))).astype(int)
    kept = np.mean([(cv2.imread(str(BASE / "masks" / f"{views[i].name}.png"), cv2.IMREAD_GRAYSCALE) > 0).sum()
                    for i in picks])
    return (FISHEYE_CROP / 2 * windows / norm) / (BASE_SIZE / 2 / kept)


def crop_weights(camera: dict, samples: int = 4_000_000, seed: int = 0) -> torch.Tensor:
    """Per-pixel loss weights that undo the centre bias of the clamped crops in TrainImages.

    Crop corners are drawn as TrainImages draws them (without its rare retries), counted in a
    histogram, and box-summed into how often each pixel falls inside a crop. The weight is the
    mean coverage inside the lens circle divided by the pixel's own coverage.
    """
    g = torch.Generator().manual_seed(seed)
    radius = camera["f"] * math.radians(FISHEYE_MAX_THETA_DEG)
    limit = FISHEYE_SIZE - FISHEYE_CROP
    r = radius * torch.rand(samples, generator=g, dtype=torch.float64).sqrt()
    a = 2 * math.pi * torch.rand(samples, generator=g, dtype=torch.float64)
    x0 = (camera["cx"] + r * torch.cos(a) - FISHEYE_CROP / 2).long().clamp(0, limit)  # int() then clip, as in TrainImages
    y0 = (camera["cy"] + r * torch.sin(a) - FISHEYE_CROP / 2).long().clamp(0, limit)
    hist = torch.zeros((limit + 1) * (limit + 1), dtype=torch.float64)
    hist.index_add_(0, y0 * (limit + 1) + x0, torch.ones(samples, dtype=torch.float64))
    table = F.pad(hist.view(limit + 1, limit + 1).cumsum(0).cumsum(1), (1, 0, 1, 0))
    idx = torch.arange(FISHEYE_SIZE)
    hi, lo = (idx + 1).clamp(max=limit + 1), (idx - FISHEYE_CROP + 1).clamp(min=0, max=limit + 1)
    coverage = (table[hi][:, hi] - table[lo][:, hi] - table[hi][:, lo] + table[lo][:, lo]) / samples
    ys, xs = torch.meshgrid(idx + 0.5, idx + 0.5, indexing="ij")
    inside = (xs - camera["cx"]).hypot(ys - camera["cy"]) < radius
    weight = coverage[inside].mean() / coverage.clamp_min(1e-6)
    return torch.where(inside, weight.clamp(max=MAX_COVERAGE_WEIGHT), torch.zeros_like(weight)).float()


def weighted_masked_loss(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """masked_loss with a per-pixel weight, still divided by the kept pixel count."""
    w = mask.float() * weight
    denominator = mask.float().sum().clamp_min(1.0)
    l1 = (torch.abs(pred - gt).mean(dim=-1) * w).sum() / denominator
    filled = torch.where(mask[..., None], gt, pred.detach())
    dssim = ((1.0 - ssim_map(pred, filled)) * w).sum() / denominator
    return 0.8 * l1 + 0.2 * dssim


@torch.no_grad()
def near_camera_count(params: dict, centers: torch.Tensor, radius: float = 0.25, opacity: float = 0.3) -> int:
    """Opaque Gaussians within radius of a training camera: floaters, since nothing real is that close."""
    near = torch.zeros(len(params["means"]), dtype=torch.bool, device=DEVICE)
    for c in centers:
        near |= (params["means"] - c).norm(dim=-1) < radius
    return int((near & (torch.sigmoid(params["opacities"]).squeeze(-1) > opacity)).sum())


def train(name: str, steps: int) -> None:
    spec = VARIANTS[name]
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(spec["seed"])
    model = pycolmap.Reconstruction(BASE / "sfm" / "metric")
    pinhole_views, _, n_exposures, _, _ = load_views(BASE, model, MAX_BLUR, TEST_EVERY)
    centers = np.array([-v.viewmat[:3, :3].T @ v.viewmat[:3, 3] for v in pinhole_views])
    scene_scale = 1.1 * float(np.linalg.norm(centers - centers.mean(0), axis=1).max())

    cameras = None
    if spec["size"] is None:
        root = OUT / "fisheye"
        cameras = json.loads((root / "cameras.json").read_text())
        views = fisheye_views(pinhole_views, cameras)
    elif spec["size"] == BASE_SIZE:
        views, root = pinhole_views, BASE
    else:
        views, root = scaled_views(pinhole_views, spec["size"]), OUT / f"pinhole{spec['size']}"

    params = init_gaussians(model)
    rates = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
             "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([params[k]], lr=lr, eps=1e-15) for k, lr in rates.items()}
    means_decay = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], 0.01 ** (1.0 / steps))
    gain = torch.nn.Parameter(torch.zeros(n_exposures, 3, device=DEVICE))
    offset = torch.nn.Parameter(torch.zeros(n_exposures, 3, device=DEVICE))
    exposure_optimizer = torch.optim.Adam([gain, offset], lr=1e-3)
    norm = expected_kept_per_step(root, views, spec["windows"]) if spec.get("fixed_norm") else None
    strategy = DefaultStrategy(refine_stop_iter=min(15_000, steps // 2), verbose=False)
    if spec.get("match_densify"):
        ratio = densify_ratio(pinhole_views, norm, spec["windows"])
        strategy.grow_grad2d *= ratio
        print(f"{name}: densification threshold x{ratio:.2f} = {strategy.grow_grad2d:.2e}", flush=True)
    strategy.check_sanity(params, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    viewmats = torch.tensor(np.array([v.viewmat for v in views]), dtype=torch.float32, device=DEVICE)
    Ks = torch.tensor(np.array([v.K for v in views]), dtype=torch.float32, device=DEVICE)
    exposures = torch.tensor([v.exposure_id for v in views], device=DEVICE)
    loader = DataLoader(TrainImages(root, views, cameras, spec.get("windows", 0)), batch_size=1, shuffle=True, num_workers=6,
                        persistent_workers=True, pin_memory=True, prefetch_factor=2, worker_init_fn=_worker_init)
    batches = iter(loader)
    weights = None
    if spec.get("coverage_weight"):
        weights = [crop_weights(camera).to(DEVICE) for camera in cameras]
        rim = [float(w[w > 0].max()) for w in weights]
        print(f"{name}: coverage weights, centre {float(weights[0][1800, 1800]):.2f}, max {max(rim):.2f}", flush=True)
    centers = torch.tensor(np.unique(np.round(np.array([-v.viewmat[:3, :3].T @ v.viewmat[:3, 3] for v in views]), 4),
                                     axis=0), dtype=torch.float32, device=DEVICE)
    print(f"{name}: {len(views)} train images, {len(params['means'])} initial gaussians, "
          f"scene scale {scene_scale:.2f} m"
          + (f", loss divided by {norm / 1e6:.2f} MP per step" if norm else ""), flush=True)

    started = time.time()
    for step in range(steps):
        try:
            batch = next(batches)
        except StopIteration:
            batches = iter(loader)
            batch = next(batches)
        index = int(batch["index"][0])
        gt = batch["image"][0].to(DEVICE, non_blocking=True).float() / 255.0  # [B, H, W, 3]
        mask = batch["mask"][0].to(DEVICE, non_blocking=True)
        corners = batch["corners"][0].to(DEVICE, torch.float32)
        n_views, height, width = gt.shape[:3]
        K = Ks[index].repeat(n_views, 1, 1)
        K[:, :2, 2] -= corners

        pred, info = render_batch(params, viewmats[index].repeat(n_views, 1, 1), K, width, height,
                                  min(step // 1000, SH_DEGREE), fisheye=cameras is not None)
        exposure = exposures[index]
        pred = pred * torch.exp(gain[exposure]) + offset[exposure]
        # Windows are weighted by their kept pixels. With one view this is the baseline loss.
        # With fixed_norm every kept pixel has the same weight, however few a step keeps.
        counts = mask.flatten(1).sum(1).float()
        if weights is not None:
            x0, y0 = (int(v) for v in corners[0])
            weights_now = weights[int(views[index].name[4])][y0 : y0 + height, x0 : x0 + width]
            loss = weighted_masked_loss(pred[0], gt[0], mask[0], weights_now) * counts[0]
        else:
            loss = sum(masked_loss(pred[b], gt[b], mask[b]) * counts[b] for b in range(n_views))
        loss = loss / (counts.sum().clamp_min(1.0) if norm is None else norm)
        scales = torch.exp(params["scales"])
        loss = loss + 0.01 * F.relu(scales.max(-1).values / scales.min(-1).values - MAX_ANISOTROPY).mean()
        loss = loss + 1e-3 * (gain[exposure].square().mean() + offset[exposure].square().mean())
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
        if count >= MAX_GAUSSIANS and strategy.refine_stop_iter > step:
            strategy.refine_stop_iter = step
            print(f"step {step}: reached {count} gaussians, densification stopped", flush=True)
        done = step + 1
        if done % 200 == 0:
            elapsed = time.time() - started
            print(f"step {done}/{steps} loss={loss.item():.4f} gaussians={count} "
                  f"vram={torch.cuda.max_memory_allocated() / 2**30:.1f}GB "
                  f"eta={(steps - done) * elapsed / done / 60:.0f}min", flush=True)
        if done % 2000 == 0:
            print(f"step {done}: {near_camera_count(params, centers)} opaque gaussians within 25 cm of a "
                  f"training camera", flush=True)

    torch.save({"step": steps, "params": {k: v.detach().cpu() for k, v in params.items()}}, out / "checkpoint.pt")
    (out / "train.json").write_text(json.dumps({"steps": steps, "gaussians": len(params["means"]),
                                                "minutes": (time.time() - started) / 60,
                                                "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30}, indent=1))
    print(f"{name}: finished in {(time.time() - started) / 60:.1f} min", flush=True)


def load_params(name: str) -> dict:
    path = BASE / "gs" / "checkpoint.pt" if name == "pinhole1600" else OUT / name / "checkpoint.pt"
    return {k: v.to(DEVICE) for k, v in torch.load(path, map_location="cpu")["params"].items()}


def score(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> tuple[float, float] | None:
    """The baseline metric: fit color on the left half of a view and score the unseen right half."""
    width = gt.shape[1]
    left, right = mask.clone(), mask.clone()
    left[:, width // 2 :] = False
    right[:, : width // 2] = False
    if left.sum() < 1000 or right.sum() < 1000:
        return None
    corrected = pred.clone()
    for c in range(3):
        x, y = pred[..., c][left], gt[..., c][left]
        solution = torch.linalg.lstsq(torch.stack([x, torch.ones_like(x)], dim=1), y[:, None]).solution[:, 0]
        corrected[..., c] = pred[..., c] * solution[0] + solution[1]
    corrected = corrected.clamp(0, 1)
    mse = ((corrected - gt) ** 2).mean(dim=-1)[right].mean()
    filled = gt * mask[..., None] + corrected * (~mask)[..., None]
    return float(-10.0 * torch.log10(mse)), float(ssim_map(corrected, filled)[right].mean())


@torch.no_grad()
def evaluate(name: str) -> None:
    params = load_params(name)
    _, test, _ = base_views()
    result = {}
    for size, root in ((BASE_SIZE, BASE), (HIGH_SIZE, OUT / f"pinhole{HIGH_SIZE}")):
        rows = []
        for view in scaled_views(test, size):
            image = cv2.imread(str(root / "images" / view.name))
            mask = cv2.imread(str(root / "masks" / f"{view.name}.png"), cv2.IMREAD_GRAYSCALE)
            gt = torch.from_numpy(image[..., ::-1].copy()).to(DEVICE).float() / 255.0
            mask = torch.from_numpy(mask > 0).to(DEVICE)
            pred, _ = render(params, torch.tensor(view.viewmat, dtype=torch.float32, device=DEVICE),
                             torch.tensor(view.K, dtype=torch.float32, device=DEVICE), size, size, SH_DEGREE)
            value = score(pred.clamp(0, 1), gt, mask)
            if value is not None:
                rows.append({"view": view.name, "psnr": value[0], "ssim": value[1]})
        result[str(size)] = {"views": len(rows), "psnr": float(np.mean([r["psnr"] for r in rows])),
                             "ssim": float(np.mean([r["ssim"] for r in rows])), "rows": rows}
        print(f"{name} @ {size}px: PSNR {result[str(size)]['psnr']:.3f}, SSIM {result[str(size)]['ssim']:.4f} "
              f"on {len(rows)} views", flush=True)
    path = OUT / "eval" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))


@torch.no_grad()
def check_fisheye() -> None:
    """Render the baseline through the fisheye camera. Correct geometry should peak at zero offset."""
    params = load_params("pinhole1600")
    cameras = json.loads((OUT / "fisheye" / "cameras.json").read_text())
    _, test, _ = base_views()
    views = fisheye_views(test, cameras)[::6]
    for dx in (-2.0, -1.0, 0.0, 1.0, 2.0):
        values = []
        for view in views:
            image = cv2.imread(str(OUT / "fisheye" / "images" / view.name))
            mask = cv2.imread(str(OUT / "fisheye" / "masks" / f"{view.name}.png"), cv2.IMREAD_GRAYSCALE)
            scale = 2  # Half resolution keeps this check quick.
            image = cv2.resize(image, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_NEAREST)
            gt = torch.from_numpy(image[..., ::-1].copy()).to(DEVICE).float() / 255.0
            K = view.K.copy()
            K[:2] /= scale
            K[0, 2] += dx / scale
            pred, _ = render(params, torch.tensor(view.viewmat, dtype=torch.float32, device=DEVICE),
                             torch.tensor(K, dtype=torch.float32, device=DEVICE), gt.shape[1], gt.shape[0], SH_DEGREE,
                             fisheye=True)
            value = score(pred.clamp(0, 1), gt, torch.from_numpy(mask > 0).to(DEVICE))
            if value is not None:
                values.append(value[0])
        print(f"principal point offset {dx:+.0f} px: PSNR {np.mean(values):.3f} on {len(values)} fisheye views",
              flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["prepare", "check", "train", "eval"])
    parser.add_argument("--variant", choices=[*VARIANTS, "pinhole1600"])
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    if args.command == "prepare":
        expected = sum(1 for _ in (BASE / "masks").glob("*/*.png"))
        high = OUT / f"pinhole{HIGH_SIZE}"
        if sum(1 for _ in high.glob("images/*/*.jpg")) != expected or sum(1 for _ in high.glob("masks/*/*.png")) != expected:
            prepare_pinhole(HIGH_SIZE)
        prepare_fisheye()
    elif args.command == "check":
        check_fisheye()
    elif args.command == "train":
        train(args.variant, args.steps)
    else:
        evaluate(args.variant)


if __name__ == "__main__":
    main()
