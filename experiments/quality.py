"""Why does the free gaussian model of capture3 _015 look better than ours, and how do we close the gap?

The free gaussian output (runs/free_gaussian_output) was trained on the same video. Its cameras show the
same input format as ours: 5 pinhole views of 1600 px and 90 degrees per lens. This script puts every
model on the same footing:
  convert   load the free gaussian PLY into our metric frame (Sim3 from trajectory fit + ICP, SH rotated)
  align     refine that Sim3 photometrically on our training views (free_gaussian_aligned)
  eval      score a model on our 320 held-out views, optionally refining each test pose on the left half
  floor     surface height seen from 30 cm above open floor (the haze probe of recon.report)
  stats     Gaussian counts, scales, opacities, and how many sit near the floor or near the cameras
  look      side-by-side renders of held-out and low views

Models are named:
  free_gaussian  the converted free gaussian model
  baseline       runs/lab_015/gs (the existing model)
  <run>/<out>    any runs/<run>/<out>/checkpoint.pt
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from gsplat import rasterization, spherical_harmonics

from recon.train_gs import DEVICE, SH_DEGREE, View, load_views, ssim_map

BASE = Path("runs/lab_015")
OUT = Path("runs/lab_015_quality")
FG = Path("runs/free_gaussian_output")
MAX_BLUR = 3.0
TEST_EVERY = 8
FPS = 29.97
POSE_STEPS = 60
POSE_SCALE = 0.5  # refine poses on half-resolution renders


# ----------------------------------------------------------------------------- models


def read_inria_ply(path: Path) -> dict:
    with path.open("rb") as stream:
        header = []
        while True:
            line = stream.readline().decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        count = int(next(h for h in header if h.startswith("element vertex")).split()[-1])
        names = [h.split()[-1] for h in header if h.startswith("property")]
        data = np.fromfile(stream, dtype=np.float32, count=count * len(names)).reshape(count, len(names))
    column = {n: i for i, n in enumerate(names)}

    def cols(prefix: str, n: int) -> np.ndarray:
        return data[:, [column[f"{prefix}{i}"] for i in range(n)]]

    rest = cols("f_rest_", 45).reshape(count, 3, 15).transpose(0, 2, 1)  # channel-major in the file
    return {"means": data[:, [column["x"], column["y"], column["z"]]], "sh0": cols("f_dc_", 3)[:, None, :],
            "shN": rest, "opacities": data[:, column["opacity"]], "scales": cols("scale_", 3), "quats": cols("rot_", 4)}


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def quat_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


@torch.no_grad()
def sh_rotation(R: np.ndarray) -> list[torch.Tensor]:
    """Per-band matrices M with new = M @ old, so colours seen along R d equal the old ones along d.

    Uses gsplat's own SH basis, so the result matches the renderer's sign conventions exactly.
    """
    dirs = F.normalize(torch.randn(512, 3, dtype=torch.float32, device=DEVICE), dim=-1)
    Rt = torch.tensor(R, dtype=torch.float32, device=DEVICE)
    K = (SH_DEGREE + 1) ** 2

    def basis(d: torch.Tensor) -> torch.Tensor:  # [n, K]
        eye = torch.eye(K, device=DEVICE)[:, :, None].expand(K, K, 3).contiguous()  # one-hot coefficients
        values = spherical_harmonics(SH_DEGREE, d[None].expand(K, -1, -1).contiguous(), eye[:, None].expand(
            K, len(d), K, 3).contiguous())
        return values[..., 0].T  # [n, K]

    new_dirs, old_dirs = basis(dirs), basis(dirs @ Rt)  # old direction = R^T new direction
    blocks = []
    for degree in range(1, SH_DEGREE + 1):
        s = slice(degree ** 2, (degree + 1) ** 2)
        blocks.append(torch.linalg.lstsq(new_dirs[:, s], old_dirs[:, s]).solution)  # [2l+1, 2l+1]
    return blocks


def convert_free_gaussian() -> None:
    sim3 = np.load(OUT / "free_gaussian_sim3.npz")
    s, R, t = float(sim3["s"]), sim3["R"], sim3["t"]
    raw = read_inria_ply(FG / "gaussian_pointcloud.ply")
    p = {k: torch.tensor(v, dtype=torch.float32, device=DEVICE) for k, v in raw.items()}
    Rt = torch.tensor(R, dtype=torch.float32, device=DEVICE)
    p["means"] = s * p["means"] @ Rt.T + torch.tensor(t, dtype=torch.float32, device=DEVICE)
    p["scales"] = p["scales"] + math.log(s)
    q = torch.tensor(quat_from_matrix(R), dtype=torch.float32, device=DEVICE)
    p["quats"] = quat_multiply(q.expand_as(p["quats"]), F.normalize(p["quats"], dim=-1))
    rest = p["shN"]  # [N, 15, 3]
    rotated, start = [], 0
    for degree, M in enumerate(sh_rotation(R), start=1):
        n = 2 * degree + 1
        # Coefficients c_old give colour sum_k Y_k(d_old) c_k. In the new frame d_old = R^T d_new,
        # and Y(R^T d) = Y(d) @ M, so the new coefficients are M @ c_old.
        rotated.append(torch.einsum("ij,njc->nic", M, rest[:, start:start + n]))
        start += n
    p["shN"] = torch.cat(rotated, dim=1)
    out = OUT / "free_gaussian"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"params": {k: v.cpu() for k, v in p.items()}, "sim3": {"s": s, "R": R, "t": t}}, out / "checkpoint.pt")
    print(f"free gaussian: {len(p['means'])} gaussians converted, scale {s:.5f}", flush=True)


def checkpoint_path(name: str) -> Path:
    if name == "baseline":
        return BASE / "gs" / "checkpoint.pt"
    if name in ("free_gaussian", "free_gaussian_aligned"):
        return OUT / name / "checkpoint.pt"
    return Path("runs") / name / "checkpoint.pt"


def load_model(name: str) -> dict:
    state = torch.load(checkpoint_path(name), map_location="cpu", weights_only=False)["params"]
    return {k: v.to(DEVICE) for k, v in state.items()}


def rasterize(params: dict, viewmat: torch.Tensor, K: torch.Tensor, width: int, height: int, mode: str = "RGB"):
    colors = torch.cat([params["sh0"], params["shN"]], dim=1)
    image, alpha, _ = rasterization(
        means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]), colors=colors, viewmats=viewmat[None], Ks=K[None],
        width=width, height=height, sh_degree=SH_DEGREE, near_plane=0.02, far_plane=100.0, packed=False,
        render_mode=mode)
    return image[0], alpha[0, ..., 0]


# ----------------------------------------------------------------------------- evaluation


def test_views() -> list[View]:
    model = pycolmap.Reconstruction(BASE / "sfm" / "metric")
    _, test, _, _, _ = load_views(BASE, model, MAX_BLUR, TEST_EVERY)
    return test


def free_gaussian_frames() -> np.ndarray:
    """Video frame numbers of the instants the free gaussian model was trained on."""
    sim3 = np.load(OUT / "free_gaussian_sim3.npz")
    cameras = json.loads((FG / "cameras.json").read_text())
    pairs = sorted({int(c["img_name"].split("_perspective_")[0]) // 2 for c in cameras})
    return float(sim3["a"]) * np.array(pairs) + float(sim3["b"])


def rotation_from_vector(v: torch.Tensor) -> torch.Tensor:
    theta = v.norm().clamp_min(1e-12)
    k = v / theta
    Kx = torch.zeros(3, 3, device=v.device)
    Kx[0, 1], Kx[0, 2], Kx[1, 0], Kx[1, 2], Kx[2, 0], Kx[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    return torch.eye(3, device=v.device) + torch.sin(theta) * Kx + (1 - torch.cos(theta)) * Kx @ Kx


def refine_pose(params: dict, viewmat: torch.Tensor, K: torch.Tensor, gt: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """Small rigid correction of a test pose that best explains the fit region (left half) only."""
    size = int(gt.shape[0] * POSE_SCALE)
    small_gt = F.interpolate(gt.permute(2, 0, 1)[None], size=(size, size), mode="area")[0].permute(1, 2, 0)
    small_region = F.interpolate(region[None, None].float(), size=(size, size), mode="area")[0, 0] > 0.99
    small_K = K.clone()
    small_K[:2] *= POSE_SCALE
    rot = torch.zeros(3, device=DEVICE, requires_grad=True)
    trans = torch.zeros(3, device=DEVICE, requires_grad=True)
    gain = torch.zeros(3, device=DEVICE, requires_grad=True)
    bias = torch.zeros(3, device=DEVICE, requires_grad=True)
    optimizer = torch.optim.Adam([{"params": [rot], "lr": 2e-4}, {"params": [trans], "lr": 5e-4},
                                  {"params": [gain, bias], "lr": 1e-2}])
    for _ in range(POSE_STEPS):
        delta = torch.eye(4, device=DEVICE)
        delta[:3, :3] = rotation_from_vector(rot + 1e-9)
        delta[:3, 3] = trans
        pred, _ = rasterize(params, delta @ viewmat, small_K, size, size)
        pred = pred * torch.exp(gain) + bias
        loss = (pred - small_gt).abs().mean(-1)[small_region].mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        delta = torch.eye(4, device=DEVICE)
        delta[:3, :3] = rotation_from_vector(rot + 1e-9)
        delta[:3, 3] = trans
        return delta @ viewmat


def score(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> tuple[float, float] | None:
    """The baseline metric: fit colour on the left half and score the unseen right half."""
    width = gt.shape[1]
    left, right = mask.clone(), mask.clone()
    left[:, width // 2:] = False
    right[:, :width // 2] = False
    if left.sum() < 1000 or right.sum() < 1000:
        return None
    corrected = pred.clone()
    for c in range(3):
        x, y = pred[..., c][left], gt[..., c][left]
        solution = torch.linalg.lstsq(torch.stack([x, torch.ones_like(x)], 1), y[:, None]).solution[:, 0]
        corrected[..., c] = pred[..., c] * solution[0] + solution[1]
    corrected = corrected.clamp(0, 1)
    mse = ((corrected - gt) ** 2).mean(-1)[right].mean()
    filled = gt * mask[..., None] + corrected * (~mask)[..., None]
    return float(-10 * torch.log10(mse)), float(ssim_map(corrected, filled)[right].mean())


def evaluate(name: str, refine: bool) -> None:
    params = load_model(name)
    views = test_views()
    fg_frames = free_gaussian_frames()
    rows, started = [], time.time()
    for i, view in enumerate(views):
        gt = torch.from_numpy(cv2.imread(str(BASE / "images" / view.name))[..., ::-1].copy()).to(DEVICE).float() / 255
        mask = torch.from_numpy(cv2.imread(str(BASE / "masks" / f"{view.name}.png"), cv2.IMREAD_GRAYSCALE) > 0).to(DEVICE)
        viewmat = torch.tensor(view.viewmat, dtype=torch.float32, device=DEVICE)
        K = torch.tensor(view.K, dtype=torch.float32, device=DEVICE)
        if refine:
            left = mask.clone()
            left[:, gt.shape[1] // 2:] = False
            viewmat = refine_pose(params, viewmat, K, gt, left)
        with torch.no_grad():
            pred, _ = rasterize(params, viewmat, K, gt.shape[1], gt.shape[0])
            result = score(pred, gt, mask)
        if result is None:
            continue
        frame = int(Path(view.name).stem)
        rows.append({"view": view.name, "psnr": result[0], "ssim": result[1],
                     "fg_gap_s": float(np.min(np.abs(fg_frames - frame)) / FPS)})
        if (i + 1) % 40 == 0:
            print(f"{name}: {i + 1}/{len(views)} ({(time.time() - started) / 60:.1f} min)", flush=True)
    out = OUT / "eval"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{name.replace('/', '__')}{'_refined' if refine else ''}"
    summary = {"model": name, "refined": refine, "views": len(rows),
               "psnr": float(np.mean([r["psnr"] for r in rows])), "ssim": float(np.mean([r["ssim"] for r in rows])),
               "rows": rows}
    (out / f"{tag}.json").write_text(json.dumps(summary, indent=1))
    print(f"{tag}: PSNR {summary['psnr']:.3f}, SSIM {summary['ssim']:.4f} on {len(rows)} views", flush=True)


def apply_similarity(params: dict, omega: torch.Tensor, tau: torch.Tensor, log_scale: torch.Tensor,
                     center: torch.Tensor, rotate_sh: bool = False) -> dict:
    """X -> exp(log_scale) R(omega) (X - center) + center + tau, applied to every Gaussian."""
    R = rotation_from_vector(omega + 1e-12)
    out = dict(params)
    out["means"] = torch.exp(log_scale) * (params["means"] - center) @ R.T + center + tau
    out["scales"] = params["scales"] + log_scale
    q = torch.stack([torch.cos(omega.norm() / 2), *(torch.sin(omega.norm() / 2) * omega / omega.norm().clamp_min(1e-12))])
    out["quats"] = quat_multiply(q.expand_as(params["quats"]), F.normalize(params["quats"], dim=-1))
    if rotate_sh:
        rotated, start = [], 0
        for degree, M in enumerate(sh_rotation(R.detach().cpu().numpy()), start=1):
            n = 2 * degree + 1
            rotated.append(torch.einsum("ij,njc->nic", M, params["shN"][:, start:start + n]))
            start += n
        out["shN"] = torch.cat(rotated, dim=1)
    return out


def align_free_gaussian(iterations: int = 500) -> None:
    """Refine the free gaussian Sim3 photometrically on our training views (held-out views unused)."""
    params = load_model("free_gaussian")
    model = pycolmap.Reconstruction(BASE / "sfm" / "metric")
    train, _, _, _, _ = load_views(BASE, model, MAX_BLUR, TEST_EVERY)
    center = params["means"].median(0).values.detach()
    omega = torch.zeros(3, device=DEVICE, requires_grad=True)
    tau = torch.zeros(3, device=DEVICE, requires_grad=True)
    log_scale = torch.zeros((), device=DEVICE, requires_grad=True)
    optimizer = torch.optim.Adam([{"params": [omega], "lr": 1e-4}, {"params": [tau], "lr": 3e-4},
                                  {"params": [log_scale], "lr": 1e-4}])
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: 0.5 * (1 + math.cos(math.pi * i / iterations)))
    rng = np.random.default_rng(0)
    size, history = 800, []
    for i in range(iterations):
        view = train[int(rng.integers(len(train)))]
        gt = cv2.resize(cv2.imread(str(BASE / "images" / view.name)), (size, size), interpolation=cv2.INTER_AREA)
        gt = torch.from_numpy(gt[..., ::-1].copy()).to(DEVICE).float() / 255
        mask = cv2.resize(cv2.imread(str(BASE / "masks" / f"{view.name}.png"), cv2.IMREAD_GRAYSCALE), (size, size),
                          interpolation=cv2.INTER_NEAREST) > 0
        mask = torch.from_numpy(mask).to(DEVICE)
        K = torch.tensor(view.K, dtype=torch.float32, device=DEVICE).clone()
        K[:2] *= size / 1600
        moved = apply_similarity(params, omega, tau, log_scale, center)
        pred, _ = rasterize(moved, torch.tensor(view.viewmat, dtype=torch.float32, device=DEVICE), K, size, size)
        with torch.no_grad():
            fitted = []
            for c in range(3):
                x, y = pred[..., c][mask], gt[..., c][mask]
                fitted.append(torch.linalg.lstsq(torch.stack([x, torch.ones_like(x)], 1), y[:, None]).solution[:, 0])
        corrected = torch.stack([pred[..., c] * fitted[c][0] + fitted[c][1] for c in range(3)], -1)
        loss = (corrected - gt).abs().mean(-1)[mask].mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        history.append(loss.item())
        if (i + 1) % 100 == 0:
            print(f"align {i + 1}/{iterations}: loss {np.mean(history[-100:]):.4f}, rotation "
                  f"{math.degrees(float(omega.norm())):.3f} deg, translation {float(tau.norm()) * 100:.2f} cm, "
                  f"scale {math.exp(float(log_scale)):.5f}", flush=True)
    with torch.no_grad():
        moved = apply_similarity(params, omega, tau, log_scale, center, rotate_sh=True)
    out = OUT / "free_gaussian_aligned"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"params": {k: v.detach().cpu() for k, v in moved.items()},
                "refinement": {"omega": omega.tolist(), "tau": tau.tolist(), "log_scale": float(log_scale)}},
               out / "checkpoint.pt")
    print(f"wrote {out / 'checkpoint.pt'}", flush=True)


# ----------------------------------------------------------------------------- geometry checks


def floor_plane() -> tuple[np.ndarray, float]:
    plane = json.loads((Path("runs/lab_015_v2") / "sfm" / "metric_checks.json").read_text())["floor"]
    return np.array(plane["normal"]), float(plane["offset"])


def floor_probe(name: str) -> None:
    from recon.report import low_view_probes, summarize_heights, surface_heights

    normal, offset = floor_plane()
    probes, _ = low_view_probes(BASE, {"normal": normal.tolist(), "offset": offset})
    params = load_model(name)
    with torch.no_grad():
        keep = torch.sigmoid(params["opacities"]) > 0.01
        params = {k: v[keep] for k, v in params.items()}
    heights = surface_heights(params, probes, normal, offset)
    result = summarize_heights(heights)
    out = OUT / "floor"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name.replace('/', '__')}.json").write_text(json.dumps(result, indent=1))
    print(f"{name}: floor seen from 30 cm: {result}", flush=True)


@torch.no_grad()
def stats(name: str) -> None:
    params = load_model(name)
    normal, offset = floor_plane()
    o = torch.sigmoid(params["opacities"]).flatten()
    s = torch.exp(params["scales"])
    height = params["means"] @ torch.tensor(normal, dtype=torch.float32, device=DEVICE) - offset
    q = torch.tensor([0.1, 0.5, 0.9], device=DEVICE)
    print(f"{name}: {len(o)} gaussians, opacity>0.5: {float((o > 0.5).float().mean()):.3f}, "
          f"max scale quantiles (mm) {[round(float(v) * 1000, 1) for v in torch.quantile(s.max(-1).values[:2_000_000], q)]}, "
          f"min scale median (mm) {float(s.min(-1).values[:2_000_000].median()) * 1000:.2f}")
    for lo, hi in ((-0.05, 0.02), (0.02, 0.10), (0.10, 0.30)):
        sel = (height > lo) & (height <= hi)
        print(f"   height {lo * 100:+.0f} to {hi * 100:+.0f} cm: {int(sel.sum())} gaussians, opacity mass {float(o[sel].sum()):.0f}")


# ----------------------------------------------------------------------------- pictures


@torch.no_grad()
def look(names: list[str], out_name: str) -> None:
    from recon.report import look_at, low_view_probes

    views = test_views()
    picks = [v for v in views if any(k in v.name for k in ("_center/", "_down/"))]
    picks = [picks[i] for i in np.linspace(0, len(picks) - 1, 4).astype(int)]
    models = {n: load_model(n) for n in names}
    rows = []
    for view in picks:
        gt = cv2.imread(str(BASE / "images" / view.name))
        tiles = [gt]
        for n, p in models.items():
            pred, _ = rasterize(p, torch.tensor(view.viewmat, dtype=torch.float32, device=DEVICE),
                                torch.tensor(view.K, dtype=torch.float32, device=DEVICE), 1600, 1600)
            tiles.append((pred.clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8))
        crops = [cv2.resize(t[500:1100, 500:1100], (600, 600), interpolation=cv2.INTER_AREA) for t in tiles]
        for c, label in zip(crops, ["GT " + view.name] + names):
            cv2.putText(c, label, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        rows.append(np.hstack(crops))
    normal, offset = floor_plane()
    probes, _ = low_view_probes(BASE, {"normal": normal.tolist(), "offset": offset})
    positions = np.array([p[0] for p in probes])
    chosen = [0]
    while len(chosen) < 3:
        distance = np.min(np.linalg.norm(positions[:, None] - positions[chosen][None], axis=-1), axis=1)
        chosen.append(int(np.argmax(distance)))
    for index in chosen:
        camera, target = probes[index]
        direction = target - camera
        direction -= (direction @ normal) * normal
        viewmat = look_at(camera, camera + direction / np.linalg.norm(direction) - 0.12 * normal, normal)
        focal = 0.5 * 600 / math.tan(math.radians(80) / 2)
        K = torch.tensor([[focal, 0, 300], [0, focal, 300], [0, 0, 1]], dtype=torch.float32, device=DEVICE)
        tiles = [np.zeros((600, 600, 3), np.uint8)]
        cv2.putText(tiles[0], "30 cm above floor", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        for n, p in models.items():
            pred, _ = rasterize(p, torch.tensor(viewmat, dtype=torch.float32, device=DEVICE), K, 600, 600)
            tile = (pred.clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8).copy()
            cv2.putText(tile, n, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    out = OUT / "look"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{out_name}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {out / f'{out_name}.jpg'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["convert", "align", "eval", "floor", "stats", "look"])
    parser.add_argument("--model", nargs="+", default=["baseline"])
    parser.add_argument("--refine", action="store_true", help="refine each test pose on the left half first")
    parser.add_argument("--name", default="compare", help="output name for look")
    args = parser.parse_args()
    if args.command == "convert":
        convert_free_gaussian()
    elif args.command == "align":
        align_free_gaussian()
    elif args.command == "look":
        look(args.model, args.name)
    else:
        for name in args.model:
            {"eval": lambda n: evaluate(n, args.refine), "floor": floor_probe, "stats": stats}[args.command](name)


if __name__ == "__main__":
    main()
