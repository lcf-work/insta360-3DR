"""Stage 9: collect every stage's key numbers into report.json and report.txt, with pass/warn checks.

It also measures what the floor constraint is for, on any scene: virtual cameras 30 cm above the
floor look at SfM floor points 1 to 3 m away, and the height of the rendered surface on that ray
should be close to zero. Hazy floors stop the ray well above it. Both the prior (unconstrained)
and the final model are measured, and report_low_views.jpg shows a few such views side by side.

The ceiling gets the same kind of measurement from the held-out views: on the pixels recon.ceiling
marks as ceiling, how far below the ceiling plane the rendered surface lies.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from gsplat import rasterization
from scipy.spatial import cKDTree

DEVICE = "cuda"
LOW_CAMERA_M = 0.30
TARGET_DISTANCE_M = (1.0, 3.0)
CLEARANCE_RADIUS_M = 0.25
SAMPLES = 400
PROBE_SIZE, PROBE_FOV_DEG = 64, 20.0
VIEW_W, VIEW_H, VIEW_FOV_DEG = 640, 427, 84.0
CEILING_VIEWS = 60  # held-out views with ceiling pixels, in order
CEILING_MIN_PIXELS = 2000
CEILING_SAMPLES_PER_VIEW = 2000  # so that views looking straight up do not dominate


def read(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def load_splats(path: Path) -> dict | None:
    if not path.exists():
        return None
    state = torch.load(path, map_location=DEVICE, weights_only=False)["params"]
    keep = torch.sigmoid(state["opacities"]) > 0.01
    return {k: v[keep] for k, v in state.items()}


def look_at(position: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    matrix = np.eye(4)
    matrix[:3, :3] = np.stack([right, np.cross(forward, right), forward])
    matrix[:3, 3] = -matrix[:3, :3] @ position
    return matrix


@torch.no_grad()
def render(params: dict, viewmat: np.ndarray, width: int, height: int, fov_deg: float):
    focal = 0.5 * width / math.tan(math.radians(fov_deg) / 2)
    K = torch.tensor([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=torch.float32, device=DEVICE)
    image, alpha, _ = rasterization(
        means=params["means"], quats=F.normalize(params["quats"], dim=-1), scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]), colors=torch.cat([params["sh0"], params["shN"]], dim=1),
        viewmats=torch.tensor(viewmat, dtype=torch.float32, device=DEVICE)[None], Ks=K[None], width=width,
        height=height, sh_degree=3, near_plane=0.02, far_plane=100.0, packed=False, render_mode="RGB+ED")
    return image[0].cpu().numpy(), alpha[0, ..., 0].cpu().numpy()


def low_view_probes(run: Path, plane: dict) -> tuple[list, np.ndarray]:
    """Pairs of (camera position, floor target) 30 cm above open floor, and the plane normal."""
    normal, offset = np.array(plane["normal"]), float(plane["offset"])
    model = pycolmap.Reconstruction(run / "sfm" / "metric")
    xyz = np.array([p.xyz for p in model.points3D.values() if p.track.length() >= 3 and p.error < 2.0])
    height = xyz @ normal - offset
    floor_points = xyz[np.abs(height) < 0.03]
    low_obstacles = xyz[(height > 0.05) & (height < 0.7)]
    centers = np.array([im.projection_center() for im in model.images.values() if im.has_pose])
    on_floor = centers - np.outer(centers @ normal - offset, normal)
    cameras = on_floor + LOW_CAMERA_M * normal
    blocked = cKDTree(low_obstacles).query_ball_point(cameras, CLEARANCE_RADIUS_M, return_length=True)
    cameras = cameras[blocked == 0]
    rng = np.random.default_rng(0)
    tree = cKDTree(floor_points)
    probes = []
    for camera in cameras[rng.permutation(len(cameras))]:
        nearby = tree.query_ball_point(camera, TARGET_DISTANCE_M[1])
        candidates = [i for i in nearby if np.linalg.norm(floor_points[i] - camera) > TARGET_DISTANCE_M[0]]
        if candidates:
            probes.append((camera, floor_points[candidates[rng.integers(len(candidates))]]))
        if len(probes) == SAMPLES:
            break
    return probes, normal


def surface_heights(params: dict, probes: list, normal: np.ndarray, offset: float) -> np.ndarray:
    heights = []
    for camera, target in probes:
        viewmat = look_at(camera, target, normal)
        image, alpha = render(params, viewmat, PROBE_SIZE, PROBE_SIZE, PROBE_FOV_DEG)
        c = PROBE_SIZE // 2
        depth = float(np.median(image[c - 1:c + 1, c - 1:c + 1, 3]))
        forward = viewmat[2, :3]
        heights.append(float((camera + forward * depth) @ normal - offset) if alpha[c, c] > 0.5 else np.nan)
    return np.array(heights)


def summarize_heights(values: np.ndarray) -> dict:
    values = values[np.isfinite(values)]
    return {"probes": int(len(values)), "median_cm": round(float(np.median(values)) * 100, 1),
            "above_5cm": round(float(np.mean(values > 0.05)), 3), "above_15cm": round(float(np.mean(values > 0.15)), 3)}


def low_views(run: Path, models: dict, probes: list, normal: np.ndarray) -> None:
    """A few low views from spread-out probes, one column per model."""
    if len(probes) < 6:
        return
    positions = np.array([p[0] for p in probes])
    chosen = [0]
    while len(chosen) < 6:
        distance = np.min(np.linalg.norm(positions[:, None] - positions[chosen][None], axis=-1), axis=1)
        chosen.append(int(np.argmax(distance)))
    rows = []
    for index in chosen:
        camera, target = probes[index]
        direction = target - camera
        direction -= (direction @ normal) * normal  # look level, a little down
        viewmat = look_at(camera, camera + direction / np.linalg.norm(direction) - 0.12 * normal, normal)
        tiles = []
        for label, params in models.items():
            image, _ = render(params, viewmat, VIEW_W, VIEW_H, VIEW_FOV_DEG)
            tile = (np.clip(image[..., :3], 0, 1)[..., ::-1] * 255).astype(np.uint8).copy()
            cv2.putText(tile, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(run / "report_low_views.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


@torch.no_grad()
def ceiling_gaps(run: Path, params: dict, normal: np.ndarray, offset: float) -> dict | None:
    """Distance below the ceiling plane of the rendered surface on held-out ceiling pixels."""
    from recon.train_gs import SH_DEGREE, load_views, pixel_rays
    from recon.train_gs import render as render_view

    model = pycolmap.Reconstruction(run / "sfm" / "metric")
    _, test, *_ = load_views(run, model, 3.0, 8)
    full_size = json.loads((run / "keyframes.json").read_text())["image_size"]
    n = torch.tensor(normal, dtype=torch.float32, device=DEVICE)
    rng = np.random.default_rng(0)
    gaps, views = [], 0
    for view in test:
        path = run / "ceiling" / f"{view.name}.png"
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None
        if mask is None or (mask > 0).sum() < CEILING_MIN_PIXELS:
            continue
        size = mask.shape[0]
        K = torch.tensor(view.K, dtype=torch.float32, device=DEVICE)
        K[:2] *= size / full_size
        viewmat = torch.tensor(view.viewmat, dtype=torch.float32, device=DEVICE)
        image, alpha, _ = render_view(params, viewmat, K, size, size, SH_DEGREE, mode="RGB+ED")
        center = -viewmat[:3, :3].T @ viewmat[:3, 3]
        points = center + (pixel_rays(K, size, size) @ viewmat[:3, :3]) * image[..., 3:4]
        below = (offset - points @ n).cpu().numpy()
        pick = (mask > 0) & (alpha.cpu().numpy() > 0.5)
        values = below[pick]
        gaps.append(values[rng.permutation(len(values))[:CEILING_SAMPLES_PER_VIEW]])
        views += 1
        if views == CEILING_VIEWS:
            break
    if not gaps:
        return None
    values = np.concatenate(gaps)
    return {"views": views, "median_cm": round(float(np.median(values)) * 100, 1),
            "below_10cm": round(float(np.mean(values > 0.10)), 3), "below_30cm": round(float(np.mean(values > 0.30)), 3)}


def check(checks: list, name: str, ok: bool, detail: str) -> None:
    checks.append({"check": name, "status": "ok" if ok else "warn", "detail": detail})


def run(run_dir: Path) -> None:
    manifest = read(run_dir / "keyframes.json")
    sfm = read(run_dir / "sfm" / "summary.json")
    rig = read(run_dir / "sfm" / "rig_calibration.json")
    imu = read(run_dir / "imu_alignment.json")
    planes = read(run_dir / "sfm" / "metric_checks.json")
    people = read(run_dir / "masks_gs" / "summary.json")
    floor = read(run_dir / "floor" / "summary.json")
    ceiling = read(run_dir / "ceiling" / "summary.json")
    mvs = read(run_dir / "mvs" / "summary.json")
    prior =(read(run_dir / "gs_prior" / "metrics.json") or [None])[-1]
    final = (read(run_dir / "gs" / "metrics.json") or [None])[-1]
    fusion = read(run_dir / "mesh" / "fusion_summary.json")
    sim = read(run_dir / "mesh" / "summary.json")

    checks: list = []
    report: dict = {"run": str(run_dir), "video": manifest["video"] if manifest else None}
    if manifest:
        used = sum(k["blur_px"] <= 3.0 for k in manifest["keyframes"])
        report["keyframes"] = {"total": len(manifest["keyframes"]), "sharp_enough": used}
        check(checks, "keyframes sharp", used >= 0.6 * len(manifest["keyframes"]),
              f"{used}/{len(manifest['keyframes'])} keyframes under 3 px blur")
    if sfm:
        report["sfm"] = {k: sfm[k] for k in ("registered_frames", "total_frames", "points3D",
                                             "mean_reprojection_error_px")}
        check(checks, "sfm registration", sfm["registered_frames"] >= 0.95 * sfm["total_frames"],
              f"{sfm['registered_frames']}/{sfm['total_frames']} frames registered")
        check(checks, "sfm reprojection", sfm["mean_reprojection_error_px"] <= 1.5,
              f"{sfm['mean_reprojection_error_px']:.2f} px mean")
    if rig:
        report["rig"] = {"rotation_from_nominal_deg": rig["rotation_from_nominal_deg"]}
        check(checks, "lens rig", rig["rotation_from_nominal_deg"] <= 1.0,
              f"lens 1 rotated {rig['rotation_from_nominal_deg']:.2f} deg from nominal")
    if imu:
        report["imu"] = {k: imu[k] for k in ("passed", "scale", "scale_split", "free_gravity_norm")}
        check(checks, "imu scale", bool(imu["passed"]),
              f"halves agree to {imu['scale_split']:.1%}, free gravity {imu['free_gravity_norm']:.2f} m/s^2")
    if planes:
        report["planes"] = {k: planes.get(k) for k in ("room_height_m", "desk_height_m", "camera_height_median_m",
                                                       "camera_height_min_m")}
        room = planes.get("room_height_m")
        check(checks, "room height", room is not None and 2.0 <= room <= 6.0,
              f"floor to ceiling {room:.2f} m" if room else "no ceiling layer found")
    if people:
        report["people"] = {k: people[k] for k in ("person_gaussians", "views_with_added_mask", "mean_added_fraction")}
        report["people"]["clusters_removed"] = sum(c["kept"] for c in people.get("clusters", []))
        check(checks, "people masks", people["mean_added_fraction"] <= 0.05,
              f"{report['people']['clusters_removed']} people clusters, "
              f"{people['mean_added_fraction']:.2%} of pixels added to masks on average")
    if floor:
        report["floor"] = {k: floor.get(k) for k in ("enabled", "views_with_floor", "sfm_floor_points_in_mask",
                                                     "sfm_points_above_floor_in_mask")}
        if floor.get("enabled"):
            check(checks, "floor masks", floor["sfm_points_above_floor_in_mask"] <= 0.03,
                  f"{floor['sfm_floor_points_in_mask']:.0%} of floor points covered, "
                  f"{floor['sfm_points_above_floor_in_mask']:.1%} of points above the floor wrongly included")
        else:
            check(checks, "floor masks", False, f"floor constraint disabled: {floor.get('reason')}")
    if ceiling:
        report["ceiling"] = {k: ceiling.get(k) for k in ("enabled", "views_with_ceiling", "footprint_m2",
                                                         "footprint_pixels_kept", "sfm_ceiling_points_in_mask",
                                                         "sfm_points_below_ceiling_in_mask")}
        if ceiling.get("enabled"):
            check(checks, "ceiling masks", ceiling["sfm_points_below_ceiling_in_mask"] <= 0.03,
                  f"{ceiling['footprint_m2']:.0f} m2 of ceiling, {ceiling['sfm_ceiling_points_in_mask']:.0%} of "
                  f"ceiling points covered, {ceiling['sfm_points_below_ceiling_in_mask']:.1%} of points below "
                  f"the ceiling wrongly included")
        else:
            check(checks, "ceiling masks", False, f"ceiling constraint disabled: {ceiling.get('reason')}")
    if mvs:
        report["mvs"] = {k: mvs[k] for k in ("points", "views", "depth_maps", "patch_match_minutes", "fusion_minutes")}
        check(checks, "mvs points", mvs["points"] >= 1_000_000,
              f"{mvs['points'] / 1e6:.1f} M dense points from {mvs['depth_maps']}/{mvs['views']} depth maps")
    for label, metrics in (("prior", prior), ("final", final)):
        if metrics:
            report[f"gs_{label}"] = {k: metrics[k] for k in ("psnr", "ssim", "gaussians", "minutes")}
            report[f"gs_{label}"]["init"] = metrics.get("init", "sfm")
            report[f"gs_{label}"]["strategy"] = metrics.get("strategy", "default")
    if prior and final:
        check(checks, "final vs prior PSNR", final["psnr"] >= prior["psnr"] - 0.3,
              f"held-out PSNR {final['psnr']:.2f} (prior {prior['psnr']:.2f})")

    if planes and planes.get("floor") and "normal" in planes["floor"]:
        probes, normal = low_view_probes(run_dir, planes["floor"])
        models = {}
        for label, folder in (("prior", "gs_prior"), ("final", "gs")):
            params = load_splats(run_dir / folder / "checkpoint.pt")
            if params is not None:
                models[label] = params
                report[f"low_view_floor_{label}"] = summarize_heights(
                    surface_heights(params, probes, normal, float(planes["floor"]["offset"])))
        low_views(run_dir, models, probes, normal)
        if "low_view_floor_final" in report:
            final_low = report["low_view_floor_final"]
            check(checks, "low-view floor", final_low["median_cm"] <= 10.0,
                  f"from 30 cm, rays to floor points stop {final_low['median_cm']} cm above the floor (median)"
                  + (f", prior {report['low_view_floor_prior']['median_cm']} cm" if "low_view_floor_prior" in report else ""))
        del models
        torch.cuda.empty_cache()

    if ceiling and ceiling.get("enabled"):
        normal, offset = np.array(ceiling["plane"]["normal"]), float(ceiling["plane"]["offset"])
        for label, folder in (("prior", "gs_prior"), ("final", "gs")):
            params = load_splats(run_dir / folder / "checkpoint.pt")
            if params is not None:
                gaps = ceiling_gaps(run_dir, params, normal, offset)
                if gaps:
                    report[f"ceiling_gap_{label}"] = gaps
            del params
            torch.cuda.empty_cache()
        if "ceiling_gap_final" in report:
            gap = report["ceiling_gap_final"]
            check(checks, "held-out ceiling", gap["median_cm"] <= 10.0,
                  f"on ceiling pixels of {gap['views']} held-out views the surface is {gap['median_cm']} cm below "
                  f"the ceiling (median)" + (f", prior {report['ceiling_gap_prior']['median_cm']} cm"
                                              if "ceiling_gap_prior" in report else ""))

    if fusion:
        report["mesh"] = {k: fusion[k] for k in ("faces", "depth_kept_fraction")}
    if sim:
        drop = sim["drop_test"]
        report["sim"] = {"collision_boxes": sim["collision"]["boxes"], "room_height_m": sim["room_height_m"],
                         "collision_desk_top_m": sim.get("collision_desk_top_m"), "drop_test": drop}
        bad = drop["fell_through_floor"] + drop["passed_through_surface"] + drop["left_room_bounds"]
        check(checks, "collision drop test", bad == 0,
              f"{drop['balls']} balls: {drop['fell_through_floor']} through floor, "
              f"{drop['passed_through_surface']} through surfaces, {drop['left_room_bounds']} left the room")

    report["checks"] = checks
    report["status"] = "ok" if all(c["status"] == "ok" for c in checks) else "warn"
    (run_dir / "report.json").write_text(json.dumps(report, indent=1))
    lines = [f"run {run_dir}: {report['status'].upper()}"]
    lines += [f"  [{c['status']:4s}] {c['check']}: {c['detail']}" for c in checks]
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    run(parser.parse_args().run)


if __name__ == "__main__":
    main()
