"""Stage 4: loosely coupled visual-inertial alignment of the SfM model.

SfM gives poses up to an unknown similarity. The IMU fixes it:
  1. gyro vs SfM rotation  -> IMU-to-camera rotation, time offset, gyro bias
  2. accelerometer vs SfM trajectory -> metric scale, gravity direction, accelerometer bias

Between registered keyframes i and j, with f the measured specific force:
    v_j   = v_i + g dt + integral(R f) - integral(R) b
    s p_j = s p_i + v_i dt + g dt^2 / 2 + double_integral(R f) - double_integral(R) b

Two independent checks guard the result: gravity is first solved without a magnitude
constraint and must come out near 9.81 m/s^2, and the two halves of the video must agree on scale.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation, Slerp

GRAVITY = 9.80665
OFFSET_SEARCH_S = 0.06
OFFSET_STEP_S = 0.001
HUBER_DELTA = 2.0
MAX_GRAVITY_ERROR = 0.5  # m/s^2, on the unconstrained estimate
MAX_SCALE_SPLIT = 0.05  # relative disagreement between video halves


@dataclass
class Trajectory:
    t: np.ndarray
    R_world_rig: np.ndarray
    p_world_rig: np.ndarray


def load_trajectory(model: pycolmap.Reconstruction, manifest: dict) -> Trajectory:
    """Rig poses (the lens 0 center view) at each registered keyframe."""
    by_name = {im.name: im for im in model.images.values() if im.has_pose}
    t, rotations, positions = [], [], []
    for key in manifest["keyframes"]:
        image = by_name.get(f"lens0_center/{key['frame']:06d}.jpg")
        if image is None:
            continue
        t.append(key["t"])
        rotations.append(image.cam_from_world().rotation.matrix().T)
        positions.append(image.projection_center())
    if len(t) < 20:
        raise RuntimeError(f"only {len(t)} registered keyframes, too few for IMU alignment")
    return Trajectory(np.array(t), np.array(rotations), np.array(positions))


def integrate_gyro(t: np.ndarray, gyro: np.ndarray) -> Rotation:
    """Orientation of the IMU relative to its first sample, at every sample."""
    dt = np.diff(t)
    mid = 0.5 * (gyro[1:] + gyro[:-1])
    steps = Rotation.from_rotvec(mid * dt[:, None]).as_quat()
    quats = np.empty((len(t), 4))
    x, y, z, w = 0.0, 0.0, 0.0, 1.0
    quats[0] = (x, y, z, w)
    for i, (bx, by, bz, bw) in enumerate(steps.tolist(), start=1):
        x, y, z, w = (
            w * bx + x * bw + y * bz - z * by,
            w * by - x * bz + y * bw + z * bx,
            w * bz + x * by - y * bx + z * bw,
            w * bw - x * bx - y * by - z * bz,
        )
        norm = (x * x + y * y + z * z + w * w) ** 0.5
        x, y, z, w = x / norm, y / norm, z / norm, w / norm
        quats[i] = (x, y, z, w)
    return Rotation.from_quat(quats)


def _kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation R minimizing |a - R b|."""
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1.0, 1.0, d]) @ vt


def calibrate_gyro(traj: Trajectory, imu_t: np.ndarray, gyro: np.ndarray) -> dict:
    """Find R_rig_imu, the IMU time offset and gyro bias from relative rotations."""
    rig = Rotation.from_matrix(traj.R_world_rig)
    rig_rel = (rig[:-1].inv() * rig[1:]).as_rotvec()
    dt = np.diff(traj.t)
    usable = dt < 1.0
    bias = np.zeros(3)
    best = {}
    for _ in range(3):
        slerp = Slerp(imu_t, integrate_gyro(imu_t, gyro - bias))
        best = {"residual": np.inf}
        for offset in np.arange(-OFFSET_SEARCH_S, OFFSET_SEARCH_S + 1e-9, OFFSET_STEP_S):
            q = slerp(np.clip(traj.t + offset, imu_t[0], imu_t[-1]))
            imu_rel = (q[:-1].inv() * q[1:]).as_rotvec()
            R = _kabsch(rig_rel[usable], imu_rel[usable])
            residual = float(np.median(np.linalg.norm(rig_rel[usable] - imu_rel[usable] @ R.T, axis=1)))
            if residual < best["residual"]:
                best = {"residual": residual, "offset": float(offset), "R_rig_imu": R, "imu_rel": imu_rel}
        rate_error = (best["R_rig_imu"].T @ rig_rel.T).T - best["imu_rel"]
        bias = bias - np.median(rate_error[usable] / dt[usable][:, None], axis=0)
    best["bias"] = bias
    best["residual_deg"] = float(np.degrees(best["residual"]))
    return best


def preintegrate(traj: Trajectory, imu_t: np.ndarray, accel: np.ndarray, gyro: np.ndarray, cal: dict) -> list[dict]:
    """World-frame integrals of the specific force between consecutive keyframes."""
    orientation = Slerp(imu_t, integrate_gyro(imu_t, gyro - cal["bias"]))
    R_rig_imu = Rotation.from_matrix(cal["R_rig_imu"])
    rig = Rotation.from_matrix(traj.R_world_rig)
    times = traj.t + cal["offset"]
    segments = []
    for k in range(len(times) - 1):
        t0, t1 = times[k], times[k + 1]
        inside = imu_t[(imu_t > t0) & (imu_t < t1)]
        if t1 - t0 >= 1.0 or len(inside) < 5:
            continue
        ts = np.r_[t0, inside, t1]
        q = orientation(ts)
        R_world_imu = (rig[k] * R_rig_imu) * (q[0].inv() * q)
        f = np.column_stack([np.interp(ts, imu_t, accel[:, c]) for c in range(3)])
        world_f = R_world_imu.apply(f)
        matrices = R_world_imu.as_matrix()
        h = np.diff(ts)
        beta, alpha = np.zeros(3), np.zeros(3)
        B, C = np.zeros((3, 3)), np.zeros((3, 3))
        for j in range(len(h)):
            step = 0.5 * (world_f[j] + world_f[j + 1])
            step_r = 0.5 * (matrices[j] + matrices[j + 1])
            alpha += beta * h[j] + 0.5 * step * h[j] ** 2
            C += B * h[j] + 0.5 * step_r * h[j] ** 2
            beta += step * h[j]
            B += step_r * h[j]
        segments.append({"i": k, "j": k + 1, "dt": t1 - t0, "alpha": alpha, "beta": beta, "B": B, "C": C})
    return segments


def _solve(traj: Trajectory, segments: list[dict], g_fixed: np.ndarray | None = None) -> dict:
    """Huber-weighted linear solve for scale, gravity, accelerometer bias and velocities."""
    index = sorted({s["i"] for s in segments} | {s["j"] for s in segments})
    slot = {k: n for n, k in enumerate(index)}
    n_g = 0 if g_fixed is not None else 3
    n_head = 1 + n_g + 3
    n_x = n_head + 3 * len(index)
    A = np.zeros((6 * len(segments), n_x))
    y = np.zeros(6 * len(segments))
    for r, s in enumerate(segments):
        dt, vi, vj = s["dt"], n_head + 3 * slot[s["i"]], n_head + 3 * slot[s["j"]]
        row = 6 * r
        pos_weight = 1.0 / dt
        A[row : row + 3, 0] = (traj.p_world_rig[s["j"]] - traj.p_world_rig[s["i"]]) * pos_weight
        A[row : row + 3, vi : vi + 3] = -np.eye(3) * dt * pos_weight
        A[row : row + 3, 1 + n_g : 4 + n_g] = s["C"] * pos_weight
        rhs_pos = s["alpha"].copy()
        A[row + 3 : row + 6, vj : vj + 3] = np.eye(3)
        A[row + 3 : row + 6, vi : vi + 3] = -np.eye(3)
        A[row + 3 : row + 6, 1 + n_g : 4 + n_g] = s["B"]
        rhs_vel = s["beta"].copy()
        if g_fixed is None:
            A[row : row + 3, 1:4] = -np.eye(3) * 0.5 * dt ** 2 * pos_weight
            A[row + 3 : row + 6, 1:4] = -np.eye(3) * dt
        else:
            rhs_pos += 0.5 * g_fixed * dt ** 2
            rhs_vel += g_fixed * dt
        y[row : row + 3] = rhs_pos * pos_weight
        y[row + 3 : row + 6] = rhs_vel

    weights = np.ones(len(y))
    x = np.zeros(n_x)
    for _ in range(8):
        x = np.linalg.lstsq(A * weights[:, None], y * weights, rcond=None)[0]
        residual = A @ x - y
        sigma = max(1.4826 * np.median(np.abs(residual)), 1e-6)
        z = np.abs(residual) / (HUBER_DELTA * sigma)
        weights = np.sqrt(1.0 / np.maximum(z, 1.0))
    return {
        "scale": float(x[0]),
        "gravity": x[1:4].copy() if g_fixed is None else g_fixed.copy(),
        "accel_bias": x[1 + n_g : 4 + n_g].copy(),
        "residual_rms": float(np.sqrt(np.mean((A @ x - y) ** 2))),
    }


def solve_scale_gravity(traj: Trajectory, segments: list[dict]) -> dict:
    free = _solve(traj, segments)
    direction = free["gravity"] / np.linalg.norm(free["gravity"])
    constrained = free
    for _ in range(4):
        constrained = _solve(traj, segments, g_fixed=direction * GRAVITY)
        # Re-estimate the direction with scale and bias held at the constrained solution.
        direction = _refine_gravity_direction(traj, segments, constrained)
    constrained = _solve(traj, segments, g_fixed=direction * GRAVITY)
    half = len(segments) // 2
    first = _solve(traj, segments[:half], g_fixed=direction * GRAVITY)["scale"]
    second = _solve(traj, segments[half:], g_fixed=direction * GRAVITY)["scale"]
    return {
        "free_gravity_norm": float(np.linalg.norm(free["gravity"])),
        "free_scale": free["scale"],
        "scale": constrained["scale"],
        "gravity_world": constrained["gravity"],
        "accel_bias": constrained["accel_bias"],
        "residual_rms": constrained["residual_rms"],
        "scale_first_half": first,
        "scale_second_half": second,
        "scale_split": abs(first - second) / constrained["scale"],
    }


def _refine_gravity_direction(traj: Trajectory, segments: list[dict], solution: dict) -> np.ndarray:
    """Least-squares gravity from velocity-free triples, holding scale and bias."""
    lhs, rhs = [], []
    s, b = solution["scale"], solution["accel_bias"]
    for first, second in zip(segments[:-1], segments[1:]):
        if first["j"] != second["i"]:
            continue
        d1, d2 = first["dt"], second["dt"]
        dp1 = traj.p_world_rig[first["j"]] - traj.p_world_rig[first["i"]]
        dp2 = traj.p_world_rig[second["j"]] - traj.p_world_rig[second["i"]]
        a1 = first["alpha"] - first["C"] @ b
        a2 = second["alpha"] - second["C"] @ b
        beta1 = first["beta"] - first["B"] @ b
        # v_i from the first segment, then predict the second displacement.
        known = s * dp2 - a2 - d2 * ((s * dp1 - a1) / d1 + beta1)
        coefficient = 0.5 * d2 ** 2 + d2 * 0.5 * d1
        lhs.append(coefficient)
        rhs.append(known)
    lhs, rhs = np.array(lhs), np.array(rhs)
    g = np.median(rhs / lhs[:, None], axis=0)
    return g / np.linalg.norm(g)


def apply_alignment(model: pycolmap.Reconstruction, solution: dict) -> pycolmap.Sim3d:
    """Scale to meters and rotate so gravity points along -Z."""
    down = solution["gravity_world"] / np.linalg.norm(solution["gravity_world"])
    rotation, _ = Rotation.align_vectors([[0.0, 0.0, -1.0]], [down])
    transform = pycolmap.Sim3d(solution["scale"], pycolmap.Rotation3d(rotation.as_matrix()), np.zeros(3))
    model.transform(transform)
    centers = np.array([im.projection_center() for im in model.images.values() if im.has_pose])
    origin = np.median(centers, axis=0)
    shift = pycolmap.Sim3d(1.0, pycolmap.Rotation3d(np.eye(3)), -origin)
    model.transform(shift)
    return transform


def lens_baseline(model: pycolmap.Reconstruction) -> float:
    """Distance between the two lens centers, in model units."""
    rig = next(iter(model.rigs.values()))
    folder_of_camera = {im.camera_id: im.name.split("/")[0] for im in model.images.values()}
    sensor = next(s for s in rig.non_ref_sensors if folder_of_camera[s.id] == "lens1_center")
    pose = rig.sensor_from_rig(sensor)
    return float(np.linalg.norm(pose.rotation.matrix().T @ np.array(pose.translation)))


def run(run_dir: Path, model_name: str) -> None:
    manifest = json.loads((run_dir / "keyframes.json").read_text())
    imu = np.load(run_dir / "imu.npz")
    model = pycolmap.Reconstruction(run_dir / "sfm" / model_name)
    traj = load_trajectory(model, manifest)

    calibration = calibrate_gyro(traj, imu["t"], imu["gyro"])
    print(f"gyro: median residual {calibration['residual_deg']:.3f} deg per keyframe step, "
          f"time offset {calibration['offset'] * 1e3:.1f} ms, bias {np.degrees(calibration['bias']).round(3).tolist()} deg/s")
    segments = preintegrate(traj, imu["t"], imu["accel"], imu["gyro"], calibration)
    solution = solve_scale_gravity(traj, segments)
    gravity_error = abs(solution["free_gravity_norm"] - GRAVITY)
    passed = (solution["scale"] > 0 and gravity_error <= MAX_GRAVITY_ERROR
              and solution["scale_split"] <= MAX_SCALE_SPLIT)

    report = {
        "passed": passed,
        "source_model": model_name,
        "lens_baseline_m_after_scaling": lens_baseline(model) * solution["scale"],
        "keyframes_used": len(traj.t),
        "segments": len(segments),
        "gyro_residual_deg": calibration["residual_deg"],
        "time_offset_ms": calibration["offset"] * 1e3,
        "gyro_bias_deg_s": np.degrees(calibration["bias"]).tolist(),
        "R_rig_imu": calibration["R_rig_imu"].tolist(),
        "free_gravity_norm": solution["free_gravity_norm"],
        "free_scale": solution["free_scale"],
        "scale": solution["scale"],
        "scale_first_half": solution["scale_first_half"],
        "scale_second_half": solution["scale_second_half"],
        "scale_split": solution["scale_split"],
        "accel_bias": solution["accel_bias"].tolist(),
        "residual_rms": solution["residual_rms"],
    }
    (run_dir / "imu_alignment.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "R_rig_imu"}, indent=1))
    if not passed:
        raise SystemExit("IMU alignment failed its checks, so no metric model was written")

    apply_alignment(model, solution)
    out = run_dir / "sfm" / "metric"
    out.mkdir(exist_ok=True)
    model.write(out)
    print(f"metric model written to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", default="calibrated", help="reconstruction folder under sfm/")
    args = parser.parse_args()
    run(args.run, args.model)


if __name__ == "__main__":
    main()
