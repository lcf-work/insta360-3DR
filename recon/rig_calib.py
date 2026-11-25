"""Stage 3b: calibrate the rigid transform between the two lenses from the SfM model.

The five views of one lens are exact by construction, so only one 6-DoF transform is unknown.
Rounds alternate between fitting it to points seen by both lenses and bundle adjustment
with the rig held fixed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

MAX_OBSERVATIONS = 400_000
MAX_INITIAL_ERROR_PX = 6.0
MAX_ROUNDS = 6
BA_ITERATIONS = 20
STOP_TRANSLATION_M = 5e-5
STOP_ROTATION_DEG = 2e-3


def _lens1_geometry(model: pycolmap.Reconstruction, manifest: dict):
    rig = next(iter(model.rigs.values()))
    folder_of_camera = {im.camera_id: im.name.split("/")[0] for im in model.images.values()}
    sensors = {folder_of_camera[s.id]: s for s in rig.non_ref_sensors}
    view_names = list(manifest["views"])
    view_from_lens = np.array([np.array(manifest["views"][n]).T for n in view_names])
    return rig, sensors, view_names, view_from_lens


def _read_lens1(rig, sensors) -> tuple[np.ndarray, np.ndarray]:
    pose = rig.sensor_from_rig(sensors["lens1_center"])
    return pose.rotation.matrix(), np.array(pose.translation)


def _write_lens1(rig, sensors, view_names, view_from_lens, R: np.ndarray, t: np.ndarray) -> None:
    for index, name in enumerate(view_names):
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(view_from_lens[index] @ R), view_from_lens[index] @ t)
        rig.set_sensor_from_rig(sensors[f"lens1_{name}"], pose)


def _cross_lens_observations(model: pycolmap.Reconstruction, view_names: list[str], rng: np.random.Generator):
    """Lens 1 observations of points that lens 0 also sees at least twice."""
    lens_of = {im.image_id: int(im.name[4]) for im in model.images.values()}
    view_of = {im.image_id: view_names.index(im.name.split("/")[0][6:]) for im in model.images.values()}
    ref_of_frame = {}
    for image in model.images.values():
        if image.has_pose and image.name.startswith("lens0_center/"):
            ref_of_frame[image.name.split("/")[1]] = image.cam_from_world()
    frame_of = {im.image_id: im.name.split("/")[1] for im in model.images.values()}

    records = []
    for point in model.points3D.values():
        elements = point.track.elements
        if sum(lens_of[e.image_id] == 0 for e in elements) < 2:
            continue
        for element in elements:
            if lens_of[element.image_id] == 1:
                records.append((element.image_id, element.point2D_idx, point.xyz))
    if len(records) > MAX_OBSERVATIONS:
        records = [records[i] for i in rng.choice(len(records), MAX_OBSERVATIONS, replace=False)]

    x_rig, uv, views = [], [], []
    for image_id, point2D_idx, xyz in records:
        reference = ref_of_frame.get(frame_of[image_id])
        if reference is None:
            continue
        x_rig.append(reference * xyz)
        uv.append(model.images[image_id].points2D[point2D_idx].xy)
        views.append(view_of[image_id])
    return np.array(x_rig), np.array(uv), np.array(views)


def _residuals(params, R0, t0, x_rig, uv, views, view_from_lens, focal, center):
    R = Rotation.from_rotvec(params[:3]).as_matrix() @ R0
    t = t0 + params[3:]
    x_lens = x_rig @ R.T + t
    x_view = np.einsum("nij,nj->ni", view_from_lens[views], x_lens)
    z = np.where(np.abs(x_view[:, 2]) < 1e-6, 1e-6, x_view[:, 2])
    projected = focal * x_view[:, :2] / z[:, None] + center
    return (projected - uv).ravel()


def _fit_lens1(model, rig, sensors, view_names, view_from_lens, rng):
    camera = next(iter(model.cameras.values()))
    focal, center = camera.params[0], camera.params[2]
    R0, t0 = _read_lens1(rig, sensors)
    x_rig, uv, views = _cross_lens_observations(model, view_names, rng)
    start = _residuals(np.zeros(6), R0, t0, x_rig, uv, views, view_from_lens, focal, center).reshape(-1, 2)
    keep = np.linalg.norm(start, axis=1) < MAX_INITIAL_ERROR_PX
    x_rig, uv, views = x_rig[keep], uv[keep], views[keep]
    solution = least_squares(
        _residuals, np.zeros(6), args=(R0, t0, x_rig, uv, views, view_from_lens, focal, center),
        loss="huber", f_scale=1.0, x_scale=np.full(6, 1e-3), max_nfev=30,
    )
    R = Rotation.from_rotvec(solution.x[:3]).as_matrix() @ R0
    t = t0 + solution.x[3:]
    final = solution.fun.reshape(-1, 2)
    return R, t, {
        "observations": int(keep.sum()),
        "median_error_before_px": float(np.median(np.linalg.norm(start[keep], axis=1))),
        "median_error_after_px": float(np.median(np.linalg.norm(final, axis=1))),
        "rotation_change_deg": float(np.degrees(np.linalg.norm(solution.x[:3]))),
        "translation_change_mm": float(np.linalg.norm(solution.x[3:]) * 1e3),
    }


def _bundle_adjust(model: pycolmap.Reconstruction) -> None:
    options = pycolmap.BundleAdjustmentOptions()
    options.refine_focal_length = False
    options.refine_principal_point = False
    options.refine_extra_params = False
    options.refine_sensor_from_rig = False
    options.refine_rig_from_world = True
    options.refine_points3D = True
    options.print_summary = False
    options.ceres.solver_options.max_num_iterations = BA_ITERATIONS
    pycolmap.bundle_adjustment(model, options)


def run(run_dir: Path, source: str, target: str) -> None:
    manifest = json.loads((run_dir / "keyframes.json").read_text())
    model = pycolmap.Reconstruction(run_dir / "sfm" / source)
    rig, sensors, view_names, view_from_lens = _lens1_geometry(model, manifest)
    rng = np.random.default_rng(0)
    nominal_R, nominal_t = _read_lens1(rig, sensors)
    start_error = model.compute_mean_reprojection_error()
    print(f"start: mean reprojection {start_error:.4f} px", flush=True)

    history = []
    for round_index in range(1, MAX_ROUNDS + 1):
        R, t, fit = _fit_lens1(model, rig, sensors, view_names, view_from_lens, rng)
        _write_lens1(rig, sensors, view_names, view_from_lens, R, t)
        _bundle_adjust(model)
        fit.update(round=round_index, mean_reprojection_px=model.compute_mean_reprojection_error(),
                   lens_center_distance=float(np.linalg.norm(R.T @ t)))
        history.append(fit)
        print(json.dumps(fit), flush=True)
        if fit["translation_change_mm"] < STOP_TRANSLATION_M * 1e3 and fit["rotation_change_deg"] < STOP_ROTATION_DEG:
            break

    R, t = _read_lens1(rig, sensors)
    delta = Rotation.from_matrix(R @ nominal_R.T).magnitude()
    result = {
        "start_mean_reprojection_px": start_error,
        "final_mean_reprojection_px": model.compute_mean_reprojection_error(),
        "rotation_from_nominal_deg": float(np.degrees(delta)),
        "lens1_center_in_rig_model_units": (-R.T @ t).tolist(),
        "nominal_lens1_center_in_rig": (-nominal_R.T @ nominal_t).tolist(),
        "R_lens1_from_rig": R.tolist(),
        "t_lens1_from_rig": t.tolist(),
        "rounds": history,
    }
    out = run_dir / "sfm" / target
    out.mkdir(exist_ok=True)
    model.write(out)
    (run_dir / "sfm" / "rig_calibration.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("rounds", "R_lens1_from_rig")}, indent=1), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", default="best")
    parser.add_argument("--target", default="calibrated")
    args = parser.parse_args()
    run(args.run, args.source, args.target)


if __name__ == "__main__":
    main()
