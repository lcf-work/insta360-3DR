"""Stage 3: rig-aware structure from motion with COLMAP.

The ten pinhole views of a keyframe form one rigid rig. Reconstruction runs twice:
sequential matches give a first model, whose poses then select loop-closure pairs
(same place, similar viewing direction, far apart in time) for the final model.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pycolmap

# The lenses are back to back: lens 1 is lens 0 turned 180 degrees about the image Y axis.
R_LENS1_FROM_LENS0 = np.diag([-1.0, 1.0, -1.0])
LENS1_CENTER_IN_LENS0 = np.array([0.0, 0.0, -0.032])
MAX_FEATURES = 8000
SEQUENTIAL_OVERLAP = 12
LOOP_PAIRS_PER_IMAGE = 25
LOOP_MIN_FRAME_GAP = 3
LOOP_MAX_ANGLE_DEG = 60.0


def rig_config(manifest: dict) -> pycolmap.RigConfig:
    cameras = []
    for lens in (0, 1):
        for name, lens_from_view in manifest["views"].items():
            view_from_lens = np.array(lens_from_view).T
            is_ref = lens == 0 and name == "center"
            if lens == 0:
                rotation, translation = view_from_lens, np.zeros(3)
            else:
                rotation = view_from_lens @ R_LENS1_FROM_LENS0
                translation = -rotation @ LENS1_CENTER_IN_LENS0
            kwargs = {"ref_sensor": is_ref, "image_prefix": f"lens{lens}_{name}/"}
            if not is_ref:
                kwargs["cam_from_rig"] = pycolmap.Rigid3d(pycolmap.Rotation3d(rotation), translation)
            cameras.append(pycolmap.RigConfigCamera(**kwargs))
    return pycolmap.RigConfig(cameras=cameras)


def extract(run: Path, manifest: dict, db: Path) -> None:
    focal, center = manifest["focal_px"], manifest["image_size"] / 2.0
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = f"{focal},{focal},{center},{center}"
    reader.mask_path = str(run / "masks")
    options = pycolmap.FeatureExtractionOptions()
    options.max_image_size = manifest["image_size"]
    options.sift.max_num_features = MAX_FEATURES
    pycolmap.extract_features(
        db, run / "images", camera_mode=pycolmap.CameraMode.PER_FOLDER,
        reader_options=reader, extraction_options=options, device=pycolmap.Device.cpu,
    )
    with pycolmap.Database.open(db) as database:
        pycolmap.apply_rig_config([rig_config(manifest)], database)


def matching_options() -> pycolmap.FeatureMatchingOptions:
    options = pycolmap.FeatureMatchingOptions()
    options.skip_image_pairs_in_same_frame = True
    return options


def match_sequential(db: Path) -> None:
    pairing = pycolmap.SequentialPairingOptions()
    pairing.overlap = SEQUENTIAL_OVERLAP
    pairing.quadratic_overlap = True
    pairing.expand_rig_images = False
    pycolmap.match_sequential(db, matching_options=matching_options(), pairing_options=pairing,
                              device=pycolmap.Device.cpu)


def reconstruct(db: Path, images: Path, out: Path) -> pycolmap.Reconstruction:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    # The virtual views are exact by construction. Refining them per sensor makes BA singular,
    # because views of the blank ceiling have too few features to constrain their own extrinsics.
    options = pycolmap.GlobalPipelineOptions()
    options.mapper.refine_sensor_from_rig = False
    options.mapper.global_positioning.refine_sensor_from_rig = False
    bundle = options.mapper.bundle_adjustment
    bundle.refine_sensor_from_rig = False
    bundle.refine_focal_length = False
    bundle.refine_principal_point = False
    bundle.refine_extra_params = False
    models = pycolmap.global_mapping(db, images, out, options)
    if not models:
        raise RuntimeError("COLMAP produced no reconstruction")
    best = max(models, key=lambda k: models[k].num_reg_images())
    for key, model in models.items():
        print(f"model {key}: {model.num_reg_images()} images, {model.num_points3D()} points")
    return models[best]


def write_loop_pairs(model: pycolmap.Reconstruction, path: Path) -> int:
    images = [im for im in model.images.values() if im.has_pose]
    names = [im.name for im in images]
    frames = np.array([int(Path(n).stem) for n in names])
    order = {f: i for i, f in enumerate(np.unique(frames))}
    frame_rank = np.array([order[f] for f in frames])
    centers = np.array([im.projection_center() for im in images])
    dirs = np.array([im.viewing_direction() for im in images])
    extent = np.percentile(np.linalg.norm(centers - np.median(centers, axis=0), axis=1), 95)
    radius = 0.5 * extent
    min_dot = np.cos(np.deg2rad(LOOP_MAX_ANGLE_DEG))

    pairs = set()
    for i in range(len(images)):
        distance = np.linalg.norm(centers - centers[i], axis=1)
        dot = dirs @ dirs[i]
        candidates = np.flatnonzero(
            (distance < radius) & (dot > min_dot) & (np.abs(frame_rank - frame_rank[i]) >= LOOP_MIN_FRAME_GAP)
        )
        if not len(candidates):
            continue
        score = dot[candidates] - distance[candidates] / radius
        for j in candidates[np.argsort(-score)[:LOOP_PAIRS_PER_IMAGE]]:
            pairs.add(tuple(sorted((names[i], names[int(j)]))))
    path.write_text("".join(f"{a} {b}\n" for a, b in sorted(pairs)))
    return len(pairs)


def match_loops(db: Path, pairs: Path) -> None:
    pairing = pycolmap.ImportedPairingOptions()
    pairing.match_list_path = pairs
    pycolmap.match_image_pairs(db, matching_options=matching_options(), pairing_options=pairing,
                               device=pycolmap.Device.cpu)


def lens_reprojection(model: pycolmap.Reconstruction, sample_every: int = 5) -> dict:
    """Reprojection error per lens. A wrong lens-to-lens extrinsic shows up as an imbalance."""
    errors: dict[int, list[float]] = {0: [], 1: []}
    for image in model.images.values():
        if not image.has_pose or image.image_id % sample_every:
            continue
        lens = int(image.name[4])
        for point in image.points2D:
            if not point.has_point3D():
                continue
            projected = image.project_point(model.points3D[point.point3D_id].xyz)
            if projected is not None:
                errors[lens].append(float(np.linalg.norm(projected - point.xy)))
    return {
        f"lens{lens}_reprojection_px": {
            "observations": len(values),
            "median": float(np.median(values)) if values else None,
            "p95": float(np.percentile(values, 95)) if values else None,
        }
        for lens, values in errors.items()
    }


def report(model: pycolmap.Reconstruction, manifest: dict) -> dict:
    """Summarize quality, including how far refinement moved the rigid in-lens view geometry."""
    by_frame: dict[str, dict[str, pycolmap.Image]] = {}
    for image in model.images.values():
        if image.has_pose:
            folder, file = image.name.split("/")
            by_frame.setdefault(file, {})[folder] = image

    errors = []
    views = {k: np.array(v) for k, v in manifest["views"].items()}
    for group in by_frame.values():
        for lens in (0, 1):
            ref = group.get(f"lens{lens}_center")
            if ref is None:
                continue
            ref_from_world = ref.cam_from_world().rotation.matrix()
            for name, lens_from_view in views.items():
                image = group.get(f"lens{lens}_{name}")
                if image is None or name == "center":
                    continue
                measured = ref_from_world @ image.cam_from_world().rotation.matrix().T
                delta = measured.T @ lens_from_view
                errors.append(np.degrees(np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1))))

    summary = {
        "registered_images": model.num_reg_images(),
        "total_images": len(manifest["keyframes"]) * 10,
        "registered_frames": len(by_frame),
        "total_frames": len(manifest["keyframes"]),
        "points3D": model.num_points3D(),
        "mean_reprojection_error_px": model.compute_mean_reprojection_error(),
        "mean_track_length": model.compute_mean_track_length(),
        "in_lens_rig_drift_deg_median": float(np.median(errors)) if errors else None,
        "in_lens_rig_drift_deg_max": float(np.max(errors)) if errors else None,
        **lens_reprojection(model),
    }
    print(json.dumps(summary, indent=1), flush=True)
    return summary


def run(run_dir: Path, reuse_matches: bool) -> None:
    manifest = json.loads((run_dir / "keyframes.json").read_text())
    sfm = run_dir / "sfm"
    sfm.mkdir(exist_ok=True)
    db = sfm / "database.db"
    if reuse_matches:
        if not db.exists():
            raise FileNotFoundError(f"{db} is required by --reuse-matches")
        print("[1/5] reusing features", flush=True)
        print("[2/5] reusing sequential matches", flush=True)
    else:
        if db.exists():
            db.unlink()
        print("[1/5] extracting features", flush=True)
        extract(run_dir, manifest, db)
        print("[2/5] sequential matching", flush=True)
        match_sequential(db)
    print("[3/5] initial reconstruction", flush=True)
    initial = reconstruct(db, run_dir / "images", sfm / "initial")
    report(initial, manifest)
    print("[4/5] loop-closure matching", flush=True)
    pairs = sfm / "loop_pairs.txt"
    print(f"loop pairs: {write_loop_pairs(initial, pairs)}", flush=True)
    match_loops(db, pairs)
    print("[5/5] final reconstruction", flush=True)
    final = reconstruct(db, run_dir / "images", sfm / "final")
    best = sfm / "best"
    if best.exists():
        shutil.rmtree(best)
    best.mkdir()
    final.write(best)
    summary = report(final, manifest)
    (sfm / "summary.json").write_text(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reuse-matches", action="store_true", help="keep existing features and sequential matches")
    args = parser.parse_args()
    run(args.run, args.reuse_matches)


if __name__ == "__main__":
    main()
