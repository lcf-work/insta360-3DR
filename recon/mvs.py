"""Stage: dense MVS point cloud (COLMAP PatchMatch stereo and fusion), used to initialize the final 3DGS.

SfM gives about 0.5 M points, mostly at corners and texture, so plain floors and walls start almost
empty and the Gaussians that grow there float above the surface (haze from low views). MVS estimates a
depth for every pixel of every view and keeps the depths that at least 3 views agree on: about 19 M
points on all visible surfaces.

Runs in .venv-mvs, whose pycolmap is the CUDA build (the project venv's pycolmap has no CUDA):
    .venv-mvs/bin/python -m recon.mvs --run runs/lab_015_v2 [--masks masks_gs] [--limit N]

Only training keyframes are used, so the held-out views never shape the geometry. The selection
repeats recon.train_gs's split (blur at most 3 px, every 8th usable keyframe held out); this module
cannot import it because .venv-mvs has no torch. Masked pixels are ignored in fusion.

Writes <run>/mvs/fused.ply and <run>/mvs/summary.json. The rest of the COLMAP workspace is deleted after
fusion unless --keep-maps is given: the depth and normal maps (about 21 GB for 2200 views), two copies of
the sparse model (1.3 GB for 3560 views) and the linked images and masks. If the stage is interrupted
after PatchMatch, mvs/patch_match.json lets the next run go straight to fusion.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import pycolmap

MAX_BLUR = 3.0  # recon.train_gs --max-blur default
TEST_EVERY = 8  # recon.train_gs --test-every default


def training_frames(run: Path, model: pycolmap.Reconstruction) -> set[int]:
    manifest = json.loads((run / "keyframes.json").read_text())
    sharp = [k["frame"] for k in manifest["keyframes"] if k["blur_px"] <= MAX_BLUR]
    registered = {int(Path(im.name).stem) for im in model.images.values() if im.has_pose}
    usable = [f for f in sharp if f in registered]
    return set(usable) - set(usable[::TEST_EVERY])


def patch_match(run: Path, work: Path, args: argparse.Namespace, settings: dict) -> dict:
    model = pycolmap.Reconstruction(run / "sfm" / "metric")
    keep = training_frames(run, model)
    if args.limit:  # from the middle of the video: at the start the camera often stands still (no parallax)
        middle = max(0, len(keep) // 2 - args.limit // 2)
        keep = set(sorted(keep)[middle : middle + args.limit])
    for frame_id, frame in list(model.frames.items()):
        frames_of = {int(Path(model.images[d.id].name).stem) for d in frame.data_ids}
        if frame.has_pose and not (frames_of & keep):
            model.deregister_frame(frame_id)
    registered = [im for im in model.images.values() if im.has_pose]
    print(f"MVS on {len(registered)} views of {len(keep)} training keyframes", flush=True)

    if work.exists():
        shutil.rmtree(work)
    sparse = work / "input_sparse"
    sparse.mkdir(parents=True)
    model.write(sparse)
    # The views are already distortion-free pinhole images, so they are linked, not resampled.
    pycolmap.undistort_images(output_path=work, input_path=sparse, image_path=run / "images",
                              image_names=[im.name for im in registered],
                              copy_policy=pycolmap.FileCopyType.softlink,
                              num_patch_match_src_images=args.sources)
    for image in registered:  # fusion masks, named like the images; zero means ignore
        target = work / "masks" / f"{image.name}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        # Relative, so the links survive renaming or moving the project folder.
        target.symlink_to(os.path.relpath(run / args.masks / f"{image.name}.png", target.parent))

    # Photometric pass only, window step 2, 3 iterations: about 2 s per view. The full setting (geometric
    # pass, step 1, 5 iterations) was several times slower in a first try and was never run to the end.
    # These maps are noisier, and fusion's 3-view agreement removes most of that noise.
    options = pycolmap.PatchMatchOptions(max_image_size=args.size, geom_consistency=False, filter=True,
                                         gpu_index="0", window_radius=5, window_step=2, num_samples=15,
                                         num_iterations=3)
    started = time.time()
    pycolmap.patch_match_stereo(work, options=options)
    maps = len(list((work / "stereo" / "depth_maps").rglob("*.photometric.bin")))
    done = {**settings, "views": len(registered), "keyframes": len(keep), "depth_maps": maps,
            "minutes": (time.time() - started) / 60}
    print(f"patch match: {maps} depth maps in {done['minutes']:.1f} min", flush=True)
    if maps == 0:
        raise SystemExit("patch match produced no depth maps (see the 'no source images' warnings above)")
    (work / "patch_match.json").write_text(json.dumps(done, indent=1))
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--masks", default="masks_gs", help="mask folder under the run")
    parser.add_argument("--size", type=int, default=800, help="max image size for PatchMatch and fusion")
    parser.add_argument("--sources", type=int, default=8, help="source views per reference view")
    parser.add_argument("--cache-gb", type=float, default=6.0, help="RAM for depth, normal and colour maps in fusion")
    parser.add_argument("--limit", type=int, default=0, help="only N training keyframes from the middle (for tests)")
    parser.add_argument("--keep-maps", action="store_true", help="keep the depth and normal maps after fusion")
    args = parser.parse_args()
    run = args.run.resolve()
    work = run / "mvs"
    if not (run / args.masks).is_dir():
        parser.error(f"{run / args.masks} does not exist")

    settings = {"size": args.size, "sources": args.sources, "masks": args.masks, "limit": args.limit}
    marker = work / "patch_match.json"
    previous = json.loads(marker.read_text()) if marker.exists() else {}
    if previous and all(previous.get(k) == v for k, v in settings.items()):
        print(f"patch match: reusing {previous['depth_maps']} depth maps from an earlier run", flush=True)
        matched = previous
    else:
        matched = patch_match(run, work, args, settings)

    started = time.time()
    # use_cache matters: without it fusion first loads every bitmap, depth and normal map (26 GB for 2200
    # views at 800 px); with it at most cache_size GB stay in RAM and the rest is read again from disk.
    options = pycolmap.StereoFusionOptions(mask_path=str(work / "masks"), min_num_pixels=3, max_reproj_error=2.0,
                                           max_depth_error=0.01, max_normal_error=10.0, max_image_size=args.size,
                                           use_cache=True, cache_size=args.cache_gb)
    fused = pycolmap.stereo_fusion(work / "fused.ply", work, input_type="photometric", options=options,
                                   output_type="PLY")
    points = fused.num_points3D()
    del fused
    minutes = (time.time() - started) / 60
    print(f"fusion: {points} points in {minutes:.1f} min", flush=True)
    if points == 0:
        raise SystemExit("fusion produced no points")

    if not args.keep_maps:  # later stages read only fused.ply
        for entry in work.iterdir():
            if entry.name == "fused.ply":
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)  # does not follow the image and mask links inside
            else:
                entry.unlink()  # includes fused.ply.vis and the patch_match.json marker
    summary = {**matched, "patch_match_minutes": matched["minutes"], "fusion_minutes": minutes,
               "points": points, "maps_kept": args.keep_maps}
    del summary["minutes"]
    (work / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
