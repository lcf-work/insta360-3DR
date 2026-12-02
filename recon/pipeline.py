"""Run the full .insv to 3D Gaussian Splatting, mesh and simulation pipeline.

Finished stages are skipped, so an interrupted run can simply be started again.
Use --from STAGE to redo that stage and everything after it, and --until STAGE to stop after it.
--skip people|floor|mvs|ceiling leaves out an optional stage, e.g. people for a video with nobody walking by.

    python -m recon.pipeline --video insta360/capture4/VID_..._016.insv --run runs/lab_016_v2

Stages:
  extract  keyframes and 10 pinhole views per keyframe, IMU samples
  masks    lens circle, hand and stick polygons, people (Mask R-CNN)
  sfm      rig-aware COLMAP, sequential then loop-closure matching
  rig      lens-to-lens calibration
  imu      metric scale and gravity from the IMU
  planes   floor, desk and ceiling planes from the metric SfM points
  prior    a first 3DGS model, used only to build the people and floor masks
  people   people that the detector missed in some frames, found by multi-view voting   (optional)
  floor    pixels that see the floor, for the floor constraint                            (optional)
  mvs      dense MVS point cloud that the final model starts from (runs in .venv-mvs)     (optional)
  ceiling  pixels that see the ceiling, for the ceiling constraint                         (optional)
  train    the final 3DGS model: MVS start, MCMC densification, completed masks, floor and ceiling constraints
  mesh     TSDF fusion of the final model's depth
  sim      MuJoCo, USD and OBJ/GLB export with box collision and a drop test
  report   one JSON with every stage's key numbers and pass/warn checks
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

OPTIONAL = ("people", "floor", "mvs", "ceiling")
MVS_SETUP = ("uv venv .venv-mvs --python 3.11 && "
             "uv pip install --python .venv-mvs/bin/python -r requirements-mvs.txt")


def masks(a) -> str:
    """The people stage completes the detector's masks; without it the detector's masks are used."""
    return "masks" if "people" in a.skip else "masks_gs"


def target_arg(value: str) -> str:
    text = value.strip().lower()
    if text == "auto":
        return "auto"
    if int(text) < 0:
        raise argparse.ArgumentTypeError("must be 'auto' or a non-negative integer")
    return str(int(text))


def train_command(a) -> list[str]:
    command = ["recon.train_gs", "--run", str(a.run), "--out", "gs", "--masks", masks(a)]
    if "floor" not in a.skip:
        command += ["--floor", "floor"]
    if "ceiling" not in a.skip:
        command += ["--ceiling", "ceiling"]
    if "mvs" not in a.skip:  # MCMC is only tested from the dense start; without MVS the old setup is kept
        command += ["--init", "mvs/fused.ply", "--strategy", "mcmc"]
    command += ["--target-gaussians", a.target_gaussians]
    return command


STAGES = (
    ("extract", "keyframes.json", lambda a: ["recon.extract", "--video", str(a.video), "--run", str(a.run)]),
    ("masks", "masks_summary.json", lambda a: ["recon.masks", "--run", str(a.run), "--self-mask", str(a.self_mask)]),
    ("sfm", "sfm/summary.json", lambda a: ["recon.sfm", "--run", str(a.run)]),
    ("rig", "sfm/rig_calibration.json", lambda a: ["recon.rig_calib", "--run", str(a.run)]),
    ("imu", "sfm/metric/images.bin", lambda a: ["recon.imu_align", "--run", str(a.run)]),
    ("planes", "sfm/metric_checks.json", lambda a: ["recon.planes", "--run", str(a.run)]),
    ("prior", "gs_prior/lab.ply",
     lambda a: ["recon.train_gs", "--run", str(a.run), "--out", "gs_prior", "--target-gaussians", "0"]),
    ("people", "masks_gs/summary.json",
     lambda a: ["recon.people", "--run", str(a.run), "--self-mask", str(a.self_mask)]),
    ("floor", "floor/summary.json", lambda a: ["recon.floor", "--run", str(a.run), "--masks", masks(a)]),
    ("mvs", "mvs/summary.json", lambda a: ["recon.mvs", "--run", str(a.run), "--masks", masks(a)]),
    ("ceiling", "ceiling/summary.json", lambda a: ["recon.ceiling", "--run", str(a.run), "--masks", masks(a)]),
    ("train", "gs/lab.ply", train_command),
    ("mesh", "mesh/fused.ply", lambda a: ["recon.mesh", "--run", str(a.run), "--masks", masks(a)]),
    ("sim", "mesh/summary.json", lambda a: ["recon.sim_export", "--run", str(a.run)]),
    ("report", "report.json", lambda a: ["recon.report", "--run", str(a.run)]),
)


def main() -> int:
    names = [stage[0] for stage in STAGES]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--self-mask", type=Path, default=Path("configs/self_mask_selfie_stick.json"))
    parser.add_argument("--from", dest="start", choices=names, help="redo this stage and all later ones")
    parser.add_argument("--until", choices=names, help="stop after this stage")
    parser.add_argument("--skip", nargs="+", choices=OPTIONAL, default=[], help="leave out these optional stages")
    parser.add_argument("--mvs-python", type=Path, default=Path(".venv-mvs/bin/python"),
                        help="Python with the CUDA build of pycolmap, for the mvs stage")
    parser.add_argument("--target-gaussians", type=target_arg, default="auto",
                        help="final 3DGS Gaussian budget ('auto' scales by metric surface area, 0 disables)")
    parser.add_argument("--dry-run", action="store_true", help="show what would run")
    args = parser.parse_args()

    for path in (args.video, args.self_mask):
        if not path.exists():
            parser.error(f"{path} does not exist")
    if "mvs" not in args.skip and not args.dry_run and not args.mvs_python.exists():
        parser.error(f"{args.mvs_python} does not exist. Create it with: {MVS_SETUP} (or pass --skip mvs)")
    # Training from 4.5 M MVS points peaks near 9 GB on the GPU; without expandable segments the caching
    # allocator fragments and ran out of memory on a 16 GB card shared with the desktop.
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF",
                                                                   "expandable_segments:True")}
    first_forced = names.index(args.start) if args.start else len(names)
    last = names.index(args.until) if args.until else len(names) - 1
    rerun_rest = False
    for index, (name, marker, command) in enumerate(STAGES[: last + 1]):
        if name in args.skip:
            print(f"[skip] {name} (--skip)", flush=True)
            continue
        if not rerun_rest and index < first_forced and (args.run / marker).exists():
            print(f"[skip] {name}", flush=True)
            continue
        rerun_rest = True  # Later stages depend on this one's output.
        python = str(args.mvs_python) if name == "mvs" else sys.executable
        if args.dry_run:
            print(f"[would run] {name}: {python} -m {' '.join(command(args))}", flush=True)
            continue
        log = args.run / "logs" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        print(f"[run] {name} (log: {log})", flush=True)
        with log.open("w") as stream:
            code = subprocess.run([python, "-m", *command(args)], stdout=stream, stderr=subprocess.STDOUT,
                                  env=env).returncode
        if code:
            print(f"[failed] {name} exited with code {code}, see {log}", file=sys.stderr)
            return code
    report = args.run / "report.txt"
    if not args.dry_run and last == len(names) - 1 and report.exists():
        print(report.read_text(), end="", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
