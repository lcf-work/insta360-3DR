"""Stage 1: decode keyframes and cut each fisheye lens into virtual pinhole views.

Output layout under the run directory:
    images/lens{L}_{view}/{frame:06d}.jpg
    valid/lens{L}_{view}.png    pixels that fall inside the usable lens circle
    keyframes.json              frame indices, timestamps, exposure, predicted blur, view geometry
    imu.npz                     timestamps (s), accelerometer (m/s^2), gyroscope (rad/s)
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np

from .camera import build_remap, default_views, lens_from_view, pinhole_focal
from .insv import read_insv
from .select_frames import rotational_blur_rad, select_keyframes

JPEG_QUALITY = 95


def _extract_lens(job: dict) -> int:
    cv2.setNumThreads(4)
    lens_index, wanted = job["lens_index"], set(job["keyframes"])
    last = max(wanted)
    views = default_views()
    maps = {}
    for view in views:
        mx, my, valid = build_remap(job["lens"], view, job["size"], job["fov"], job["video_size"], job["crop"])
        maps[view.name] = (mx, my)
        name = f"lens{lens_index}_{view.name}"
        (job["run"] / "images" / name).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(job["run"] / "valid" / f"{name}.png"), valid.astype(np.uint8) * 255)

    written = 0
    with av.open(str(job["video"])) as container:
        stream = container.streams.video[lens_index]
        stream.thread_type = "AUTO"
        for index, frame in enumerate(container.decode(stream)):
            if index in wanted:
                image = frame.to_ndarray(format="bgr24")
                for view in views:
                    mx, my = maps[view.name]
                    out = cv2.remap(image, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
                    path = job["run"] / "images" / f"lens{lens_index}_{view.name}" / f"{index:06d}.jpg"
                    if not cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                        raise OSError(f"failed to write {path}")
                    written += 1
            if index >= last:
                break
    return written


def run(video: Path, run_dir: Path, size: int, fov: float, interval: float, max_blur: float, max_gap: float) -> None:
    with av.open(str(video)) as container:
        n_frames = container.streams.video[0].frames
    data = read_insv(video, n_frames)
    blur_px = rotational_blur_rad(data) * pinhole_focal(size, fov)
    keyframes = select_keyframes(blur_px, data.frame_t_s, interval, max_blur, max_gap)

    (run_dir / "valid").mkdir(parents=True, exist_ok=True)
    jobs = [
        {
            "video": video, "run": run_dir, "lens_index": i, "lens": lens,
            "keyframes": keyframes.tolist(), "size": size, "fov": fov,
            "video_size": data.width, "crop": data.sensor_crop,
        }
        for i, lens in enumerate(data.lenses)
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        counts = list(pool.map(_extract_lens, jobs))
    expected = len(keyframes) * len(default_views())
    if counts != [expected, expected]:
        raise RuntimeError(f"wrote {counts} images per lens, expected {expected}")

    np.savez(run_dir / "imu.npz", t=data.imu_t_s, accel=data.accel_mps2, gyro=data.gyro_rps)
    manifest = {
        "video": str(video),
        "camera": data.model,
        "image_size": size,
        "fov_deg": fov,
        "focal_px": pinhole_focal(size, fov),
        "views": {v.name: lens_from_view(v).tolist() for v in default_views()},
        "lens_translation_m": [list(l.translation_m) for l in data.lenses],
        "keyframes": [
            {"frame": int(k), "t": float(data.frame_t_s[k]), "exposure": float(data.exposure_s[k]),
             "blur_px": float(blur_px[k])}
            for k in keyframes
        ],
    }
    (run_dir / "keyframes.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(keyframes)} keyframes, {sum(counts)} images written to {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--size", type=int, default=1600)
    parser.add_argument("--fov", type=float, default=90.0)
    parser.add_argument("--interval", type=float, default=0.4)
    parser.add_argument("--max-blur", type=float, default=1.5)
    parser.add_argument("--max-gap", type=float, default=0.6)
    args = parser.parse_args()
    run(args.video, args.run, args.size, args.fov, args.interval, args.max_blur, args.max_gap)


if __name__ == "__main__":
    main()
