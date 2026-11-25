"""Pick sharp keyframes using the gyro: rotation during exposure predicts motion blur."""
from __future__ import annotations

import sys

import numpy as np

from .camera import pinhole_focal
from .insv import InsvData, read_insv


def rotational_blur_rad(data: InsvData) -> np.ndarray:
    """Camera rotation accumulated during each frame's exposure, in radians."""
    speed = np.linalg.norm(data.gyro_rps, axis=1)
    cumulative = np.r_[0.0, np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(data.imu_t_s))]
    half = data.exposure_s / 2.0
    start = np.interp(data.frame_t_s - half, data.imu_t_s, cumulative)
    end = np.interp(data.frame_t_s + half, data.imu_t_s, cumulative)
    return end - start


def select_keyframes(
    blur_px: np.ndarray,
    frame_t_s: np.ndarray,
    interval_s: float,
    max_blur_px: float,
    max_gap_s: float,
) -> np.ndarray:
    """Keep the sharpest frame per time bin, then fill gaps so tracking cannot break."""
    t = frame_t_s - frame_t_s[0]
    bins = (t / interval_s).astype(int)
    keep = set()
    for b in np.unique(bins):
        members = np.flatnonzero(bins == b)
        best = int(members[np.argmin(blur_px[members])])
        if blur_px[best] <= max_blur_px:
            keep.add(best)

    anchors = sorted(keep | {0, len(t) - 1})
    pending = list(zip(anchors[:-1], anchors[1:]))
    while pending:
        a, b = pending.pop()
        gap = t[b] - t[a]
        if gap <= max_gap_s or b - a < 2:
            continue
        # Split on the sharpest frame in the middle half, so each side strictly shrinks.
        members = np.flatnonzero((t >= t[a] + gap / 4) & (t <= t[b] - gap / 4))
        members = members[(members > a) & (members < b)]
        if not len(members):
            continue
        split = int(members[np.argmin(blur_px[members])])
        keep.add(split)
        pending += [(a, split), (split, b)]
    return np.array(sorted(keep), dtype=int)


def main() -> int:
    data = read_insv(sys.argv[1], int(sys.argv[2]))
    size, fov = 1600, 90.0
    blur = rotational_blur_rad(data) * pinhole_focal(size, fov)
    print(f"blur at {size}px/{fov:.0f}deg views, p10/50/90/99/max:",
          np.round(np.percentile(blur, [10, 50, 90, 99, 100]), 2).tolist())
    for interval in (0.4, 0.3, 0.25):
        k = select_keyframes(blur, data.frame_t_s, interval, max_blur_px=1.5, max_gap_s=0.6)
        gaps = np.diff(data.frame_t_s[k])
        print(f"interval={interval}s: keyframes={len(k)} images={len(k) * 10} "
              f"blur median={np.median(blur[k]):.2f}px max={blur[k].max():.2f}px "
              f"over_1.5px={(blur[k] > 1.5).sum()} largest_gap={gaps.max():.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
