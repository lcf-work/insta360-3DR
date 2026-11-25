"""Read IMU, frame timing and factory calibration from an Insta360 .insv file.

The trailer layout is undocumented. Everything here was derived from an Insta360 X5
clip (firmware v1.7.43) and is validated at load time, so an unsupported file fails
loudly instead of producing wrong data.

Trailer layout, relative to end of file:
    [index payload][id:u16][size:u32][32 zero bytes][trailer_size:u32][version:u32][magic:32]
Index payload: 10 zero bytes, then [id:u16][size:u32][offset_from_trailer_start:u32] entries.
"""
from __future__ import annotations

import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"8db42d694ccc418790edff439fe026bf"
FOOTER_SIZE = 78
REC_INFO = 0x0101
REC_IMU = 0x0003
REC_EXPOSURE = 0x0004

# Field numbers inside the REC_INFO protobuf message.
F_SERIAL, F_MODEL, F_FIRMWARE = 1, 2, 3
F_FIRST_FRAME_US = 24
F_SENSOR = 27  # {1: sensor w, 2: sensor h, 3: crop w, 4: crop h}
F_CALIBRATION = 54
F_IMU_RANGE = 65
F_VIDEO_SIZE = 44

LENS_TOKENS = 19
STANDARD_GRAVITY = 9.80665


@dataclass(frozen=True)
class LensCalibration:
    """Unified (Mei) omnidirectional model in factory sensor pixels."""

    xi: float
    fx: float
    fy: float
    cx: float
    cy: float
    ypr_deg: tuple[float, float, float]
    translation_m: tuple[float, float, float]
    k1: float
    k2: float
    k3: float
    p1: float
    p2: float
    sensor_size: int


@dataclass(frozen=True)
class InsvData:
    path: Path
    model: str
    serial: str
    firmware: str
    width: int
    height: int
    sensor_crop: int
    frame_t_s: np.ndarray
    exposure_s: np.ndarray
    imu_t_s: np.ndarray
    accel_mps2: np.ndarray
    gyro_rps: np.ndarray
    lenses: tuple[LensCalibration, LensCalibration]


def _varint(b: bytes, i: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        c = b[i]
        i += 1
        value |= (c & 0x7F) << shift
        shift += 7
        if not c & 0x80:
            return value, i


def _proto_fields(b: bytes) -> dict[int, list]:
    fields: dict[int, list] = {}
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _varint(b, i)
        elif wire == 1:
            value = struct.unpack_from("<d", b, i)[0]
            i += 8
        elif wire == 2:
            n, i = _varint(b, i)
            value = b[i : i + n]
            i += n
        elif wire == 5:
            value = struct.unpack_from("<f", b, i)[0]
            i += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        fields.setdefault(number, []).append(value)
    return fields


def _read_index(f, file_size: int) -> dict[int, tuple[int, int]]:
    f.seek(file_size - FOOTER_SIZE)
    footer = f.read(FOOTER_SIZE)
    if not footer.endswith(MAGIC):
        raise ValueError("not an Insta360 file: trailer magic missing")
    _, index_size = struct.unpack_from("<HI", footer, 0)
    trailer_size, _ = struct.unpack_from("<II", footer, 38)
    start = file_size - trailer_size
    f.seek(file_size - FOOTER_SIZE - index_size)
    table = f.read(index_size)
    records = {}
    for o in range(10, len(table) - 9, 10):
        rid, size, offset = struct.unpack_from("<HII", table, o)
        if size:
            records[rid] = (start + offset, size)
    return records


def _parse_calibration(text: str, sensor_size: int) -> tuple[LensCalibration, LensCalibration]:
    tokens = text.split("_")
    if tokens[0] != "2" or len(tokens) != 2 * LENS_TOKENS + 2:
        raise ValueError(f"unexpected calibration layout ({len(tokens)} tokens)")
    lenses = []
    for lens in range(2):
        v = [float(x) for x in tokens[1 + lens * LENS_TOKENS : 1 + (lens + 1) * LENS_TOKENS]]
        # Lens 1 principal point is stored in side-by-side coordinates.
        cx = v[3] - lens * sensor_size
        lenses.append(
            LensCalibration(
                xi=v[0], fx=v[1], fy=v[2], cx=cx, cy=v[4],
                ypr_deg=(v[5], v[6], v[7]), translation_m=(v[8], v[9], v[10]),
                k1=v[11], k2=v[12], k3=v[13], p1=v[14], p2=v[15],
                sensor_size=sensor_size,
            )
        )
    return lenses[0], lenses[1]


def read_insv(path: str | Path, n_frames: int) -> InsvData:
    """Load metadata. ``n_frames`` is the video stream's frame count from ffprobe."""
    path = Path(path)
    file_size = path.stat().st_size
    with path.open("rb") as f:
        records = _read_index(f, file_size)
        missing = {REC_INFO, REC_IMU, REC_EXPOSURE} - records.keys()
        if missing:
            raise ValueError(f"missing trailer records: {sorted(hex(m) for m in missing)}")
        blobs = {}
        for rid in (REC_INFO, REC_IMU, REC_EXPOSURE):
            offset, size = records[rid]
            f.seek(offset)
            blobs[rid] = f.read(size)

    info = _proto_fields(blobs[REC_INFO])
    video = _proto_fields(info[F_VIDEO_SIZE][0])
    width, height = video[1][0], video[2][0]
    imu_range = _proto_fields(info[F_IMU_RANGE][0])
    accel_range_g, gyro_range_dps = imu_range[1][0], imu_range[2][0]

    imu = np.frombuffer(blobs[REC_IMU], np.dtype([("t", "<u8"), ("v", "<u2", (6,))]))
    raw = imu["v"].astype(np.float64) - 32768.0
    accel = raw[:, :3] * accel_range_g / 32768.0 * STANDARD_GRAVITY
    gyro = np.deg2rad(raw[:, 3:] * gyro_range_dps / 32768.0)
    imu_t = imu["t"].astype(np.float64) * 1e-6
    if np.any(np.diff(imu_t) <= 0):
        raise ValueError("IMU timestamps are not strictly increasing")
    accel_norm = float(np.median(np.linalg.norm(accel, axis=1)))
    if not 0.8 * STANDARD_GRAVITY < accel_norm < 1.2 * STANDARD_GRAVITY:
        raise ValueError(f"IMU scale check failed: median |a| = {accel_norm:.2f} m/s^2")

    exposure = np.frombuffer(blobs[REC_EXPOSURE], np.dtype([("t", "<u8"), ("e", "<f8")]))
    first_us = info[F_FIRST_FRAME_US][0]
    exposure_t = exposure["t"].astype(np.int64)
    first = int(np.argmin(np.abs(exposure_t - first_us)))
    if abs(int(exposure_t[first]) - first_us) > 1000:
        raise ValueError("no exposure record matches the first video frame")
    if first + n_frames > len(exposure):
        raise ValueError(f"only {len(exposure) - first} exposure records for {n_frames} frames")
    selected = exposure[first : first + n_frames]

    sensor = _proto_fields(info[F_SENSOR][0])
    sensor_size, sensor_crop = sensor[1][0], sensor[3][0]
    if sensor[2][0] != sensor_size or sensor[4][0] != sensor_crop:
        raise ValueError("non-square sensor or crop is not supported")

    calibration = info[F_CALIBRATION][0].decode("ascii").rstrip("\x00")
    return InsvData(
        path=path,
        model=info[F_MODEL][0].decode(),
        serial=info[F_SERIAL][0].decode(),
        firmware=info[F_FIRMWARE][0].decode(),
        width=width,
        height=height,
        sensor_crop=sensor_crop,
        frame_t_s=selected["t"].astype(np.float64) * 1e-6,
        exposure_s=selected["e"].astype(np.float64),
        imu_t_s=imu_t,
        accel_mps2=accel,
        gyro_rps=gyro,
        lenses=_parse_calibration(calibration, sensor_size=sensor_size),
    )


def main() -> int:
    data = read_insv(sys.argv[1], int(sys.argv[2]))
    print(f"{data.model} fw={data.firmware} {data.width}x{data.height} frames={len(data.frame_t_s)}")
    print(f"video {data.frame_t_s[-1] - data.frame_t_s[0]:.3f}s, "
          f"fps={(len(data.frame_t_s) - 1) / (data.frame_t_s[-1] - data.frame_t_s[0]):.3f}")
    print(f"imu n={len(data.imu_t_s)} rate={(len(data.imu_t_s) - 1) / (data.imu_t_s[-1] - data.imu_t_s[0]):.1f}Hz "
          f"median|a|={np.median(np.linalg.norm(data.accel_mps2, axis=1)):.3f} m/s^2")
    for i, lens in enumerate(data.lenses):
        print(f"lens{i}: xi={lens.xi} fx={lens.fx} fy={lens.fy} cx={lens.cx:.2f} cy={lens.cy:.2f} "
              f"ypr={lens.ypr_deg} t={lens.translation_m} k=({lens.k1:.4f},{lens.k2:.4f},{lens.k3:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
