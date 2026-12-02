"""Build the light point-cloud payload for the viewer at the top of docs/index.html (CPU only).

    .venv/bin/python docs/src/project_page/viewer_data.py [voxel_m=0.05] [min_points_per_voxel=6]

Reads runs/lab_018: MVS fused.ply, SfM points3D.bin, images.bin (poses only) and the
sim_from_world transform, voxel-averages both clouds on the same grid, and writes
  docs/assets/page/viewer/mvs.bin, sfm.bin   (uint16 xyz quantised to the bbox, then uint8 rgb)
  docs/assets/page/viewer/scene.json         (bbox, counts, trajectory, room size)
MVS voxels with fewer than min_points_per_voxel points are dropped: they are mostly floating noise.
SfM voxels are all kept, since every SfM point already has a verified track. Peak RAM is about 1.5 GB.
"""
import json, struct, sys
from pathlib import Path
import numpy as np

RUN = Path("runs/lab_018")
OUT = Path("docs/assets/page/viewer")
VOX = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
MINPTS = int(sys.argv[2]) if len(sys.argv) > 2 else 6
OUT.mkdir(parents=True, exist_ok=True)

S = np.array(json.load(open(RUN / "mesh/summary.json"))["sim_from_world"])
summ = json.load(open(RUN / "mesh/summary.json"))
(rx0, ry0), (rx1, ry1) = summ["room_rectangle_m"]
H = summ["room_height_m"]
MARGIN = 0.25
lo = np.array([rx0 - MARGIN, ry0 - MARGIN, -0.10])
hi = np.array([rx1 + MARGIN, ry1 + MARGIN, H + 0.10])


def to_sim(p):
    return p @ S[:3, :3].T + S[:3, 3]


def voxel_avg(xyz, rgb, acc=None):
    keep = np.all((xyz >= lo) & (xyz <= hi), axis=1)
    xyz, rgb = xyz[keep], rgb[keep].astype(np.float64)
    ijk = np.floor((xyz - lo) / VOX).astype(np.int64)
    dims = np.ceil((hi - lo) / VOX).astype(np.int64) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    u, inv = np.unique(key, return_inverse=True)
    n = np.bincount(inv)
    sums = np.stack([np.bincount(inv, w) for w in (*xyz.T, *rgb.T)], 1)
    return u, n, sums


def merge(parts):
    u = np.concatenate([p[0] for p in parts])
    n = np.concatenate([p[1] for p in parts])
    s = np.concatenate([p[2] for p in parts])
    uu, inv = np.unique(u, return_inverse=True)
    nn = np.bincount(inv, n)
    ss = np.stack([np.bincount(inv, s[:, j]) for j in range(6)], 1)
    return nn, ss / nn[:, None]


# ---- MVS dense cloud, read in chunks through a memmap
dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
               ("r", "u1"), ("g", "u1"), ("b", "u1")])
ply = RUN / "mvs/fused.ply"
with open(ply, "rb") as f:
    head = b""
    while not head.endswith(b"end_header\n"):
        head += f.readline()
nv = int([l for l in head.split(b"\n") if l.startswith(b"element vertex")][0].split()[-1])
mm = np.memmap(ply, dtype=dt, mode="r", offset=len(head), shape=(nv,))
parts = []
CH = 3_000_000
for i in range(0, nv, CH):
    c = np.array(mm[i:i + CH])
    xyz = to_sim(np.stack([c["x"], c["y"], c["z"]], 1).astype(np.float64))
    rgb = np.stack([c["r"], c["g"], c["b"]], 1)
    parts.append(voxel_avg(xyz, rgb))
    print(f"mvs chunk {i // CH}: {len(parts[-1][0])} voxels", flush=True)
mvs_n, mvs = merge(parts)
del parts, mm
mvs = mvs[mvs_n >= MINPTS]
print("mvs voxels", len(mvs), "of", nv, "points")

# ---- SfM sparse cloud (points3D.bin)
raw = open(RUN / "sfm/metric/points3D.bin", "rb").read()
npts = struct.unpack_from("<Q", raw, 0)[0]
off = 8
xyz = np.empty((npts, 3)); rgb = np.empty((npts, 3), np.uint8)
for k in range(npts):
    _, x, y, z, r, g, b, _, tl = struct.unpack_from("<Q3d3BdQ", raw, off)
    off += 8 + 24 + 3 + 8 + 8 + tl * 8
    xyz[k] = (x, y, z); rgb[k] = (r, g, b)
del raw
sfm_n, sfm = merge([voxel_avg(to_sim(xyz), rgb)])
print("sfm voxels", len(sfm), "of", npts, "points")

# ---- camera centres of lens0_center images, time-ordered
cams = []
with open(RUN / "sfm/metric/images.bin", "rb") as f:
    nimg = struct.unpack("<Q", f.read(8))[0]
    for _ in range(nimg):
        iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<I7dI", f.read(64))
        name = b""
        while (ch := f.read(1)) != b"\0":
            name += ch
        np2 = struct.unpack("<Q", f.read(8))[0]
        f.seek(np2 * 24, 1)
        name = name.decode()
        if "center" in name and "lens0" in name:
            R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                          [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                          [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
            c = -R.T @ np.array([tx, ty, tz])
            frame = int("".join(ch for ch in Path(name).stem if ch.isdigit()))
            cams.append((frame, *to_sim(c[None])[0]))
cams.sort()
cams = np.array(cams)
print("trajectory", len(cams), "z range", cams[:, 3].min(), cams[:, 3].max(), "example name frame", cams[0, 0])


def write(name, pts):
    q = np.clip(np.round((pts[:, :3] - lo) / (hi - lo) * 65535), 0, 65535).astype("<u2")
    col = np.clip(np.round(pts[:, 3:]), 0, 255).astype(np.uint8)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(q))          # shuffled so a partial draw is still uniform
    with open(OUT / name, "wb") as f:
        f.write(q[order].tobytes()); f.write(col[order].tobytes())
    return len(q)


n_mvs = write("mvs.bin", mvs)
n_sfm = write("sfm.bin", sfm)
planes = json.load(open(RUN / "sfm/metric_checks.json"))
floor_z = planes["floor"]["z"] + S[2, 3]
scene = {
    "run": "runs/lab_018", "voxel_m": VOX, "bbox_min": lo.round(4).tolist(), "bbox_max": hi.round(4).tolist(),
    "room_rect": summ["room_rectangle_m"], "room_height_m": round(H, 3), "desk_height_m": round(summ["desk_height_m"], 3),
    "mvs": {"points_raw": nv, "voxels": n_mvs}, "sfm": {"points_raw": npts, "voxels": n_sfm},
    "floor_z": round(floor_z, 4),
    "trajectory": np.round(cams[:, 1:4], 3).tolist(),
}
json.dump(scene, open(OUT / "scene.json", "w"), separators=(",", ":"))
print(json.dumps({k: v for k, v in scene.items() if k != "trajectory"}))
