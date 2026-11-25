"""Stage 7: export the fused mesh with collision for MuJoCo, Isaac Sim and general viewers.

The simulation frame has the floor at z = 0, +Z up, meters, and X/Y aligned with the walls.
Collision is one set of boxes merged from a voxelized surface, plus a floor and a ceiling.
MuJoCo needs convex colliders, and boxes keep thin walls and desks stable and fast.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import fast_simplification
import mujoco
import numpy as np
import open3d as o3d
import trimesh
import xatlas
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy import ndimage
from scipy.spatial import cKDTree

TEXTURE_SIZE = 4096
VISUAL_FACES = 300_000
COLLISION_VOXEL_M = 0.06
DESK_TOP_MARGIN_M = 0.02
FLOOR_CONTACT_M = 0.24
ANCHOR_HEIGHT_M = 0.24
ANCHOR_DILATION_VOXELS = 2
PERIMETER_M = 0.10
MIN_VOXEL_HITS = 3
MIN_COLLIDER_VOXELS = 40
FLOOR_BAND_M = 0.06
CEILING_BAND_M = 0.40
OPEN_CEILING_MARGIN_M = 0.30
SLAB_M = 0.10


def wall_yaw(normals: np.ndarray, areas: np.ndarray) -> float:
    """Return the rotation about Z, in radians, of the dominant wall direction."""
    vertical = np.abs(normals[:, 2]) < 0.2
    angle = np.arctan2(normals[vertical, 1], normals[vertical, 0])
    weight = areas[vertical]
    bins = 360
    hist, _ = np.histogram(np.mod(angle, np.pi / 2), bins=bins, range=(0, np.pi / 2), weights=weight)
    smooth = ndimage.uniform_filter1d(hist, 5, mode="wrap")
    peak = (np.argmax(smooth) + 0.5) * (np.pi / 2) / bins
    offset = np.mod(angle - peak + np.pi / 4, np.pi / 2) - np.pi / 4
    near = np.abs(offset) < np.deg2rad(3)
    yaw = peak + np.average(offset[near], weights=weight[near])
    return float(np.mod(yaw + np.pi / 4, np.pi / 2) - np.pi / 4)


def sim_transform(vertices: np.ndarray, faces: np.ndarray, floor_z: float) -> np.ndarray:
    a, b = vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]]
    cross = np.cross(a, b)
    double_area = np.linalg.norm(cross, axis=1)
    usable = double_area > 1e-12
    yaw = wall_yaw(cross[usable] / double_area[usable, None], double_area[usable] / 2)
    c, s = np.cos(-yaw), np.sin(-yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    rotated = vertices @ R.T
    low, high = np.percentile(rotated[:, :2], [1, 99], axis=0)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -floor_z]
    return T


def sample_surface(vertices, faces, spacing, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    counts = rng.poisson(areas / spacing**2)
    index = np.repeat(np.arange(len(faces)), counts)
    r1, r2 = np.sqrt(rng.random(len(index))), rng.random(len(index))
    return ((1 - r1)[:, None] * a[index] + (r1 * (1 - r2))[:, None] * b[index]
            + (r1 * r2)[:, None] * c[index]).astype(np.float32)


def greedy_boxes(occupancy: np.ndarray) -> list[tuple[int, int, int, int, int, int]]:
    """Cover occupied voxels with boxes, trying each growth order and keeping the fewest."""
    best = None
    for order in ((2, 0, 1), (0, 1, 2), (1, 0, 2)):
        grid = np.transpose(occupancy, order).copy()
        n0, n1, n2 = grid.shape
        boxes = []
        for i, j, k in np.argwhere(grid):
            if not grid[i, j, k]:
                continue
            i2 = i + 1
            while i2 < n0 and grid[i2, j, k]:
                i2 += 1
            j2 = j + 1
            while j2 < n1 and grid[i:i2, j2, k].all():
                j2 += 1
            k2 = k + 1
            while k2 < n2 and grid[i:i2, j:j2, k2].all():
                k2 += 1
            grid[i:i2, j:j2, k:k2] = False
            low, high = [0, 0, 0], [0, 0, 0]
            for axis, (start, stop) in zip(order, ((i, i2), (j, j2), (k, k2))):
                low[axis], high[axis] = int(start), int(stop)
            boxes.append((*low, *high))
        if best is None or len(boxes) < len(best):
            best = boxes
    return best


def build_collision(vertices, faces, room_height: float, desk_height: float | None,
                    room: np.ndarray) -> tuple[np.ndarray, dict]:
    """Return boxes as rows of center xyz and half-size xyz."""
    points = sample_surface(vertices, faces, COLLISION_VOXEL_M / 4)
    inside = (points[:, 2] > FLOOR_BAND_M) & (points[:, 2] < room_height - CEILING_BAND_M)
    interior = points[inside]
    origin = np.floor(interior.min(axis=0) / COLLISION_VOXEL_M) * COLLISION_VOXEL_M
    # Put a voxel boundary just above the desk so the main work surface keeps its height.
    # Without a detected desk, align the voxel layers with the floor instead.
    boundary = desk_height + DESK_TOP_MARGIN_M if desk_height is not None else 0.0
    origin[2] = boundary - np.ceil((boundary - interior[:, 2].min()) / COLLISION_VOXEL_M) * COLLISION_VOXEL_M
    index = np.floor((interior - origin) / COLLISION_VOXEL_M).astype(np.int32)
    shape = index.max(axis=0) + 1
    flat = np.ravel_multi_index(index.T, shape)
    hits = np.bincount(flat, minlength=int(np.prod(shape))).reshape(shape)
    occupancy = ndimage.binary_closing(hits >= MIN_VOXEL_HITS, iterations=1)
    labels, count = ndimage.label(occupancy, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = sizes >= MIN_COLLIDER_VOXELS
    keep[0] = False
    occupancy = keep[labels]
    # The fused floor is wavy, so low voxels count only under something that rises above the band.
    # Those columns are filled down to the floor, which seals walls and furniture at their base.
    layers = min(int(np.ceil(FLOOR_CONTACT_M / COLLISION_VOXEL_M)), occupancy.shape[2])
    anchor_layers = int(np.ceil(ANCHOR_HEIGHT_M / COLLISION_VOXEL_M))
    anchored = occupancy[:, :, layers : layers + anchor_layers].any(axis=2)
    anchored = ndimage.binary_dilation(anchored, iterations=ANCHOR_DILATION_VOXELS)
    occupancy[:, :, :layers] = anchored[..., None]
    cells = greedy_boxes(occupancy)
    low = origin + np.array([c[:3] for c in cells]) * COLLISION_VOXEL_M
    high = origin + np.array([c[3:] for c in cells]) * COLLISION_VOXEL_M
    low[np.array([c[2] for c in cells]) == 0, 2] = 0.0
    # Columns that reach the top of the kept band continue to the ceiling, which seals the walls.
    high[np.array([c[5] for c in cells]) == occupancy.shape[2], 2] = room_height
    boxes = np.hstack([(low + high) / 2, (high - low) / 2])

    all_low, all_high = low.min(axis=0), high.max(axis=0)
    center_xy, half_xy = (all_low[:2] + all_high[:2]) / 2, (all_high[:2] - all_low[:2]) / 2 + 0.2
    floor = [*center_xy, -SLAB_M / 2, *half_xy, SLAB_M / 2]
    ceiling = [*center_xy, room_height + SLAB_M / 2, *half_xy, SLAB_M / 2]
    # A closed perimeter keeps objects inside even where a wall was never observed or a door stood open.
    (x0, y0), (x1, y1) = room
    mid_x, mid_y, half_z, w = (x0 + x1) / 2, (y0 + y1) / 2, room_height / 2, PERIMETER_M / 2
    half_x, half_y = (x1 - x0) / 2 + PERIMETER_M, (y1 - y0) / 2 + PERIMETER_M
    perimeter = [[mid_x, y0 - w, half_z, half_x, w, half_z], [mid_x, y1 + w, half_z, half_x, w, half_z],
                 [x0 - w, mid_y, half_z, w, half_y, half_z], [x1 + w, mid_y, half_z, w, half_y, half_z]]
    boxes = np.vstack([floor, ceiling, boxes, perimeter])
    return boxes, {"voxel_m": COLLISION_VOXEL_M, "occupied_voxels": int(occupancy.sum()), "boxes": len(boxes)}


def bake_atlas(vertices, faces, dense_vertices, dense_colors, size: int):
    """Unwrap the mesh into charts and sample the dense mesh colors into a texture.

    Returns the texture, a map from new to old vertices, the new faces and per-vertex UVs.
    """
    atlas = xatlas.Atlas()
    atlas.add_mesh(vertices.astype(np.float32), faces.astype(np.uint32))
    pack = xatlas.PackOptions()
    pack.resolution = size
    pack.padding = 2
    atlas.generate(pack_options=pack)
    vertex_map, new_faces, uv = atlas[0]
    new_faces = new_faces.astype(np.int64)
    pixels = np.column_stack([uv[:, 0] * size, (1.0 - uv[:, 1]) * size])

    face_ids = np.full((size, size), -1, np.int32)
    for index, corners in enumerate(np.round(pixels[new_faces] * 16).astype(np.int32)):
        cv2.fillConvexPoly(face_ids, corners, index, lineType=cv2.LINE_8, shift=4)
    row, col = np.nonzero(face_ids >= 0)
    ids = face_ids[row, col]
    a, b, c = (pixels[new_faces[ids, i]] for i in range(3))
    point = np.column_stack([col + 0.5, row + 0.5])
    v0, v1, v2 = b - a, c - a, point - a
    denominator = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    denominator = np.where(np.abs(denominator) < 1e-9, 1e-9, denominator)
    w1 = np.clip((v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / denominator, 0, 1)
    w2 = np.clip((v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / denominator, 0, 1)
    excess = np.maximum(w1 + w2 - 1, 0) / 2
    w1, w2 = w1 - excess, w2 - excess
    world = vertices[vertex_map]
    positions = (world[new_faces[ids, 0]] * (1 - w1 - w2)[:, None] + world[new_faces[ids, 1]] * w1[:, None]
                 + world[new_faces[ids, 2]] * w2[:, None])

    tree = cKDTree(dense_vertices)
    texture = np.zeros((size, size, 3), np.uint8)
    for start in range(0, len(positions), 1_000_000):
        _, nearest = tree.query(positions[start : start + 1_000_000], workers=-1)
        texture[row[start : start + 1_000_000], col[start : start + 1_000_000]] = dense_colors[nearest]
    # Fill the gaps between charts so mipmaps never blend in black.
    nearest_row, nearest_col = ndimage.distance_transform_edt(face_ids < 0, return_distances=False,
                                                              return_indices=True)
    return texture[nearest_row, nearest_col], vertex_map, new_faces, uv


def write_obj(path: Path, vertices, normals, faces, uv, material: str) -> None:
    with path.open("w") as stream:
        stream.write(f"mtllib {path.stem}.mtl\nusemtl {material}\n")
        stream.writelines(f"v {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in vertices)
        stream.writelines(f"vn {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in normals)
        stream.writelines(f"vt {u:.6f} {v:.6f}\n" for u, v in uv)
        stream.writelines(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n" for a, b, c in faces + 1)
    path.with_suffix(".mtl").write_text(
        f"newmtl {material}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd {path.stem}.png\n")


def read_obj(path: Path):
    vertices, normals, uv, faces = [], [], [], []
    with path.open() as stream:
        for line in stream:
            if line.startswith("v "):
                vertices.append(line[2:].split())
            elif line.startswith("vn "):
                normals.append(line[3:].split())
            elif line.startswith("vt "):
                uv.append(line[3:].split())
            elif line.startswith("f "):
                faces.append([int(token.split("/")[0]) - 1 for token in line[2:].split()])
    return (np.array(vertices, np.float64), np.array(normals, np.float64), np.array(uv, np.float64),
            np.array(faces, np.int64))


def box_mesh(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    quads = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    vertices = (boxes[:, None, :3] + signs[None] * boxes[:, None, 3:]).reshape(-1, 3)
    faces = (quads[None] + 8 * np.arange(len(boxes))[:, None, None]).reshape(-1, 3)
    return vertices, faces


def write_mjcf(out: Path, boxes: np.ndarray, center: np.ndarray, floor_rgb: np.ndarray, room: np.ndarray) -> None:
    geoms = [f'    <geom name="floor" type="plane" size="0 0 1" rgba="0.45 0.55 0.6 0.5" group="3"/>']
    mid, half = room.mean(axis=0), (room[1] - room[0]) / 2
    geoms.append(f'    <geom name="floor_visual" type="box" pos="{mid[0]:.3f} {mid[1]:.3f} -0.012" '
                 f'size="{half[0]:.3f} {half[1]:.3f} 0.01" material="floor_patch" '
                 'contype="0" conaffinity="0" group="1"/>')
    c = boxes[1]
    geoms.append(f'    <geom name="ceiling" type="box" pos="{c[0]:.3f} {c[1]:.3f} {c[2]:.3f}" '
                 f'size="{c[3]:.3f} {c[4]:.3f} {c[5]:.3f}" rgba="0.5 0.5 0.55 0.25" group="4"/>')
    for index, box in enumerate(boxes[2:]):
        p, h = box[:3], box[3:]
        geoms.append(f'    <geom name="c{index}" type="box" pos="{p[0]:.3f} {p[1]:.3f} {p[2]:.3f}" '
                     f'size="{h[0]:.3f} {h[1]:.3f} {h[2]:.3f}" rgba="0.1 0.7 0.75 0.45" group="3"/>')
    (out / "lab.xml").write_text(f"""<mujoco model="lab">
  <compiler meshdir="." texturedir="."/>
  <option gravity="0 0 -9.81" timestep="0.002" integrator="implicitfast"/>
  <visual>
    <global offwidth="1600" offheight="1000" azimuth="125" elevation="-35"/>
    <map znear="0.01" zfar="200"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.25 0.25 0.25" specular="0 0 0"/>
    <quality shadowsize="0"/>
  </visual>
  <statistic center="{center[0]:.2f} {center[1]:.2f} 0.9" extent="9"/>
  <asset>
    <texture name="lab" type="2d" file="lab_visual.png"/>
    <material name="lab" texture="lab" specular="0" shininess="0" emission="0.4"/>
    <material name="floor_patch" rgba="{floor_rgb[0]:.3f} {floor_rgb[1]:.3f} {floor_rgb[2]:.3f} 1" specular="0" shininess="0" emission="0.4"/>
    <mesh name="lab_visual" file="lab_visual.obj" inertia="shell"/>
  </asset>
  <default><geom friction="0.8 0.02 0.001" solref="0.004 1"/></default>
  <worldbody>
    <geom name="visual" type="mesh" mesh="lab_visual" material="lab" contype="0" conaffinity="0" group="1"/>
""" + "\n".join(geoms) + """
  </worldbody>
</mujoco>
""")


def write_demo(out: Path, drops: np.ndarray) -> None:
    bodies = []
    for index, (x, y, z) in enumerate(drops):
        hue = np.array([[0.95, 0.35, 0.2], [0.2, 0.55, 0.95], [0.95, 0.75, 0.15]])[index % 3]
        bodies.append(f'    <body name="ball{index}" pos="{x:.3f} {y:.3f} {z:.3f}"><freejoint/>'
                      f'<geom type="sphere" size="0.07" mass="0.3" condim="6" friction="0.8 0.02 0.01" rgba="{hue[0]} {hue[1]} {hue[2]} 1"/>'
                      f'<inertial pos="0 0 0" mass="0.3" diaginertia="0.0006 0.0006 0.0006"/></body>')
    (out / "lab_demo.xml").write_text('<mujoco model="lab_demo">\n  <include file="lab.xml"/>\n  <worldbody>\n'
                                      + "\n".join(bodies) + "\n  </worldbody>\n</mujoco>\n")


def write_usd(path: Path, vertices, normals, faces, uv, boxes: np.ndarray, floor_rgb: np.ndarray,
              room: np.ndarray) -> None:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Lab")
    stage.SetDefaultPrim(root.GetPrim())
    scene = UsdPhysics.Scene.Define(stage, "/Lab/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)

    visual = UsdGeom.Mesh.Define(stage, "/Lab/Visual")
    visual.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
    visual.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
    visual.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    visual.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    visual.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    visual.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    st = UsdGeom.PrimvarsAPI(visual).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                   UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))

    material = UsdShade.Material.Define(stage, "/Lab/Looks/Lab")
    shader = UsdShade.Shader.Define(stage, "/Lab/Looks/Lab/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    reader = UsdShade.Shader.Define(stage, "/Lab/Looks/Lab/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader_output = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture = UsdShade.Shader.Define(stage, "/Lab/Looks/Lab/Texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./lab_visual.png")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader_output)
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    rgb = texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(material)

    floor_visual = UsdGeom.Mesh.Define(stage, "/Lab/FloorVisual")
    floor_visual.CreatePointsAttr([Gf.Vec3f(float(room[i, 0]), float(room[j, 1]), -0.002)
                                   for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))])
    floor_visual.CreateFaceVertexCountsAttr([4])
    floor_visual.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor_visual.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    floor_visual.CreateDisplayColorAttr([Gf.Vec3f(*map(float, floor_rgb))])

    box_vertices, box_faces = box_mesh(boxes)
    collision = UsdGeom.Mesh.Define(stage, "/Lab/Collision")
    collision.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(box_vertices.astype(np.float32)))
    collision.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(box_faces), 3, np.int32)))
    collision.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(box_faces.reshape(-1).astype(np.int32)))
    collision.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    collision.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(collision.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(collision.GetPrim()).CreateApproximationAttr("none")
    stage.GetRootLayer().Save()


def drop_test(xml: Path, boxes: np.ndarray, room_height: float, floor_xy: np.ndarray, room: np.ndarray,
              trials: int = 300) -> dict:
    """Drop one ball at many places and check that it stops on a real surface."""
    spec = mujoco.MjSpec.from_file(str(xml))
    radius = 0.05
    body = spec.worldbody.add_body(name="probe", pos=[0, 0, 1])
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[radius, 0, 0], mass=0.2, condim=6,
                  friction=[0.8, 0.02, 0.01])
    model = spec.compile()
    data = mujoco.MjData(model)
    probe = model.body("probe").id
    rng = np.random.default_rng(0)
    interior = boxes[2:]
    start_z = room_height - 0.25
    rest, through_floor, through_surface, no_contact, left_room, skipped, on_furniture = [], 0, 0, 0, 0, 0, 0
    geom_id = np.zeros(1, np.int32)
    collision_group = np.array([0, 0, 0, 1, 0, 0], np.uint8)
    down = np.array([0, 0, -1.0])
    for _ in range(trials):
        x, y = floor_xy[rng.integers(len(floor_xy))]
        inside = np.abs(interior[:, :3] - [x, y, start_z]) <= interior[:, 3:] + radius
        if inside.all(axis=1).any():
            skipped += 1
            continue
        mujoco.mj_resetData(model, data)
        data.qpos[:3] = x, y, start_z
        mujoco.mj_forward(model, data)
        first = mujoco.mj_ray(model, data, np.array([x, y, start_z]), down, collision_group, 1, probe, geom_id)
        surface_z = start_z - first if first >= 0 else 0.0
        lowest = start_z
        for _ in range(2500):
            mujoco.mj_step(model, data)
            lowest = min(lowest, float(data.qpos[2]))
        final = data.qpos[:3].copy()
        if lowest < radius - 0.02:
            through_floor += 1
        elif np.hypot(final[0] - x, final[1] - y) < radius / 2 and final[2] < surface_z + radius - 0.03:
            through_surface += 1
        if data.ncon == 0:
            no_contact += 1
        if (final[:2] < room[0]).any() or (final[:2] > room[1]).any():
            left_room += 1
        if final[2] > radius + 0.05:
            on_furniture += 1
        rest.append(float(final[2]))
    return {"balls": len(rest), "skipped_inside_geometry": skipped, "fell_through_floor": through_floor,
            "passed_through_surface": through_surface, "no_contact_at_end": no_contact,
            "left_room_bounds": left_room, "rested_on_furniture": on_furniture,
            "max_rest_height_m": max(rest) if rest else None}


def top_near(boxes: np.ndarray, height: float, window: float = 0.08) -> float:
    """Return the box-top height nearest the expected desk height, weighted by top area."""
    tops = boxes[2:, 2] + boxes[2:, 5]
    areas = 4 * boxes[2:, 3] * boxes[2:, 4]
    near = np.abs(tops - height) < window
    values, inverse = np.unique(np.round(tops[near], 3), return_inverse=True)
    return float(values[np.argmax(np.bincount(inverse, weights=areas[near]))])


def run(run_dir: Path, reuse_visual: bool = False) -> None:
    checks = json.loads((run_dir / "sfm" / "metric_checks.json").read_text())
    out = run_dir / "mesh"
    fused = o3d.io.read_triangle_mesh(str(out / "fused.ply"))
    world = np.asarray(fused.vertices)
    colors = (np.asarray(fused.vertex_colors) * 255).round().astype(np.uint8)
    dense_faces = np.asarray(fused.triangles)
    T = sim_transform(world, dense_faces, checks["floor"]["z"])
    dense = world @ T[:3, :3].T + T[:3, 3]
    room_height = checks["room_height_m"]
    if room_height is None:  # no ceiling layer in the SfM points: take the top of the fused mesh
        room_height = float(np.percentile(dense[:, 2], 99.5))
    print(f"yaw aligned, faces: {len(dense_faces)}", flush=True)

    near_floor = np.abs(dense[:, 2]) < 0.03
    floor_rgb = np.median(colors[near_floor], axis=0) / 255.0
    floor_xy = dense[near_floor, :2][:: max(1, int(near_floor.sum()) // 200_000)]
    room = np.percentile(floor_xy, [0.5, 99.5], axis=0) + np.array([[-0.25, -0.25], [0.25, 0.25]])
    floor_xy = floor_xy[((floor_xy > room[0] + 0.1) & (floor_xy < room[1] - 0.1)).all(axis=1)]

    boxes, collision_info = build_collision(dense, dense_faces, room_height, checks["desk_height_m"], room)
    print(collision_info, flush=True)
    if reuse_visual:
        atlas_vertices, normals, uv, atlas_faces = read_obj(out / "lab_visual.obj")
    else:
        ratio = max(0.0, 1.0 - VISUAL_FACES / len(dense_faces))
        points, faces = fast_simplification.simplify(dense.astype(np.float32), dense_faces.astype(np.int32),
                                                     target_reduction=ratio)
        points = points.astype(np.float64)
        print(f"visual faces: {len(faces)}", flush=True)

        # The simulator copy leaves the ceiling off so the room can be inspected from above.
        sliced = trimesh.intersections.slice_faces_plane(points, faces, plane_normal=[0, 0, -1.0],
                                                         plane_origin=[0, 0, room_height - OPEN_CEILING_MARGIN_M])
        points, open_faces = sliced[0], sliced[1]
        welded_normals = np.asarray(trimesh.Trimesh(points, open_faces, process=False).vertex_normals)
        texture, vertex_map, atlas_faces, uv = bake_atlas(points, open_faces, dense, colors, TEXTURE_SIZE)
        atlas_vertices, normals = points[vertex_map], welded_normals[vertex_map]
        print(f"atlas: {len(atlas_vertices)} vertices, {len(atlas_faces)} faces", flush=True)
        if not cv2.imwrite(str(out / "lab_visual.png"), texture[..., ::-1]):
            raise RuntimeError("could not write texture")
        write_obj(out / "lab_visual.obj", atlas_vertices, normals, atlas_faces, uv, "lab")
        glb = trimesh.Trimesh(atlas_vertices, atlas_faces, process=False, vertex_normals=normals,
                              visual=trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(texture)))
        glb.export(out / "lab_visual.glb")
    trimesh.Trimesh(*box_mesh(boxes), process=False).export(out / "lab_collision.obj")

    interior = boxes[2:]
    center = ((interior[:, :3] - interior[:, 3:]).min(axis=0) + (interior[:, :3] + interior[:, 3:]).max(axis=0)) / 2
    write_mjcf(out, boxes, center, floor_rgb, room)
    write_usd(out / "lab.usd", atlas_vertices, normals, atlas_faces, uv, boxes, floor_rgb, room)

    rng = np.random.default_rng(7)
    drops = []
    while len(drops) < 24:
        x, y = floor_xy[rng.integers(len(floor_xy))]
        p = np.array([x, y, room_height - 0.3])
        if not (np.abs(interior[:, :3] - p) <= interior[:, 3:] + 0.09).all(axis=1).any():
            drops.append(p)
    write_demo(out, np.array(drops))

    summary = {
        "sim_from_world": T.tolist(), "room_height_m": room_height, "room_rectangle_m": room.tolist(),
        "visual_faces": len(atlas_faces), "collision": collision_info,
        "desk_height_m": checks["desk_height_m"],
        "collision_desk_top_m": top_near(boxes, checks["desk_height_m"]) if checks["desk_height_m"] else None,
        "drop_test": drop_test(out / "lab.xml", boxes, room_height, floor_xy, room),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "sim_from_world"}, indent=1), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reuse-visual", action="store_true", help="keep the textured mesh, rebuild collision")
    args = parser.parse_args()
    run(args.run, args.reuse_visual)


if __name__ == "__main__":
    main()
