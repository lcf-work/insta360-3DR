"""Stage 6b: complete the people masks by multi-view voting on the prior 3DGS model.

Mask R-CNN misses a person in some frames (far away, half hidden behind a monitor). Someone who sits
still for the whole capture is then learned from those frames, and the frames that did detect them
are masked out, so nothing corrects it. Voting finds them in 3D instead:
  1. render the prior model's depth in every registered view,
  2. every Gaussian visible there (its depth matches the rendered depth) votes "person" when it lands
     on that view's detected people and "background" when it lands on kept pixels,
  3. Gaussians voted mostly "person" form a 3D model of the people,
  4. their share of each view's render (so occluders still win) is added to that view's mask.
Writes masks_gs/<image>.png in COLMAP's convention (black = ignore) for every image, for the final
training and the mesh. The SfM stage keeps using the original masks.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
from gsplat import rasterization
from scipy import ndimage

from recon.masks import load_self_masks
from recon.train_gs import DEVICE, FAR_PLANE, NEAR_PLANE, SH_DEGREE, load_views, render

RENDER_SIZE = 800
MIN_OPACITY = 0.05
DEPTH_TOLERANCE_M = 0.03
DEPTH_TOLERANCE_FRACTION = 0.03
MIN_ALPHA = 0.5
# The operator is always within about 2 m of the camera, and their dilated mask also covers nearby
# furniture. Only Gaussians farther away may vote "person", so that furniture is not mistaken for them.
MIN_PERSON_VOTE_DEPTH_M = 2.0
MIN_PERSON_VOTES = 3
MIN_PERSON_SHARE = 0.5
PERSON_RENDER_SHARE = 0.3
# The operator's own body leaves a few Gaussians along the camera path. Within this distance of a
# later camera they would fill most of its view, and nobody else stands that close.
PERSON_NEAR_PLANE_M = 0.5
MAX_PERSON_GAUSSIAN_M = 0.15  # large blobs voted "person" are floaters, not people
# Candidates are grouped into connected clusters. A person who stayed is a large cluster that many
# views agree on. Someone walking past a door or a shelf leaves a small, rarely seen cluster on it,
# and removing that would cut a hole in real furniture.
CLUSTER_VOXEL_M = 0.10
MIN_CLUSTER_GAUSSIANS = 200
MIN_CLUSTER_MEDIAN_VOTES = 15
DILATE_PX = 12  # at the source image resolution


def load_prior(run: Path) -> dict:
    state = torch.load(run / "gs_prior" / "checkpoint.pt", map_location=DEVICE, weights_only=False)["params"]
    keep = torch.sigmoid(state["opacities"]) > MIN_OPACITY
    return {k: v[keep].detach() for k, v in state.items()}


class MaskSource:
    """Detected people and kept pixels of one view, from the stage 2 masks."""

    def __init__(self, run: Path, self_mask: Path, size: int):
        self.run, self.size = run, size
        self.self_masks = load_self_masks(self_mask, size)
        self.valid = {p.stem: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0 for p in (run / "valid").glob("*.png")}

    def keep(self, name: str) -> np.ndarray:
        mask = cv2.imread(str(self.run / "masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(name)
        return mask > 0

    def people(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        folder = name.split("/")[0]
        keep = self.keep(name)
        person = ~keep & self.valid[folder]
        if folder in self.self_masks:
            person &= ~self.self_masks[folder]
        return person, keep


def small(mask: np.ndarray) -> torch.Tensor:
    resized = cv2.resize(mask.astype(np.uint8), (RENDER_SIZE, RENDER_SIZE), interpolation=cv2.INTER_NEAREST)
    return torch.from_numpy(resized > 0).to(DEVICE)


@torch.no_grad()
def vote(params: dict, views, source: MaskSource, K: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    means = params["means"]
    person_votes = torch.zeros(len(means), dtype=torch.int32, device=DEVICE)
    background_votes = torch.zeros_like(person_votes)
    for index, view in enumerate(views):
        viewmat = torch.tensor(view.viewmat, dtype=torch.float32, device=DEVICE)
        image, alpha, _ = render(params, viewmat, K, RENDER_SIZE, RENDER_SIZE, SH_DEGREE, mode="RGB+ED")
        depth = image[..., 3]
        person, keep = source.people(view.name)
        person, keep = small(person), small(keep)

        camera = means @ viewmat[:3, :3].T + viewmat[:3, 3]
        z = camera[:, 2]
        u = K[0, 0] * camera[:, 0] / z.clamp_min(1e-6) + K[0, 2]
        v = K[1, 1] * camera[:, 1] / z.clamp_min(1e-6) + K[1, 2]
        inside = (z > 0.05) & (u >= 0) & (u < RENDER_SIZE) & (v >= 0) & (v < RENDER_SIZE)
        ids = torch.nonzero(inside)[:, 0]
        col, row = u[ids].long(), v[ids].long()
        rendered = depth[row, col]
        visible = ((z[ids] - rendered).abs() < DEPTH_TOLERANCE_M + DEPTH_TOLERANCE_FRACTION * rendered) \
            & (alpha[row, col] > MIN_ALPHA)
        person_votes[ids[visible & person[row, col] & (z[ids] > MIN_PERSON_VOTE_DEPTH_M)]] += 1
        background_votes[ids[visible & keep[row, col]]] += 1
        if (index + 1) % 500 == 0:
            print(f"votes: {index + 1}/{len(views)}", flush=True)
    return person_votes, background_votes


def keep_people_clusters(means: np.ndarray, candidate: np.ndarray, votes: np.ndarray) -> tuple[np.ndarray, list]:
    """Candidates in clusters large and well-voted enough to be a person, and every cluster's stats."""
    index = np.flatnonzero(candidate)
    if not len(index):
        return candidate, []
    voxel = np.floor(means[index] / CLUSTER_VOXEL_M).astype(np.int64)
    voxel -= voxel.min(axis=0)
    grid = np.zeros(voxel.max(axis=0) + 1, bool)
    grid[tuple(voxel.T)] = True
    labels, _ = ndimage.label(ndimage.binary_dilation(grid), structure=np.ones((3, 3, 3)))
    cluster = labels[tuple(voxel.T)]
    keep = np.zeros_like(candidate)
    stats = []
    for label in np.unique(cluster):
        members = index[cluster == label]
        median_votes = float(np.median(votes[members]))
        kept = len(members) >= MIN_CLUSTER_GAUSSIANS and median_votes >= MIN_CLUSTER_MEDIAN_VOTES
        keep[members] = kept
        if len(members) >= 50:
            stats.append({"gaussians": int(len(members)), "median_votes": median_votes, "kept": bool(kept),
                          "centre": np.round(means[members].mean(axis=0), 2).tolist()})
    return keep, sorted(stats, key=lambda s: -s["gaussians"])


@torch.no_grad()
def person_share(params: dict, is_person: torch.Tensor, viewmat: torch.Tensor, K: torch.Tensor) -> np.ndarray:
    """Fraction of each pixel's colour that comes from person Gaussians, with occlusion."""
    image, _, _ = rasterization(
        means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]), colors=is_person[:, None].float(),
        viewmats=viewmat[None], Ks=K[None], width=RENDER_SIZE, height=RENDER_SIZE, sh_degree=None,
        near_plane=PERSON_NEAR_PLANE_M, far_plane=FAR_PLANE, packed=False, render_mode="RGB")
    return image[0, ..., 0].cpu().numpy()


def run(run_dir: Path, self_mask: Path) -> None:
    manifest = json.loads((run_dir / "keyframes.json").read_text())
    size = manifest["image_size"]
    model = pycolmap.Reconstruction(run_dir / "sfm" / "metric")
    train, test, *_ = load_views(run_dir, model, max_blur=3.0, test_every=8)
    views = train + test
    params = load_prior(run_dir)
    source = MaskSource(run_dir, self_mask, size)
    K = torch.tensor(views[0].K, dtype=torch.float32, device=DEVICE)
    K[:2] *= RENDER_SIZE / size
    print(f"views: {len(views)}, prior gaussians: {len(params['means'])}", flush=True)

    person_votes, background_votes = vote(params, views, source, K)
    total = person_votes + background_votes
    small_enough = torch.exp(params["scales"]).max(dim=-1).values < MAX_PERSON_GAUSSIAN_M
    candidate = (person_votes >= MIN_PERSON_VOTES) & (person_votes >= MIN_PERSON_SHARE * total) & small_enough
    keep, clusters = keep_people_clusters(params["means"].cpu().numpy(), candidate.cpu().numpy(),
                                          person_votes.cpu().numpy())
    is_person = torch.from_numpy(keep).to(DEVICE)
    print(f"candidates: {int(candidate.sum())}, person gaussians kept: {int(is_person.sum())} "
          f"in {sum(c['kept'] for c in clusters)} clusters", flush=True)

    out = run_dir / "masks_gs"
    by_name = {v.name: v for v in views}
    names = sorted(str(p.relative_to(run_dir / "images")) for p in (run_dir / "images").glob("*/*.jpg"))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DILATE_PX + 1, 2 * DILATE_PX + 1))
    added: dict[str, float] = {}

    def write(name: str, extra: np.ndarray | None) -> None:
        keep = source.keep(name)
        if extra is not None:
            keep &= ~extra
        path = out / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), keep.astype(np.uint8) * 255):
            raise OSError(f"failed to write {path}")

    with ThreadPoolExecutor(8) as pool:
        jobs = []
        for name in names:
            extra = None
            view = by_name.get(name)
            if view is not None and bool(is_person.any()):
                share = person_share(params, is_person, torch.tensor(view.viewmat, dtype=torch.float32,
                                                                     device=DEVICE), K)
                share = cv2.resize(share, (size, size), interpolation=cv2.INTER_LINEAR)
                extra = cv2.dilate((share > PERSON_RENDER_SHARE).astype(np.uint8), kernel) > 0
                added[name] = float((extra & source.keep(name)).mean())
            jobs.append(pool.submit(write, name, extra))
        for job in jobs:
            job.result()

    fractions = np.array(list(added.values())) if added else np.zeros(1)
    summary = {
        "views_voting": len(views),
        "candidate_gaussians": int(candidate.sum()),
        "person_gaussians": int(is_person.sum()),
        "clusters": clusters,
        "images_written": len(names),
        "views_with_added_mask": int(np.sum(fractions > 0.001)),
        "mean_added_fraction": float(fractions.mean()),
        "max_added_fraction": float(fractions.max()),
        "thresholds": {"min_votes": MIN_PERSON_VOTES, "min_share": MIN_PERSON_SHARE,
                       "min_vote_depth_m": MIN_PERSON_VOTE_DEPTH_M, "cluster_voxel_m": CLUSTER_VOXEL_M,
                       "min_cluster_gaussians": MIN_CLUSTER_GAUSSIANS,
                       "min_cluster_median_votes": MIN_CLUSTER_MEDIAN_VOTES,
                       "render_share": PERSON_RENDER_SHARE, "near_plane_m": PERSON_NEAR_PLANE_M,
                       "max_gaussian_m": MAX_PERSON_GAUSSIAN_M, "dilate_px": DILATE_PX},
    }
    sheet = []
    for name in sorted(added, key=lambda n: -added[n])[:8]:
        photo = cv2.imread(str(run_dir / "images" / name))
        keep_old, keep_new = source.keep(name), cv2.imread(str(out / f"{name}.png"), cv2.IMREAD_GRAYSCALE) > 0
        photo[~keep_old] = (photo[~keep_old] * 0.5 + np.array([0, 0, 255]) * 0.5).astype(np.uint8)
        new = keep_old & ~keep_new
        photo[new] = (photo[new] * 0.35 + np.array([0, 230, 255]) * 0.65).astype(np.uint8)
        tile = cv2.resize(photo, (400, 400), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"{name} +{added[name]:.3f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        sheet.append(tile)
    if len(sheet) >= 4:
        rows = [np.hstack(sheet[i:i + 4]) for i in range(0, len(sheet) - len(sheet) % 4, 4)]
        cv2.imwrite(str(out / "check.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--self-mask", type=Path, required=True, help="JSON polygons for the hand and stick")
    args = parser.parse_args()
    run(args.run, args.self_mask)


if __name__ == "__main__":
    main()
