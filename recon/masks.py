"""Stage 2: mask pixels that must not enter SfM or 3DGS.

Three sources are combined:
  * the usable lens circle,
  * the hand, selfie stick and camera body, which stay fixed in the lens image (polygons from a config),
  * people, detected per image with Mask R-CNN.

Masks are written in COLMAP's convention: masks/<image name>.png, black means ignore.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

PERSON_WORK_SIZE = 800
PERSON_LABEL = 1
PERSON_DILATE_PX = 10


def _ellipse(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def load_self_masks(config: Path, image_size: int) -> dict[str, np.ndarray]:
    """Rasterize the per-view polygons. True marks the camera rig or hand."""
    spec = json.loads(config.read_text())
    scale = image_size / spec["reference_size"]
    masks = {}
    for view, polygon in spec["polygons"].items():
        canvas = np.zeros((image_size, image_size), np.uint8)
        cv2.fillPoly(canvas, [np.round(np.array(polygon, np.float64) * scale).astype(np.int32)], 1)
        masks[view] = canvas.astype(bool)
    return masks


def detect_people(run: Path, names: list[str], image_size: int, score: float, batch: int) -> dict[str, np.ndarray]:
    import torch
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

    device = "cuda"
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1).eval().to(device)

    def load(name: str) -> torch.Tensor:
        image = cv2.imread(str(run / "images" / name))
        image = cv2.resize(image, (PERSON_WORK_SIZE, PERSON_WORK_SIZE), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(image[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0

    results: dict[str, np.ndarray] = {}
    kernel = _ellipse(PERSON_DILATE_PX)
    with ThreadPoolExecutor(8) as pool, torch.inference_mode(), torch.autocast(device):
        for start in range(0, len(names), batch):
            chunk = names[start : start + batch]
            tensors = [t.to(device) for t in pool.map(load, chunk)]
            for name, output in zip(chunk, model(tensors)):
                keep = (output["labels"] == PERSON_LABEL) & (output["scores"] >= score)
                if not keep.any():
                    continue
                union = (output["masks"][keep, 0] > 0.5).any(dim=0).cpu().numpy().astype(np.uint8)
                union = cv2.dilate(union, kernel)
                results[name] = cv2.resize(union, (image_size, image_size),
                                           interpolation=cv2.INTER_NEAREST).astype(bool)
            if start % (batch * 100) == 0:
                print(f"people: {start}/{len(names)}", flush=True)
    return results


def write_masks(run: Path, names: list[str], self_masks: dict[str, np.ndarray], people: dict[str, np.ndarray]) -> dict:
    valid = {p.stem: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0 for p in (run / "valid").glob("*.png")}

    def write(name: str) -> float:
        folder = name.split("/")[0]
        keep = valid[folder].copy()
        if folder in self_masks:
            keep &= ~self_masks[folder]
        if name in people:
            keep &= ~people[name]
        path = run / "masks" / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), keep.astype(np.uint8) * 255):
            raise OSError(f"failed to write {path}")
        return float(keep.mean())

    with ThreadPoolExecutor(8) as pool:
        kept = list(pool.map(write, names))
    return {
        "images": len(names),
        "images_with_people": len(people),
        "mean_kept_fraction": float(np.mean(kept)),
        "min_kept_fraction": float(np.min(kept)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--self-mask", type=Path, required=True, help="JSON polygons for the hand and stick")
    parser.add_argument("--score", type=float, default=0.5)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()

    manifest = json.loads((args.run / "keyframes.json").read_text())
    size = manifest["image_size"]
    self_masks = load_self_masks(args.self_mask, size)
    names = sorted(str(p.relative_to(args.run / "images")) for p in (args.run / "images").glob("*/*.jpg"))
    people = detect_people(args.run, names, size, args.score, args.batch)
    summary = write_masks(args.run, names, self_masks, people)
    (args.run / "masks_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
