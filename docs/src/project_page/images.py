"""Cut the comparison-slider images of docs/index.html into docs/assets/page/img/ (CPU only).

    .venv/bin/python docs/src/project_page/images.py

Sources: the held-out renders that training saves as [photo | render] pairs (gs*/renders/step_030000,
1600 px per half) and the composite figures of the technical report (docs/src/recon_pipeline/fig).
viewer_poster.jpg is a screenshot of the point-cloud viewer and is not made here.
"""
from pathlib import Path

from PIL import Image

OUT = Path("docs/assets/page/img")
FIG = Path("docs/src/recon_pipeline/fig")
Q = dict(quality=82, optimize=True, progressive=True)


def save(im, name, w=None):
    if w and im.width > w:
        im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    im.convert("RGB").save(OUT / name, **Q)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # held-out views, 4:3 crops starting y0 pixels from the top of each 1600 px half
    views = [("runs/lab_018/gs/renders/step_030000/000_lens0_center_000011.jpg", "nvs1", 400),
             ("runs/lab_018/gs/renders/step_030000/020_lens0_right_002040.jpg", "nvs2", 400),
             ("runs/lab_015_v2/gs/renders/step_030000/000_lens0_center_000014.jpg", "nvs3", 400),
             ("runs/lab_015_v2/gs/renders/step_030000/020_lens0_right_001202.jpg", "nvs4", 300)]
    for src, name, y0 in views:
        im = Image.open(src); s = im.height
        for k, tag in ((0, "gt"), (1, "ours")):
            save(im.crop((k * s, y0, k * s + s, y0 + s * 3 // 4)), f"{name}_{tag}.jpg", 1200)
    hero = Image.open(FIG / "hero.jpg")  # capture3 lens0_down/000999, [photo | render] with an 11 px gutter
    for x0, tag in ((0, "gt"), (812, "ours")):
        save(hero.crop((x0 + 16, 0, x0 + 16 + 767, 575)), f"nvs0_{tag}.jpg")

    # ceiling, capture5: top 4:3 of the photo, the render with the constraint and the one without
    for src, name in ((views[0][0], "ceil1"), (views[1][0], "ceil2")):
        a, b = Image.open(src), Image.open(src.replace("/gs/", "/gs_no_ceiling/")); s = a.height
        save(a.crop((0, 0, s, s * 3 // 4)), f"{name}_gt.jpg", 1200)
        save(a.crop((s, 0, 2 * s, s * 3 // 4)), f"{name}_ours.jpg", 1200)
        save(b.crop((s, 0, 2 * s, s * 3 // 4)), f"{name}_noceil.jpg", 1200)

    # low views (capture3, 30 cm above the floor): 2 rows x [old | floor only | free gaussian | ours]
    lv = Image.open(FIG / "lowview.jpg")
    for r in range(2):
        for c, tag in enumerate(("old", "flooronly", "fg", "ours")):
            save(lv.crop((c * 490, r * 490, c * 490 + 480, r * 490 + 480)), f"low{r + 1}_{tag}.jpg")

    p = Image.open(FIG / "people_capture4.jpg")  # [detector masks | completed masks]
    save(p.crop((0, 0, 594, 378)), "people_det.jpg"); save(p.crop((600, 0, 1194, 378)), "people_ours.jpg")
    pt = Image.open(FIG / "points.jpg")  # [photo | SfM | MVS]
    for (x0, x1), tag in (((0, 560), "photo"), ((572, 1132), "sfm"), ((1144, 1704), "mvs")):
        save(pt.crop((x0, 0, x1, 403)), f"points_{tag}.jpg")
    save(Image.open("docs/assets/handheld-insta360-x5.jpg"), "capture.jpg", 900)
    for name in ("mesh_triptych_015.jpg", "five_views.jpg"):  # used as is
        (OUT / name).write_bytes((FIG / name).read_bytes())


if __name__ == "__main__":
    main()
