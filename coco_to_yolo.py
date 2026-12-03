"""Convert a COCO annotation file (e.g. a CVAT export) into a YOLO dataset ready to train.

Polygons are written as YOLO segmentation labels. Ultralytics also accepts these for a
detection model (it derives boxes from the polygons), so the same dataset trains either
yolo11n.pt (boxes) or yolo11n-seg.pt (outlines). Tiles with no annotations get an
empty label file, so they are used as background examples.

Split: tiles named <stem>_rRR_cCC are split by column so neighbouring tiles of the same
photo do not land in different splits (they overlap in content near the shared edge):
the left ~70% of columns go to train, the next ~15% to val, the rest to test, with one
unused gap column between each split. Tiles without _rRR_cCC in the name are split
randomly instead.

Usage:
  .venv/bin/python coco_to_yolo.py --images path/to/image_04_tiles
  .venv/bin/python coco_to_yolo.py annotations/instances_default.json --images tiles --out images/dataset_coco

Then train:
  .venv/bin/yolo segment train data=images/dataset_coco/data.yaml model=yolo11n-seg.pt imgsz=160 epochs=100
"""
import argparse, json, random, re, shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("coco", nargs="?", default="annotations/instances_default.json")
    p.add_argument("--images", required=True, help="folder holding the images named in the COCO file")
    p.add_argument("--out", default="images/dataset_coco")
    p.add_argument("--val", type=float, default=0.15, help="fraction of columns (or images) for val")
    p.add_argument("--test", type=float, default=0.15, help="fraction of columns (or images) for test")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    coco = json.loads(Path(a.coco).read_text())
    cats = sorted(coco["categories"], key=lambda c: c["id"])
    cls = {c["id"]: k for k, c in enumerate(cats)}  # COCO ids -> 0-based YOLO ids
    anns = {}
    for an in coco["annotations"]:
        anns.setdefault(an["image_id"], []).append(an)

    src = Path(a.images)
    found = {f.name: f for f in src.rglob("*") if f.is_file()}
    imgs = [im for im in coco["images"] if Path(im["file_name"]).name in found]
    missing = len(coco["images"]) - len(imgs)
    if not imgs:
        p.error(f"none of the {len(coco['images'])} images in {a.coco} were found under {src}")
    if missing:
        print(f"warning: {missing} images listed in {a.coco} not found under {src}, skipped")

    # split
    col = {im["id"]: re.search(r"_c(\d+)", Path(im["file_name"]).stem) for im in imgs}
    if all(col.values()):
        cols = sorted({int(m.group(1)) for m in col.values()})
        n = len(cols)
        n_test, n_val = max(1, round(n * a.test)), max(1, round(n * a.val))
        n_train = n - n_test - n_val - 2  # two gap columns
        if n_train < 1:
            p.error(f"only {n} tile columns, too few for a column split")
        which = {}
        for k, c in enumerate(cols):
            which[c] = ("train" if k < n_train else None if k == n_train else
                        "val" if k <= n_train + n_val else None if k == n_train + n_val + 1 else "test")
        split = {i: which[int(m.group(1))] for i, m in col.items()}
    else:
        ids = [im["id"] for im in imgs]
        random.Random(a.seed).shuffle(ids)
        n_test, n_val = round(len(ids) * a.test), round(len(ids) * a.val)
        split = {i: "test" if k < n_test else "val" if k < n_test + n_val else "train" for k, i in enumerate(ids)}

    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    counts = {}
    for im in imgs:
        s = split[im["id"]]
        if s is None:
            continue
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)
        f = found[Path(im["file_name"]).name]
        shutil.copy(f, out / "images" / s / f.name)
        W, H = im["width"], im["height"]
        lines = []
        for an in anns.get(im["id"], []):
            if an.get("iscrowd"):
                continue
            segs = an.get("segmentation")
            if isinstance(segs, list) and segs:
                polys = [s_ for s_ in segs if len(s_) >= 6]
            else:  # no polygon: use the box corners
                x, y, w, h = an["bbox"]
                polys = [[x, y, x + w, y, x + w, y + h, x, y + h]]
            for poly in polys:
                xy = [min(max(v / (W if k % 2 == 0 else H), 0.0), 1.0) for k, v in enumerate(poly)]
                lines.append(" ".join([str(cls[an["category_id"]])] + [f"{v:.6f}" for v in xy]))
        (out / "labels" / s / f"{f.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        c = counts.setdefault(s, [0, 0, 0])
        c[0] += 1; c[1] += bool(lines); c[2] += len(lines)

    names = "".join(f"  {k}: {c['name']}\n" for k, c in enumerate(cats))
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}")
    for s in ("train", "val", "test"):
        n, pos, objs = counts.get(s, [0, 0, 0])
        print(f"{s:5s}: {n} images, {pos} with objects, {objs} objects")
    print(f"-> {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
