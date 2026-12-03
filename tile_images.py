"""Tile aerial photos into fixed-size square tiles (default 900x900).

Edge handling (images rarely divide evenly, e.g. 5472x3648 / 900):
  shift (default) - last row/column is moved back to end at the image edge, so every
                    tile is full size and covers real pixels (it overlaps its neighbor).
  pad             - last row/column is padded with --pad-color to full size.
  drop            - partial tiles at the right/bottom edge are skipped.

Tiles are named <stem>_rRR_cCC.<ext>. A tiles.csv in the output folder records each
tile's source image and pixel offset, so detections can be mapped back to the photo.

Usage:
  .venv/bin/python tile_images.py                          # images/aerial -> images/900x900/
  .venv/bin/python tile_images.py images/aerial/DJI_0046.JPG --out images/tiles_test
  .venv/bin/python tile_images.py --size 900 --overlap 100 --ext png --edge pad
"""
import argparse, csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image, ImageOps

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def starts(length, size, stride, edge):
    """Tile start offsets along one axis."""
    if length <= size:
        return [0]
    s = list(range(0, length - size + 1, stride))
    if s[-1] + size < length:  # leftover strip at the far edge
        if edge == "shift":
            s.append(length - size)
        elif edge == "pad":
            s.append(s[-1] + stride)
    return s


def tile_one(job):
    src, out, a = job
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    W, H = im.size
    stride = a.size - a.overlap
    rows = []
    for r, y in enumerate(starts(H, a.size, stride, a.edge)):
        for c, x in enumerate(starts(W, a.size, stride, a.edge)):
            crop = im.crop((x, y, min(x + a.size, W), min(y + a.size, H)))
            if crop.size != (a.size, a.size):
                if a.edge == "drop":
                    continue
                canvas = Image.new("RGB", (a.size, a.size), a.pad_color)
                canvas.paste(crop, (0, 0))
                crop = canvas
            name = f"{src.stem}_r{r:02d}_c{c:02d}.{a.ext}"
            kw = {"quality": a.quality, "subsampling": 0} if a.ext == "jpg" else {}
            crop.save(out / name, **kw)
            rows.append([name, src.name, x, y, a.size, W, H])
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="?", default="images/aerial", help="image file or folder")
    p.add_argument("--out", default=None, help="output folder (default images/<size>x<size>)")
    p.add_argument("--size", type=int, default=900, help="tile width and height in px")
    p.add_argument("--overlap", type=int, default=0, help="overlap between adjacent tiles in px")
    p.add_argument("--edge", choices=["shift", "pad", "drop"], default="shift")
    p.add_argument("--ext", choices=["jpg", "png"], default="jpg")
    p.add_argument("--quality", type=int, default=95, help="JPEG quality")
    p.add_argument("--pad-color", type=lambda s: tuple(int(v) for v in s.split(",")), default=(0, 0, 0),
                   help="R,G,B for --edge pad")
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args()
    if not 0 <= a.overlap < a.size:
        p.error("--overlap must be >= 0 and < --size")

    inp = Path(a.input)
    srcs = [inp] if inp.is_file() else sorted(f for f in inp.iterdir() if f.suffix.lower() in EXTS)
    if not srcs:
        p.error(f"no images found in {inp}")
    out = Path(a.out or f"images/{a.size}x{a.size}")
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (src, r) in enumerate(zip(srcs, ex.map(tile_one, [(s, out, a) for s in srcs])), 1):
            rows += r
            print(f"[{i}/{len(srcs)}] {src.name}: {len(r)} tiles")

    with open(out / "tiles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tile", "source", "x", "y", "size", "src_w", "src_h"])
        w.writerows(rows)
    print(f"{len(rows)} tiles from {len(srcs)} images -> {out}/")


if __name__ == "__main__":
    main()
