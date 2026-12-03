"""Score each tile for broccoli presence using the colour mask from plants.py (no training).

For each tile, at quarter resolution:
  coverage  - fraction of pixels that are broccoli-coloured (teal hue, enough saturation).
              --hue-max excludes blue objects such as tarps.
  plants    - number of plant centers: local maxima of smoothed lit-leaf density,
              same rule as plants.py. Unreliable on closed canopy (often 0), so it is
              reported but not used by default (--min-plants 0).
  broccoli  - 1 if coverage >= --min-coverage and plants >= --min-plants, else 0

Checked by eye on DJI_0001..0190 tiles: coverage < 0.02 is soil, grass or weeds;
0.02-0.05 is mostly weed rows, with the odd broccoli sliver at the tile edge;
0.05-0.10 is mostly a broccoli row at the edge, with some dense-weed tiles;
> 0.10 is almost always broccoli. Default threshold 0.05.

Writes <tiles>/scores.csv and, with --sheets, contact sheets of tiles sorted by coverage
so the threshold can be checked by eye.

Usage:
  .venv/bin/python score_tiles.py                      # scores images/900x900/
  .venv/bin/python score_tiles.py images/900x900 --sheets   # sheets -> images/sheets_900x900/
"""
import argparse, csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np

Q = 4  # analysis downscale, as in plants.py


def score(job):
    path, a = job
    img = cv2.imread(str(path))
    sm = cv2.resize(img, None, fx=1 / Q, fy=1 / Q, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 0] >= a.hue_min) & (hsv[..., 0] <= a.hue_max) & (hsv[..., 1] >= a.sat_min)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    dens = cv2.GaussianBlur(mask.astype(np.float32) * (hsv[..., 2] / 255.0), (0, 0), 9)
    r = a.min_dist // Q
    peak = (dens == cv2.dilate(dens, np.ones((2 * r + 1, 2 * r + 1), np.uint8))) & (dens > a.dens_min)
    return path.name, float(mask.mean()), int(peak.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tiles", nargs="?", default="images/900x900")
    p.add_argument("--hue-min", type=int, default=62)
    p.add_argument("--hue-max", type=int, default=100, help="OpenCV hue (0-179); canopy p99 is ~106, blue tarp ~110+")
    p.add_argument("--sat-min", type=int, default=40)
    p.add_argument("--dens-min", type=float, default=0.35)
    p.add_argument("--min-dist", type=int, default=72, help="min plant spacing, tile px")
    p.add_argument("--min-plants", type=int, default=0)
    p.add_argument("--min-coverage", type=float, default=0.05)
    p.add_argument("--sheets", nargs="?", const="", default=None,
                   help="folder for contact sheets sorted by coverage (default images/sheets_<tiles folder>)")
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args()

    d = Path(a.tiles)
    paths = sorted(d.glob("*.jpg")) + sorted(d.glob("*.png"))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(score, [(pth, a) for pth in paths], chunksize=32))

    with open(d / "scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tile", "coverage", "plants", "broccoli"])
        for name, cov, n in rows:
            w.writerow([name, f"{cov:.4f}", n, int(n >= a.min_plants and cov >= a.min_coverage)])
    pos = sum(n >= a.min_plants and c >= a.min_coverage for _, c, n in rows)
    print(f"{len(rows)} tiles scored: {pos} broccoli, {len(rows) - pos} none -> {d / 'scores.csv'}")

    if a.sheets is not None:  # 8x6 grids of 150px thumbs, lowest coverage first, label = coverage/plants
        out = Path(a.sheets or f"images/sheets_{d.name}"); out.mkdir(parents=True, exist_ok=True)
        rows.sort(key=lambda r: r[1])
        T, C, R = 150, 8, 6
        for s in range(0, len(rows), C * R):
            sheet = np.zeros((R * T, C * T, 3), np.uint8)
            for k, (name, cov, n) in enumerate(rows[s:s + C * R]):
                th = cv2.resize(cv2.imread(str(d / name)), (T, T), interpolation=cv2.INTER_AREA)
                cv2.putText(th, f"{cov:.3f} {n}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                sheet[k // C * T:(k // C + 1) * T, k % C * T:(k % C + 1) * T] = th
            cv2.imwrite(str(out / f"sheet_{s // (C * R):03d}.jpg"), sheet)
        print(f"contact sheets -> {out}/")


if __name__ == "__main__":
    main()
