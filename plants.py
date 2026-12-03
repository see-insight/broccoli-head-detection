"""Stage 1: segment individual broccoli plants in a full aerial photo.

1. Broccoli mask from HSV (teal hue; weeds are yellow-green, soil is tan).
2. Plant centers = local maxima of smoothed lit-leaf density (follows crop rows).
3. SAM box prompt per center (batched per tile) -> one mask per plant.
4. Clean masks (largest blob, holes filled, overlap resolved by nearest center).
Writes crops, masks, overlay and CSV.

Usage: .venv/bin/python plants.py images/aerial/DJI_0046.JPG [--out images/plants_out]
"""
import argparse, csv
from pathlib import Path
import cv2, numpy as np, torch
from ultralytics import SAM

p = argparse.ArgumentParser()
p.add_argument("image")
p.add_argument("--out", default="images/plants_out")
p.add_argument("--weights", default="models/sam_b.pt")
p.add_argument("--box", type=int, default=110, help="box half-size around a center, full-res px")
p.add_argument("--min-dist", type=int, default=72, help="min center spacing, full-res px")
p.add_argument("--dens-min", type=float, default=0.35)
p.add_argument("--hue-min", type=int, default=62)
p.add_argument("--sat-min", type=int, default=40)
p.add_argument("--min-area", type=int, default=5000)
p.add_argument("--max-area", type=int, default=45000)
p.add_argument("--tile", type=int, default=900)
p.add_argument("--pad", type=int, default=24)
a = p.parse_args()

img = cv2.imread(a.image)
H, W = img.shape[:2]
Q = 4  # analysis downscale

# --- 1/2: mask + centers (quarter res) ---
sm = cv2.resize(img, None, fx=1 / Q, fy=1 / Q, interpolation=cv2.INTER_AREA)
hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
mask = ((hsv[..., 0] >= a.hue_min) & (hsv[..., 1] >= a.sat_min)).astype(np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
dens = cv2.GaussianBlur(mask.astype(np.float32) * (hsv[..., 2] / 255.0), (0, 0), 9)
r = a.min_dist // Q
peak = (dens == cv2.dilate(dens, np.ones((2 * r + 1, 2 * r + 1), np.uint8))) & (dens > a.dens_min)
cy, cx = np.nonzero(peak)
centers = np.stack([cx * Q + Q // 2, cy * Q + Q // 2], 1)
print(f"{len(centers)} plant centers", flush=True)

# --- 3: SAM box prompts, batched per tile ---
dev = "mps" if torch.backends.mps.is_available() else "cpu"
Path(a.weights).parent.mkdir(exist_ok=True)
model = SAM(a.weights)
h = a.box
masks = {}  # idx -> (box, bool submask)
cell = {}
for i, (x, y) in enumerate(centers):
    cell.setdefault((int(x // a.tile), int(y // a.tile)), []).append(i)
for n, ((tx, ty), idxs) in enumerate(sorted(cell.items())):
    # window = tile plus margin so every box fits
    wx0, wy0 = max(tx * a.tile - h, 0), max(ty * a.tile - h, 0)
    wx1, wy1 = min((tx + 1) * a.tile + h, W), min((ty + 1) * a.tile + h, H)
    win = img[wy0:wy1, wx0:wx1]
    boxes = [[max(centers[i][0] - h, 0) - wx0, max(centers[i][1] - h, 0) - wy0,
              min(centers[i][0] + h, W) - wx0, min(centers[i][1] + h, H) - wy0] for i in idxs]
    res = model(win, bboxes=boxes, device=dev, verbose=False)[0]
    md = res.masks.data.cpu().numpy().astype(bool)
    for i, m in zip(idxs, md):
        masks[i] = (wx0, wy0, m)
    print(f"window {n + 1}/{len(cell)}: {len(idxs)} plants", flush=True)

# --- 4: clean ---
keep = []
for i, (wx0, wy0, m) in masks.items():
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        continue
    cxl, cyl = centers[i][0] - wx0, centers[i][1] - wy0
    j = lab[min(max(cyl, 0), lab.shape[0] - 1), min(max(cxl, 0), lab.shape[1] - 1)]
    if j == 0:  # center not inside mask: take the biggest blob
        j = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    m = lab == j
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m, np.uint8)
    cv2.drawContours(filled, cs, -1, 1, -1)
    ys, xs = np.nonzero(filled)
    area = len(ys)
    if not a.min_area <= area <= a.max_area:
        continue
    keep.append((i, xs.min() + wx0, ys.min() + wy0, xs.max() + 1 + wx0, ys.max() + 1 + wy0,
                 filled[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(bool), area))
print(f"{len(keep)}/{len(masks)} masks pass area filter", flush=True)

# resolve overlaps: label canvas, each pixel goes to nearest center
canvas = np.full((H, W), -1, np.int32)
dist = np.full((H, W), np.inf, np.float32)
for k, (i, x0, y0, x1, y1, sub, area) in enumerate(keep):
    yy, xx = np.nonzero(sub)
    d = np.hypot(xx + x0 - centers[i][0], yy + y0 - centers[i][1]).astype(np.float32)
    cur = dist[yy + y0, xx + x0]
    win = d < cur
    canvas[(yy + y0)[win], (xx + x0)[win]] = k
    dist[(yy + y0)[win], (xx + x0)[win]] = d[win]

out = Path(a.out) / Path(a.image).stem
(out / "crops").mkdir(parents=True, exist_ok=True)
(out / "masks").mkdir(exist_ok=True)
overlay = img.copy()
rng = np.random.default_rng(0)
rows = []
for k, (i, x0, y0, x1, y1, _, _) in enumerate(keep):
    sub = canvas[y0:y1, x0:x1] == k
    area = int(sub.sum())
    if area < a.min_area // 2:
        continue
    px0, py0 = max(x0 - a.pad, 0), max(y0 - a.pad, 0)
    px1, py1 = min(x1 + a.pad, W), min(y1 + a.pad, H)
    cv2.imwrite(str(out / "crops" / f"plant_{k:04d}.jpg"), img[py0:py1, px0:px1])
    cv2.imwrite(str(out / "masks" / f"plant_{k:04d}.png"), sub.astype(np.uint8) * 255)
    col = rng.integers(60, 255, 3).tolist()
    reg = overlay[y0:y1, x0:x1]
    reg[sub] = (0.5 * reg[sub] + 0.5 * np.array(col)).astype(np.uint8)
    cs, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(reg, cs, -1, col, 3)
    rows.append([k, centers[i][0], centers[i][1], x0, y0, x1, y1, area, px0, py0, px1, py1])
cv2.imwrite(str(out / "overlay.jpg"), cv2.resize(overlay, (W // 3, H // 3)))
with open(out / "plants.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["id", "cx", "cy", "x0", "y0", "x1", "y1", "area", "crop_x0", "crop_y0", "crop_x1", "crop_y1"])
    w.writerows(rows)
print(f"{len(rows)} plants -> {out}")
