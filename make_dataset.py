"""Split 715 tiles of one photo into spatial column blocks (gap columns avoid neighbor leakage)."""
import re, shutil
from pathlib import Path
root = Path(__file__).parent
imgs = root/"image_02_jazlyn"; lbls = root/"jazlyn_annotation_ultralytics_yolo/labels/train"
out = root/"images"/"dataset"
if out.exists(): shutil.rmtree(out)
def split(c):
    if c <= 15: return "train"
    if 17 <= c <= 20: return "val"
    if c >= 22: return "test"
    return None  # gap columns 16, 21
n = {}
for p in sorted(imgs.glob("*.png")):
    c = int(re.search(r"_c(\d+)", p.stem).group(1)); s = split(c)
    if not s: continue
    (out/"images"/s).mkdir(parents=True, exist_ok=True); (out/"labels"/s).mkdir(parents=True, exist_ok=True)
    shutil.copy(p, out/"images"/s/p.name)
    l = lbls/f"{p.stem}.txt"
    (out/"labels"/s/f"{p.stem}.txt").write_text(l.read_text() if l.exists() else "")
    n[s] = n.get(s, 0) + 1
(out/"data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: Head\n")
print(n)
