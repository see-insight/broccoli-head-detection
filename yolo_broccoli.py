"""CVAT auto-annotation function: detect broccoli heads with a YOLO model.

Use with cvat-cli. The task must have a label named exactly "broccoli".
This version outputs POLYGONS, because the label in the task is a polygon label.
"""

import cvat_sdk.auto_annotation as cvataa
from ultralytics import YOLO

# False: box detector, each box is saved as a 4-corner polygon (fast, rough).
# True:  segmentation model, saves real outlines (slower, downloads yolo11n-seg.pt).
USE_SEGMENTATION = True

COCO_BROCCOLI = 50  # COCO class id for "broccoli"
CONF = 0.25         # lower it to find more heads, raise it to cut false positives

MODEL = YOLO("yolo11n-seg.pt" if USE_SEGMENTATION else "yolo11n.pt")
CLASSES = [COCO_BROCCOLI]

# --- Later: your own fine-tuned weights (single class "broccoli") ----------
# MODEL = YOLO("best.pt")
# CLASSES = None

spec = cvataa.DetectionFunctionSpec(
    labels=[cvataa.label_spec("broccoli", 0)],
)


def detect(context, image):
    res = MODEL.predict(image, conf=CONF, classes=CLASSES, verbose=False)[0]
    shapes = []

    if USE_SEGMENTATION and res.masks is not None:
        for pts in res.masks.xy:
            if len(pts) >= 3:
                flat = [float(v) for xy in pts for v in xy]
                shapes.append(cvataa.polygon(0, flat))
    else:
        for box in res.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            shapes.append(cvataa.polygon(0, [x1, y1, x2, y1, x2, y2, x1, y2]))

    return shapes
