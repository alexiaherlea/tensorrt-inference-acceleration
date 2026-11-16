from pathlib import Path
from collections import Counter

import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

image_path = PROJECT_ROOT / "images" / "test_image_001.jpg"

pytorch_model = YOLO(str(SRC_DIR / "yolo11n.pt"))
onnx_model = YOLO(str(SRC_DIR / "yolo11n.onnx"), task="detect")


settings = {
    "source": str(image_path),
    "imgsz": 640,
    "conf": 0.25,
    "iou": 0.7,
    "device": "cpu",
    "verbose": False,
    "rect": False
}


pt_result = pytorch_model.predict(**settings)[0]
onnx_result = onnx_model.predict(**settings)[0]

pt_boxes = pt_result.boxes.data.cpu().numpy()
onnx_boxes = onnx_result.boxes.data.cpu().numpy()


def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


print("PyTorch detections:", len(pt_boxes))
print("ONNX detections:", len(onnx_boxes))

# distributie clase
pt_classes = Counter(pt_boxes[:, 5].astype(int))
onnx_classes = Counter(onnx_boxes[:, 5].astype(int))

print("\nClass distributions match:", pt_classes == onnx_classes)

# perechi de aceeasi clasa
candidates = []

for i, pt in enumerate(pt_boxes):
    for j, onnx in enumerate(onnx_boxes):
        if int(pt[5]) == int(onnx[5]):
            iou = calculate_iou(pt[:4], onnx[:4])
            candidates.append((iou, i, j))

# asociem intai perechile cu suprapunerea cea mai mare
candidates.sort(reverse=True)

matched_pt = set()
matched_onnx = set()
ious = []
confidence_diffs = []
coordinate_diffs = []

for iou, i, j in candidates:
    if i in matched_pt or j in matched_onnx:
        continue

    matched_pt.add(i)
    matched_onnx.add(j)

    ious.append(iou)
    confidence_diffs.append(
        abs(float(pt_boxes[i, 4]) - float(onnx_boxes[j, 4]))
    )
    coordinate_diffs.append(
        np.max(np.abs(pt_boxes[i, :4] - onnx_boxes[j, :4]))
    )

print("\nMatched detections:", len(ious))
print("Unmatched PyTorch:", len(pt_boxes) - len(matched_pt))
print("Unmatched ONNX:", len(onnx_boxes) - len(matched_onnx))

if ious:
    print("Mean IoU:", round(float(np.mean(ious)), 6))
    print("Minimum IoU:", round(float(np.min(ious)), 6))
    print("Maximum confidence difference:",
          round(float(np.max(confidence_diffs)), 6))
    print("Maximum coordinate difference (pixels):",
          round(float(np.max(coordinate_diffs)), 4))

    # criterii orientative pentru aceasta verificare
    passed = (
        len(matched_pt) == len(pt_boxes)
        and len(matched_onnx) == len(onnx_boxes)
        and min(ious) >= 0.95
        and max(confidence_diffs) <= 0.01
    )

    print("\nPreliminary validation:",
          "PASSED" if passed else "NOT PASSED")
else:
    print("\nNo matching detections found.")
