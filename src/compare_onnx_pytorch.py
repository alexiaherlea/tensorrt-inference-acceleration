from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

from preprocessing import preprocess
from postprocessing import postprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_PATH = PROJECT_ROOT / "images" / "test_image_001.jpg"

image = cv2.imread(str(IMAGE_PATH))
if image is None:
    raise FileNotFoundError(IMAGE_PATH)

# PyTorch inference through Ultralytics
model = YOLO(str(PROJECT_ROOT / "src" / "yolo11n.pt"))

pt_result = model.predict(
    source=str(IMAGE_PATH),
    imgsz=640,
    conf=0.25,
    iou=0.7,
    rect=False,
    device="cpu",
    verbose=False
)[0]

pt_boxes = pt_result.boxes.data.cpu().numpy()

# ONNX inference with custom preprocessing/postprocessing
input_tensor, scale, padding = preprocess(image)

session = ort.InferenceSession(
    str(PROJECT_ROOT / "src" / "yolo11n.onnx"),
    providers=["CPUExecutionProvider"]
)

output = session.run(
    None,
    {session.get_inputs()[0].name: input_tensor}
)[0]

boxes, confidences, class_ids = postprocess(
    output, image.shape, scale, padding
)

# Both arrays: [x1, y1, x2, y2, confidence, class_id]
onnx_boxes = np.column_stack(
    (boxes, confidences, class_ids)
)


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


# Match detections by class and highest IoU
candidates = []

for i, pt in enumerate(pt_boxes):
    for j, onnx in enumerate(onnx_boxes):
        if int(pt[5]) == int(onnx[5]):
            iou = calculate_iou(pt[:4], onnx[:4])
            candidates.append((iou, i, j))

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

print("PyTorch detections:", len(pt_boxes))
print("Custom ONNX detections:", len(onnx_boxes))
print("Matched detections:", len(ious))

if ious:
    print("Mean IoU:", round(float(np.mean(ious)), 6))
    print("Minimum IoU:", round(float(np.min(ious)), 6))
    print("Maximum confidence difference:",
          round(float(np.max(confidence_diffs)), 6))
    print("Maximum coordinate difference (pixels):",
          round(float(np.max(coordinate_diffs)), 4))

passed = (
    len(matched_pt) == len(pt_boxes)
    and len(matched_onnx) == len(onnx_boxes)
    and (min(ious) >= 0.95 if ious else True)
    and (max(confidence_diffs) <= 0.01 if ious else True)
)

print("Validation:", "PASSED" if passed else "NOT PASSED")
