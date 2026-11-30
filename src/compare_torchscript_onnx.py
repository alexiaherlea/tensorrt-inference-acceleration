from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from preprocessing import preprocess
from postprocessing import postprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TORCHSCRIPT_PATH = PROJECT_ROOT / "src" / "yolo11n.torchscript"
ONNX_PATH = PROJECT_ROOT / "src" / "yolo11n.onnx"
IMAGE_PATH = PROJECT_ROOT / "images" / "test_image_001.jpg"

IOU_THRESHOLD = 0.95
CONFIDENCE_THRESHOLD = 0.01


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


def main():
    image = cv2.imread(str(IMAGE_PATH))
    if image is None:
        raise FileNotFoundError(IMAGE_PATH)

    # Identical preprocessing for both models
    input_array, scale, padding = preprocess(image)

    # TorchScript inference (CPU)
    model = torch.jit.load(
        str(TORCHSCRIPT_PATH),
        map_location="cpu"
    )
    model.eval()

    with torch.inference_mode():
        torch_output = model(
            torch.from_numpy(input_array)
        )

    if isinstance(torch_output, (tuple, list)):
        torch_output = torch_output[0]

    torch_output = torch_output.cpu().numpy()

    # ONNX Runtime inference (CPU)
    session = ort.InferenceSession(
        str(ONNX_PATH),
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name

    onnx_output = session.run(
        None,
        {input_name: input_array}
    )[0]

    # Identical postprocessing
    torch_boxes, torch_scores, torch_classes = postprocess(
        torch_output, image.shape, scale, padding
    )

    onnx_boxes, onnx_scores, onnx_classes = postprocess(
        onnx_output, image.shape, scale, padding
    )

    print("TorchScript detections:", len(torch_boxes))
    print("ONNX detections:", len(onnx_boxes))

    matched_ious = []
    confidence_differences = []
    coordinate_differences = []

    used_onnx = set()

    for i, torch_box in enumerate(torch_boxes):
        best_index = None
        best_iou = -1.0

        for j, onnx_box in enumerate(onnx_boxes):
            if j in used_onnx:
                continue

            if torch_classes[i] != onnx_classes[j]:
                continue

            iou = calculate_iou(torch_box, onnx_box)

            if iou > best_iou:
                best_iou = iou
                best_index = j

        if best_index is None or best_iou < IOU_THRESHOLD:
            continue

        used_onnx.add(best_index)

        matched_ious.append(best_iou)
        confidence_differences.append(
            abs(
                float(torch_scores[i])
                - float(onnx_scores[best_index])
            )
        )
        coordinate_differences.append(
            np.max(
                np.abs(torch_box - onnx_boxes[best_index])
            )
        )

    matched_count = len(matched_ious)

    print("Matched detections:", matched_count)

    if matched_count == 0:
        print("Validation FAILED: no matching detections")
        return

    print(f"Mean IoU: {np.mean(matched_ious):.6f}")
    print(f"Min IoU: {np.min(matched_ious):.6f}")
    print(
        "Max confidence difference: "
        f"{np.max(confidence_differences):.6f}"
    )
    print(
        "Max coordinate difference: "
        f"{np.max(coordinate_differences):.4f} pixels"
    )

    passed = (
        len(torch_boxes) == len(onnx_boxes)
        and matched_count == len(torch_boxes)
        and min(matched_ious) >= IOU_THRESHOLD
        and max(confidence_differences) <= CONFIDENCE_THRESHOLD
    )

    if passed:
        print("Validation PASSED")
    else:
        print("Validation FAILED")


if __name__ == "__main__":
    main()
