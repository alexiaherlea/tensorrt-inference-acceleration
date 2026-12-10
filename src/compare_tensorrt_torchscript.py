import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from preprocessing import preprocess
from postprocessing import postprocess
from trt_engine import TensorRTModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TORCHSCRIPT = PROJECT_ROOT / "src" / "yolo11n.torchscript"
DEFAULT_IMAGES = PROJECT_ROOT / "images"

# Two boxes count as the same object above this IoU
MATCH_IOU = 0.5

# Strict thresholds for an image to pass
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


def match_detections(ref_boxes, ref_scores, ref_classes,
                     test_boxes, test_scores, test_classes):
    # Build all same-class pairs, then match the highest IoUs first
    candidates = []

    for i, ref_box in enumerate(ref_boxes):
        for j, test_box in enumerate(test_boxes):
            if ref_classes[i] == test_classes[j]:
                iou = calculate_iou(ref_box, test_box)
                if iou >= MATCH_IOU:
                    candidates.append((iou, i, j))

    candidates.sort(key=lambda c: c[0], reverse=True)

    used_ref = set()
    used_test = set()
    ious = []
    confidence_diffs = []
    coordinate_diffs = []

    for iou, i, j in candidates:
        if i in used_ref or j in used_test:
            continue

        used_ref.add(i)
        used_test.add(j)

        ious.append(iou)
        confidence_diffs.append(
            abs(float(ref_scores[i]) - float(test_scores[j]))
        )
        coordinate_diffs.append(
            np.max(np.abs(ref_boxes[i] - test_boxes[j]))
        )

    return ious, confidence_diffs, coordinate_diffs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--torchscript", default=str(DEFAULT_TORCHSCRIPT))
    parser.add_argument("--images", default=str(DEFAULT_IMAGES))
    parser.add_argument(
        "--torch-device",
        default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    image_paths = sorted(
        p for p in Path(args.images).iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.is_file()
    )

    # Reference: TorchScript (PyTorch FP32)
    torch_model = torch.jit.load(
        args.torchscript, map_location=args.torch_device
    )
    torch_model.eval()

    trt_model = TensorRTModel(args.engine)

    print(f"Engine: {args.engine}")
    print(f"Reference: TorchScript on {args.torch_device}\n")

    passed_count = 0
    total_ref = 0
    total_trt = 0
    all_ious = []
    all_confidence_diffs = []

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)

        # Identical preprocessing for both models
        input_array, scale, padding = preprocess(image)

        with torch.inference_mode():
            torch_output = torch_model(
                torch.from_numpy(input_array).to(args.torch_device)
            )

        if isinstance(torch_output, (tuple, list)):
            torch_output = torch_output[0]

        torch_output = torch_output.cpu().numpy()
        trt_output = trt_model.infer(input_array)

        # Identical postprocessing for both models
        ref = postprocess(torch_output, image.shape, scale, padding)
        test = postprocess(trt_output, image.shape, scale, padding)

        ious, confidence_diffs, coordinate_diffs = match_detections(
            *ref, *test
        )

        ref_count = len(ref[0])
        trt_count = len(test[0])
        matched = len(ious)

        passed = (
            ref_count == trt_count
            and matched == ref_count
            and (min(ious) >= IOU_THRESHOLD if ious else True)
            and (max(confidence_diffs) <= CONFIDENCE_THRESHOLD
                 if ious else True)
        )

        if passed:
            passed_count += 1

        total_ref += ref_count
        total_trt += trt_count
        all_ious.extend(ious)
        all_confidence_diffs.extend(confidence_diffs)

        min_iou = f"{min(ious):.4f}" if ious else "-"
        max_conf = f"{max(confidence_diffs):.4f}" if ious else "-"
        max_coord = f"{max(coordinate_diffs):.2f}" if ious else "-"

        print(
            f"{image_path.name}: "
            f"torch={ref_count} trt={trt_count} matched={matched} "
            f"minIoU={min_iou} maxConfDiff={max_conf} "
            f"maxCoordDiff={max_coord}px "
            f"{'PASSED' if passed else 'FAILED'}"
        )

    print(f"\nImages passed: {passed_count}/{len(image_paths)}")
    print(f"TorchScript detections: {total_ref}")
    print(f"TensorRT detections: {total_trt}")
    print(f"Matched detections: {len(all_ious)}")

    if all_ious:
        print(f"Mean IoU: {np.mean(all_ious):.6f}")
        print(f"Min IoU: {np.min(all_ious):.6f}")
        print(
            "Max confidence difference: "
            f"{np.max(all_confidence_diffs):.6f}"
        )


if __name__ == "__main__":
    main()
