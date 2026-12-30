import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from postprocessing import postprocess
from preprocessing import preprocess

# Measures detection accuracy (mAP) on COCO validation images.
# mAP compares the detected boxes with the correct boxes drawn by people: 1.0 is perfect, 0.0 is useless.

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TORCHSCRIPT_PATH = PROJECT_ROOT / "src" / "yolo11n.torchscript"

NUM_CLASSES = 80

# mAP needs the unsure detections too, so the threshold is much lower than the usual 0.25
CONF_THRESHOLD = 0.001

# How much a detection must overlap the correct box to count: 0.50, 0.55, ... 0.95
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def load_pytorch():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.jit.load(str(TORCHSCRIPT_PATH), map_location=device)
    model.eval()

    def detect(image):
        input_array, scale, padding = preprocess(image)

        with torch.inference_mode():
            output = model(torch.from_numpy(input_array).to(device))

        if isinstance(output, (tuple, list)):
            output = output[0]

        return postprocess(output.cpu().numpy(), image.shape, scale, padding, CONF_THRESHOLD)

    return detect


def load_tensorrt(engine_path):
    from trt_engine import TensorRTModel

    model = TensorRTModel(engine_path)

    def detect(image):
        input_array, scale, padding = preprocess(image)
        output = model.infer(input_array)
        return postprocess(output, image.shape, scale, padding, CONF_THRESHOLD)

    return detect


def load_tensorrt_cuda(engine_path):
    # Same as above, but with the CUDA preprocessing and postprocessing kernels
    from gpu_postprocessing import postprocess_gpu
    from gpu_preprocessing import preprocess_gpu
    from trt_engine import TensorRTModel

    model = TensorRTModel(engine_path)

    def detect(image):
        input_gpu, scale, padding = preprocess_gpu(image)
        model.set_input_gpu(input_gpu)
        model.execute()
        return postprocess_gpu(model.get_output_gpu(), image.shape, scale, padding, CONF_THRESHOLD)

    return detect


def load_correct_boxes(annotations_path):
    with open(annotations_path, encoding="utf-8") as f:
        data = json.load(f)

    # COCO numbers its 80 classes from 1 to 90 with gaps, YOLO numbers them from 0 to 79
    coco_ids = sorted(category["id"] for category in data["categories"])
    yolo_class = {coco_id: i for i, coco_id in enumerate(coco_ids)}

    # Image id -> list of [class, x1, y1, x2, y2]
    correct_boxes = {}

    for annotation in data["annotations"]:
        # "Crowd" boxes cover a whole group of objects, not a single one, so skip them
        if annotation["iscrowd"]:
            continue

        x, y, width, height = annotation["bbox"]
        correct_boxes.setdefault(annotation["image_id"], []).append(
            [yolo_class[annotation["category_id"]], x, y, x + width, y + height]
        )

    return correct_boxes


def calculate_ious(boxes, correct):
    # Table with the IoU of every detected box (rows) with every correct box (columns)
    left = np.maximum(boxes[:, None, 0], correct[None, :, 0])
    top = np.maximum(boxes[:, None, 1], correct[None, :, 1])
    right = np.minimum(boxes[:, None, 2], correct[None, :, 2])
    bottom = np.minimum(boxes[:, None, 3], correct[None, :, 3])

    intersection = np.maximum(0, right - left) * np.maximum(0, bottom - top)

    boxes_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    correct_area = (correct[:, 2] - correct[:, 0]) * (correct[:, 3] - correct[:, 1])
    union = boxes_area[:, None] + correct_area[None, :] - intersection

    return intersection / np.maximum(union, 1e-6)


def find_hits(boxes, correct):
    # For one image and one class: hits[i, t] is True when detection i found
    # a correct box at IoU threshold t. The detections are sorted by confidence.
    hits = np.zeros((len(boxes), len(IOU_THRESHOLDS)), dtype=bool)

    if len(boxes) == 0 or len(correct) == 0:
        return hits

    ious = calculate_ious(boxes, correct)

    for t, threshold in enumerate(IOU_THRESHOLDS):
        available = np.ones(len(correct), dtype=bool)

        for i in range(len(boxes)):
            # Best correct box that wasn't already found by a more confident detection
            candidates = np.where(available, ious[i], 0)
            best = np.argmax(candidates)

            if candidates[best] >= threshold:
                hits[i, t] = True
                available[best] = False

    return hits


def average_precision(hits, num_correct):
    # For one class and one IoU threshold, with detections sorted by confidence.
    # Precision: how many of the detections so far are right.
    # Recall: how many of the correct boxes were found so far.
    found = np.cumsum(hits)
    precision = found / np.arange(1, len(hits) + 1)
    recall = found / num_correct

    # At each point use the best precision still reachable at that recall or higher
    precision = np.maximum.accumulate(precision[::-1])[::-1]

    # Average the precision at 101 recall levels (0.00, 0.01, ... 1.00), like COCO does.
    # Recall levels that were never reached count as 0.
    positions = np.searchsorted(recall, np.linspace(0, 1, 101))
    precision = np.append(precision, 0)

    return np.mean(precision[positions])


def evaluate(detect, image_paths, correct_boxes):
    # For each class: confidences and hits from all images, and how many correct boxes exist
    confidences_per_class = [[] for _ in range(NUM_CLASSES)]
    hits_per_class = [[] for _ in range(NUM_CLASSES)]
    num_correct = np.zeros(NUM_CLASSES, dtype=int)

    for number, image_path in enumerate(image_paths, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)

        boxes, confidences, class_ids = detect(image)

        # COCO file names are the image ids, e.g. 000000000139.jpg -> 139
        correct = np.array(correct_boxes.get(int(image_path.stem), [])).reshape(-1, 5)

        for c in np.union1d(class_ids, correct[:, 0]).astype(int):
            detected = class_ids == c
            correct_of_class = correct[correct[:, 0] == c, 1:]

            confidences_per_class[c].append(confidences[detected])
            hits_per_class[c].append(find_hits(boxes[detected], correct_of_class))
            num_correct[c] += len(correct_of_class)

        if number % 100 == 0:
            print(f"  {number}/{len(image_paths)} images")

    # One row per class, one column per IoU threshold
    results = []

    for c in range(NUM_CLASSES):
        # A class that doesn't appear in these images can't be scored
        if num_correct[c] == 0:
            continue

        # Put the detections from all images in one list, most confident first
        order = np.argsort(-np.concatenate(confidences_per_class[c]), kind="stable")
        hits = np.concatenate(hits_per_class[c])[order]

        results.append([
            average_precision(hits[:, t], num_correct[c])
            for t in range(len(IOU_THRESHOLDS))
        ])

    return np.array(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, help="folder with COCO val2017 images")
    parser.add_argument("--annotations", required=True, help="path to instances_val2017.json")
    parser.add_argument("--engine", help="TensorRT engine (without it, PyTorch is evaluated)")
    parser.add_argument("--cuda", action="store_true", help="use the CUDA pre/postprocessing kernels")
    args = parser.parse_args()

    if args.cuda and not args.engine:
        parser.error("--cuda needs --engine")

    if args.cuda:
        name = f"{args.engine} + CUDA pre/postprocessing"
        detect = load_tensorrt_cuda(args.engine)
    elif args.engine:
        name = args.engine
        detect = load_tensorrt(args.engine)
    else:
        name = "PyTorch (TorchScript)"
        detect = load_pytorch()

    image_paths = sorted(Path(args.images).glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No .jpg images in {args.images}")

    print(f"Model: {name}")
    print(f"Images: {len(image_paths)}")

    results = evaluate(detect, image_paths, load_correct_boxes(args.annotations))

    print(f"\nmAP50-95: {np.mean(results):.4f}")
    print(f"mAP50:    {np.mean(results[:, 0]):.4f}")


if __name__ == "__main__":
    main()
