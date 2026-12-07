import cupy as cp
import numpy as np

# Same job and same results as postprocess() in postprocessing.py, but on the GPU.

def postprocess_gpu(output, original_shape, scale, padding,conf_threshold=0.25, iou_threshold=0.7):
    # 'output' can be a NumPy array, a CuPy array or a PyTorch tensor on the GPU.
    # A GPU tensor (like the TensorRT output) is used directly, without copying.

    # YOLO output: (1, 84, 8400) -> (8400, 84)
    predictions = cp.asarray(output, dtype=cp.float32)[0].T

    boxes, confidences, class_ids = filter_detections(predictions, conf_threshold)

    keep = non_max_suppression(boxes, class_ids, iou_threshold)

    boxes = restore_boxes(boxes[keep], original_shape, scale, padding)

    # Only the final few detections are copied back to the CPU
    return (
        cp.asnumpy(boxes),
        cp.asnumpy(confidences[keep]),
        cp.asnumpy(class_ids[keep]),
    )


def filter_detections(predictions, conf_threshold):
    # GPU: handles all 8400 candidate boxes at once

    scores = predictions[:, 4:]

    class_ids = cp.argmax(scores, axis=1)
    confidences = cp.max(scores, axis=1)

    # Confidence filtering: from 8400 candidates down to a few dozen
    keep = confidences >= conf_threshold

    centers = predictions[keep, :4]
    confidences = confidences[keep]
    class_ids = class_ids[keep]

    # xywh (center) -> xyxy (corners)
    boxes = cp.empty_like(centers)
    boxes[:, 0] = centers[:, 0] - centers[:, 2] / 2
    boxes[:, 1] = centers[:, 1] - centers[:, 3] / 2
    boxes[:, 2] = centers[:, 0] + centers[:, 2] / 2
    boxes[:, 3] = centers[:, 1] + centers[:, 3] / 2

    # Most confident first, which is the order NMS needs
    order = cp.argsort(-confidences)

    return boxes[order], confidences[order], class_ids[order]


def non_max_suppression(boxes, class_ids, iou_threshold, max_detections=300):
    # Boxes must already be sorted from most to least confident

    # GPU: compare every box with every other box at once
    overlap_table = compute_overlap_table(boxes, class_ids, iou_threshold)

    # CPU: the final keep/drop pass is sequential by nature, so only the small yes/no table is copied over for it
    keep = select_boxes(cp.asnumpy(overlap_table))

    return cp.asarray(keep[:max_detections])


def compute_overlap_table(boxes, class_ids, iou_threshold):
    # GPU: overlap_table[i, j] is True when box i would remove box j,
    # i.e. both have the same class and they overlap more than iou_threshold

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    # [:, None] and [None, :] turn each list into a column and a row,
    # so the result is a table with one value for every pair of boxes
    left = cp.maximum(x1[:, None], x1[None, :])
    top = cp.maximum(y1[:, None], y1[None, :])
    right = cp.minimum(x2[:, None], x2[None, :])
    bottom = cp.minimum(y2[:, None], y2[None, :])

    intersection = cp.maximum(0, right - left) * cp.maximum(0, bottom - top)

    areas = (x2 - x1) * (y2 - y1)
    union = areas[:, None] + areas[None, :] - intersection

    iou = intersection / cp.maximum(union, 1e-6)

    same_class = class_ids[:, None] == class_ids[None, :]

    return (iou > iou_threshold) & same_class


def select_boxes(overlap_table):
    # CPU: go from the most confident box down, keep a box unless one of the boxes already kept removes it

    removed = np.zeros(len(overlap_table), dtype=bool)
    keep = []

    for i in range(len(overlap_table)):
        if removed[i]:
            continue

        keep.append(i)
        removed |= overlap_table[i]

    return np.array(keep, dtype=np.int64)


def restore_boxes(boxes, original_shape, scale, padding):
    # GPU: undo the letterbox, i.e. remove the gray border and scale back to the original image size

    boxes[:, [0, 2]] -= padding[0]
    boxes[:, [1, 3]] -= padding[1]
    boxes /= scale

    height, width = original_shape[:2]
    boxes[:, [0, 2]] = cp.clip(boxes[:, [0, 2]], 0, width)
    boxes[:, [1, 3]] = cp.clip(boxes[:, [1, 3]], 0, height)

    return boxes
