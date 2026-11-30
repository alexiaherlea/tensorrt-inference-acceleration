import numpy as np


def postprocess(output, original_shape, scale, padding, conf_threshold=0.25, iou_threshold=0.7):

    # YOLO output: (1, 84, 8400) -> (8400, 84)
    predictions = output[0].T

    boxes = predictions[:, :4]
    scores = predictions[:, 4:]

    class_ids = np.argmax(scores, axis=1)
    confidences = np.max(scores, axis=1)

    # Confidence filtering
    keep = confidences >= conf_threshold

    boxes = boxes[keep]
    confidences = confidences[keep]
    class_ids = class_ids[keep]

    # xywh (center) -> xyxy
    xyxy = np.empty_like(boxes)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2

    # Non-Maximum Suppression, separately per class
    selected = []

    for class_id in np.unique(class_ids):
        indices = np.where(class_ids == class_id)[0]
        indices = indices[np.argsort(confidences[indices])[::-1]]

        while len(indices) > 0:
            best = indices[0]
            selected.append(best)

            remaining = indices[1:]
            if len(remaining) == 0:
                break

            x1 = np.maximum(xyxy[best, 0], xyxy[remaining, 0])
            y1 = np.maximum(xyxy[best, 1], xyxy[remaining, 1])
            x2 = np.minimum(xyxy[best, 2], xyxy[remaining, 2])
            y2 = np.minimum(xyxy[best, 3], xyxy[remaining, 3])

            intersection = (
                np.maximum(0, x2 - x1) *
                np.maximum(0, y2 - y1)
            )

            area_best = (
                (xyxy[best, 2] - xyxy[best, 0]) *
                (xyxy[best, 3] - xyxy[best, 1])
            )

            areas = (
                (xyxy[remaining, 2] - xyxy[remaining, 0]) *
                (xyxy[remaining, 3] - xyxy[remaining, 1])
            )

            iou = intersection / np.maximum(
                area_best + areas - intersection, 1e-6
            )

            indices = remaining[iou <= iou_threshold]

    selected = sorted(
        selected, key=lambda i: confidences[i], reverse=True
    )[:300]

    # Restore coordinates to original image
    xyxy = xyxy[selected]
    xyxy[:, [0, 2]] -= padding[0]
    xyxy[:, [1, 3]] -= padding[1]
    xyxy /= scale

    height, width = original_shape[:2]
    xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, width)
    xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, height)

    return xyxy, confidences[selected], class_ids[selected]
