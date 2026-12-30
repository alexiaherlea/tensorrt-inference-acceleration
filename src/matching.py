import numpy as np

# Compares the detections of two models, used by all the scripts that check correctness.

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


def is_passed(ref_count, test_count, ious, confidence_diffs):
    # Every detection must have a match, with almost the same box and confidence
    if ref_count != test_count or len(ious) != ref_count:
        return False

    # No detections in either model is also a correct result
    if ref_count == 0:
        return True

    return (
        min(ious) >= IOU_THRESHOLD
        and max(confidence_diffs) <= CONFIDENCE_THRESHOLD
    )
