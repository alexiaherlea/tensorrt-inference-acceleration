import ctypes
from pathlib import Path

import numpy as np
import torch

# Same job and same results as postprocess() in postprocessing.py, but on the GPU.
# The CUDA kernels are in cuda/postprocessing.cu.
# cuda/build.sh compiles them into this library file, which Python loads with ctypes.
LIBRARY_PATH = Path(__file__).resolve().parent.parent / "cuda" / "build" / "libpostprocessing.so"

if not LIBRARY_PATH.exists():
    raise FileNotFoundError(f"{LIBRARY_PATH} not found, build the kernels first: bash cuda/build.sh")

library = ctypes.CDLL(str(LIBRARY_PATH))

# Tell Python the types of the arguments, in the same order as in the .cu file.
# c_void_p is a GPU memory address (or the stream), c_int a whole number, c_float a decimal number.
library.launch_decode.argtypes = [
    ctypes.c_void_p,  # output: model output on the GPU
    ctypes.c_int,     # num_candidates (8400)
    ctypes.c_int,     # num_classes (80)
    ctypes.c_float,   # conf_threshold
    ctypes.c_void_p,  # boxes
    ctypes.c_void_p,  # confidences
    ctypes.c_void_p,  # class_ids
    ctypes.c_void_p,  # count
    ctypes.c_void_p,  # stream
]
library.launch_decode.restype = ctypes.c_int

library.launch_overlap.argtypes = [
    ctypes.c_void_p,  # boxes
    ctypes.c_void_p,  # class_ids
    ctypes.c_int,     # num_boxes
    ctypes.c_float,   # iou_threshold
    ctypes.c_void_p,  # table
    ctypes.c_void_p,  # stream
]
library.launch_overlap.restype = ctypes.c_int


def postprocess_gpu(output, original_shape, scale, padding, conf_threshold=0.25, iou_threshold=0.7):
    # 'output' can be a PyTorch tensor on the GPU (like the TensorRT output) or a NumPy array.
    # A GPU tensor is used directly, without copying it to the CPU.
    # The kernels work with float32, so an FP16 output is converted first (on the GPU).
    output = torch.as_tensor(output, device="cuda").float().contiguous()

    boxes, confidences, class_ids = filter_detections(output, conf_threshold)

    keep = non_max_suppression(boxes, class_ids, iou_threshold)

    boxes = restore_boxes(boxes[keep], original_shape, scale, padding)

    # Only the final few detections are copied back to the CPU
    return (
        boxes.cpu().numpy(),
        confidences[keep].cpu().numpy(),
        class_ids[keep].cpu().numpy(),
    )


def filter_detections(output, conf_threshold):
    # GPU: decode_kernel handles all 8400 candidate boxes at once

    # YOLO output: (1, 84, 8400) -> 4 box numbers + 80 classes, 8400 candidates
    num_classes = output.shape[1] - 4
    num_candidates = output.shape[2]

    # Room for the worst case where every candidate is kept
    boxes = torch.empty((num_candidates, 4), dtype=torch.float32, device="cuda")
    confidences = torch.empty(num_candidates, dtype=torch.float32, device="cuda")
    class_ids = torch.empty(num_candidates, dtype=torch.int32, device="cuda")
    count = torch.empty(1, dtype=torch.int32, device="cuda")

    error = library.launch_decode(
        output.data_ptr(),
        num_candidates,
        num_classes,
        conf_threshold,
        boxes.data_ptr(),
        confidences.data_ptr(),
        class_ids.data_ptr(),
        count.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )

    if error != 0:
        raise RuntimeError(f"decode kernel failed with CUDA error {error}")

    # How many boxes passed the confidence filter (one number copied to the CPU)
    num_kept = int(count.item())

    boxes = boxes[:num_kept]
    confidences = confidences[:num_kept]
    class_ids = class_ids[:num_kept]

    # The kernel writes the boxes in random order, but NMS needs the most confident first
    order = torch.argsort(confidences, descending=True)

    return boxes[order], confidences[order], class_ids[order]


def non_max_suppression(boxes, class_ids, iou_threshold, max_detections=300):
    # Boxes must already be sorted from most to least confident

    # GPU: compare every box with every other box at once
    overlap_table = compute_overlap_table(boxes, class_ids, iou_threshold)

    # CPU: the final keep/drop pass is sequential by nature, so only the small yes/no table is copied over for it
    keep = select_boxes(overlap_table.cpu().numpy().astype(bool))

    return torch.from_numpy(keep[:max_detections]).to("cuda")


def compute_overlap_table(boxes, class_ids, iou_threshold):
    # GPU: overlap_kernel fills table[i, j] with 1 when box i would remove box j,
    # i.e. both have the same class and they overlap more than iou_threshold

    num_boxes = len(boxes)
    table = torch.empty((num_boxes, num_boxes), dtype=torch.uint8, device="cuda")

    error = library.launch_overlap(
        boxes.data_ptr(),
        class_ids.data_ptr(),
        num_boxes,
        iou_threshold,
        table.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )

    if error != 0:
        raise RuntimeError(f"overlap kernel failed with CUDA error {error}")

    return table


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
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height)

    return boxes
