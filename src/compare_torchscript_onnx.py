from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from matching import is_passed, match_detections
from preprocessing import preprocess
from postprocessing import postprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TORCHSCRIPT_PATH = PROJECT_ROOT / "src" / "yolo11n.torchscript"
ONNX_PATH = PROJECT_ROOT / "src" / "yolo11n.onnx"
IMAGE_PATH = PROJECT_ROOT / "images" / "test_image_001.jpg"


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

    matched_ious, confidence_differences, coordinate_differences = match_detections(
        torch_boxes, torch_scores, torch_classes,
        onnx_boxes, onnx_scores, onnx_classes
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

    passed = is_passed(
        len(torch_boxes), len(onnx_boxes), matched_ious, confidence_differences
    )

    if passed:
        print("Validation PASSED")
    else:
        print("Validation FAILED")


if __name__ == "__main__":
    main()
