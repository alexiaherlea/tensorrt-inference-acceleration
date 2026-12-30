from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

from matching import is_passed, match_detections
from postprocessing import postprocess
from preprocessing import preprocess

# Compares the original PyTorch model, run by Ultralytics, with the exported ONNX model,
# run with this project's own preprocessing and postprocessing.
# If they match, both the export and the custom code are correct.

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
IMAGES_DIR = PROJECT_ROOT / "images"


def run_pytorch(model, image):
    result = model.predict(
        source=image, imgsz=640, conf=0.25, iou=0.7,
        rect=False, device="cpu", verbose=False
    )[0]

    return (
        result.boxes.xyxy.cpu().numpy(),
        result.boxes.conf.cpu().numpy(),
        result.boxes.cls.cpu().numpy().astype(int),
    )


def run_onnx(session, image):
    input_array, scale, padding = preprocess(image)
    input_name = session.get_inputs()[0].name
    output = session.run(None, {input_name: input_array})[0]
    return postprocess(output, image.shape, scale, padding)


def main():
    image_paths = sorted(
        path for path in IMAGES_DIR.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    pytorch_model = YOLO(str(SRC_DIR / "yolo11n.pt"))
    onnx_session = ort.InferenceSession(
        str(SRC_DIR / "yolo11n.onnx"), providers=["CPUExecutionProvider"]
    )

    passed_count = 0

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)

        pytorch_result = run_pytorch(pytorch_model, image)
        onnx_result = run_onnx(onnx_session, image)

        ious, confidence_diffs, coordinate_diffs = match_detections(
            *pytorch_result, *onnx_result
        )

        pytorch_count = len(pytorch_result[0])
        onnx_count = len(onnx_result[0])
        passed = is_passed(pytorch_count, onnx_count, ious, confidence_diffs)

        if passed:
            passed_count += 1

        print(
            f"\n{image_path.name}: PyTorch {pytorch_count} vs ONNX {onnx_count} detections, "
            f"matched {len(ious)} {'PASSED' if passed else 'FAILED'}"
        )

        if ious:
            print(f"  Mean IoU: {np.mean(ious):.6f}")
            print(f"  Min IoU: {np.min(ious):.6f}")
            print(f"  Max confidence difference: {np.max(confidence_diffs):.6f}")
            print(f"  Max coordinate difference: {np.max(coordinate_diffs):.4f} pixels")

    print(f"\nImages passed: {passed_count}/{len(image_paths)}")


if __name__ == "__main__":
    main()
