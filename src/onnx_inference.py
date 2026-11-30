from pathlib import Path

import cv2
import onnxruntime as ort

from preprocessing import preprocess
from postprocessing import postprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent

model_path = PROJECT_ROOT / "src" / "yolo11n.onnx"
image_path = PROJECT_ROOT / "images" / "test_image_001.jpg"

# Load image
image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(image_path)

# Preprocessing
input_tensor, scale, padding = preprocess(image)

# ONNX inference
session = ort.InferenceSession(
    str(model_path),
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

output = session.run(
    None,
    {input_name: input_tensor}
)[0]

# Postprocessing
boxes, confidences, class_ids = postprocess(
    output, image.shape, scale, padding
)

print("Detections:", len(boxes))

for box, confidence, class_id in zip(
    boxes, confidences, class_ids
):
    print(
        f"Class: {class_id}, "
        f"Confidence: {confidence:.3f}, "
        f"Box: {box.round(1)}"
    )
