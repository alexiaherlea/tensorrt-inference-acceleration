from pathlib import Path

import cv2
import torch

from preprocessing import preprocess
from postprocessing import postprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent

model_path = PROJECT_ROOT / "src" / "yolo11n.torchscript"
image_path = PROJECT_ROOT / "images" / "test_image_001.jpg"

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load PyTorch model without Ultralytics
model = torch.jit.load(str(model_path), map_location=device)
model.eval()

image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(image_path)

input_array, scale, padding = preprocess(image)
input_tensor = torch.from_numpy(input_array).to(device)

# PyTorch inference
with torch.inference_mode():
    output = model(input_tensor)

if isinstance(output, (tuple, list)):
    output = output[0]

output = output.cpu().numpy()

# Custom postprocessing
boxes, confidences, class_ids = postprocess(
    output, image.shape, scale, padding
)

print("Device:", device)
print("Detections:", len(boxes))

for box, confidence, class_id in zip(
    boxes, confidences, class_ids
):
    print(
        f"Class: {class_id}, "
        f"Confidence: {confidence:.3f}, "
        f"Box: {box.round(1)}"
    )
