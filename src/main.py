import argparse

import cv2

from gpu_postprocessing import postprocess_gpu
from gpu_preprocessing import preprocess_gpu
from trt_engine import TensorRTModel

# The final application:
# image -> CUDA preprocessing -> TensorRT -> CUDA postprocessing -> image with the detected objects

# The 80 COCO classes the model knows, in the order of their class numbers
CLASS_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

GREEN = (0, 255, 0)


def detect(model, image):
    input_gpu, scale, padding = preprocess_gpu(image)
    model.set_input_gpu(input_gpu)
    model.execute()
    return postprocess_gpu(model.get_output_gpu(), image.shape, scale, padding)


def draw_detection(image, box, label):
    # Bigger photos need thicker lines and bigger text to stay readable
    size = max(image.shape[:2]) / 1000
    thickness = max(1, round(2 * size))

    x1, y1, x2, y2 = [round(float(value)) for value in box]
    cv2.rectangle(image, (x1, y1), (x2, y2), GREEN, thickness)

    # Write the label above the box, or inside it if the box touches the top of the image
    text_y = y1 - 5 if y1 > 30 * size else y1 + round(25 * size)
    cv2.putText(image, label, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * size, GREEN, thickness)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default="result.jpg")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(args.image)

    model = TensorRTModel(args.engine)
    boxes, confidences, class_ids = detect(model, image)

    print(f"Detections: {len(boxes)}")

    for box, confidence, class_id in zip(boxes, confidences, class_ids):
        label = f"{CLASS_NAMES[class_id]} {confidence:.2f}"
        print(f"  {label}")
        draw_detection(image, box, label)

    if not cv2.imwrite(args.output, image):
        raise RuntimeError(f"Could not save {args.output}")

    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
