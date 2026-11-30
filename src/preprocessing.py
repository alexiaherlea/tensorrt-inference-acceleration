import cv2
import numpy as np


def preprocess(image, size=640):
    height, width = image.shape[:2]

    # Resize with aspect ratio preserved
    scale = min(size / width, size / height)

    new_width = round(width * scale)
    new_height = round(height * scale)

    resized = cv2.resize(
        image, (new_width, new_height)
    )

    # Letterbox padding
    pad_x = (size - new_width) / 2
    pad_y = (size - new_height) / 2

    left = round(pad_x - 0.1)
    right = round(pad_x + 0.1)
    top = round(pad_y - 0.1)
    bottom = round(pad_y + 0.1)

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    # BGR -> RGB, HWC -> CHW, normalization
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1)
    tensor = np.ascontiguousarray(tensor, dtype=np.float32)
    tensor /= 255.0

    # Add batch dimension
    tensor = tensor[None]

    return tensor, scale, (left, top)
