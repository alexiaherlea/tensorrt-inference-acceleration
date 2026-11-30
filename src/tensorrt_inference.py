import argparse
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt
import torch

from preprocessing import preprocess
from postprocessing import postprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_tensorrt(engine_path, image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)

    input_array, scale, padding = preprocess(image)

    # Load TensorRT engine
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    with open(engine_path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())

    if engine is None:
        raise RuntimeError("Could not load TensorRT engine")

    context = engine.create_execution_context()

    input_name = engine.get_tensor_name(0)
    output_name = engine.get_tensor_name(1)

    # Use the same input type expected by TensorRT
    input_dtype = trt.nptype(engine.get_tensor_dtype(input_name))
    input_array = input_array.astype(input_dtype)

    input_gpu = torch.from_numpy(input_array).to("cuda")

    output_shape = tuple(context.get_tensor_shape(output_name))
    output_dtype = trt.nptype(engine.get_tensor_dtype(output_name))

    torch_dtype = {
        np.dtype("float32"): torch.float32,
        np.dtype("float16"): torch.float16
    }[np.dtype(output_dtype)]

    output_gpu = torch.empty(
        output_shape, device="cuda", dtype=torch_dtype
    )

    context.set_tensor_address(input_name, input_gpu.data_ptr())
    context.set_tensor_address(output_name, output_gpu.data_ptr())

    stream = torch.cuda.current_stream()

    # TensorRT inference on GPU
    success = context.execute_async_v3(
        stream_handle=stream.cuda_stream
    )

    if not success:
        raise RuntimeError("TensorRT inference failed")

    stream.synchronize()

    output = output_gpu.cpu().numpy()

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    run_tensorrt(args.engine, args.image)
