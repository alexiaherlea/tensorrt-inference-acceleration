import argparse
from pathlib import Path
from time import perf_counter

import cv2
import torch

from benchmark_pytorch import get_free_memory, print_memory, print_results
from preprocessing import preprocess
from postprocessing import postprocess
from trt_engine import TensorRTModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = PROJECT_ROOT / "images" / "test_image_001.jpg"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--image", default=str(DEFAULT_IMAGE))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()

    free_before = get_free_memory()

    model = TensorRTModel(args.engine)

    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(args.image)

    print(f"Engine: {args.engine}")
    print(f"Warmup runs: {args.warmup}")
    print(f"Benchmark runs: {args.runs}")

    # Warm up the engine
    input_array, scale, padding = preprocess(image)
    model.set_input(input_array)

    for _ in range(args.warmup):
        model.execute()

    # Measure inference and end-to-end in the same iteration
    inference_times = []
    total_times = []

    for _ in range(args.runs):
        torch.cuda.synchronize()
        total_start = perf_counter()

        input_array, scale, padding = preprocess(image)
        model.set_input(input_array)

        torch.cuda.synchronize()
        inference_start = perf_counter()

        model.execute()

        inference_ms = (perf_counter() - inference_start) * 1000

        output = model.get_output()
        boxes, _, _ = postprocess(output, image.shape, scale, padding)

        total_ms = (perf_counter() - total_start) * 1000

        inference_times.append(inference_ms)
        total_times.append(total_ms)

    free_after = get_free_memory()

    print(f"Detections (last run): {len(boxes)}")

    print_results("Inference only", inference_times)
    print_results("End-to-end", total_times)
    print_memory(free_before, free_after)


if __name__ == "__main__":
    main()
