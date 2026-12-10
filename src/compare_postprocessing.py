import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from gpu_postprocessing import postprocess_gpu
from postprocessing import postprocess
from preprocessing import preprocess
from trt_engine import TensorRTModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGES_DIR = PROJECT_ROOT / "images"
TIMING_IMAGE = IMAGES_DIR / "test_image_001.jpg"

WARMUP_RUNS = 10
BENCHMARK_RUNS = 100

# Boxes are in pixels, so a difference this small is just float rounding
MAX_BOX_DIFFERENCE = 0.01
MAX_CONFIDENCE_DIFFERENCE = 1e-5


def run_model(model, image):
    # The model output is the input for postprocessing, so get it from the TensorRT engine
    input_array, scale, padding = preprocess(image)
    output = model.infer(input_array)
    return output, scale, padding


def sort_by_confidence(boxes, confidences, class_ids):
    # The CPU version returns detections grouped by class, the GPU version by confidence, so put both in the same order before comparing them
    order = np.argsort(-confidences, kind="stable")
    return boxes[order], confidences[order], class_ids[order]


def check_correctness(model):
    image_paths = sorted(
        path for path in IMAGES_DIR.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    print("Correctness (CPU vs GPU):")
    all_passed = True

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)

        output, scale, padding = run_model(model, image)

        cpu_boxes, cpu_confidences, cpu_classes = sort_by_confidence(
            *postprocess(output, image.shape, scale, padding)
        )
        gpu_boxes, gpu_confidences, gpu_classes = sort_by_confidence(
            *postprocess_gpu(output, image.shape, scale, padding)
        )

        passed = len(cpu_boxes) == len(gpu_boxes)

        if passed and len(cpu_boxes) > 0:
            passed = (
                np.array_equal(cpu_classes, gpu_classes)
                and np.max(np.abs(cpu_confidences - gpu_confidences)) <= MAX_CONFIDENCE_DIFFERENCE
                and np.max(np.abs(cpu_boxes - gpu_boxes)) <= MAX_BOX_DIFFERENCE
            )

        if not passed:
            all_passed = False

        print(
            f"  {image_path.name}: "
            f"CPU {len(cpu_boxes)} vs GPU {len(gpu_boxes)} detections "
            f"{'PASSED' if passed else 'FAILED'}"
        )

    print(f"  Result: {'PASSED' if all_passed else 'FAILED'}")


def measure(function, output, image_shape, scale, padding, uses_gpu):
    # Warm up
    for _ in range(WARMUP_RUNS):
        function(output, image_shape, scale, padding)

    if uses_gpu:
        torch.cuda.synchronize()

    times = []

    for _ in range(BENCHMARK_RUNS):
        start = perf_counter()

        function(output, image_shape, scale, padding)

        # Wait for the GPU to finish so the time measured is the real time
        if uses_gpu:
            torch.cuda.synchronize()

        times.append((perf_counter() - start) * 1000)

    return np.array(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    args = parser.parse_args()

    model = TensorRTModel(args.engine)

    check_correctness(model)

    image = cv2.imread(str(TIMING_IMAGE))
    if image is None:
        raise FileNotFoundError(TIMING_IMAGE)

    output, scale, padding = run_model(model, image)

    # infer() returns the output in CPU memory, but in the real pipeline it stays in GPU memory.
    # Move it to the GPU once, before timing, so the time measured is only the postprocessing.
    output_gpu = torch.from_numpy(output).to("cuda")

    cpu_times = measure(postprocess, output, image.shape, scale, padding, uses_gpu=False)
    gpu_times = measure(postprocess_gpu, output_gpu, image.shape, scale, padding, uses_gpu=True)

    print(f"\nTiming on {TIMING_IMAGE.name} ({BENCHMARK_RUNS} runs):")
    print(
        f"  CPU postprocessing: mean {np.mean(cpu_times):.2f} ms, "
        f"median {np.median(cpu_times):.2f} ms"
    )
    print(
        f"  GPU postprocessing: mean {np.mean(gpu_times):.2f} ms, "
        f"median {np.median(gpu_times):.2f} ms"
    )
    print(f"  Speedup: {np.mean(cpu_times) / np.mean(gpu_times):.2f}x")


if __name__ == "__main__":
    main()
