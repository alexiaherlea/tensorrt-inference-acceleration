import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from benchmark_pytorch import print_results
from compare_tensorrt_torchscript import match_detections
from gpu_postprocessing import postprocess_gpu
from gpu_preprocessing import preprocess_gpu
from postprocessing import postprocess
from preprocessing import preprocess
from trt_engine import TensorRTModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = PROJECT_ROOT / "images" / "test_image_001.jpg"
DEFAULT_IMAGES = PROJECT_ROOT / "images"


def cpu_pipeline(model, image):
    # Pre- and postprocessing on the CPU, so the full model output is copied back to the CPU
    input_array, scale, padding = preprocess(image)
    model.set_input(input_array)
    model.execute()
    output = model.get_output()
    return postprocess(output, image.shape, scale, padding)


def gpu_pipeline(model, image):
    # Pre- and postprocessing on the GPU, so only the final detections are copied back to the CPU
    input_gpu, scale, padding = preprocess_gpu(image)
    model.set_input_gpu(input_gpu)
    model.execute()
    output_gpu = model.get_output_gpu()
    return postprocess_gpu(output_gpu, image.shape, scale, padding)


def compare_results(model, images_dir):
    # GPU preprocessing can differ from the CPU one by 1/255 per pixel, so the model
    # sees a very slightly different input and the results can shift a little.
    # That's why this only reports how close the two pipelines are, without PASSED/FAILED.
    # (Each GPU step on its own is checked in compare_preprocessing.py and compare_postprocessing.py.)
    image_paths = sorted(
        path for path in Path(images_dir).iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    print("Agreement (CPU pipeline vs GPU pipeline):")

    total_cpu = 0
    total_gpu = 0
    all_ious = []
    all_confidence_diffs = []

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)

        cpu_result = cpu_pipeline(model, image)
        gpu_result = gpu_pipeline(model, image)

        ious, confidence_diffs, _ = match_detections(*cpu_result, *gpu_result)

        cpu_count = len(cpu_result[0])
        gpu_count = len(gpu_result[0])

        total_cpu += cpu_count
        total_gpu += gpu_count
        all_ious.extend(ious)
        all_confidence_diffs.extend(confidence_diffs)

        min_iou = f"{min(ious):.4f}" if ious else "-"
        max_confidence_diff = f"{max(confidence_diffs):.4f}" if ious else "-"

        print(
            f"  {image_path.name}: CPU {cpu_count} vs GPU {gpu_count} detections, "
            f"matched {len(ious)}, min IoU {min_iou}, "
            f"max confidence difference {max_confidence_diff}"
        )

    print(f"\n  CPU pipeline detections: {total_cpu}")
    print(f"  GPU pipeline detections: {total_gpu}")
    print(f"  Matched detections: {len(all_ious)}")

    if all_ious:
        print(f"  Mean IoU: {np.mean(all_ious):.4f}")
        print(f"  Min IoU: {np.min(all_ious):.4f}")
        print(f"  Max confidence difference: {np.max(all_confidence_diffs):.4f}")


def measure(pipeline, model, image, warmup, runs):
    # Warm up (the first GPU calls are slower)
    for _ in range(warmup):
        pipeline(model, image)

    times = []

    for _ in range(runs):
        torch.cuda.synchronize()
        start = perf_counter()

        # Both pipelines end with the detections back in CPU memory,
        # so the GPU work is already finished when this returns
        pipeline(model, image)

        times.append((perf_counter() - start) * 1000)

    return times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--image", default=str(DEFAULT_IMAGE))
    parser.add_argument("--images", default=str(DEFAULT_IMAGES))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()

    model = TensorRTModel(args.engine)

    print(f"Engine: {args.engine}\n")

    compare_results(model, args.images)

    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(args.image)

    print(f"\nTiming on {Path(args.image).name} ({args.runs} runs, image -> final detections):")

    cpu_times = measure(cpu_pipeline, model, image, args.warmup, args.runs)
    gpu_times = measure(gpu_pipeline, model, image, args.warmup, args.runs)

    print_results("CPU pre/postprocessing + TensorRT", cpu_times)
    print_results("GPU pre/postprocessing + TensorRT", gpu_times)

    speedup = np.mean(cpu_times) / np.mean(gpu_times)
    print(f"\nSpeedup of the GPU pipeline: {speedup:.2f}x")


if __name__ == "__main__":
    main()
