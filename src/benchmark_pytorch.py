from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from preprocessing import preprocess
from postprocessing import postprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "src" / "yolo11n.torchscript"
IMAGE_PATH = PROJECT_ROOT / "images" / "test_image_001.jpg"

WARMUP_RUNS = 10
BENCHMARK_RUNS = 100


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    free_before = get_free_memory()

    model = torch.jit.load(
        str(MODEL_PATH),
        map_location=device
    )
    model.eval()

    image = cv2.imread(str(IMAGE_PATH))
    if image is None:
        raise FileNotFoundError(IMAGE_PATH)

    # Prepare the input for inference-only measurements
    input_array, scale, padding = preprocess(image)
    input_tensor = torch.from_numpy(input_array).to(device)

    print(f"Device: {device}")
    print(f"Warmup runs: {WARMUP_RUNS}")
    print(f"Benchmark runs: {BENCHMARK_RUNS}")

    # Warm up the model
    with torch.inference_mode():
        for _ in range(WARMUP_RUNS):
            model(input_tensor)

        synchronize(device)


        # Measure inference and end-to-end in the same iteration
        inference_times = []
        total_times = []

        for _ in range(BENCHMARK_RUNS):
            synchronize(device)
            total_start = perf_counter()

            input_array, scale, padding = preprocess(image)
            input_tensor = torch.from_numpy(input_array).to(device)

            synchronize(device)
            inference_start = perf_counter()

            output = model(input_tensor)

            synchronize(device)
            inference_ms = (
                perf_counter() - inference_start
            ) * 1000

            if isinstance(output, (tuple, list)):
                output = output[0]

            output_array = output.cpu().numpy()

            postprocess(
                output_array,
                image.shape,
                scale,
                padding
            )

            total_ms = (perf_counter() - total_start) * 1000

            inference_times.append(inference_ms)
            total_times.append(total_ms)

    free_after = get_free_memory()

    print_results("Inference only", inference_times)
    print_results("End-to-end", total_times)
    print_memory(free_before, free_after)


def get_free_memory():
    # Free GPU memory in MB. This counts everything on the GPU, including TensorRT,
    # while PyTorch's own memory counter only sees PyTorch.
    if not torch.cuda.is_available():
        return None

    free_bytes, _ = torch.cuda.mem_get_info()
    return free_bytes / 1024 ** 2


def print_memory(free_before, free_after):
    # Memory used = how much less is free after loading and running the model
    if free_before is None:
        print("\nGPU memory: not measured (no GPU)")
    else:
        print(f"\nGPU memory used: {free_before - free_after:.0f} MB")


def print_results(name, times):
    times = np.array(times)

    mean_ms = np.mean(times)
    median_ms = np.median(times)

    print(f"\n{name}:")
    print(f"  Mean latency: {mean_ms:.2f} ms")
    print(f"  Median latency: {median_ms:.2f} ms")
    print(f"  Min latency: {np.min(times):.2f} ms")
    print(f"  Max latency: {np.max(times):.2f} ms")
    print(f"  Estimated FPS: {1000 / mean_ms:.2f}")


if __name__ == "__main__":
    main()
