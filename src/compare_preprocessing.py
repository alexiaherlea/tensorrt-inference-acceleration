from pathlib import Path
from time import perf_counter

import cupy as cp
import cv2
import numpy as np

from gpu_preprocessing import preprocess_gpu
from preprocessing import preprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGES_DIR = PROJECT_ROOT / "images"
TIMING_IMAGE = IMAGES_DIR / "test_image_001.jpg"

WARMUP_RUNS = 10
BENCHMARK_RUNS = 100

# OpenCV rounds slightly differently inside cv2.resize,
# so a difference of one color step (1/255) is expected and harmless
MAX_ALLOWED_DIFFERENCE = 1.5 / 255


def check_correctness():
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

        cpu_tensor, cpu_scale, cpu_padding = preprocess(image)
        gpu_tensor, gpu_scale, gpu_padding = preprocess_gpu(image)

        # Bring the GPU result back to the CPU so both can be compared
        gpu_tensor = cp.asnumpy(gpu_tensor)

        max_difference = np.max(np.abs(cpu_tensor - gpu_tensor))

        passed = (
            cpu_tensor.shape == gpu_tensor.shape
            and cpu_scale == gpu_scale
            and cpu_padding == gpu_padding
            and max_difference <= MAX_ALLOWED_DIFFERENCE
        )

        if not passed:
            all_passed = False

        print(
            f"  {image_path.name}: "
            f"max difference {max_difference * 255:.1f}/255 "
            f"{'PASSED' if passed else 'FAILED'}"
        )

    print(f"  Result: {'PASSED' if all_passed else 'FAILED'}")


def measure(function, image, uses_gpu):
    # Warm up (the first GPU call also compiles the CUDA kernel)
    for _ in range(WARMUP_RUNS):
        function(image)

    if uses_gpu:
        cp.cuda.Device().synchronize()

    times = []

    for _ in range(BENCHMARK_RUNS):
        start = perf_counter()

        function(image)

        # GPU work runs in the background; wait for it to finish so the time measured is the real time
        if uses_gpu:
            cp.cuda.Device().synchronize()

        times.append((perf_counter() - start) * 1000)

    return np.array(times)


def main():
    check_correctness()

    image = cv2.imread(str(TIMING_IMAGE))
    if image is None:
        raise FileNotFoundError(TIMING_IMAGE)

    # GPU time includes copying the image from CPU to GPU memory
    cpu_times = measure(preprocess, image, uses_gpu=False)
    gpu_times = measure(preprocess_gpu, image, uses_gpu=True)

    print(f"\nTiming on {TIMING_IMAGE.name} ({BENCHMARK_RUNS} runs):")
    print(
        f"  CPU preprocessing: mean {np.mean(cpu_times):.2f} ms, "
        f"median {np.median(cpu_times):.2f} ms"
    )
    print(
        f"  GPU preprocessing: mean {np.mean(gpu_times):.2f} ms, "
        f"median {np.median(gpu_times):.2f} ms"
    )
    print(f"  Speedup: {np.mean(cpu_times) / np.mean(gpu_times):.2f}x")


if __name__ == "__main__":
    main()
