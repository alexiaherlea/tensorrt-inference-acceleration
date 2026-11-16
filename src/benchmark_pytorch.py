from pathlib import Path
from time import perf_counter

import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent

model_path = PROJECT_ROOT / "src" / "yolo11n.pt"
image_path = PROJECT_ROOT / "images" / "test_image_001.jpg"

model = YOLO(str(model_path))

WARMUP = 10
ITERATIONS = 100

settings = {
    "source": str(image_path),
    "device": "cpu",
    "imgsz": 640,
    "rect": False,
    "verbose": False,
    "save": False
}

print("Warming up...")

for _ in range(WARMUP):
    model.predict(**settings)

print("Running benchmark...")

latencies = []

for _ in range(ITERATIONS):
    start = perf_counter()

    model.predict(**settings)

    end = perf_counter()
    latencies.append((end - start) * 1000)



average_latency = np.mean(latencies)
median_latency = np.median(latencies)
min_latency = np.min(latencies)
max_latency = np.max(latencies)

fps = 1000 / average_latency

print("\n--- PyTorch Benchmark Results ---")
print(f"Device: CPU")
print(f"Iterations: {ITERATIONS}")
print(f"Average latency: {average_latency:.2f} ms")
print(f"Median latency: {median_latency:.2f} ms")
print(f"Minimum latency: {min_latency:.2f} ms")
print(f"Maximum latency: {max_latency:.2f} ms")
print(f"FPS: {fps:.2f}")
