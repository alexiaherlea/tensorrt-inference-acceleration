# Benchmark Results

## PyTorch - Laptop CPU

- **Model:** YOLO11n
- **Input size:** 640x640
- **Device:** CPU
- **Warm-up:** 10 iterations
- **Benchmark:** 100 iterations
- **Measurement:** model.predict() (preprocessing + inference + postprocessing)

| Metric | Value |
|---|---|
| Average latency | 115.44 ms |
| Median latency | 115.56 ms |
| Minimum latency | 104.38 ms |
| Maximum latency | 134.28 ms |
| FPS | 8.66 |

**Note:** Preliminary results measured on the laptop CPU. Final benchmarks will be performed on Jetson Orin Nano.

