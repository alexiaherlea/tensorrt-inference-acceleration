# Benchmark Results

## 1. PyTorch + Ultralytics - Laptop CPU (Initial Baseline)

- **Model:** YOLO11n
- **Input size:** 640x640
- **Device:** CPU
- **Warm-up:** 10 iterations
- **Benchmark:** 100 iterations
- **Measurement:** `model.predict()` (preprocessing + inference + postprocessing)

| Metric | Value |
|---|---:|
| Average latency | 115.44 ms |
| Median latency | 115.56 ms |
| Minimum latency | 104.38 ms |
| Maximum latency | 134.28 ms |
| FPS | 8.66 |

## 2. PyTorch TorchScript - Laptop CPU

- **Model:** YOLO11n TorchScript
- **Input size:** 640x640
- **Device:** CPU
- **Warm-up:** 10 iterations
- **Benchmark:** 100 iterations
- **Preprocessing:** Custom OpenCV/NumPy
- **Postprocessing:** Custom NumPy

| Metric | Inference only | End-to-end |
|---|---:|---:|
| Average latency | 106.54 ms | 117.85 ms |
| Median latency | 134.71 ms | 147.59 ms |
| Minimum latency | 54.76 ms | 62.71 ms |
| Maximum latency | 156.23 ms | 169.55 ms |
| FPS | 9.39 | 8.49 |

## 3. TorchScript vs ONNX Validation

- **Image:** `test_image_001.jpg`
- **Result:** PASSED
- **Matching criteria:** IoU >= 0.95, confidence difference <= 0.01

| Metric | Value |
|---|---:|
| TorchScript detections | 20 |
| ONNX detections | 20 |
| Matched detections | 20 |
| Mean IoU | 0.999999 |
| Minimum IoU | 0.999994 |
| Maximum confidence difference | 0.000002 |
| Maximum coordinate difference | 0.0002 pixels |

## 4. Jetson Orin Nano - Final Benchmark

| Metric | PyTorch FP32 | TensorRT FP32 | TensorRT FP16 |
|---|---:|---:|---:|
| Inference latency (ms) | TBD | TBD | TBD |
| End-to-end latency (ms) | TBD | TBD | TBD |
| FPS | TBD | TBD | TBD |
| GPU memory (MB) | TBD | TBD | TBD |
| Speedup | 1.00x | TBD | TBD |
| Detection accuracy (mAP) | TBD | TBD | TBD |

**Note:** Laptop measurements are preliminary. Final performance comparisons will use the same Jetson hardware and benchmarking methodology.