# Accelerating YOLO11n Object Detection on Jetson Orin Nano with TensorRT and CUDA

An object detection pipeline for the NVIDIA Jetson Orin Nano, where every heavy step runs on the GPU: preparing the image, running the network and filtering the detections.

A pretrained network is rarely fast enough on embedded hardware as it comes. This project takes one from PyTorch to an optimized TensorRT engine and measures what each step gains, and whether it costs any accuracy.

```
image → CUDA preprocessing → TensorRT (FP32 / FP16) → CUDA postprocessing → detections
```

## How it works

**The model.** YOLO11n is exported from PyTorch to ONNX, then compiled by TensorRT into an engine built for the Jetson's GPU. There are two versions: FP32, which keeps the original precision, and FP16, which uses half the bits per number in exchange for speed.

**Preprocessing.** YOLO expects a 640×640 image, so each photo is resized, padded with gray to keep its proportions, and normalized. A CUDA kernel does all of this in a single pass, with one thread for each output pixel.

**Postprocessing.** The network proposes 8400 candidate boxes for every image, and most of them are noise. One kernel drops the weak candidates, and a second one compares every remaining pair of boxes to find duplicates. The last step of non-maximum suppression stays on the CPU, because each decision depends on the ones before it.

**Memory transfers.** Moving data between the CPU and the GPU can cost more than the computation it saves. The image is copied to the GPU once, the network's full output never leaves it, and only the little that the CPU needs comes back.

The kernels are written from scratch in CUDA C++ and called directly from Python, without any extra GPU library.

## Validation

Each optimization can introduce small numerical differences, so every stage is validated against a trusted reference:

- the ONNX model against the original PyTorch model
- the TensorRT engines against the PyTorch model
- the CUDA kernels against their CPU implementations

Two detections match when they have the same class and almost the same box and confidence. Overall accuracy is measured as mAP on images from the COCO validation set.

## Results

PyTorch, TensorRT FP32 and TensorRT FP16 are compared on the same Jetson by latency, FPS, memory use, speedup and mAP. The measurements are collected in [docs/benchmark_results.md](docs/benchmark_results.md). The final Jetson numbers are still to be added.

## Project structure

| Path | Contents |
|---|---|
| `src/` | the application, the CPU and GPU processing, and the comparison and benchmark scripts |
| `cuda/` | the CUDA kernels |
| `images/` | the test photos |
| `docs/` | the roadmap, the theory behind the project and the results |

## Running it

The model is exported on a regular computer, and everything else runs on the Jetson. There, `run_all.sh` builds the kernels and the engines, then runs all the checks and benchmarks. `src/main.py` is the application itself: it takes a photo and saves a copy with the detected objects drawn on it.

## Built with

Python, PyTorch, ONNX, TensorRT, CUDA and OpenCV. The model is [YOLO11n](https://docs.ultralytics.com/models/yolo11/) by Ultralytics, pretrained on [COCO](https://cocodataset.org).
