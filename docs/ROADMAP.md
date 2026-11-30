
# Jetson TensorRT Object Detection

GPU-accelerated YOLO object detection on NVIDIA Jetson Orin Nano using Python, PyTorch, ONNX, TensorRT, and CUDA.

## Project Roadmap

### Week 8 – Environment Setup & Model Preparation

- [x] Set up the NVIDIA Jetson Orin Nano development environment
- [x] Select a pretrained YOLO11n model
- [x] Implement initial object detection inference in PyTorch
- [x] Export the PyTorch model to ONNX
- [x] Validate the ONNX model against PyTorch outputs

### Week 10 – TensorRT Optimization

- [ ] Convert ONNX model into TensorRT FP32 and FP16 engines
- [ ] Implement TensorRT inference in Python
- [ ] Validate inference results for both configurations
- [ ] Measure initial inference latency and FPS
- [ ] Compare PyTorch FP32, TensorRT FP32 and TensorRT FP16 performance

### Week 12 – CUDA Preprocessing & Postprocessing

- [ ] Implement GPU preprocessing (resize, normalization, format conversion)
- [ ] Implement GPU postprocessing (detection filtering and required operations)
- [ ] Integrate CUDA operations into the TensorRT pipeline
- [ ] Reduce unnecessary CPU-GPU memory transfers
- [ ] Compare CPU and CUDA preprocessing/postprocessing times

### Week 14 – Final Benchmark & Evaluation

- [ ] Run performance benchmarks under controlled conditions
- [ ] Measure inference and end-to-end latency, FPS and memory usage
- [ ] Calculate FP32 and FP16 speedups
- [ ] Evaluate detection accuracy using the COCO validation dataset
- [ ] Generate comparison tables and charts
- [ ] Finalize project documentation
