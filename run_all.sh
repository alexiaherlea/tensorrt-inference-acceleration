#!/bin/bash
# Runs everything on the Jetson and saves the output of every step in results/.

cd "$(dirname "$0")"
mkdir -p results

TRTEXEC=/usr/src/tensorrt/bin/trtexec
COCO=~/coco

# Show Python's output right away instead of in big chunks
export PYTHONUNBUFFERED=1

for file in src/yolo11n.onnx src/yolo11n.torchscript; do
    if [ ! -f "$file" ]; then
        echo "Missing $file, copy it from the laptop first"
        exit 1
    fi
done

summary=""


# Runs the command, shows its output and saves it in results/<name>.txt.
# If a step fails, the script continues with the next one.
run() {
    name=$1
    shift

    echo
    echo "===== $name ====="
    "$@" 2>&1 | tee "results/$name.txt"
    exit_code=${PIPESTATUS[0]}

    if [ "$exit_code" -ne 0 ]; then
        status="ERROR "
    elif grep -q "FAILED" "results/$name.txt"; then
        status="FAILED"
    else
        status="ok    "
    fi

    summary+="$status $name"$'\n'
}

# The power mode changes the speed
run power_mode nvpmodel -q

# Build the CUDA kernels and the TensorRT engines (the engines only the first time)
run build_kernels bash cuda/build.sh

if [ ! -f yolo11n_fp32.engine ]; then
    run build_fp32 $TRTEXEC --onnx=src/yolo11n.onnx --saveEngine=yolo11n_fp32.engine
fi

if [ ! -f yolo11n_fp16.engine ]; then
    run build_fp16 $TRTEXEC --onnx=src/yolo11n.onnx --saveEngine=yolo11n_fp16.engine --fp16
fi

# Week 10: TensorRT
run compare_fp32 python3 src/compare_tensorrt_torchscript.py --engine yolo11n_fp32.engine
run compare_fp16 python3 src/compare_tensorrt_torchscript.py --engine yolo11n_fp16.engine

# 3 times each
for i in 1 2 3; do
    run benchmark_pytorch_$i python3 src/benchmark_pytorch.py
    run benchmark_fp32_$i python3 src/benchmark_tensorrt.py --engine yolo11n_fp32.engine
    run benchmark_fp16_$i python3 src/benchmark_tensorrt.py --engine yolo11n_fp16.engine
done

# Week 12: CUDA kernels
run preprocessing python3 src/compare_preprocessing.py
run postprocessing_fp32 python3 src/compare_postprocessing.py --engine yolo11n_fp32.engine
run postprocessing_fp16 python3 src/compare_postprocessing.py --engine yolo11n_fp16.engine
run pipeline_fp32 python3 src/benchmark_gpu_pipeline.py --engine yolo11n_fp32.engine
run pipeline_fp16 python3 src/benchmark_gpu_pipeline.py --engine yolo11n_fp16.engine

# Week 14: accuracy on COCO
if [ -d "$COCO/images" ] && [ -f "$COCO/instances_val2017.json" ]; then
    data="--images $COCO/images --annotations $COCO/instances_val2017.json"
    run accuracy_pytorch python3 src/evaluate_accuracy.py $data
    run accuracy_fp32 python3 src/evaluate_accuracy.py $data --engine yolo11n_fp32.engine
    run accuracy_fp16 python3 src/evaluate_accuracy.py $data --engine yolo11n_fp16.engine
    run accuracy_fp32_cuda python3 src/evaluate_accuracy.py $data --engine yolo11n_fp32.engine --cuda
    run accuracy_fp16_cuda python3 src/evaluate_accuracy.py $data --engine yolo11n_fp16.engine --cuda
else
    summary+="skipped accuracy (no COCO files in $COCO)"$'\n'
fi

echo
echo "===== Summary ====="
echo "$summary" | tee results/summary.txt
