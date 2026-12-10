#!/bin/bash
# Compiles the CUDA kernels into libraries that Python can load.
# Run it once on the Jetson (and again after changing a .cu file):
#     bash cuda/build.sh
#
# -arch=sm_87     : the Jetson Orin Nano's GPU generation
# -shared -fPIC   : make a library (.so) instead of a program

set -e
cd "$(dirname "$0")"
mkdir -p build

nvcc -O3 -arch=sm_87 -shared -Xcompiler -fPIC -o build/libpreprocessing.so preprocessing.cu
nvcc -O3 -arch=sm_87 -shared -Xcompiler -fPIC -o build/libpostprocessing.so postprocessing.cu

echo "Done: kernels built in cuda/build/"
