import ctypes
from pathlib import Path

import numpy as np
import torch

# The CUDA kernel itself is in cuda/preprocessing.cu.
# cuda/build.sh compiles it into this library file, which Python loads with ctypes.
LIBRARY_PATH = Path(__file__).resolve().parent.parent / "cuda" / "build" / "libpreprocessing.so"

if not LIBRARY_PATH.exists():
    raise FileNotFoundError(f"{LIBRARY_PATH} not found, build the kernels first: bash cuda/build.sh")

library = ctypes.CDLL(str(LIBRARY_PATH))

# Tell Python the types of launch_letterbox's arguments, in the same order as in the .cu file.
# c_void_p is a GPU memory address (or the stream), c_int is a whole number.
library.launch_letterbox.argtypes = [
    ctypes.c_void_p,  # src: original image on the GPU
    ctypes.c_int,     # src_width
    ctypes.c_int,     # src_height
    ctypes.c_void_p,  # dst: output tensor on the GPU
    ctypes.c_int,     # size
    ctypes.c_int,     # new_width
    ctypes.c_int,     # new_height
    ctypes.c_int,     # left
    ctypes.c_int,     # top
    ctypes.c_void_p,  # stream
]
library.launch_letterbox.restype = ctypes.c_int


def preprocess_gpu(image, size=640):
    # Does the same job as preprocess() in preprocessing.py, but on the GPU.
    # Returns the same things: (input tensor, scale, (left, top)),
    # except the tensor is a PyTorch tensor that already lives on the GPU.

    height, width = image.shape[:2]

    # Same size and padding calculation as preprocessing.py
    scale = min(size / width, size / height)

    new_width = round(width * scale)
    new_height = round(height * scale)

    pad_x = (size - new_width) / 2
    pad_y = (size - new_height) / 2

    left = round(pad_x - 0.1)
    top = round(pad_y - 0.1)

    # Copy the original image (BGR, uint8) from CPU memory to GPU memory
    image_gpu = torch.from_numpy(np.ascontiguousarray(image)).to("cuda")

    output_gpu = torch.empty((1, 3, size, size), dtype=torch.float32, device="cuda")

    # Run the kernel on PyTorch's current stream, so it happens in order with the copy above
    stream = torch.cuda.current_stream().cuda_stream

    error = library.launch_letterbox(
        image_gpu.data_ptr(),
        width,
        height,
        output_gpu.data_ptr(),
        size,
        new_width,
        new_height,
        left,
        top,
        stream,
    )

    if error != 0:
        raise RuntimeError(f"letterbox kernel failed with CUDA error {error}")

    return output_gpu, scale, (left, top)
