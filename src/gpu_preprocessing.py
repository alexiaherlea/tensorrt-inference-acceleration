import cupy as cp
import numpy as np

# CUDA code that runs on the GPU.
# The GPU starts one small "thread" for every pixel of the 640x640 output,
# and each thread fills in its own pixel. All pixels are done in parallel.
LETTERBOX_KERNEL = r"""
extern "C" __global__
void letterbox(const unsigned char* src, int src_width, int src_height,
               float* dst, int size,
               int new_width, int new_height, int left, int top)
{
    // Which output pixel this thread is responsible for
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= size || y >= size) {
        return;
    }

    float blue, green, red;

    // Position of this pixel inside the resized image (without the gray border)
    int rx = x - left;
    int ry = y - top;

    if (rx < 0 || ry < 0 || rx >= new_width || ry >= new_height) {
        // Gray border, same color as the CPU version
        blue = 114.0f;
        green = 114.0f;
        red = 114.0f;
    } else {
        // Bilinear resize, same formula as cv2.resize:
        // find the matching point in the original image...
        float sx = (rx + 0.5f) * ((float)src_width / new_width) - 0.5f;
        float sy = (ry + 0.5f) * ((float)src_height / new_height) - 0.5f;
        sx = fmaxf(sx, 0.0f);
        sy = fmaxf(sy, 0.0f);

        // ...and the 4 original pixels around it
        int x0 = min((int)sx, src_width - 1);
        int y0 = min((int)sy, src_height - 1);
        int x1 = min(x0 + 1, src_width - 1);
        int y1 = min(y0 + 1, src_height - 1);

        // How close the point is to the right / bottom neighbor (0..1)
        float wx = sx - x0;
        float wy = sy - y0;

        // The image is stored row by row, 3 bytes (B, G, R) per pixel
        int top_left = (y0 * src_width + x0) * 3;
        int top_right = (y0 * src_width + x1) * 3;
        int bottom_left = (y1 * src_width + x0) * 3;
        int bottom_right = (y1 * src_width + x1) * 3;

        float value[3];
        for (int c = 0; c < 3; c++) {
            float top_mix = src[top_left + c] * (1.0f - wx) + src[top_right + c] * wx;
            float bottom_mix = src[bottom_left + c] * (1.0f - wx) + src[bottom_right + c] * wx;

            // Round like OpenCV does, since it stores the resized image as whole numbers
            value[c] = roundf(top_mix * (1.0f - wy) + bottom_mix * wy);
        }

        blue = value[0];
        green = value[1];
        red = value[2];
    }

    // Output layout is [channel][row][column] with channels in R, G, B order,
    // and values scaled from 0..255 to 0..1
    int plane = size * size;
    int index = y * size + x;

    dst[0 * plane + index] = red / 255.0f;
    dst[1 * plane + index] = green / 255.0f;
    dst[2 * plane + index] = blue / 255.0f;
}
"""

letterbox_kernel = cp.RawKernel(LETTERBOX_KERNEL, "letterbox")


def preprocess_gpu(image, size=640):
    # Does the same job as preprocess() in preprocessing.py, but on the GPU.
    # Returns the same things: (input tensor, scale, (left, top)),
    # except the tensor is a CuPy array that already lives on the GPU.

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
    image_gpu = cp.asarray(np.ascontiguousarray(image))

    output_gpu = cp.empty((1, 3, size, size), dtype=cp.float32)

    # Threads are started in 16x16 groups ("blocks"),
    # with enough blocks to cover the whole 640x640 output
    block = (16, 16)
    grid = ((size + 15) // 16, (size + 15) // 16)

    letterbox_kernel(
        grid,
        block,
        (
            image_gpu,
            np.int32(width),
            np.int32(height),
            output_gpu,
            np.int32(size),
            np.int32(new_width),
            np.int32(new_height),
            np.int32(left),
            np.int32(top),
        ),
    )

    return output_gpu, scale, (left, top)
