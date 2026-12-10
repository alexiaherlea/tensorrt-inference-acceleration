// GPU preprocessing for YOLO (letterbox)
// The GPU starts one small "thread" for every pixel of the 640x640 output,
// and each thread fills in its own pixel. All pixels are done in parallel.

#include <cuda_runtime.h>

__global__ void letterbox_kernel(const unsigned char* src, int src_width, int src_height,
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
        // find the matching point in the original image...
        float sx = (rx + 0.5f) * ((float)src_width / new_width) - 0.5f;
        float sy = (ry + 0.5f) * ((float)src_height / new_height) - 0.5f;
        sx = fmaxf(sx, 0.0f);
        sy = fmaxf(sy, 0.0f);

        // and the 4 original pixels around it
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

    // Output layout is [channel][row][column] with channels in R, G, B order and values scaled from 0..255 to 0..1
    int plane = size * size;
    int index = y * size + x;

    dst[0 * plane + index] = red / 255.0f;
    dst[1 * plane + index] = green / 255.0f;
    dst[2 * plane + index] = blue / 255.0f;
}


// Python can't start a kernel directly, so it calls this normal function,
// which starts the kernel. extern "C" keeps the name simple so Python can find it.
// Returns 0 if the kernel started fine, otherwise a CUDA error code.
extern "C" int launch_letterbox(const unsigned char* src, int src_width, int src_height,
                                float* dst, int size,
                                int new_width, int new_height, int left, int top,
                                void* stream)
{
    // Threads are started in 16x16 groups ("blocks"),
    // with enough blocks to cover the whole output image
    dim3 block(16, 16);
    dim3 grid((size + 15) / 16, (size + 15) / 16);

    letterbox_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        src, src_width, src_height, dst, size, new_width, new_height, left, top
    );

    return (int)cudaGetLastError();
}
