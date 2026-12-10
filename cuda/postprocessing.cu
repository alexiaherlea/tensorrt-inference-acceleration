// GPU postprocessing for YOLO
// 1. decode_kernel : one thread per candidate box (8400), keeps the confident ones
// 2. overlap_kernel: one thread per pair of boxes, finds which boxes NMS should remove

#include <cuda_runtime.h>


// The model output has shape (84, 8400): for every candidate box there are
// 4 numbers for the box (center x, center y, width, height) and 80 class scores.
// Value number "row" of candidate "i" is stored at output[row * num_candidates + i].
__global__ void decode_kernel(const float* output, int num_candidates, int num_classes,
                              float conf_threshold,
                              float* boxes, float* confidences, int* class_ids, int* count)
{
    // Which candidate box this thread is responsible for
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= num_candidates) {
        return;
    }

    // Find the class with the highest score
    int best_class = 0;
    float best_score = output[4 * num_candidates + i];

    for (int c = 1; c < num_classes; c++) {
        float score = output[(4 + c) * num_candidates + i];
        if (score > best_score) {
            best_score = score;
            best_class = c;
        }
    }

    // Confidence filtering: most threads stop here
    if (best_score < conf_threshold) {
        return;
    }

    // Many threads may find a confident box at the same time.
    // atomicAdd gives each of them its own free place in the output list.
    int slot = atomicAdd(count, 1);

    float center_x = output[0 * num_candidates + i];
    float center_y = output[1 * num_candidates + i];
    float width = output[2 * num_candidates + i];
    float height = output[3 * num_candidates + i];

    // xywh (center) -> xyxy (corners)
    boxes[slot * 4 + 0] = center_x - width / 2;
    boxes[slot * 4 + 1] = center_y - height / 2;
    boxes[slot * 4 + 2] = center_x + width / 2;
    boxes[slot * 4 + 3] = center_y + height / 2;

    confidences[slot] = best_score;
    class_ids[slot] = best_class;
}


// table[i * num_boxes + j] becomes 1 when box i would remove box j in NMS,
// i.e. both have the same class and they overlap more than iou_threshold.
// Boxes must already be sorted from most to least confident.
__global__ void overlap_kernel(const float* boxes, const int* class_ids, int num_boxes,
                               float iou_threshold, unsigned char* table)
{
    // Which pair of boxes (i, j) this thread is responsible for
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= num_boxes || j >= num_boxes) {
        return;
    }

    const float* a = boxes + i * 4;
    const float* b = boxes + j * 4;

    // Overlapping rectangle of the two boxes
    float left = fmaxf(a[0], b[0]);
    float top = fmaxf(a[1], b[1]);
    float right = fminf(a[2], b[2]);
    float bottom = fminf(a[3], b[3]);

    float intersection = fmaxf(0.0f, right - left) * fmaxf(0.0f, bottom - top);

    float area_a = (a[2] - a[0]) * (a[3] - a[1]);
    float area_b = (b[2] - b[0]) * (b[3] - b[1]);
    float union_area = area_a + area_b - intersection;

    float iou = intersection / fmaxf(union_area, 1e-6f);

    bool same_class = class_ids[i] == class_ids[j];

    table[i * num_boxes + j] = (same_class && iou > iou_threshold) ? 1 : 0;
}


// Python can't start a kernel directly, so it calls these normal functions,
// which start the kernels. Each returns 0 if fine, otherwise a CUDA error code.

extern "C" int launch_decode(const float* output, int num_candidates, int num_classes,
                             float conf_threshold,
                             float* boxes, float* confidences, int* class_ids, int* count,
                             void* stream)
{
    // Start counting the kept boxes from 0
    cudaMemsetAsync(count, 0, sizeof(int), (cudaStream_t)stream);

    // 256 threads per block, enough blocks for all candidates
    int block = 256;
    int grid = (num_candidates + block - 1) / block;

    decode_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        output, num_candidates, num_classes, conf_threshold,
        boxes, confidences, class_ids, count
    );

    return (int)cudaGetLastError();
}

extern "C" int launch_overlap(const float* boxes, const int* class_ids, int num_boxes,
                              float iou_threshold, unsigned char* table, void* stream)
{
    // No boxes means nothing to compare (and a kernel can't start with 0 blocks)
    if (num_boxes == 0) {
        return 0;
    }

    // 16x16 threads per block, enough blocks to cover the whole num_boxes x num_boxes table
    dim3 block(16, 16);
    dim3 grid((num_boxes + 15) / 16, (num_boxes + 15) / 16);

    overlap_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        boxes, class_ids, num_boxes, iou_threshold, table
    );

    return (int)cudaGetLastError();
}
