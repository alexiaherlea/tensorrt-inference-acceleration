import cupy as cp
import tensorrt as trt
import torch

TORCH_DTYPES = {
    trt.DataType.FLOAT: torch.float32,
    trt.DataType.HALF: torch.float16,
}


class TensorRTModel:
    #Loads a TensorRT engine once and reuses its GPU buffers.

    def __init__(self, engine_path):
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)

        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())

        if self.engine is None:
            raise RuntimeError(f"Could not load TensorRT engine: {engine_path}")

        self.context = self.engine.create_execution_context()

        # Find the input and output tensors by their role, not their index
        names = [
            self.engine.get_tensor_name(i)
            for i in range(self.engine.num_io_tensors)
        ]
        inputs = [
            n for n in names
            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT
        ]
        outputs = [
            n for n in names
            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT
        ]

        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(
                f"Expected 1 input and 1 output, got {inputs} and {outputs}"
            )

        self.input_name = inputs[0]
        self.output_name = outputs[0]

        # Allocate GPU memory once, reused for every image
        self.input_gpu = self._allocate(self.input_name)
        self.output_gpu = self._allocate(self.output_name)

        self.context.set_tensor_address(
            self.input_name, self.input_gpu.data_ptr()
        )
        self.context.set_tensor_address(
            self.output_name, self.output_gpu.data_ptr()
        )

        # Dedicated CUDA stream (the default stream makes TensorRT add extra syncs)
        self.stream = torch.cuda.Stream()

    def _allocate(self, name):
        shape = tuple(self.context.get_tensor_shape(name))
        dtype = TORCH_DTYPES[self.engine.get_tensor_dtype(name)]
        return torch.empty(shape, dtype=dtype, device="cuda")

    def set_input(self, input_array):
        # CPU (NumPy) -> GPU copy on our stream, converting dtype if needed
        with torch.cuda.stream(self.stream):
            self.input_gpu.copy_(torch.from_numpy(input_array))

    def set_input_gpu(self, input_gpu_array):
        # Same as set_input(), but for an array that is already on the GPU
        # (like the CuPy array from preprocess_gpu), so the copy is GPU -> GPU

        # CuPy and our stream work independently, so first wait
        # for the preprocessing kernel to finish writing the array
        cp.cuda.get_current_stream().synchronize()

        # torch.as_tensor only wraps the CuPy array (no copy);
        # copy_ then converts float32 -> float16 too if the engine is FP16
        with torch.cuda.stream(self.stream):
            self.input_gpu.copy_(torch.as_tensor(input_gpu_array, device="cuda"))

    def execute(self):
        if not self.context.execute_async_v3(stream_handle=self.stream.cuda_stream):
            raise RuntimeError("TensorRT inference failed")

        self.stream.synchronize()

    def get_output(self):
        # GPU -> CPU copy on the same stream, returned as float32
        with torch.cuda.stream(self.stream):
            return self.output_gpu.float().cpu().numpy()

    def get_output_gpu(self):
        # The output without copying it to the CPU, for postprocess_gpu().
        # Use it before the next execute(), which overwrites this buffer.
        return self.output_gpu

    def infer(self, input_array):
        self.set_input(input_array)
        self.execute()
        return self.get_output()
