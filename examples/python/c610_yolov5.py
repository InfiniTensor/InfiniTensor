"""Run a precompiled C610 YOLOv5s engine through InfiniTensor's tensor API."""

import argparse
import os
from math import prod
from pathlib import Path

import numpy as np
import onnx

from pyinfinitensor.engine import EngineStub


class C610Engine:
    """One synchronous session for a static FP32 engine on cluster 0."""

    def __init__(self, path, device=0):
        import dlnne as nne
        import pycuda.driver as cuda

        self.cuda = cuda
        self.device = device
        cuda.set_device(device)
        self.engine = nne.deserialize(path.read_bytes())
        if not self.engine.handle:
            raise RuntimeError(f"Cannot deserialize {path}")
        self.context = self.engine.create_execution_context(nne.ClusterConfig.cluster0)
        if not self.context.handle:
            raise RuntimeError("Cannot create C610 execution context")

        # EngineStub addresses tensors by ONNX name. DLNNE's execute() takes
        # the same allocations in engine binding order, including the outputs.
        self.buffers = {}
        self.bindings = []
        for index in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(index)
            shape = tuple(self.engine.get_binding_shape(index))
            dtype = self.engine.get_binding_dtype(index)
            is_input = self.engine.binding_is_input(index)
            if dtype != nne.DataType.FLOAT or not shape or min(shape) <= 0:
                raise ValueError(
                    f"Expected static FP32 binding: {name} {shape} {dtype}"
                )
            if name in self.buffers:
                raise ValueError(f"Duplicate binding: {name}")
            size = prod(shape) * np.dtype(np.float32).itemsize
            memory = cuda.mem_alloc(size)
            self.buffers[name] = (memory, shape, is_input)
            self.bindings.append(memory.as_buffer(size))

    def __call__(self, feeds):
        """Upload one batch, run the engine, and return its outputs in host memory."""
        self.cuda.set_device(self.device)
        inputs = {name for name, (_, _, is_input) in self.buffers.items() if is_input}
        if feeds.keys() != inputs:
            raise ValueError(f"Expected engine inputs {inputs}, got {list(feeds)}")
        for name, data in feeds.items():
            memory, shape, _ = self.buffers[name]
            if data.shape != shape or data.dtype != np.float32:
                raise ValueError(f"Expected {name} to be FP32 with shape {shape}")
            self.cuda.memcpy_htod(memory, data)
        if not self.context.execute(1, self.bindings):
            raise RuntimeError("C610 engine execution failed")
        return {
            name: self.cuda.from_device(memory, shape, np.float32)
            for name, (memory, shape, is_input) in self.buffers.items()
            if not is_input
        }


def load_input(path):
    """Read one FP32 NCHW tensor or prepare one from an image."""
    if path.suffix.lower() == ".bin":
        shape = (1, 3, 640, 640)
        if path.stat().st_size != prod(shape) * np.dtype(np.float32).itemsize:
            raise ValueError(f"Expected a raw FP32 tensor of shape {shape}: {path}")
        return np.fromfile(path, dtype=np.float32).reshape(shape)

    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    height, width = image.shape[:2]
    scale = np.float32(max(height, width)) / np.float32(640)
    size = tuple(max(1, min(640, int(np.float32(d) / scale))) for d in (width, height))
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # The C610 reference preprocessor places the resized image at the top left.
    padded = np.zeros((640, 640, 3), dtype=np.float32)
    padded[: size[1], : size[0]] = cv2.resize(rgb, size)
    return np.ascontiguousarray(padded.transpose(2, 0, 1)[None] / 255)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("engine", type=Path)
    parser.add_argument(
        "inputs", type=Path, nargs="+", help="Images or FP32 NCHW .bin files"
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    # An early output can share a name with an input we have yet to read.
    outputs = [
        args.output_dir / f"{i:04d}-{path.stem}.bin"
        for i, path in enumerate(args.inputs)
    ]
    for output in outputs:
        if os.path.lexists(output):
            parser.error(f"Output path already exists: {output}")

    # The ONNX file describes the host tensors. DLNNE loads the executable
    # graph and its weights from the matching .engine file.
    model = onnx.load(args.model, load_external_data=False)
    stub = EngineStub(model, C610Engine(args.engine, args.device))
    if set(stub.inputs) != {"images"} or set(stub.outputs) != {"output0"}:
        raise ValueError("Expected a YOLOv5s model with images and output0 bindings")
    if (
        stub.inputs["images"].shape() != [1, 3, 640, 640]
        or stub.inputs["images"].dtype() != onnx.TensorProto.FLOAT
    ):
        raise ValueError("Expected FP32 input of shape [1, 3, 640, 640]")
    if (
        stub.outputs["output0"].shape() != [1, 25200, 85]
        or stub.outputs["output0"].dtype() != onnx.TensorProto.FLOAT
    ):
        raise ValueError("Expected FP32 output of shape [1, 25200, 85]")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, output in zip(args.inputs, outputs):
        stub.inputs["images"].copyin_numpy(load_input(path))
        stub.run()
        raw = stub.outputs["output0"].copyout_numpy()
        if not np.isfinite(raw).all():
            raise RuntimeError(f"Non-finite predictions for {path}")
        with output.open("xb") as file:
            raw.tofile(file)
        print(f"{path} -> {output} {raw.shape} {raw.dtype}")


if __name__ == "__main__":
    main()
