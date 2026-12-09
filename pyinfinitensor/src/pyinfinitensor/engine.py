"""Run an externally compiled ONNX model with InfiniTensor host tensors."""

import numpy as np
from onnx import TensorProto, helper

from pyinfinitensor import backend


class EngineStub:
    """Expose the inputs, outputs and run() interface of a precompiled model.

    Only the ONNX I/O signature is imported. The caller supplies a synchronous
    executor that accepts a dictionary of NumPy inputs and returns a dictionary
    of NumPy outputs. The executor owns the engine, device buffers and stream.
    """

    def __init__(self, model, execute):
        self._execute = execute
        self._handler = backend.GraphHandler(backend.cpu_runtime())
        weights = {initializer.name for initializer in model.graph.initializer}
        weights.update(item.values.name for item in model.graph.sparse_initializer)
        self.inputs = self._tensors(
            value for value in model.graph.input if value.name not in weights
        )
        self.outputs = self._tensors(model.graph.output)
        for tensor in self.inputs.values():
            tensor.set_input()
        for tensor in self.outputs.values():
            tensor.set_output()
        self._handler.data_malloc()

    def _tensors(self, values):
        tensors = {}
        for value in values:
            if not value.name or value.name in tensors:
                raise ValueError(f"Invalid or duplicate binding name: {value.name!r}")
            spec = value.type.tensor_type
            shape = [dim.dim_value for dim in spec.shape.dim]
            if not shape or any(dim <= 0 for dim in shape):
                raise ValueError(f"{value.name} requires a static, positive shape")
            if spec.elem_type not in (
                TensorProto.FLOAT,
                TensorProto.FLOAT16,
                TensorProto.DOUBLE,
                TensorProto.INT8,
                TensorProto.INT16,
                TensorProto.INT32,
                TensorProto.INT64,
                TensorProto.UINT8,
                TensorProto.UINT16,
                TensorProto.UINT32,
                TensorProto.UINT64,
                TensorProto.BOOL,
            ):
                raise TypeError(f"Unsupported engine tensor type for {value.name}")
            tensors[value.name] = self._handler.tensor(shape, spec.elem_type)
        return tensors

    def run(self):
        feeds = {name: tensor.copyout_numpy() for name, tensor in self.inputs.items()}
        results = self._execute(feeds)
        if not isinstance(results, dict):
            raise TypeError("Engine must return a dictionary of NumPy outputs")
        if results.keys() != self.outputs.keys():
            raise ValueError(
                f"Expected outputs {list(self.outputs)}, got {list(results)}"
            )

        # Validate every binding before overwriting any result from the last run.
        for name, tensor in self.outputs.items():
            value = results[name]
            shape = tuple(tensor.shape())
            dtype = helper.tensor_dtype_to_np_dtype(tensor.dtype())
            if (
                not isinstance(value, np.ndarray)
                or value.shape != shape
                or value.dtype != dtype
            ):
                raise ValueError(
                    f"Expected {name} to have shape {shape} and dtype {dtype}"
                )
        for name, tensor in self.outputs.items():
            tensor.copyin_numpy(np.ascontiguousarray(results[name]))
