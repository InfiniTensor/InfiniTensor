"""Run an externally compiled ONNX model with InfiniTensor host tensors."""

import numpy as np
from onnx import TensorProto, helper

from pyinfinitensor import backend


class EngineStub:
    """Allocate InfiniTensor host tensors for a precompiled model.

    The ONNX model supplies the input and output names, shapes and dtypes.
    Each run calls execute(feeds) once for the whole model. The callable
    owns the device-side execution and must return NumPy arrays keyed by
    ONNX output name when the results are ready to read.
    """

    def __init__(self, model, execute):
        self._execute = execute
        self._handler = backend.GraphHandler(backend.cpu_runtime())
        # ONNX can list weights as graph inputs. The engine already contains them.
        weights = {initializer.name for initializer in model.graph.initializer}
        weights.update(item.values.name for item in model.graph.sparse_initializer)
        self.inputs, _ = self._tensors(
            value for value in model.graph.input if value.name not in weights
        )
        self.outputs, self._output_dtypes = self._tensors(model.graph.output)
        for tensor in self.inputs.values():
            tensor.set_input()
        for tensor in self.outputs.values():
            tensor.set_output()
        self._handler.data_malloc()

    def _tensors(self, values):
        tensors = {}
        dtypes = {}
        for value in values:
            if not value.name or value.name in tensors:
                raise ValueError(f"Invalid or duplicate binding name: {value.name!r}")
            if not value.type.HasField("tensor_type"):
                raise TypeError(f"Unsupported non-tensor binding for {value.name}")
            spec = value.type.tensor_type
            if not spec.HasField("shape"):
                raise ValueError(f"{value.name} requires a static, positive shape")
            shape = []
            for dim in spec.shape.dim:
                if dim.HasField("dim_param") or dim.dim_value <= 0:
                    raise ValueError(f"{value.name} requires a static, positive shape")
                shape.append(dim.dim_value)
            if not shape:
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
            dtypes[value.name] = np.dtype(
                helper.tensor_dtype_to_np_dtype(spec.elem_type)
            )
        return tensors, dtypes

    def run(self):
        # The executor receives host copies and may reuse its own device buffers.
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
            dtype = self._output_dtypes[name]
            if (
                not isinstance(value, np.ndarray)
                or value.shape != shape
                or value.dtype != dtype
            ):
                raise ValueError(
                    f"Expected {name} to have shape {shape} and dtype {dtype}"
                )
        for name, tensor in self.outputs.items():
            tensor.copyin_numpy(results[name])
