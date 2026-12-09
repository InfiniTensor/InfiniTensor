import unittest

import numpy as np
from onnx import TensorProto, helper

from pyinfinitensor import backend
from pyinfinitensor.engine import EngineStub


class TestPythonAPI(unittest.TestCase):
    @unittest.skipUnless(
        hasattr(backend, "InfiniRuntime"), "InfiniOps provider is not enabled"
    )
    def test_graph_cache_api(self):
        device = backend.default_infini_device()
        runtime = backend.InfiniRuntime(
            device=device, index=0, graph_cache_capacity=2
        )
        self.assertEqual(runtime.graph_cache_size(), 0)
        self.assertEqual(runtime.graph_capture_count(), 0)
        runtime.clear_graph_cache()
        self.assertEqual(runtime.graph_cache_size(), 0)
        self.assertEqual(runtime.graph_capture_count(), 0)

        factory_runtime = backend.runtime(
            device=device, index=0, graph_cache_capacity=2
        )
        self.assertEqual(factory_runtime.graph_cache_size(), 0)
        with self.assertRaises(RuntimeError):
            backend.InfiniRuntime(
                device=device, index=0, graph_cache_capacity=0
            )

    def test_copyin_numpy(self):
        dims = [2, 3, 5, 4]
        np_array = np.random.random(dims).astype(np.float32)
        handler = backend.GraphHandler(backend.cpu_runtime())
        tensor1 = handler.tensor(dims, TensorProto.FLOAT)
        tensor2 = handler.tensor(dims, TensorProto.FLOAT)
        handler.data_malloc()
        tensor1.copyin_numpy(np_array)
        tensor2.copyin_float(np_array.flatten().tolist())
        array1 = tensor1.copyout_float()
        array2 = tensor2.copyout_float()
        self.assertEqual(array1, array2)
        self.assertTrue(np.array_equal(np.array(array1).reshape(dims), np_array))

        np_array = np.random.random(dims).astype(np.int64)
        handler = backend.GraphHandler(backend.cpu_runtime())
        tensor1 = handler.tensor(dims, TensorProto.INT64)
        tensor2 = handler.tensor(dims, TensorProto.INT64)
        handler.data_malloc()
        tensor1.copyin_numpy(np_array)
        tensor2.copyin_int64(np_array.flatten().tolist())
        array1 = tensor1.copyout_int64()
        array2 = tensor2.copyout_int64()
        self.assertEqual(array1, array2)
        self.assertTrue(np.array_equal(np.array(array1).reshape(dims), np_array))

    def test_copyout_numpy(self):
        dims = [2, 1, 3, 4]
        size = np.prod(dims)
        cases = [
            (np.arange(size, dtype=np.float32).reshape(dims), TensorProto.FLOAT),
            (np.arange(size, dtype=np.float16).reshape(dims), TensorProto.FLOAT16),
            (np.arange(size, dtype=np.int32).reshape(dims), TensorProto.INT32),
        ]

        for expected, tensor_dtype in cases:
            with self.subTest(dtype=expected.dtype):
                handler = backend.GraphHandler(backend.cpu_runtime())
                tensor = handler.tensor(dims, tensor_dtype)
                handler.data_malloc()
                tensor.copyin_numpy(expected)

                actual = tensor.copyout_numpy()
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(actual.strides, expected.strides)
                self.assertTrue(actual.flags.c_contiguous)
                self.assertTrue(np.array_equal(actual, expected))

                tensor.copyin_numpy(np.zeros_like(expected))
                self.assertTrue(np.array_equal(actual, expected))


class TestEngineStub(unittest.TestCase):
    @staticmethod
    def model(shape=(2, 3)):
        x, weight, y, z = [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
            for name in ("x", "weight", "y", "z")
        ]
        graph = helper.make_graph(
            [
                helper.make_node("Add", ["x", "weight"], ["y"]),
                helper.make_node("Neg", ["x"], ["z"]),
            ],
            "compiled",
            [x, weight],
            [y, z],
            [helper.make_tensor("weight", TensorProto.FLOAT, [2, 3], [1.0] * 6)],
        )
        return helper.make_model(graph)

    def test_run_twice(self):
        def execute(feeds):
            self.assertEqual(set(feeds), {"x"})
            x = feeds["x"]
            return {"z": -x, "y": np.asfortranarray(x + 1)}

        stub = EngineStub(self.model(), execute)
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        for data in (x, x + 10):
            stub.inputs["x"].copyin_numpy(data)
            stub.run()
            np.testing.assert_array_equal(stub.outputs["y"].copyout_numpy(), data + 1)
            np.testing.assert_array_equal(stub.outputs["z"].copyout_numpy(), -data)

    def test_reject_bad_output_before_writing(self):
        data = np.ones((2, 3), dtype=np.float32)
        results = {"y": data, "z": data}
        stub = EngineStub(self.model(), lambda feeds: results)
        stub.inputs["x"].copyin_numpy(data)
        stub.run()
        results["y"] = data * 2
        for invalid in (data.T, data.astype(np.int32), None):
            results["z"] = invalid
            with self.assertRaisesRegex(ValueError, "Expected z"):
                stub.run()
            np.testing.assert_array_equal(stub.outputs["y"].copyout_numpy(), data)
        del results["z"]
        with self.assertRaisesRegex(ValueError, "Expected outputs"):
            stub.run()

    def test_reject_dynamic_shape(self):
        with self.assertRaisesRegex(ValueError, "static"):
            EngineStub(self.model(("batch", 3)), lambda feeds: {})

    def test_reject_unsupported_dtype(self):
        model = self.model()
        model.graph.input[0].type.tensor_type.elem_type = TensorProto.STRING
        with self.assertRaisesRegex(TypeError, "Unsupported"):
            EngineStub(model, lambda feeds: {})

    def test_propagate_engine_error(self):
        def fail(feeds):
            raise RuntimeError("engine execution failed")

        stub = EngineStub(self.model(), fail)
        stub.inputs["x"].copyin_numpy(np.zeros((2, 3), dtype=np.float32))
        with self.assertRaisesRegex(RuntimeError, "engine execution failed"):
            stub.run()


if __name__ == "__main__":
    unittest.main()
