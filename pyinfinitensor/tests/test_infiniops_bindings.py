"""Python contracts for the generated InfiniOps graph API."""
import json
import math
import unittest

import numpy as np
from onnx import TensorProto
from pyinfinitensor import backend


class TestInfiniOpsBindings(unittest.TestCase):
    def handler(self):
        return backend.GraphHandler(backend.InfiniRuntime(backend.default_infini_device(), 0))

    def require_operators(self, *names):
        # The ATen test configuration requires the full set exercised below.
        if backend.has_infini_aten_kernels:
            return
        schemas = json.loads(backend.infini_operator_schemas())
        missing = [name for name in names if name not in schemas]
        if missing:
            self.skipTest(f"Native InfiniOps SDK does not export {', '.join(missing)}")

    def test_schema_exposes_sdk_parameters(self):
        schemas = json.loads(backend.infini_operator_schemas())
        self.assertIn("Add", schemas)
        self.assertIn("Cat", schemas)

    def test_single_and_multiple_tensor_lists(self):
        for count in (1, 2):
            handler = self.handler()
            inputs = [handler.tensor([1, 3], TensorProto.FLOAT) for _ in range(count)]
            y = handler.tensor([count, 3], TensorProto.FLOAT)
            for tensor in inputs:
                tensor.set_input()
            y.set_output()
            handler.infini_op("Cat", {"tensors": inputs}, {"out": [y]}, {"dim": 0})
            handler.data_malloc()
            for i, tensor in enumerate(inputs):
                tensor.copyin_float([i, i + 1, i + 2])
            handler.run()
            np.testing.assert_array_equal(y.copyout_numpy(), [[i, i + 1, i + 2] for i in range(count)])

    def test_optional_dtype_accepts_onnx_code_and_canonical_name(self):
        self.require_operators("Softmax")
        for dtype in (TensorProto.DOUBLE, "float64"):
            handler = self.handler()
            x = handler.tensor([1, 3], TensorProto.FLOAT)
            y = handler.tensor([1, 3], TensorProto.DOUBLE)
            x.set_input()
            y.set_output()
            handler.infini_op("Softmax", {"input": [x]}, {"out": [y]}, {"dim": -1, "dtype": dtype})
            handler.data_malloc()
            x.copyin_float([1, 2, 3])
            handler.run()
            expected = np.exp(np.array([[1, 2, 3]], np.float64))
            expected /= expected.sum()
            np.testing.assert_allclose(y.copyout_numpy(), expected, atol=1e-12)

    def test_explicit_dynamic_shapes_with_intermediate_input(self):
        handler = self.handler()
        x = handler.tensor([1, 4], TensorProto.FLOAT)
        w = handler.tensor([4], TensorProto.FLOAT)
        intermediate = handler.identity(x, None)
        y = handler.tensor([1, 4], TensorProto.FLOAT)
        x.set_input()
        w.set_weight()
        y.set_output()
        op = handler.infini_op("Add", {"input": [intermediate], "other": [w]}, {"out": [y]})
        for batch in (1, 3, 1):
            handler.change_shape([batch, 4], x.fuid())
            op.set_output_shapes([[batch, 4]])
            handler.shape_infer()
            handler.data_malloc()
            x.copyin_float([1, 2, 3, 4] * batch)
            w.copyin_float([1] * 4)
            handler.run()
            np.testing.assert_allclose(y.copyout_numpy(), np.tile(np.arange(2, 6), (batch, 1)), atol=1e-6)

    def test_legacy_hard_sigmoid(self):
        self.require_operators("Mul", "Add", "Clip")
        self.check_unary("hardSigmoid", TensorProto.FLOAT, TensorProto.DOUBLE)

    def test_legacy_silu(self):
        self.require_operators("Silu")
        self.check_unary("silu", TensorProto.FLOAT)

    def test_legacy_gelu(self):
        self.require_operators("Gelu")
        self.check_unary("gelu", TensorProto.FLOAT)

    def check_unary(self, name, *dtypes):
        values = np.array([[-8, -2, -.5, 0, .5, 2]], np.float32)
        for dtype in dtypes:
            values = values.astype(np.float64 if dtype == TensorProto.DOUBLE else np.float32)
            handler = self.handler()
            x = handler.tensor([1, 6], dtype)
            x.set_input()
            if name == "hardSigmoid":
                y = handler.hardSigmoid(x, None, .3, .1)
                expected = np.clip(values * .3 + .1, 0, 1)
            else:
                y = getattr(handler, name)(x, None)
                expected = (values / (1 + np.exp(-values)) if name == "silu"
                            else values * .5 * (1 + np.vectorize(math.erf)(values / np.sqrt(2))))
            y.set_output()
            handler.data_malloc()
            x.copyin_numpy(values)
            handler.run()
            np.testing.assert_allclose(y.copyout_numpy(), expected, rtol=1e-12 if dtype == TensorProto.DOUBLE else 1e-5, atol=1e-12 if dtype == TensorProto.DOUBLE else 1e-6)

    def test_matmul_preserves_batch_axes_transpose_and_bias(self):
        self.require_operators("Matmul", "Add")
        handler = self.handler()
        a = handler.tensor([2, 3, 2, 4], TensorProto.FLOAT)
        b = handler.tensor([1, 3, 5, 4], TensorProto.FLOAT)
        bias = handler.tensor([5], TensorProto.FLOAT)
        for tensor in (a, b, bias):
            tensor.set_input()
        y = handler.matmul(a, b, None, False, True, bias, backend.ActType.Linear, "default")
        y.set_output()
        handler.data_malloc()
        av = np.arange(48, dtype=np.float32).reshape(2, 3, 2, 4) / 10
        bv = np.arange(60, dtype=np.float32).reshape(1, 3, 5, 4) / 20
        cv = np.arange(5, dtype=np.float32)
        a.copyin_numpy(av)
        b.copyin_numpy(bv)
        bias.copyin_numpy(cv)
        handler.run()
        np.testing.assert_allclose(y.copyout_numpy(), av @ bv.swapaxes(-1, -2) + cv, rtol=1e-5, atol=1e-5)

    def test_batch_norm_rejects_updates_to_running_statistics(self):
        self.require_operators("NativeBatchNorm")
        for training, mean_len, var_len in (
                (False, 1, 1), (True, 1, 1), (False, 0, 1),
                (False, 1, 0), (False, 2, 1), (False, 1, 2)):
            h = self.handler()
            x = h.tensor([2, 1, 1, 1], TensorProto.FLOAT)
            inputs = {"input": [x]}
            for key, length in (("running_mean", mean_len), ("running_var", var_len)):
                if length:
                    inputs[key] = [h.tensor([length], TensorProto.FLOAT)]
            for (t,) in inputs.values():
                t.set_input()
            y = h.tensor([2, 1, 1, 1], TensorProto.FLOAT)
            y.set_output()
            h.infini_op(
                "NativeBatchNorm", inputs,
                {"out": [y], "save_mean": [h.tensor([1], TensorProto.FLOAT)],
                 "save_invstd": [h.tensor([1], TensorProto.FLOAT)]},
                {"training": training, "momentum": 0.1, "eps": 1e-5})
            h.data_malloc()
            if mean_len != 1 or var_len != 1:
                with self.assertRaisesRegex(RuntimeError, "running_mean and running_var"):
                    h.run()
                continue
            mean, var = inputs["running_mean"][0], inputs["running_var"][0]
            x.copyin_float([3, 7])
            mean.copyin_float([1])
            var.copyin_float([4])
            if training:
                with self.assertRaisesRegex(RuntimeError, "training=false"):
                    h.run()
            else:
                h.run()
                np.testing.assert_allclose(y.copyout_numpy().ravel(), [1, 3], rtol=1e-5)
            np.testing.assert_array_equal(mean.copyout_numpy(), [1])
            np.testing.assert_array_equal(var.copyout_numpy(), [4])

    def test_invalid_attributes_fail_before_execution(self):
        for attributes in ({"dim": True}, {"dim": 2**64 - 1}, {"dim": [2**64 - 1]}, {"dim": 0, "extra": 1}):
            handler = self.handler()
            x = handler.tensor([1, 3], TensorProto.FLOAT)
            y = handler.tensor([1, 3], TensorProto.FLOAT)
            x.set_input()
            y.set_output()
            handler.infini_op("Cat", {"tensors": [x]}, {"out": [y]}, attributes)
            handler.data_malloc()
            x.copyin_float([1, 2, 3])
            y.copyin_float([77] * 3)
            with self.assertRaises(RuntimeError):
                handler.run()
            np.testing.assert_array_equal(y.copyout_numpy(), [[77] * 3])


if __name__ == "__main__":
    unittest.main()
