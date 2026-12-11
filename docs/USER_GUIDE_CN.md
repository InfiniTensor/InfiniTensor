# 使用指南

## 1. 常用构建命令

项目通过顶层 `Makefile` 提供常用入口：

- `make build`：编译 C++ 项目；
- `make clean`：清理生成文件；
- `make install-python`：编译并安装 `pyinfinitensor`；
- `make test-cpp`：运行 C++ 测试；
- `make test-onnx`：运行 ONNX 前端测试；
- `make test-api`：运行 Python API 测试。

主要变量：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `PYTHON` | `python3` | 用于构建和安装的 Python |
| `TYPE` | `Release` | CMake 构建类型 |
| `INFINI` | `ON` | 启用 InfiniOps 执行后端；缺少下层前缀时会关闭 |
| `ATEN` | `ON` | 启用 InfiniOps 生成的 ATen 实现 |
| `INFINIOPS_ROOT` | 空 | InfiniOps 安装前缀 |
| `INFINIRT_ROOT` | 空 | 与 InfiniOps 匹配的 InfiniRT 安装前缀 |
| `BACKTRACE` | `OFF` | 启用栈回溯；需要额外系统依赖 |
| `TEST` | `ON` | 构建测试目标 |
| `PROVIDER_MODULES` | 空 | 安装检查前预加载的 Python provider |

完整安装步骤见[安装部署指南](INSTALL_GUIDE_CN.md)。

## 2. 选择运行设备

原生 CPU 和加速设备使用同一入口：

```python
from pyinfinitensor import backend

cpu_runtime = backend.runtime("cpu", index=0)
device_runtime = backend.runtime("device_name", index=0)
```

`device_name` 由当前 InfiniRT 构建提供，例如某个已启用的 GPU 或 NPU 后端名称。名称无效、设备不可见或后端未编译时会直接报错。

如果 InfiniOps 依赖额外 Python provider，请在启动应用前设置：

```bash
export INFINIOPS_PROVIDER_MODULES=module_a,module_b
```

## 3. 导入并运行 ONNX 模型

下面的示例使用 NumPy 输入执行一个 ONNX 模型：

```python
import numpy as np
import onnx

from pyinfinitensor import backend
from pyinfinitensor.onnx import OnnxStub

runtime = backend.runtime("cpu", index=0)
stub = OnnxStub(onnx.load("model.onnx"), runtime)

stub.init()

for name, tensor in stub.inputs.items():
    shape = tuple(tensor.shape())
    value = np.random.random(shape).astype(np.float32)
    tensor.copyin_numpy(value)
    print("input", name, shape, value.dtype)

stub.run()

outputs = {
    name: tensor.copyout_numpy()
    for name, tensor in stub.outputs.items()
}

for name, value in outputs.items():
    print("output", name, value.shape, value.dtype)
```

切换到加速卡时，只替换 runtime：

```python
runtime = backend.runtime("device_name", index=0)
```

输入的 shape 和 dtype 必须与模型声明一致。实际应用应使用预处理后的数据，不要照搬示例中的随机输入。

### 3.1 运行已编译的整图引擎

已有整图引擎时，可以用 `pyinfinitensor.engine.EngineStub` 读取配套 ONNX 模型的输入输出声明。
它只分配主机端的 InfiniTensor 张量，跳过模型内部的节点导入和算子调度。
调用 `stub.run()` 时，执行函数接收按名称索引的 NumPy 输入，完成设备计算和同步后返回同样按名称索引的 NumPy 输出。
使用 `stub.inputs[name].copyin_numpy(array)` 写入时，数组的形状和数据类型须与声明一致。转置和切片得到的数组按逻辑顺序复制。
输出名称、形状和数据类型必须与模型一致。执行错误会直接传给调用者。

以 [C610 YOLOv5s 示例](../examples/python/c610_yolov5.py) 为例，先安装原生 CPU 版
`pyinfinitensor`、OpenCV 和 C610 SDK 配套的 `pydlnne`、`pydlcuda` Python 包。
按 SDK 的说明配置动态库和 TVM 的搜索路径。请使用同一模型和目标设备对应的可信引擎文件。

```bash
python examples/python/c610_yolov5.py yolov5s.onnx yolov5s.onnx.engine \
    image1.jpg image2.jpg --output-dir results
```

示例在 C610 的 cluster 0 上复用执行上下文和设备缓冲区，每次处理一张图片。
图片转为 RGB，等比缩放后在右侧和底部补零，归一化到 `[0, 1]`。
输入 `images` 为 FP32 `[1, 3, 640, 640]`，输出 `output0` 为 FP32 `[1, 25200, 85]`。
上面的命令会生成 `results/0000-image1.bin` 和 `results/0001-image2.bin`。
每个文件保存一张图的 25,200 行原始预测，每行包含 4 个框参数、1 个目标置信度和 80 个类别分数。可以用 NumPy 读回第一张图的结果，再按应用需要解码和做非极大值抑制。

```python
import numpy as np

predictions = np.fromfile("results/0000-image1.bin", dtype=np.float32)
predictions = predictions.reshape(1, 25200, 85)
```

示例会在加载模型前检查本批次的所有输出路径。如果目标文件已存在，命令会报告冲突路径并退出。再次运行同一批输入时可以指定新的输出目录。

不同版本的图像解码库可能产生不同的输入像素。逐字节对照时，请让两条路径使用同一份预处理结果。
示例可直接读取连续存储、无文件头的 FP32 NCHW `.bin` 输入，跳过图片解码和缩放。

```bash
python examples/python/c610_yolov5.py yolov5s.onnx yolov5s.onnx.engine \
    input.bin --output-dir results
cmp results/0000-input.bin reference.bin
```

## 4. 模型兼容范围

InfiniTensor 不用固定模型名单定义支持范围。模型能否运行，需要同时满足：

1. ONNX 图中的节点、属性和张量信息能够被前端导入；
2. 图执行所需的算子语义已经接入 InfiniTensor；
3. 目标 InfiniOps 后端支持相应算子、数据类型和形状；
4. InfiniRT 能够在目标设备上正确创建 runtime、分配内存并执行任务。

因此，某个测试模型通过只能说明该模型及其覆盖路径已验证，不能作为完整支持边界。遇到失败时，应先判断问题属于 ONNX 导入、InfiniTensor 图执行、InfiniOps 算子实现，还是 InfiniRT/驱动环境。

缺失算子或后端实现会明确报错，不会自动转到 CPU 执行。

## 5. 导出 ONNX

`OnnxStub` 可以重新导出计算图：

```python
model = stub.to_onnx("optimized")

with open("optimized.onnx", "wb") as file:
    file.write(model.SerializeToString())
```

需要补充 shape 信息时，可以使用 ONNX 的 shape inference：

```python
from onnx.shape_inference import infer_shapes

model = infer_shapes(stub.to_onnx("optimized"))

with open("optimized.onnx", "wb") as file:
    file.write(model.SerializeToString())
```

导出后可以使用 [ONNX checker](https://onnx.ai/onnx/api/checker.html) 检查结构，并使用 [Netron](https://netron.app/) 查看计算图。数值正确性应使用与原模型相同的输入逐项比较，容差根据模型精度和目标数据类型设定。

## 6. 命令行示例

仓库提供一个通用 ONNX 推理示例：

```bash
python3 examples/python/onnx_inference.py model.onnx
```

默认使用 CPU。通过环境变量选择加速设备：

```bash
INFINITENSOR_DEVICE=device_name \
python3 examples/python/onnx_inference.py model.onnx
```

## 7. 测试与问题定位

安装后先运行与改动最相关的测试：

```bash
make test-cpp
make test-onnx
make test-api
```

模型验证建议同时保存：

- 原始 ONNX 文件及 SHA-256；
- 输入数据、参考输出和生成方式；
- InfiniTensor、InfiniOps、InfiniRT 的版本；
- 驱动、SDK、Python 和 provider 版本；
- 设备名称、卡号、执行命令和数值误差。

提交问题时，请附上最小复现模型、命令、完整错误日志和上述环境信息。问题入口为 [GitHub Issues](https://github.com/InfiniTensor/InfiniTensor/issues)。
