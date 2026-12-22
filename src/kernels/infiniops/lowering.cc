#include "lowering.h"
#include "core/kernel.h"
#include "operators/batch_norm.h"
#include "operators/concat.h"
#include "operators/conv.h"
#include "operators/infini_op.h"
#include "operators/matmul.h"
#include "operators/pooling.h"
#include "operators/reduce.h"
#include "operators/rope.h"
#include "operators/slice.h"
#include "operators/softmax.h"
#include "operators/transpose.h"
#include "operators/unary.h"
#include "tensor_view.h"
#include "utils/data_convert.h"
#include <array>
#include <cmath>
#include <cstring>
#include <unordered_set>
#include <utility>

namespace infini::infiniops {
namespace {
TensorView view(const Tensor &tensor, const RuntimeObj *runtime) {
    return toInfiniOpsTensor(tensor, runtime);
}
TensorView temporary(Builder &builder, const RuntimeObj *runtime,
                     const Shape &shape, const ::infini::DataType &dtype) {
    size_t count = 1;
    ::infini::rt::TensorView::Shape dims;
    for (auto dim : shape) {
        IT_ASSERT(dim >= 0 &&
                  (!dim || count <= std::numeric_limits<size_t>::max() / dim));
        dims.push_back(dim);
        count *= dim;
    }
    IT_ASSERT(count <= std::numeric_limits<size_t>::max() / dtype.getSize());
    auto allocation = builder.temporary(count * dtype.getSize());
    return makeInfiniOpsTensor(allocation.get(), dims,
                               toInfiniOpsDataType(dtype), runtime);
}
TensorView scalar(Builder &builder, const RuntimeObj *runtime,
                  const ::infini::DataType &dtype, double number) {
    std::array<uint8_t, sizeof(double)> data{};
    if (dtype == ::infini::DataType::Float32) {
        const float v = static_cast<float>(number);
        std::memcpy(data.data(), &v, sizeof(v));
    } else if (dtype == ::infini::DataType::Double) {
        std::memcpy(data.data(), &number, sizeof(number));
    } else if (dtype == ::infini::DataType::Float16 ||
               dtype == ::infini::DataType::BFloat16) {
        const auto v = dtype == ::infini::DataType::Float16
                           ? float_to_fp16(number)
                           : float_to_bfp16(number);
        std::memcpy(data.data(), &v, sizeof(v));
    } else
        IT_ASSERT(false, "HardSigmoid requires floating point input");
    auto storage = builder.constant(dtype.getSize(), [&](void *ptr) {
        runtime->copyBlobFromCPU(ptr, data.data(), dtype.getSize());
    });
    return makeInfiniOpsTensor(storage.get(), {}, toInfiniOpsDataType(dtype),
                               runtime);
}
TensorView transposed(TensorView tensor, bool transpose) {
    if (!transpose)
        return tensor;
    TensorView::Shape shape(tensor.shape().begin(), tensor.shape().end());
    TensorView::Strides strides(tensor.strides().begin(),
                                tensor.strides().end());
    IT_ASSERT(shape.size() >= 2, "Matmul transpose requires rank >= 2");
    std::swap(shape[shape.size() - 1], shape[shape.size() - 2]);
    std::swap(strides[strides.size() - 1], strides[strides.size() - 2]);
    return {tensor.data(), shape, tensor.dtype(), tensor.device(), strides};
}
// Materialize a strided view into the contiguous IR output. The CPU SDK
// exposes strided same-type Cast instead of Copy.
void materialize(Builder &builder, TensorView src, TensorView dst) {
    IT_ASSERT(src.shape() == dst.shape() && src.dtype() == dst.dtype());
    // These kernels dispatch on numeric types. Preserve the mask bytes and
    // element strides without changing the logical dtype of either tensor.
    const auto storageView = [](TensorView &t) {
        return t.dtype() == DataType::kBool
                   ? TensorView{t.data(), t.shape(), DataType::kUInt8,
                                t.device(), t.strides()}
                   : t;
    };
    if (src.device().type() != ::infini::rt::Device::Type::kCpu &&
        Registry::instance().contains("Copy"))
        builder.emit("Copy", storageView(src), false, storageView(dst));
    else
        builder.emit("Cast", storageView(src), storageView(dst));
}
// SDK convolutions take symmetric pads. Only axes sampled explicitly need
// their symmetric padding materialized in addition to the unmatched tail.
TensorView convolutionInput(Builder &builder, const RuntimeObj *runtime,
                            const Ref<ConvBaseObj> &op,
                            std::vector<int64_t> &pad,
                            const std::vector<int64_t> &dilation, bool sample) {
    const auto &extra = op->getExtraPadding();
    const auto x = op->getInputs(0);
    const auto input = view(x, runtime);
    auto dims = x->getDims();
    std::vector<int64_t> pads(2 * pad.size(), 0);
    for (size_t i = 0; i < pad.size(); ++i) {
        const auto start =
            sample && dilation[i] > 1 ? std::exchange(pad[i], 0) : 0;
        const auto axis = 2 * (pad.size() - i - 1);
        pads[axis] = start;
        pads[axis + 1] = start + extra[i];
        const auto extent = dims[i + 2] + 2 * start + extra[i];
        IT_ASSERT(extent <= std::numeric_limits<int>::max());
        dims[i + 2] = extent;
    }
    if (dims == x->getDims())
        return input;
    auto padded = temporary(builder, runtime, dims, x->getDType());
    if (input.device().type() != ::infini::rt::Device::Type::kCpu) {
        builder.emit("Pad", input, pads, std::string("constant"), 0.0, padded);
    } else if (!builder.isPlanning()) {
        auto ptr = static_cast<uint8_t *>(padded.data());
        const auto bytes = padded.numel() * x->getDType().getSize();
        builder.plan.steps.push_back(
            {[ptr, bytes](const Handle &) { std::memset(ptr, 0, bytes); },
             false, "Zero"});
        for (size_t i = 0; i < pad.size(); ++i)
            ptr += pads[2 * i] * padded.strides()[padded.ndim() - 1 - i] *
                   x->getDType().getSize();
        materialize(builder, input,
                    TensorView{ptr, input.shape(), padded.dtype(),
                               padded.device(), padded.strides()});
    }
    return padded;
}

// Pack only the taps selected by dilation. A zero weight at a skipped
// position would still multiply NaN/Inf and contaminate the convolution.
TensorView sampleCpuInput(Builder &builder, const RuntimeObj *runtime,
                          const Operator &node, TensorView input,
                          std::vector<int64_t> &stride,
                          const std::vector<int64_t> &dilation) {
    if (std::all_of(dilation.begin(), dilation.end(),
                    [](int64_t d) { return d == 1; }))
        return input;
    const auto kernel = node->getInputs(1)->getDims();
    const auto out = node->getOutput()->getDims();
    Shape packed(input.shape().begin(), input.shape().end());
    TensorView::Shape windows;
    TensorView::Strides steps;
    for (size_t axis = 0; axis < input.ndim(); ++axis) {
        const auto step = input.strides()[axis];
        if (axis < 2 || dilation[axis - 2] == 1) {
            windows.push_back(input.size(axis));
            steps.push_back(step);
            continue;
        }
        const auto i = axis - 2;
        // When the windows share a sampling grid, store each point once.
        if (stride[i] % dilation[i] == 0) {
            stride[i] /= dilation[i];
            packed[axis] = (packed[axis] - 1) / dilation[i] + 1;
            windows.push_back(packed[axis]);
            steps.push_back(step * dilation[i]);
            continue;
        }
        const auto extent = int64_t(out[axis]) * kernel[axis];
        IT_ASSERT(extent <= std::numeric_limits<int>::max());
        packed[axis] = extent;
        windows.push_back(out[axis]);
        steps.push_back(step * stride[i]);
        windows.push_back(kernel[axis]);
        steps.push_back(step * dilation[i]);
        stride[i] = kernel[axis];
    }
    auto result =
        temporary(builder, runtime, packed, node->getInputs(0)->getDType());
    if (!builder.isPlanning())
        materialize(builder,
                    TensorView{input.data(), windows, input.dtype(),
                               input.device(), steps},
                    TensorView{result.data(), windows, result.dtype(),
                               result.device()});
    return result;
}

// The CPU SDK exposes ungrouped, unit-dilation convolutions.
void cpuConvolution(Builder &builder, const RuntimeObj *runtime,
                    const Operator &node, const TensorView &padded,
                    const char *name, int groups, std::vector<int64_t> stride,
                    const std::vector<int64_t> &pad,
                    const std::vector<int64_t> &dilation) {
    const auto x = node->getInputs(0), w = node->getInputs(1),
               y = node->getOutput();
    const auto dtype = w->getDType();
    IT_ASSERT(dtype == x->getDType() && dtype == y->getDType());
    const auto dims = w->getDims();
    IT_ASSERT(groups > 0 && dims[0] % groups == 0);
    const auto input =
        sampleCpuInput(builder, runtime, node, padded, stride, dilation);
    if (builder.isPlanning())
        return;
    const auto weights = view(w, runtime);
    const std::vector<int64_t> kernel(dims.begin() + 2, dims.end());
    const auto emit = [&](TensorView input, TensorView weight, TensorView out) {
        builder.emit(name, input, weight, std::optional<TensorView>{}, kernel,
                     stride, pad, out);
    };
    if (groups == 1)
        return emit(input, weights, view(y, runtime));
    const auto block = [&](TensorView t, size_t i, bool filter) {
        IT_ASSERT(t.shape().size() == stride.size() + 2);
        const auto batches = filter ? 1 : t.size(0);
        TensorView::Shape shape;
        shape.push_back(filter ? t.size(0) / groups : 1);
        shape.push_back(filter ? t.size(1) : t.size(1) / groups);
        for (size_t axis = 2; axis < t.shape().size(); ++axis)
            shape.push_back(t.size(axis));
        const auto bytes = t.numel() / batches / groups * dtype.getSize();
        return TensorView{static_cast<uint8_t *>(t.data()) + i * bytes, shape,
                          t.dtype(), t.device()};
    };
    const auto output = view(y, runtime);
    for (size_t n = 0; n < input.size(0); ++n)
        for (int g = 0; g < groups; ++g) {
            const size_t i = n * groups + g;
            emit(block(input, i, false), block(weights, g, true),
                 block(output, i, false));
        }
}
Value jsonValue(const nlohmann::json &value) {
    if (value.is_null())
        return std::monostate{};
    if (value.is_boolean())
        return value.get<bool>();
    if (value.is_number_unsigned()) {
        IT_ASSERT(value.get<uint64_t>() <=
                      uint64_t(std::numeric_limits<int64_t>::max()),
                  "Integer attribute out of range");
        return value.get<int64_t>();
    }
    if (value.is_number_integer())
        return value.get<int64_t>();
    if (value.is_number_float())
        return value.get<double>();
    if (value.is_string())
        return value.get<std::string>();
    if (value.is_array()) {
        std::vector<int64_t> result;
        for (const auto &item : value) {
            IT_ASSERT(item.is_number_integer(),
                      "Only integer vector attributes are supported");
            result.push_back(std::get<int64_t>(jsonValue(item)));
        }
        return result;
    }
    IT_ASSERT(false, "Unsupported InfiniOp attribute type");
    return {};
}
void generic(const InfiniOpObj &op, const RuntimeObj *runtime,
             Builder &builder) {
    NamedValues values;
    const auto bind = [&](const auto &bindings, const TensorVec &tensors,
                          Role role) {
        for (const auto &[name, range] : bindings) {
            std::vector<TensorView> views;
            for (size_t i = 0; i < range.second; ++i)
                views.push_back(view(tensors.at(range.first + i), runtime));
            values.emplace(name, std::make_pair(role, range.second == 1
                                                          ? Value{views[0]}
                                                          : Value{views}));
        }
    };
    bind(op.getInputBindings(), op.getInputs(), Role::Input);
    bind(op.getOutputBindings(), op.getOutputs(), Role::Output);
    for (const auto &item : op.getAttributes().items())
        values.emplace(item.key(), std::make_pair(Role::Attribute,
                                                  jsonValue(item.value())));
    builder.emit(op.getOperation(), values);
}
std::vector<int64_t> readPositions(const Tensor &pos,
                                   const RuntimeObj *context) {
    IT_ASSERT(pos != nullptr);
    const auto count = pos->size();
    std::vector<int64_t> positions;
    const auto read = [&](auto scalar) {
        std::vector<decltype(scalar)> host(count);
        context->copyBlobToCPU(host.data(), pos->getRawDataPtr<void *>(),
                               pos->getBytes());
        positions.assign(host.begin(), host.end());
    };
    if (pos->getDType() == ::infini::DataType::Int32)
        read(int32_t{});
    else if (pos->getDType() == ::infini::DataType::Int64)
        read(int64_t{});
    else
        IT_TODO_HALT_MSG("RoPE position ids must be int32 or int64");
    IT_ASSERT(std::all_of(positions.begin(), positions.end(),
                          [](int64_t value) { return value >= 0; }));
    return positions;
}

void lowerRope(const Operator &node, const RuntimeObj *context,
               Builder &builder) {
    auto op = as<RoPEObj>(node);
    auto pos = op->getInputs(0);
    auto input = op->getInputs(1);
    auto output = op->getOutput();

    const auto inputDims = input->getDims();
    const auto posDims = pos->getDims();
    const auto outputDims = output->getDims();
    IT_ASSERT(inputDims.size() == 3);
    IT_ASSERT(posDims.size() == 2);
    IT_ASSERT(outputDims == inputDims);
    IT_ASSERT(inputDims[0] == posDims[0]);
    IT_ASSERT(inputDims[1] == posDims[1]);

    const size_t seqLen = static_cast<size_t>(inputDims[1]);
    const size_t hidden = static_cast<size_t>(inputDims[2]);
    const size_t headDim = 128;
    IT_ASSERT(hidden % headDim == 0);
    const size_t tableDim = headDim / 2;

    const auto positions = readPositions(pos, context);
    const auto maxPos = positions.empty()
                            ? size_t{0}
                            : static_cast<size_t>(*std::max_element(
                                  positions.begin(), positions.end()));
    auto tableLen = std::max(seqLen, maxPos + 1);
    // The public operator consumes one packed [cos, sin] cache and updates
    // query in place. NeoX selects the legacy half-split rotation.
    std::vector<float> cacheHost(tableLen * headDim);
    for (size_t i = 0; i < tableDim; ++i) {
        const auto invFreq = std::pow(
            10000.0f, -static_cast<float>(2 * i) / static_cast<float>(headDim));
        for (size_t row = 0; row < tableLen; ++row) {
            const auto angle = static_cast<float>(row) * invFreq;
            cacheHost[row * headDim + i] = std::cos(angle);
            cacheHost[row * headDim + tableDim + i] = std::sin(angle);
        }
    }
    const auto dtype = input->getDType();
    auto cache =
        builder.constant(cacheHost.size() * dtype.getSize(), [&](void *ptr) {
            if (dtype == ::infini::DataType::Float32) {
                context->copyBlobFromCPU(ptr, cacheHost.data(),
                                         cacheHost.size() * sizeof(float));
            } else {
                IT_ASSERT(dtype == ::infini::DataType::Float16 ||
                          dtype == ::infini::DataType::BFloat16);
                std::vector<uint16_t> encoded(cacheHost.size());
                const auto encode = dtype == ::infini::DataType::Float16
                                        ? float_to_fp16
                                        : float_to_bfp16;
                std::transform(cacheHost.begin(), cacheHost.end(),
                               encoded.begin(), encode);
                context->copyBlobFromCPU(ptr, encoded.data(),
                                         encoded.size() * sizeof(uint16_t));
            }
        });
    auto posView = infiniops::toInfiniOpsTensor(pos, context);
    std::optional<TensorView> convertedPos;
    if (pos->getDType() == ::infini::DataType::Int32) {
        // Positions were already read for the cache extent. Widen that copy
        // instead of requiring an integer Cast from every device provider.
        auto ids = builder.constant(
            positions.size() * sizeof(int64_t), [&](void *ptr) {
                context->copyBlobFromCPU(ptr, positions.data(),
                                         positions.size() * sizeof(int64_t));
            });
        const TensorView::Shape shape(posView.shape().begin(),
                                      posView.shape().end());
        convertedPos.emplace(makeInfiniOpsTensor(
            ids.get(), shape, ::infini::rt::DataType::kInt64, context));
    }
    auto cacheView = makeInfiniOpsTensor(cache.get(), {tableLen, headDim},
                                         toInfiniOpsDataType(dtype), context);
    auto outputView = infiniops::toInfiniOpsTensor(output, context);
    builder.plan.steps.push_back(
        {[context, src = input.get(), dst = output.get()](const Handle &) {
             context->copyBlob(dst, src);
         },
         true, "RoPE input copy"});
    builder.emit("RotaryEmbedding", convertedPos ? *convertedPos : posView,
                 outputView, std::optional<TensorView>{}, cacheView,
                 int64_t(headDim), true, int64_t{0}, false);
}

bool lower(const Operator &node, const RuntimeObj *runtime, Builder &builder) {
    if (const auto op = dynamic_cast<const InfiniOpObj *>(node.get())) {
        generic(*op, runtime, builder);
        return true;
    }
    const auto type = node->getOpType();
    const auto input = [&](size_t i = 0) {
        return view(node->getInputs(i), runtime);
    };
    const auto output = [&] { return view(node->getOutput(), runtime); };
    if (type == OpType::Reshape || type == OpType::Flatten ||
        type == OpType::Identity || type == OpType::Squeeze ||
        type == OpType::Unsqueeze) {
        auto *src = node->getInputs(0).get();
        auto *dst = node->getOutput().get();
        builder.plan.steps.push_back({[runtime, src, dst](const Handle &) {
                                          runtime->copyBlob(dst, src);
                                      },
                                      true, "Copy"});
        return true;
    }
    if (type == OpType::MatMul) {
        const auto op = as<MatmulObj>(node);
        IT_ASSERT(op->getAct() == ActType::None,
                  "Fused Matmul activation is unsupported");
        builder.emit("Matmul", transposed(input(0), op->getTransA()),
                     transposed(input(1), op->getTransB()), output());
        if (op->getBias())
            builder.emit("Add", output(),
                         toInfiniOpsBroadcastTensor(op->getBias(),
                                                    op->getOutput()->getDims(),
                                                    runtime),
                         1.0, output());
        return true;
    }
    if (type == OpType::Conv || type == OpType::Conv3d) {
        std::vector<int64_t> stride, pad, dilation;
        const auto conv = as<ConvBaseObj>(node);
        const auto groups = conv->getNumGroups();
        const auto activation = conv->getAct();
        if (type == OpType::Conv) {
            const auto op = as<ConvObj>(node);
            const auto [ph, pw, sh, sw, dh, dw] = op->getPadStrideDilation();
            stride = {sh, sw};
            pad = {ph, pw};
            dilation = {dh, dw};
        } else {
            const auto op = as<Conv3dObj>(node);
            const auto [pd, ph, pw, sd, sh, sw, dd, dh, dw] =
                op->getPadStrideDilation();
            stride = {sd, sh, sw};
            pad = {pd, ph, pw};
            dilation = {dd, dh, dw};
        }
        // The default ATen CPU SDK exports rank-specific convolutions.
        const auto cpuOp = type == OpType::Conv ? "ThnnConv2d" : "SlowConv3d";
        const auto useCpu =
            input(0).device().type() == ::infini::rt::Device::Type::kCpu &&
            Registry::instance().contains(cpuOp);
        const auto x =
            convolutionInput(builder, runtime, conv, pad, dilation, useCpu);
        if (useCpu) {
            cpuConvolution(builder, runtime, node, x, cpuOp, groups, stride,
                           pad, dilation);
        } else {
            builder.emit("Convolution", x, input(1),
                         std::optional<TensorView>{}, stride, pad, dilation,
                         false, std::vector<int64_t>(stride.size(), 0),
                         int64_t(groups), output());
        }
        if (activation == ActType::Relu)
            builder.emit("Relu", output(), output());
        else if (activation == ActType::Sigmoid)
            builder.emit("Sigmoid", output(), output());
        else
            IT_ASSERT(activation == ActType::None,
                      "Unsupported Conv activation");
        return true;
    }
    if (type == OpType::RoPE) {
        // Position IDs may be produced by an earlier node. Resolve them at
        // this step, after its producers have executed, never during prepare.
        WRef<OperatorObj> weak = node;
        builder.plan.steps.push_back(
            {[weak, runtime](const Handle &handle) {
                 auto live = weak.lock();
                 IT_ASSERT(live != nullptr, "Prepared graph was destroyed");
                 const auto *infini =
                     dynamic_cast<const InfiniRuntimeObj *>(runtime);
                 IT_ASSERT(infini != nullptr);
                 infini->sync();
                 Builder late([infini](size_t bytes) {
                     return infini->acquireWorkspace(bytes);
                 });
                 try {
                     lowerRope(live, runtime, late);
                     late.finalize();
                     late.plan.run(handle);
                     infini->sync();
                 } catch (...) {
                     try {
                         infini->sync();
                     } catch (...) {
                     }
                     throw;
                 }
             },
             false, "RoPE"});
        return true;
    }
    if (type == OpType::RMSNorm) {
        auto weight = node->getInputs(1);
        builder.emit("RmsNorm", input(0),
                     contiguousView(weight, runtime, {weight->size()}), 1e-6f,
                     output());
        return true;
    }
    if (type == OpType::Softmax) {
        const auto op = as<SoftmaxObj>(node);
        builder.emit("Softmax", input(), int64_t(op->getAxis()),
                     std::optional<DataType>{}, output());
        return true;
    }
    if (type == OpType::Concat) {
        const auto op = as<ConcatObj>(node);
        std::vector<TensorView> tensors;
        for (const auto &t : op->getInputs())
            tensors.push_back(view(t, runtime));
        builder.emit("Cat", tensors, int64_t(op->getDim()), output());
        return true;
    }
    if (type == OpType::ReduceMean) {
        const auto op = as<ReduceMeanObj>(node);
        const auto dims = op->getAxes();
        std::vector<int64_t> axes(dims.begin(), dims.end());
        builder.emit("Mean", input(), std::optional<std::vector<int64_t>>{axes},
                     op->getKeepDims(), std::optional<DataType>{}, output());
        return true;
    }
    if (type == OpType::BatchNormalization) {
        const auto op = as<BatchNormObj>(node);
        IT_ASSERT(!op->getTrainingMode(), "Training BatchNorm is unsupported");
        const Shape saved{0};
        builder.emit(
            "NativeBatchNorm", input(0), std::optional<TensorView>{input(3)},
            std::optional<TensorView>{input(4)},
            std::optional<TensorView>{input(1)},
            std::optional<TensorView>{input(2)}, false,
            double(op->getMomentum()), double(op->getEps()), output(),
            temporary(builder, runtime, saved, ::infini::DataType::Float32),
            temporary(builder, runtime, saved, ::infini::DataType::Float32));
        return true;
    }
    if (type == OpType::MaxPool || type == OpType::AveragePool) {
        const auto op = as<PoolingObj>(node);
        const auto [ph, pw, sh, sw, dh, dw] = op->getPadStrideDilation();
        const bool oneD = node->getInputs(0)->getRank() == 3;
        const auto spatial = [&](int h, int w, int neutral = 1) {
            return std::vector<int64_t>{oneD ? neutral : h, w};
        };
        const auto poolView = [&](const Tensor &t) {
            if (!oneD)
                return view(t, runtime);
            auto dims = t->getDims();
            dims.insert(dims.begin() + 2, 1); // NCL -> NC1L
            return contiguousView(t, runtime,
                                  TensorView::Shape(dims.begin(), dims.end()));
        };
        auto src = poolView(node->getInputs(0)),
             dst = poolView(node->getOutput());
        const auto kernel = spatial(op->getKh(), op->getKw()),
                   stride = spatial(sh, sw), padding = spatial(ph, pw, 0);
        if (type == OpType::MaxPool)
            builder.emit("MaxPool2d", src, kernel, stride, padding,
                         spatial(dh, dw), op->getCeilMode() != 0, dst);
        else {
            IT_ASSERT((oneD || dh == 1) && dw == 1,
                      "AvgPool dilation is unsupported");
            builder.emit("AvgPool2d", src, kernel, stride, padding,
                         op->getCeilMode() != 0, true, std::optional<int64_t>{},
                         dst);
        }
        return true;
    }
    if (type == OpType::Transpose) {
        auto src = input();
        TensorView::Shape dims;
        TensorView::Strides strides;
        for (int axis : as<TransposeObj>(node)->getPermute()) {
            dims.push_back(src.size(axis));
            strides.push_back(src.stride(axis));
        }
        materialize(builder,
                    {src.data(), dims, src.dtype(), src.device(), strides},
                    output());
        return true;
    }
    if (type == OpType::Expand) {
        materialize(builder,
                    toInfiniOpsBroadcastTensor(node->getInputs(0),
                                               node->getOutput()->getDims(),
                                               runtime),
                    output());
        return true;
    }
    if (type == OpType::Slice) {
        const auto op = as<SliceObj>(node);
        const auto starts = op->getStarts(), steps = op->getSteps();
        const auto dims = op->getOutput()->getDims(),
                   strides = op->getInputs(0)->getStride();
        IT_ASSERT(starts.size() == dims.size() && steps.size() == dims.size());
        size_t offset = 0;
        TensorView::Shape shape;
        TensorView::Strides viewStrides;
        for (size_t i = 0; i < dims.size(); ++i) {
            IT_ASSERT(starts[i] >= 0 && steps[i] > 0,
                      "Negative Slice steps are unsupported");
            offset += size_t(starts[i]) * strides[i];
            shape.push_back(dims[i]);
            viewStrides.push_back(size_t(strides[i]) * steps[i]);
        }
        auto ptr = op->getInputs(0)->getRawDataPtr<uint8_t *>() +
                   offset * op->getDType().getSize();
        TensorView sliced{ptr, shape, toInfiniOpsDataType(op->getDType()),
                          toInfiniOpsDevice(runtime), viewStrides};
        materialize(builder, sliced, output());
        return true;
    }
    if (type == OpType::Clip) {
        const auto op = as<ClipObj>(node);
        builder.emit(
            "Clip", input(),
            op->getMin() ? std::optional<double>{*op->getMin()} : std::nullopt,
            op->getMax() ? std::optional<double>{*op->getMax()} : std::nullopt,
            output());
        return true;
    }
    if (type == OpType::HardSigmoid) {
        const auto op = as<HardSigmoidObj>(node);
        const auto temp = temporary(builder, runtime,
                                    op->getOutput()->getDims(), op->getDType());
        builder.emit("Mul", input(),
                     scalar(builder, runtime, op->getDType(), op->getAlpha()),
                     temp);
        builder.emit("Add", temp,
                     scalar(builder, runtime, op->getDType(), op->getBeta()),
                     1.0, temp);
        builder.emit("Clip", temp, std::optional<double>{0},
                     std::optional<double>{1}, output());
        return true;
    }
    if (type == OpType::Gelu) {
        builder.emit("Gelu", input(), std::string("none"), output());
        return true;
    }
    if (type == OpType::Add || type == OpType::Mul) {
        const auto dims = node->getOutput()->getDims();
        builder.emit(
            type == OpType::Add ? "Add" : "Mul",
            toInfiniOpsBroadcastTensor(node->getInputs(0), dims, runtime),
            toInfiniOpsBroadcastTensor(node->getInputs(1), dims, runtime),
            output());
        return true;
    }
    if (type == OpType::Cast) {
        // CastObj already resolved the conversion into the output dtype.
        builder.emit("Cast", input(), output());
        return true;
    }
    if (type == OpType::Log) {
        const auto base = as<LogObj>(node)->getType();
        IT_ASSERT(base == LogObj::LogE || base == LogObj::Log2 ||
                  base == LogObj::Log10);
        builder.emit(base == LogObj::Log2    ? "Log2"
                     : base == LogObj::Log10 ? "Log10"
                                             : "Log",
                     input(), output());
        return true;
    }
    // A matching SDK signature alone does not establish IR semantics.
    static const std::unordered_set<OpType::underlying_t> direct{
        OpType::Abs,        OpType::Acos,  OpType::Acosh,
        OpType::Asin,       OpType::Asinh, OpType::Atan,
        OpType::Atanh,      OpType::Ceil,  OpType::Cos,
        OpType::Cosh,       OpType::Erf,   OpType::Exp,
        OpType::Floor,      OpType::Neg,   OpType::Relu,
        OpType::Silu,       OpType::Round, OpType::Sigmoid,
        OpType::Sin,        OpType::Sinh,  OpType::Sqrt,
        OpType::Tan,        OpType::Tanh,  OpType::Div,
        OpType::Pow,        OpType::Sub,   OpType::Equal,
        OpType::Greater,    OpType::Less,  OpType::GreaterOrEqual,
        OpType::LessOrEqual};
    const auto name = std::string(type.toString());
    if (direct.count(type.underlying()) &&
        Registry::instance().simple(name, node->getInputs().size(),
                                    node->getOutputs().size())) {
        Values values;
        for (const auto &t : node->getInputs())
            values.push_back(view(t, runtime));
        values.push_back(output());
        builder.emit(name, values);
        return true;
    }
    return false;
}
} // namespace
std::shared_ptr<PreparedGraph> prepareGraph(const Graph &graph,
                                            const RuntimeObj *runtime,
                                            MemoryAllocator allocate) {
    if (!allocate)
        allocate = [runtime](size_t bytes) {
            const auto *infini =
                dynamic_cast<const InfiniRuntimeObj *>(runtime);
            IT_ASSERT(infini != nullptr,
                      "Prepared execution requires an Infini runtime");
            return infini->acquireWorkspace(bytes);
        };
    const auto lowerAll = [&](Builder &builder) {
        for (const auto &op : graph->getOperators()) {
            builder.beginNode();
            if (lower(op, runtime, builder))
                continue;
            const auto attrs = KernelAttrs{ExecutionProvider::Infini,
                                           op->getOpType().underlying()};
            auto *kernel = KernelRegistry::getInstance().getKernel(attrs);
            WRef<OperatorObj> weak = op;
            builder.plan.steps.push_back(
                {[kernel, weak, runtime](const Handle &) {
                     auto live = weak.lock();
                     IT_ASSERT(live != nullptr, "Prepared graph was destroyed");
                     kernel->compute(live, runtime);
                 },
                 kernel->captureSafe(), op->getOpType().toString()});
        }
    };
    // Layout pass only: no provider is constructed or invoked, no constant is
    // uploaded, and no device memory is allocated. This fixes all helper
    // addresses before descriptors can borrow them in the real pass.
    size_t temporaryBytes;
    {
        Builder layout(allocate, 0, true);
        lowerAll(layout);
        temporaryBytes = layout.temporaryPeak();
    }
    Builder builder(std::move(allocate), temporaryBytes);
    lowerAll(builder);
    builder.finalize();
    auto prepared = std::make_shared<PreparedGraph>();
    prepared->owner = graph;
    prepared->graphId = graph->getCaptureStateId();
    prepared->generation = graph->getCaptureGeneration();
    prepared->plan = std::move(builder.plan);
    return prepared;
}
} // namespace infini::infiniops
