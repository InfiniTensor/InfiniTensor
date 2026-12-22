#include "core/graph.h"
#include "core/infini_runtime.h"
#include "operators/conv.h"
#include "operators/expand.h"
#include "operators/infini_op.h"
#include "operators/pooling.h"
#include "operators/reshape.h"
#include "operators/rms_norm.h"
#include "operators/rope.h"
#include "operators/slice.h"
#include "operators/transpose.h"
#include "operators/unary.h"
#include "test.h"
#include "test_infini_aten.h"
#include <cmath>
#include <limits>
#include <map>
#include <numeric>

namespace infini {
namespace {
using Bindings = std::map<std::string, TensorVec>;
Ref<InfiniRuntimeObj> runtime() {
    initializeTestAtenProviders();
    return make_ref<InfiniRuntimeObj>(
        string(::infini::rt::Device::StringFromType(
            ::infini::rt::runtime_device_type())));
}
TEST(GeneratedInfiniOpsTest, StridedMaskViews) {
    auto rt = runtime();
    auto g = make_ref<GraphObj>(rt);
    auto x = g->addTensor({2, 3}, DataType::Bool);
    x->setInput();
    auto t = g->addOp<TransposeObj>(x, nullptr, Shape{1, 0})->getOutput();
    auto e = g->addOp<ExpandObj>(t, nullptr, Shape{2, 3, 2})->getOutput();
    auto y =
        g->addOp<SliceObj>(e, nullptr, Shape{0}, Shape{3}, Shape{1}, Shape{2})
            ->getOutput();
    g->dataMalloc();
    const uint8_t mask[] = {1, 0, 1, 0, 1, 1};
    x->copyin(mask, sizeof(mask));
    rt->run(g);
    vector<uint8_t> result(y->getBytes());
    y->copyout(result.data(), result.size());
    EXPECT_EQ(result, (vector<uint8_t>{1, 0, 1, 1, 1, 0, 1, 1}));
}
TEST(GeneratedInfiniOpsTest, GenericNodeClonePreservesBindings) {
    auto rt = runtime();
    auto graph = make_ref<GraphObj>(rt);
    auto x = graph->addTensor({2, 4}, DataType::Float32);
    auto w = graph->addTensor({4}, DataType::Float32);
    auto y = graph->addTensor({2, 4}, DataType::Float32);
    x->setInput();
    w->setWeight();
    y->setOutput();
    auto op = graph->addOp<InfiniOpObj>(
        "Add", Bindings{{"input", {x}}, {"other", {w}}},
        Bindings{{"out", {y}}});
    EXPECT_GE(rt->getPerfTime(graph), 0.);
    EXPECT_FALSE(x->hasData());
    EXPECT_FALSE(w->hasData());
    EXPECT_FALSE(y->hasData());
    graph->dataMalloc();
    x->copyin(vector<float>(8, 2));
    w->copyin(vector<float>(4, 1));
    rt->run(graph);
    EXPECT_EQ(y->copyout<float>(), vector<float>(8, 3));
    auto clone = op->clone({x, w}, {y});
    EXPECT_EQ(clone->getOpType(), OpType::InfiniOp);
    EXPECT_EQ(clone->getInputs(), op->getInputs());
    EXPECT_EQ(clone->getOutputs(), op->getOutputs());
    auto fp16 = graph->addTensor({2, 4}, DataType::Float16);
    EXPECT_FALSE(op->getOpPerfKey() ==
                 op->clone({x, w}, {fp16})->getOpPerfKey());
    auto invalid = make_ref<GraphObj>(rt);
    auto a = invalid->addTensor({2}, DataType::Float32);
    auto b = invalid->addTensor({2}, DataType::Float32);
    auto c = invalid->addTensor({2}, DataType::Float32);
    invalid->addOp<InfiniOpObj>("Add", Bindings{{"input", {a}}, {"out", {b}}},
                                Bindings{{"other", {c}}});
    invalid->dataMalloc();
    EXPECT_THROW(rt->run(invalid), std::exception);
}
TEST(GeneratedInfiniOpsTest,
     GenericShapesAreExplicitAndValidationIsRecoverable) {
    auto rt = runtime();
    auto graph = make_ref<GraphObj>(rt);
    auto x = graph->addTensor({2, 4}, DataType::Float32);
    auto w = graph->addTensor({4}, DataType::Float32);
    auto y = graph->addTensor({2, 4}, DataType::Float32);
    auto op = graph->addOp<InfiniOpObj>(
        "Add", Bindings{{"input", {x}}, {"other", {w}}},
        Bindings{{"out", {y}}});
    x->setShape({3, 4});
    EXPECT_THROW(graph->shape_infer(), std::exception);
    op->setOutputShapes({{3, 4}});
    graph->shape_infer();
    EXPECT_EQ(y->getDims(), (Shape{3, 4}));
    EXPECT_THROW(op->setOutputShapes({}), std::exception);
}
TEST(GeneratedInfiniOpsTest, ExplicitShapesFollowIntermediateInputs) {
    auto rt = runtime();
    auto graph = make_ref<GraphObj>(rt);
    auto x = graph->addTensor({1, 4}, DataType::Float32);
    auto w = graph->addTensor({4}, DataType::Float32);
    auto intermediate = graph->addOp<IdentityObj>(x, nullptr)->getOutput();
    auto y = graph->addTensor({1, 4}, DataType::Float32);
    auto op = graph->addOp<InfiniOpObj>(
        "Add", Bindings{{"input", {intermediate}}, {"other", {w}}},
        Bindings{{"out", {y}}});
    for (int batch : {3, 1}) {
        x->setShape({batch, 4});
        op->setOutputShapes({{batch, 4}});
        graph->shape_infer();
        EXPECT_EQ(y->getDims(), (Shape{batch, 4}));
    }
}
TEST(GeneratedInfiniOpsTest, RopeReadsPositionsAfterProducerOnEveryRun) {
#if !INFINITENSOR_TEST_HAS_ATEN
    const auto device = ::infini::rt::runtime_device_type();
    if (device != ::infini::rt::Device::Type::kNvidia &&
        device != ::infini::rt::Device::Type::kCambricon)
        GTEST_SKIP() << "Requires native NVIDIA, Cambricon or ATen";
#endif
    auto rt = runtime();
    for (auto positionType : {DataType::Int64, DataType::Int32}) {
        auto graph = make_ref<GraphObj>(rt);
        auto positions = graph->addTensor({1, 2}, positionType);
        auto x = graph->addTensor({1, 2, 128}, DataType::Float32);
        positions->setInput();
        x->setInput();
        auto produced =
            graph->addOp<IdentityObj>(positions, nullptr)->getOutput();
        auto y = graph->addOp<RoPEObj>(produced, x, nullptr)->getOutput();
        y->setOutput();
        graph->dataMalloc();
        vector<float> values(256);
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = (int(i % 23) - 11) / 16.f;
        x->copyin(values);
        for (int64_t position : {3, 7, 1}) {
            if (positionType == DataType::Int64)
                positions->copyin(vector<int64_t>{position, position + 1});
            else
                positions->copyin(
                    vector<int32_t>{int32_t(position), int32_t(position + 1)});
            if (position == 3) {
                // Only the producer can supply valid positions on a cold query.
                if (positionType == DataType::Int64)
                    produced->copyin(vector<int64_t>{-1, -1});
                else
                    produced->copyin(vector<int32_t>{-1, -1});
                EXPECT_GE(rt->getPerfTime(graph), 0.);
            }
            rt->run(graph);
            auto result = y->copyout<float>();
            EXPECT_EQ(x->copyout<float>(), values);
            for (int token = 0; token < 2; ++token) {
                for (int feature = 0; feature < 64; ++feature) {
                    const float angle =
                        (position + token) *
                        std::pow(10000.0f, -2.0f * feature / 128.0f);
                    EXPECT_NEAR(result[token * 128 + feature],
                                values[token * 128 + feature] *
                                        std::cos(angle) -
                                    values[token * 128 + feature + 64] *
                                        std::sin(angle),
                                1e-5);
                    EXPECT_NEAR(
                        result[token * 128 + feature + 64],
                        values[token * 128 + feature + 64] * std::cos(angle) +
                            values[token * 128 + feature] * std::sin(angle),
                        1e-5);
                }
            }
        }
        EXPECT_THROW(rt->runWithGraph(graph), std::exception);
        rt->run(graph);
    }
}
#if INFINITENSOR_TEST_HAS_ATEN
TEST(GeneratedInfiniOpsTest, CpuConvolutionAcrossSpatialRanks) {
    auto rt = runtime();
    if (rt->getInfiniDevice().type() != ::infini::rt::Device::Type::kCpu)
        GTEST_SKIP() << "ATen CPU convolution";
    for (int rank : {4, 5}) {
        for (int groups : {1, 2}) {
            auto g = make_ref<GraphObj>(rt);
            Shape shape(rank, 2);
            shape[0] = groups;
            shape[1] = 1;
            auto w = g->addTensor(shape, DataType::Float32);
            shape[0] = 1;
            shape[1] = groups;
            const int dilation = groups == 1 ? 1 : 2;
            shape.back() = dilation == 1 ? 3 : 6;
            auto x = g->addTensor(shape, DataType::Float32);
            w->setWeight();
            x->setInput();
            auto y = rank == 4
                         ? g->addOp<ConvObj>(x, w, nullptr, 0, 0, 1, dilation,
                                             1, dilation)
                               ->getOutput()
                         : g->addOp<Conv3dObj>(x, w, nullptr, 0, 0, 0, 1, 1,
                                               dilation, 1, 1, dilation)
                               ->getOutput();
            g->dataMalloc();
            w->copyin(vector<float>(w->size(), 1));
            vector<float> values(x->size());
            std::iota(values.begin(), values.end(), 1.f);
            // Odd columns are never sampled at stride = dilation = 2.
            if (dilation == 2)
                for (size_t i = 1; i < values.size(); i += 2)
                    values[i] = i % 4 == 1
                                    ? std::numeric_limits<float>::quiet_NaN()
                                    : std::numeric_limits<float>::infinity();
            x->copyin(values);
            rt->run(g);
            if (groups == 1)
                EXPECT_EQ(y->copyout<float>(), rank == 4
                                                   ? vector<float>({12, 16})
                                                   : vector<float>({48, 56}));
            else
                EXPECT_EQ(y->copyout<float>(),
                          rank == 4 ? vector<float>({20, 28, 68, 76})
                                    : vector<float>({88, 104, 280, 296}));
        }
        // SAME_UPPER with an effective 5-wide kernel needs pads (1, 2).
        auto g = make_ref<GraphObj>(rt);
        Shape dims(rank, 8), kernel(rank, 3), expected(rank, 4);
        dims[0] = expected[0] = kernel[1] = 1;
        dims[1] = expected[1] = kernel[0] = 2;
        auto x = g->addTensor(dims, DataType::Float32);
        auto w = g->addTensor(kernel, DataType::Float32);
        x->setInput();
        w->setWeight();
        const auto same = ConvObj::PaddingMode::Same;
        auto y = rank == 4 ? g->addOp<ConvObj>(x, w, nullptr, same, 2, 2, 2, 2)
                                 ->getOutput()
                           : g->addOp<Conv3dObj>(x, w, nullptr, same, 2, 2, 2,
                                                 2, 2, 2)
                                 ->getOutput();
        ASSERT_EQ(y->getDims(), expected);
        g->dataMalloc();
        w->copyin(vector<float>(w->size(), 1));
        vector<float> values(x->size());
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = i % 8 + 1;
        x->copyin(values);
        rt->run(g);
        const auto result = y->copyout<float>();
        const int widthSum[] = {6, 12, 18, 14};
        const int taps[] = {2, 3, 3, 2};
        for (size_t i = 0; i < result.size(); ++i)
            EXPECT_EQ(result[i], widthSum[i % 4] * taps[i / 4 % 4] *
                                     (rank == 5 ? taps[i / 16 % 4] : 1));
    }
}
TEST(GeneratedInfiniOpsTest, LogBasesAndSpatialViews) {
    auto rt = runtime();
    auto g = make_ref<GraphObj>(rt);
    auto x = g->addTensor({1, 2, 4}, DataType::Float32);
    auto w = g->addTensor({1, 2}, DataType::Float32);
    x->setInput();
    w->setWeight();
    auto pooled = g->addOp<MaxPoolObj>(x, nullptr, 2, 2, 1, 1, 0, 0, 2, 2, 0)
                      ->getOutput();
    auto norm = g->addOp<RMSNormObj>(pooled, w, nullptr)->getOutput();
    auto logs = TensorVec{};
    for (auto base : {LogObj::LogE, LogObj::Log2, LogObj::Log10}) {
        logs.push_back(g->addOp<LogObj>(pooled, nullptr, base)->getOutput());
        logs.back()->setOutput();
    }
    norm->setOutput();
    g->dataMalloc();
    x->copyin(vector<float>{1, 8, 4, 6, 3, 4, 1, 2});
    w->copyin(vector<float>{1, 1});
    rt->run(g);
    EXPECT_NEAR(norm->copyout<float>()[0], 8 / std::sqrt(50.f), 1e-5);
    EXPECT_NEAR(logs[0]->copyout<float>()[0], std::log(8.f), 1e-5);
    EXPECT_NEAR(logs[1]->copyout<float>()[0], 3.f, 1e-5);
    EXPECT_NEAR(logs[2]->copyout<float>()[0], std::log10(8.f), 1e-5);
}
TEST(GeneratedInfiniOpsTest, PoolingSpatialChangesAndCeilBoundary) {
    auto rt = runtime();
    auto graph = make_ref<GraphObj>(rt);
    auto x = graph->addTensor({1, 1, 2, 2}, DataType::Float32);
    auto y = graph->addOp<MaxPoolObj>(x, nullptr, 1, 1, 1, 1, 0, 0, 2, 2, 1)
                 ->getOutput();
    for (int size : {2, 8, 4, 2}) {
        x->setShape({1, 1, size, size});
        graph->shape_infer();
        graph->dataMalloc();
        vector<float> input(size * size), expected;
        for (int i = 0; i < size * size; ++i)
            input[i] = i;
        for (int row = 0; row < size; row += 2)
            for (int col = 0; col < size; col += 2)
                expected.push_back(input[row * size + col]);
        x->copyin(input);
        rt->run(graph);
        EXPECT_EQ(y->copyout<float>(), expected);
    }
}

#endif
} // namespace
} // namespace infini
