#pragma once

#include "dl_base_reduce.hpp"
#include "dl_module_base.hpp"
#include <string>
#include <vector>

namespace dl {
namespace module {

template <typename BaseOp>
class Reduce : public Module {
private:
    BaseOp m_exec; /*!< Base layer Reduce executor. */

public:
    Reduce(int keepdims = 1,
           int noop_with_empty_axes = 0,
           std::vector<int> axes = {},
           const char *name = NULL,
           module_inplace_t inplace = MODULE_NON_INPLACE,
           quant_type_t quant_type = QUANT_TYPE_NONE);

    ~Reduce() override;

    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes) override;

    void forward(ModelContext *context, runtime_mode_t mode = RUNTIME_MODE_AUTO) override;

    void print() override;

    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name);
};

// https://onnx.ai/onnx/operators/onnx__ReduceSum.html
using ReduceSum = Reduce<base::ReduceSum>;
// https://onnx.ai/onnx/operators/onnx__ReduceMean.html
using ReduceMean = Reduce<base::ReduceMean>;
// https://onnx.ai/onnx/operators/onnx__ReduceMax.html
using ReduceMax = Reduce<base::ReduceMax>;
// https://onnx.ai/onnx/operators/onnx__ReduceMin.html
using ReduceMin = Reduce<base::ReduceMin>;
// https://onnx.ai/onnx/operators/onnx__ReduceL1.html
using ReduceL1 = Reduce<base::ReduceL1>;
// https://onnx.ai/onnx/operators/onnx__ReduceL2.html
using ReduceL2 = Reduce<base::ReduceL2>;
// https://onnx.ai/onnx/operators/onnx__ReduceSumSquare.html
using ReduceSumSquare = Reduce<base::ReduceSumSquare>;
// https://onnx.ai/onnx/operators/onnx__ReduceProd.html
using ReduceProd = Reduce<base::ReduceProd>;
// https://onnx.ai/onnx/operators/onnx__ReduceLogSum.html
using ReduceLogSum = Reduce<base::ReduceLogSum>;
// https://onnx.ai/onnx/operators/onnx__ReduceLogSumExp.html
using ReduceLogSumExp = Reduce<base::ReduceLogSumExp>;

} // namespace module
} // namespace dl
