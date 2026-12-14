#pragma once

#include "dl_base_elemwise.hpp"
#include "dl_module_base.hpp"
#include <string>
#include <vector>

namespace dl {
namespace module {

template <typename BaseOp>
class Elementwise : public Module {
private:
    BaseOp m_exec;

public:
    Elementwise(const char *name = NULL,
                module_inplace_t inplace = MODULE_NON_INPLACE,
                quant_type_t quant_type = QUANT_TYPE_NONE);

    ~Elementwise() override;

    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes) override;

    void forward(ModelContext *context, runtime_mode_t mode = RUNTIME_MODE_AUTO) override;

    void print() override;

    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name);
};

// https://onnx.ai/onnx/operators/onnx__Add.html
using Add = Elementwise<base::Add>;
// https://onnx.ai/onnx/operators/onnx__Sub.html
using Sub = Elementwise<base::Sub>;
// https://onnx.ai/onnx/operators/onnx__Mul.html
using Mul = Elementwise<base::Mul>;
// https://onnx.ai/onnx/operators/onnx__Div.html
using Div = Elementwise<base::Div>;
// https://onnx.ai/onnx/operators/onnx__Pow.html
using Pow = Elementwise<base::Pow>;
// https://onnx.ai/onnx/operators/onnx__Mod.html
using Mod = Elementwise<base::Mod>;
// https://onnx.ai/onnx/operators/onnx__Equal.html
using Equal = Elementwise<base::Equal>;
// https://onnx.ai/onnx/operators/onnx__Greater.html
using Greater = Elementwise<base::Greater>;
// https://onnx.ai/onnx/operators/onnx__GreaterOrEqual.html
using GreaterOrEqual = Elementwise<base::GreaterOrEqual>;
// https://onnx.ai/onnx/operators/onnx__Less.html
using Less = Elementwise<base::Less>;
// https://onnx.ai/onnx/operators/onnx__LessOrEqual.html
using LessOrEqual = Elementwise<base::LessOrEqual>;
// https://onnx.ai/onnx/operators/onnx__And.html
using And = Elementwise<base::And>;
// https://onnx.ai/onnx/operators/onnx__Or.html
using Or = Elementwise<base::Or>;
// https://onnx.ai/onnx/operators/onnx__Xor.html
using Xor = Elementwise<base::Xor>;
// https://onnx.ai/onnx/operators/onnx__Min.html
using Min = Elementwise<base::Min>;
// https://onnx.ai/onnx/operators/onnx__Max.html
using Max = Elementwise<base::Max>;

} // namespace module
} // namespace dl
