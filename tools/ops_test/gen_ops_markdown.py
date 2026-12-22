import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

import toml
from tabulate import tabulate

_ESPDL_DIR = Path(__file__).resolve().parents[2] / "esp-dl"
if str(_ESPDL_DIR) not in sys.path:
    sys.path.insert(0, str(_ESPDL_DIR))

from spec.rules.elemwise import OP_TYPES as _ELEMWISE_OP_TYPES  # noqa: E402
from spec.rules.reduce import OP_TYPES as _REDUCE_OP_TYPES  # noqa: E402

_ELEMWISE_OPS = frozenset(_ELEMWISE_OP_TYPES)
_REDUCE_OPS = frozenset(_REDUCE_OP_TYPES)


def camel_to_snake(name):
    if name in _ELEMWISE_OPS:
        return "elemwise"
    if name in _REDUCE_OPS:
        return "reduce"
    if name == "PRelu":
        return "prelu"
    if name == "MatMul":
        return "matmul"
    if name == "ConvTranspose":
        return "insert_zeros"
    if name in ("Gelu", "LUT"):
        return "lut"
    if name in ("QuantizeLinear", "DequantizeLinear", "RequantizeLinear"):
        return "requantize_linear"

    s1 = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub("([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def create_md(config_file, output_path):
    op_test_config = toml.load(config_file)["ops_test"]

    data = []
    yes_icon = "&#10004;"
    no_icon = "&#10006;"
    onnx_link = "[(ONNX)](https://onnx.ai/onnx/operators/onnx__##.html)"
    espdl_link = "[(ESP-DL)](esp-dl/dl/module/include/dl_module_##.hpp)"

    # ESP-DL operators that have no page in the ONNX standard operator set
    # (onnx.ai returns 404 for them, e.g. InverseSigmoid) get no ONNX link.
    non_onnx_ops = {"InverseSigmoid"}

    for op_type in op_test_config:
        if op_type == "class_package" or op_type == "Requantize":
            continue
        quant_types = set(op_test_config[op_type].get("quant_type", []))
        restrictions = op_test_config[op_type].get("restrictions", "")

        onnx_op_link = (
            "" if op_type in non_onnx_ops else onnx_link.replace("##", op_type)
        )
        espdl_op_link = espdl_link.replace("##", camel_to_snake(op_type))

        item = [op_type + espdl_op_link + onnx_op_link]
        if "int8" in quant_types or "w8a8" in quant_types:
            item.append(yes_icon)
        else:
            item.append(no_icon)

        if "int16" in quant_types or "w16a16" in quant_types:
            item.append(yes_icon)
        else:
            item.append(no_icon)

        if "w8a16" in quant_types:
            item.append(yes_icon)
        else:
            item.append(no_icon)

        if "float32" in quant_types or "none" in quant_types:
            item.append(yes_icon)
        else:
            item.append(no_icon)

        item.append(restrictions)
        data.append(item)

    sorted_op_list = sorted(data, key=lambda x: x[0].lower())
    sorted_op_list = [
        ["Operator", "int8", "int16", "w8a16", "float32", "Restrictions"]
    ] + sorted_op_list
    markdown_table = tabulate(sorted_op_list, headers="firstrow", tablefmt="github")

    content = """# Operator Support State

| Supported Targets | ESP32 | ESP32-C2 | ESP32-C3 | ESP32-C5 | ESP32-C6 | ESP32-S2 | ESP32-S3 | ESP32-P4 | ESP32-S31 |
| ----------------- | ----- | -------- | -------- | -------- | -------- | -------- | -------- | -------- | -------- |

## Quantization Strategy

The quantization type of all operators is symmetric quantization. Now ESP-DL supports both 8-bit(w8a8), 16-bit(w16a16) and w8a16 mixed quantization.

Currently supported targets can be divided into three categories:

1. **ESP32 / ESP32-C2 / ESP32-C3 / ESP32-C5 / ESP32-C6 / ESP32-S2** — no PIE instructions. All operators are implemented in C, which is significantly slower compared to PIE-accelerated targets. Rounding strategy: [rounding half up](https://simple.wikipedia.org/wiki/Rounding#Round_half_up).

2. **ESP32-S3** — PIE V1 instructions. Rounding strategy: [rounding half up](https://simple.wikipedia.org/wiki/Rounding#Round_half_up).

3. **ESP32-P4 / ESP32-S31** — PIE V2 instructions. Rounding strategy: [rounding half to even](https://simple.wikipedia.org/wiki/Rounding#Round_half_to_even).

## Support Operators

The ESP-DL operator interface is aligned with ONNX. The opset 18 is recommended to export ONNX.
Currently, the following {op_num} operators have been implemented and tested. Some operators do not implement all functionalities and attributes. Please refer to the restrictions of each operator or [test cases]({config_file}) for details.

Most operators maintain the same input/output data layout as ONNX or PyTorch. However, to fully leverage instruction-level acceleration, certain operators such as Conv, GlobalAveragePool, AveragePool, MaxPool, and Resize adopt NHWC or NWC data layouts for their inputs/outputs.
"""

    current_time = datetime.now()
    formatted_time = current_time.strftime("%Y-%m-%d %H:%M:%S")

    content = (
        content.format(
            op_num=len(data), config_file="./tools/ops_test/config/op_cfg.toml"
        )
        + markdown_table
        + f"\n\nGeneration Time: {formatted_time}"
    )
    filename = "operator_support_state.md"

    with open(Path(output_path) / filename, "w") as f:
        f.write(content)
    print("Generate file:", str(Path(output_path) / filename))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument(
        "-c",
        "--config",
        default="./config/op_cfg.toml",
        type=str,
        help="Config (*.toml).",
    )
    parser.add_argument(
        "-o",
        "--output-path",
        type=str,
        default="../../",
        help="Output Path.",
    )

    args = parser.parse_args()
    create_md(args.config, args.output_path)
