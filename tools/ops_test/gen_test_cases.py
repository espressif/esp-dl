# -*- coding: utf-8 -*-

import argparse
import hashlib
import importlib
import math
import os
import random
import re
import sys
from typing import (
    Iterable,
)

import numpy as np
import onnx
import toml
import torch
from esp_ppq import QuantizationSettingFactory
from esp_ppq.api import espdl_quantize_onnx, espdl_quantize_torch, get_target_platform
from esp_ppq.quantization.optim import *
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

_DEFAULT_SEED = 42


def derive_case_seed(base_seed: int, op_type: str, case_name: str) -> int:
    """Derive a deterministic 31-bit seed independent of op/case ordering."""
    key = f"{base_seed}:{op_type}:{case_name}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def seed_case_rng(seed: int) -> None:
    """Reset Python, NumPy, and PyTorch RNGs for a single test case."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


_VALID_QUANT_TYPES = ("w8a8", "w8a16", "w16a16", "none")
_QUANT_TYPE_ACT_BITS = {"w8a8": 8, "w8a16": 16, "w16a16": 16, "none": 8}
_CFG_TO_QUANT_TYPE = {
    "int8": "w8a8",
    "int16": "w16a16",
    "float32": "none",
    "w8a8": "w8a8",
    "w8a16": "w8a16",
    "w16a16": "w16a16",
    "none": "none",
}
_QUANT_TYPE_EXPORT_SUFFIX = {
    "w8a8": "_s8",
    "w8a16": "_w8a16",
    "w16a16": "_s16",
    "none": "_f32",
}
# Conv and Attention fixtures are large enough that packing every
# quantization into one models.espdl overflows the model partition:
# ESP32/C5 8MB / 3800K, and ESP32-P4 16MB / 7900K (P4 also packs float32).
_SPLIT_BY_QUANT_OPS = ("Conv", "Attention")


def op_export_dirname(op_type, quant_type):
    if op_type in _SPLIT_BY_QUANT_OPS:
        return op_type + _QUANT_TYPE_EXPORT_SUFFIX[quant_type]
    return op_type


_DEFAULT_TEST_MAX_ERROR = 5e-4


def resolve_max_error(quant_type, *cfgs):
    """Pick max_error with later configs overriding earlier ones.

    Typical order: meta -> op -> case.

    max_error can be:
    - a single number: shared by every quant_type
    - a list of one number: same as a single number
    - a list: each entry maps to the same-index item in that config's
      (or an earlier config's) quant_type list
    """
    value = _DEFAULT_TEST_MAX_ERROR
    quant_types = None
    # A later cfg may narrow quant_type without replacing max_error.
    # Keep the quant_type list that was current when max_error was set.
    value_quant_types = None
    for cfg in cfgs:
        if cfg is None:
            continue
        if "quant_type" in cfg:
            quant_types = cfg["quant_type"]
        if "max_error" in cfg:
            value = cfg["max_error"]
            value_quant_types = cfg.get("quant_type", quant_types)

    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return float(value[0])
        quant_types = value_quant_types or quant_types
        if not quant_types:
            raise ValueError(
                "max_error is a list of {} values but no quant_type list is available".format(
                    len(value)
                )
            )
        resolved_types = [_CFG_TO_QUANT_TYPE.get(item, item) for item in quant_types]
        if len(value) != len(resolved_types):
            raise ValueError(
                "max_error list length {} does not match quant_type list {}.".format(
                    len(value), quant_types
                )
            )
        try:
            return float(value[resolved_types.index(quant_type)])
        except ValueError:
            raise ValueError(
                "quant_type '{}' is not in quant_type list {}.".format(
                    quant_type, quant_types
                )
            ) from None
    return float(value)


def resolve_quant_type(quant_type, num_of_bits, use_float):
    if quant_type is not None:
        resolved = quant_type.lower()
        if resolved not in _VALID_QUANT_TYPES:
            raise ValueError(
                "Unsupported quant_type '{}'. Expected one of {}.".format(
                    quant_type, list(_VALID_QUANT_TYPES)
                )
            )
        return resolved
    if use_float:
        return "none"
    if num_of_bits == 8:
        return "w8a8"
    if num_of_bits == 16:
        return "w16a16"
    raise ValueError("Unsupported bits: {}".format(num_of_bits))


_DTYPE_MAP = {
    "float32": torch.float32,
    "float": torch.float32,
    "bool": torch.bool,
    "int32": torch.int32,
    "int64": torch.int64,
}


def _make_equal_mix_pair(shape0, shape1):
    """Build two float tensors where ~50% of broadcast elements are equal."""
    bshape = list(torch.broadcast_shapes(shape0, shape1))
    s0, s1 = list(shape0), list(shape1)
    if s0 == bshape and s1 == bshape:
        a = torch.randn(size=bshape)
        noise = torch.randn(size=bshape)
        mask = torch.randint(0, 2, size=bshape, dtype=torch.bool)
        b = torch.where(mask, a, noise)
        return [a, b]
    if s0 == bshape:
        b = torch.randn(size=s1)
        noise = torch.randn(size=bshape)
        mask = torch.randint(0, 2, size=bshape, dtype=torch.bool)
        a = torch.where(mask, b.expand(bshape), noise)
        return [a, b]
    if s1 == bshape:
        a = torch.randn(size=s0)
        noise = torch.randn(size=bshape)
        mask = torch.randint(0, 2, size=bshape, dtype=torch.bool)
        b = torch.where(mask, a.expand(bshape), noise)
        return [a, b]
    # Cross-broadcast (neither operand has full bshape): set ~sqrt(0.5) of each side
    # to a shared value so ~50% of broadcasted pairs match.
    a = torch.randn(size=s0)
    b = torch.randn(size=s1)
    shared = torch.randn(1).item()
    p = 0.5**0.5
    a = torch.where(torch.rand(size=s0) < p, torch.full_like(a, shared), a)
    b = torch.where(torch.rand(size=s1) < p, torch.full_like(b, shared), b)
    return [a, b]


class BaseInferencer:
    def __init__(
        self,
        model,
        export_path,
        model_cfg,
        target="esp32p4",
        num_of_bits=8,
        model_version="1.0",
        meta_cfg=None,
        use_float=False,
        quant_type=None,
        test_max_error=_DEFAULT_TEST_MAX_ERROR,
    ):
        if not os.path.exists(export_path):
            os.makedirs(export_path)
        self.export_path = export_path

        self.model = model
        self.model_cfg = model_cfg
        self.onnx_file = None

        if isinstance(model, onnx.ModelProto):
            self.model_cfg = model_cfg
            self.onnx_file = os.path.join(
                export_path, self.model_cfg["export_name_prefix"] + ".onnx"
            )
            onnx.save(self.model, self.onnx_file)

        # config device
        self.device_str = "cpu"
        self.calib_steps = meta_cfg["calib_steps"] if meta_cfg is not None else 32
        self.batch_size = meta_cfg["batch_size"] if meta_cfg is not None else 1

        self.input_shape = self.model_cfg["input_shape"]
        if not isinstance(self.input_shape[0], list):
            self.input_shape = [self.input_shape]
            self.multi_input = False
        else:
            self.multi_input = True
        # Most historical operator cases describe a graph batch of one and
        # rely on DataLoader to restore the stripped leading dimension.
        # Multi-input operators can have semantically different leading axes
        # (for example RoPE X has B while a 2-D cache starts with L). Those
        # cases opt into preserving every declared ONNX input shape exactly.
        self.preserve_input_shapes = bool(
            self.model_cfg.get("preserve_input_shapes", False)
        )

        # Resolve input dtype before building calibration dataset.
        dtype_name = self.model_cfg.get("input_dtype", "float32")
        self.input_dtype = _DTYPE_MAP[dtype_name]

        # get calibration dataset.
        calibration_dataset = self.load_calibration_dataset()
        self.calib_dataloader = DataLoader(
            dataset=calibration_dataset,
            batch_size=None if self.preserve_input_shapes else self.batch_size,
            shuffle=False,
        )

        # get quantization config.
        self.quant_type = resolve_quant_type(quant_type, num_of_bits, use_float)
        self.use_float = self.quant_type == "none"
        self.num_of_bits = _QUANT_TYPE_ACT_BITS[self.quant_type]
        self.model_version = model_version
        self.target = target
        self.test_max_error = test_max_error

    def __call__(self):
        # get the export files path
        name_prefix = (
            self.model_cfg["export_name_prefix"]
            + _QUANT_TYPE_EXPORT_SUFFIX[self.quant_type]
        )
        espdl_export_file = os.path.join(self.export_path, name_prefix + ".espdl")

        collate_fn = (
            (lambda x: x.type(self.input_dtype).to(self.device_str))
            if not self.multi_input
            else (lambda x: [xx.type(self.input_dtype).to(self.device_str) for xx in x])
        )

        print("start PTQ")
        # create a setting for quantizing your network with ESPDL.
        quant_setting = QuantizationSettingFactory.espdl_setting()
        quant_setting.dispatcher = "allin"
        if self.model_cfg.get("dispatch_table", {}):
            for op_name, num_bit in self.model_cfg.get("dispatch_table", {}).items():
                quant_setting.dispatching_table.append(
                    op_name, get_target_platform(self.target, num_bit)
                )

        # C++ Model::test() reads metadata key "test_max_error".
        metadata_props = {
            "target": self.target,
            "test_max_error": format(self.test_max_error, "g"),
        }

        # Explicit test inputs for non-float dtypes (e.g. bool) or equal_mix cases.
        explicit_inputs = None
        if self.input_dtype == torch.bool:
            explicit_inputs = [
                torch.randint(0, 2, size=s, dtype=torch.bool, device=self.device_str)
                for s in self.input_shape
            ]
        elif self.model_cfg.get("equal_mix", False) and len(self.input_shape) == 2:
            explicit_inputs = [
                t.type(self.input_dtype).to(self.device_str)
                for t in _make_equal_mix_pair(self.input_shape[0], self.input_shape[1])
            ]

        if self.onnx_file is None:
            espdl_quantize_torch(
                model=self.model,
                espdl_export_file=espdl_export_file,
                calib_dataloader=self.calib_dataloader,
                calib_steps=self.calib_steps,
                input_shape=self.input_shape,
                inputs=explicit_inputs,
                target=self.target,
                num_of_bits=self.num_of_bits,
                collate_fn=collate_fn,
                setting=quant_setting,
                device=self.device_str,
                error_report=False,
                skip_export=False,
                export_test_values=True,
                export_config=True,
                verbose=1,
                int16_lut_step=1,
                metadata_props=metadata_props,
                quant_type=self.quant_type,
                input_dtype=self.input_dtype,
            )

        else:
            espdl_quantize_onnx(
                onnx_import_file=self.onnx_file,
                espdl_export_file=espdl_export_file,
                calib_dataloader=self.calib_dataloader,
                calib_steps=self.calib_steps,
                input_shape=self.input_shape,
                inputs=explicit_inputs,
                target=self.target,
                num_of_bits=self.num_of_bits,
                collate_fn=collate_fn,
                setting=quant_setting,
                device=self.device_str,
                error_report=False,
                skip_export=False,
                export_test_values=True,
                export_config=True,
                verbose=1,
                int16_lut_step=1,
                metadata_props=metadata_props,
                quant_type=self.quant_type,
            )

    def _gen_sample_tensor(self, shape):
        if self.input_dtype == torch.bool:
            return torch.randint(0, 2, size=shape, dtype=torch.bool)
        return torch.randn(size=shape)

    def load_calibration_dataset(self) -> Iterable:
        if self.model_cfg.get("equal_mix", False) and len(self.input_shape) == 2:
            if self.preserve_input_shapes:
                return [
                    _make_equal_mix_pair(self.input_shape[0], self.input_shape[1])
                    for _ in range(self.batch_size)
                ]
            return [
                _make_equal_mix_pair(self.input_shape[0][1:], self.input_shape[1][1:])
                for _ in range(self.batch_size)
            ]
        if self.preserve_input_shapes:
            if not self.multi_input:
                return [
                    self._gen_sample_tensor(self.input_shape[0])
                    for _ in range(self.batch_size)
                ]
            return [
                [self._gen_sample_tensor(shape) for shape in self.input_shape]
                for _ in range(self.batch_size)
            ]
        if not self.multi_input:
            return [
                self._gen_sample_tensor(self.input_shape[0][1:])
                for _ in range(self.batch_size)
            ]
        else:
            return [
                [self._gen_sample_tensor(i[1:]) for i in self.input_shape]
                for _ in range(self.batch_size)
            ]


def get_op_set(op_test_config, ops):
    op_set = []
    for op_type in op_test_config:
        op_set.append(op_type)

    if "opset_" in ops[0]:
        set_name = ops[0]
        pattern = r"opset_(\d+)_(\d+)"
        match = re.match(pattern, set_name)
        if match:
            number1 = int(match.group(1))
            number2 = int(match.group(2))
            left_num = len(op_set)
            step = int(math.ceil(left_num / number1))
            for i in range(number2):
                left_num = left_num - step
                step = int(math.ceil(left_num / (number1 - i - 1)))
            start = len(op_set) - left_num
            end = start + step
            if end > len(op_set):
                end = len(op_set)
            op_set[:] = op_set[start:end]
            return op_set
    elif ops[0] == "ALL" or ops[0] == "all":
        return op_set
    else:
        return ops


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument(
        "-c", "--config", required=True, type=str, help="Config (*.toml)."
    )
    parser.add_argument(
        "-o",
        "--output-path",
        required=True,
        type=str,
        default=None,
        help="Output Path.",
    )
    parser.add_argument(
        "-t",
        "--target",
        type=str,
        default="esp32p4",
        help="esp32p4, esp32s31, esp32s3 or c, (defaults: esp32p4).",
    )
    parser.add_argument(
        "-b",
        "--bits",
        type=int,
        default=8,
        help="the number of bits, support 8 or 16, (defaults: 8).",
    )
    parser.add_argument(
        "-q",
        "--quant-type",
        type=str,
        default=None,
        choices=list(_VALID_QUANT_TYPES),
        help="quantization scheme: w8a8, w8a16, w16a16, or none (FP32). "
        "Overrides --bits/--float when set.",
    )
    parser.add_argument(
        "-v",
        "--version",
        type=str,
        default="v1.0",
        help="the version of the test case, (defaults: v1.0)",
    )
    parser.add_argument(
        "-f",
        "--float",
        action="store_true",
        help="export float model.",
    )
    parser.add_argument("--ops", nargs="+", type=str, help="An array of ops")
    parser.add_argument(
        "--models", type=str, default=None, help="Specify the model to test."
    )
    args = parser.parse_args()

    # load config
    config = toml.load(args.config)
    meta_seed = int(config.get("meta", {}).get("seed", _DEFAULT_SEED))

    use_float = args.float or args.bits > 16
    quant_type = resolve_quant_type(args.quant_type, args.bits, use_float)

    if not args.models:
        op_test_config = config["ops_test"]

        # generate test cases
        op_set = get_op_set(op_test_config, args.ops)

        for op_type in op_set:
            pkg = importlib.import_module(op_test_config[op_type]["package"])
            op_configs = op_test_config[op_type]["cfg"]
            op_test_func = op_test_config[op_type]["test_func"]
            op_base_seed = int(op_test_config[op_type].get("seed", meta_seed))
            op_quant_types = {
                _CFG_TO_QUANT_TYPE.get(item, item)
                for item in op_test_config[op_type].get("quant_type", [])
            }

            # Add for per channel testing, only for conv, convtranspose and gemm op on esp32p4/esp32s31 platform.
            per_channel_enable = False
            if args.target in ["esp32p4", "esp32s31"] and op_type in [
                "Conv",
                "ConvTranspose",
                "Gemm",
            ]:
                per_channel_enable = True

            if quant_type in op_quant_types:
                export_path = os.path.join(
                    args.output_path, op_export_dirname(op_type, quant_type)
                )
                seen_prefixes = set()
                for cfg in op_configs:
                    if "quant_type" in cfg:
                        cfg_quant_types = {
                            _CFG_TO_QUANT_TYPE.get(item, item)
                            for item in cfg["quant_type"]
                        }
                        if quant_type not in cfg_quant_types:
                            continue
                    export_prefix = cfg["export_name_prefix"]
                    if export_prefix in seen_prefixes:
                        raise ValueError(
                            f"Duplicate export_name_prefix '{export_prefix}' in op '{op_type}'"
                        )
                    seen_prefixes.add(export_prefix)
                    cfg["per_channel_enable"] = per_channel_enable
                    for inherited_key in ("input_dtype", "equal_mix"):
                        if (
                            inherited_key not in cfg
                            and inherited_key in op_test_config[op_type]
                        ):
                            cfg[inherited_key] = op_test_config[op_type][inherited_key]
                    test_max_error = resolve_max_error(
                        quant_type,
                        config["meta"],
                        op_test_config[op_type],
                        op_test_config[op_type].get(args.target),
                        cfg,
                    )
                    case_seed = (
                        int(cfg["seed"]) & 0x7FFFFFFF
                        if "seed" in cfg
                        else derive_case_seed(op_base_seed, op_type, export_prefix)
                    )
                    print(
                        "target: ",
                        args.target,
                        "Op Test Function: ",
                        op_test_func,
                        "Configs: ",
                        cfg,
                        "Package: ",
                        pkg.__name__,
                        "Output Path: ",
                        export_path,
                        "quant_type: ",
                        quant_type,
                        "test_max_error: ",
                        test_max_error,
                        "seed: ",
                        case_seed,
                    )
                    seed_case_rng(case_seed)
                    op = getattr(pkg, op_test_func)(cfg)
                    BaseInferencer(
                        op,
                        export_path=export_path,
                        model_cfg=cfg,
                        target=args.target,
                        num_of_bits=args.bits,
                        model_version=args.version,
                        meta_cfg=config["meta"],
                        use_float=use_float,
                        quant_type=quant_type,
                        test_max_error=test_max_error,
                    )()
            else:
                print(
                    f"Skip op: {op_type}, do not support quantization with {quant_type}."
                )
    else:
        model_config = config["models_test"][args.models]
        model_seed = (
            int(model_config["seed"]) & 0x7FFFFFFF
            if "seed" in model_config
            else derive_case_seed(meta_seed, "model", args.models)
        )
        seed_case_rng(model_seed)
        model = onnx.load(model_config["onnx_model_path"])
        BaseInferencer(
            model,
            export_path=args.output_path,
            model_cfg=model_config,
            target=args.target,
            num_of_bits=args.bits,
            model_version=args.version,
            meta_cfg=config["meta"],
            use_float=use_float,
            quant_type=quant_type,
            test_max_error=resolve_max_error(quant_type, config["meta"], model_config),
        )()
