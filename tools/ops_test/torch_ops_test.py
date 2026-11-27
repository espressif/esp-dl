# -*- coding: utf-8 -*-

import argparse
import os
import sys

import toml
import torch
import torch.nn as nn
import torch.nn.functional as F


class CONV_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()

        conv_class = nn.Conv1d if len(config["input_shape"]) == 3 else nn.Conv2d
        self.conv = conv_class(
            in_channels=config["in_channels"],
            out_channels=config["out_channels"],
            kernel_size=config["kernel_size"],
            stride=config["stride"],
            padding=config["padding"],
            dilation=config["dilation"],
            groups=config["groups"],
            bias=config["bias"],
        )

        # === Optional per-channel differential initialization ===
        if config.get("per_channel_enable", False):
            # Set different weight ranges for each output channel to create inter-channel differences
            with torch.no_grad():
                out_ch = self.conv.weight.shape[0]  # [out_ch, in_ch, H, W]
                for i in range(out_ch):
                    # Increase weight magnitude for each channel exponentially or linearly
                    # For example: channel 0 uses [-0.1, 0.1], channel N-1 uses [-10, 10]
                    scale = 0.1 * (
                        2 ** (i % 4)
                    )  # Exponential growth, prevent from being too large
                    self.conv.weight[i] = torch.randn_like(self.conv.weight[i]) * scale
                    if self.conv.bias is not None:
                        self.conv.bias[i] = torch.randn(1) * scale * 0.5

        op_list = [self.conv]
        if config["activation_func"] == "ReLU":
            op_list.append(nn.ReLU())
        self.ops = nn.Sequential(*op_list)
        self.config = config

    def forward(self, inputs):
        output = self.ops(inputs)
        return output


class CONVTRANSPOSE_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()

        conv_class = (
            nn.ConvTranspose1d
            if len(config["input_shape"]) == 3
            else nn.ConvTranspose2d
        )

        op_list = [
            conv_class(
                in_channels=config["in_channels"],
                out_channels=config["out_channels"],
                kernel_size=config["kernel_size"],
                stride=config["stride"],
                padding=config["padding"],
                output_padding=config["output_padding"],
                dilation=config["dilation"],
                groups=config["groups"],
                bias=config["bias"],
            )
        ]
        if config["activation_func"] == "ReLU":
            op_list.append(nn.ReLU())
        self.ops = nn.Sequential(*op_list)
        self.config = config

    def forward(self, inputs):
        output = self.ops(inputs)
        return output


class LINEAR_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()

        op_list = [
            nn.Linear(
                in_features=config["in_features"],
                out_features=config["out_features"],
                bias=config["bias"],
            )
        ]
        if config["activation_func"] == "ReLU":
            op_list.append(nn.ReLU())
        self.ops = nn.Sequential(*op_list)
        self.config = config

    def forward(self, inputs):
        output = self.ops(inputs)
        return output


class ADD2D_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config["activation_func"] == "ReLU":
            self.act = nn.ReLU()

    def forward(self, input1, input2):
        output = input1 + input2
        if hasattr(self, "act"):
            output = self.act(output)
        return output


class ADD_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config["activation_func"] == "ReLU":
            self.act = nn.ReLU()

        if config["input0_is_weight"] and config["input_weight_shape"]:
            self.input0_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )
        elif config["input1_is_weight"] and config["input_weight_shape"]:
            self.input1_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )

    def forward(self, *args):
        input0 = None
        input1 = None
        if len(args) == 2:
            input0 = args[0]
            input1 = args[1]
        elif len(args) == 1 and hasattr(self, "input0_weight"):
            input0 = self.input0_weight
            input1 = args[0]
        elif len(args) == 1 and hasattr(self, "input1_weight"):
            input0 = args[0]
            input1 = self.input1_weight
        else:
            raise ValueError("Config of MatMul is error.")

        output = input0 + input1
        if hasattr(self, "act"):
            output = self.act(output)
        return output


class SUB_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config["activation_func"] == "ReLU":
            self.act = nn.ReLU()

        if config["input0_is_weight"] and config["input_weight_shape"]:
            self.input0_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )
        elif config["input1_is_weight"] and config["input_weight_shape"]:
            self.input1_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )

    def forward(self, *args):
        input0 = None
        input1 = None
        if len(args) == 2:
            input0 = args[0]
            input1 = args[1]
        elif len(args) == 1 and hasattr(self, "input0_weight"):
            input0 = self.input0_weight
            input1 = args[0]
        elif len(args) == 1 and hasattr(self, "input1_weight"):
            input0 = args[0]
            input1 = self.input1_weight
        else:
            raise ValueError("Config of MatMul is error.")

        output = input0 - input1
        if hasattr(self, "act"):
            output = self.act(output)
        return output


class MUL2D_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config["activation_func"] == "ReLU":
            self.act = nn.ReLU()

    def forward(self, input1, input2):
        output = input1 * input2
        if hasattr(self, "act"):
            output = self.act(output)
        return output


class MUL_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config["activation_func"] == "ReLU":
            self.act = nn.ReLU()

        if config["input0_is_weight"] and config["input_weight_shape"]:
            self.input0_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )
        elif config["input1_is_weight"] and config["input_weight_shape"]:
            self.input1_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )

    def forward(self, *args):
        input0 = None
        input1 = None
        if len(args) == 2:
            input0 = args[0]
            input1 = args[1]
        elif len(args) == 1 and hasattr(self, "input0_weight"):
            input0 = self.input0_weight
            input1 = args[0]
        elif len(args) == 1 and hasattr(self, "input1_weight"):
            input0 = args[0]
            input1 = self.input1_weight
        else:
            raise ValueError("Config of MatMul is error.")

        output = input0 * input1
        if hasattr(self, "act"):
            output = self.act(output)
        return output


class DIV_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config["activation_func"] == "ReLU":
            self.act = nn.ReLU()

        if config["input0_is_weight"] and config["input_weight_shape"]:
            self.input0_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )
        elif config["input1_is_weight"] and config["input_weight_shape"]:
            self.input1_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )

    def forward(self, *args):
        input0 = None
        input1 = None
        if len(args) == 2:
            input0 = args[0]
            input1 = args[1]
        elif len(args) == 1 and hasattr(self, "input0_weight"):
            input0 = self.input0_weight
            input1 = args[0]
        elif len(args) == 1 and hasattr(self, "input1_weight"):
            input0 = args[0]
            input1 = self.input1_weight
        else:
            raise ValueError("Config of MatMul is error.")

        output = input0 / input1
        if hasattr(self, "act"):
            output = self.act(output)
        return output


class EQUAL4D_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config["activation_func"] == "ReLU":
            self.act = nn.ReLU()

    def forward(self, input1, input2):
        output = torch.eq(input1, input2)
        if hasattr(self, "act"):
            output = self.act(output)
        return output


class GLOBAL_AVERAGE_POOLING_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.global_avg_pool = (
            nn.AdaptiveAvgPool1d(1)
            if len(config["input_shape"]) == 3
            else nn.AdaptiveAvgPool2d((1, 1))
        )

    def forward(self, input):
        return self.global_avg_pool(input)


class AVERAGE_POOLING_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        avgpool_class = (
            nn.AvgPool1d if len(config["input_shape"]) == 3 else nn.AvgPool2d
        )
        self.avg_pool = avgpool_class(
            kernel_size=config["kernel_size"],
            stride=config["stride"],
            padding=config["padding"],
        )

    def forward(self, input):
        return self.avg_pool(input)


class MAX_POOLING_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        conv_class, maxpool_class = (
            (nn.Conv1d, nn.MaxPool1d)
            if len(config["input_shape"]) == 3
            else (nn.Conv2d, nn.MaxPool2d)
        )

        c = self.config["input_shape"][1]
        self.pre_max_pool = nn.Sequential(
            conv_class(c, c, kernel_size=3, padding=1), nn.ReLU()
        )
        self.max_pool = maxpool_class(
            kernel_size=config["kernel_size"],
            stride=config["stride"],
            padding=config["padding"],
        )

    def forward(self, input):
        x = self.pre_max_pool(input)
        x = self.max_pool(x)
        return x


class RESIZE_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config["conv"]:
            op_list = [
                nn.Conv2d(
                    in_channels=config["in_features"],
                    out_channels=config["out_features"],
                    kernel_size=[1, 1],
                    stride=[1, 1],
                    padding=[0, 0],
                    dilation=[1, 1],
                    groups=1,
                    bias=True,
                ),
                nn.Upsample(
                    size=(
                        tuple(config["size"])
                        if isinstance(config.get("size", None), list)
                        else config.get("size", None)
                    ),
                    scale_factor=(
                        tuple(config["scale_factor"])
                        if isinstance(config.get("scale_factor", None), list)
                        else config.get("scale_factor", None)
                    ),
                    mode=config["mode"],
                    align_corners=(
                        config["align_corners"] if config["align_corners"] else None
                    ),
                ),
            ]
        else:
            op_list = [
                nn.Upsample(
                    size=(
                        tuple(config["size"])
                        if isinstance(config.get("size", None), list)
                        else config.get("size", None)
                    ),
                    scale_factor=(
                        tuple(config["scale_factor"])
                        if isinstance(config.get("scale_factor", None), list)
                        else config.get("scale_factor", None)
                    ),
                    mode=config["mode"],
                    align_corners=(
                        config["align_corners"] if config["align_corners"] else None
                    ),
                )
            ]
        self.ops = nn.Sequential(*op_list)

    def forward(self, input):
        return self.ops(input)


class SIGMOID_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.sigmoid = nn.Sigmoid()

    def forward(self, input):
        return self.sigmoid(input)


class LAYERNORMALIZATION_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        input_shape = config["input_shape"]
        axis = config.get("axis", -1)
        epsilon = config.get("epsilon", 1e-5)
        self.input_gain = float(config.get("input_gain", 1.0))
        self.input_offset = float(config.get("input_offset", 0.0))

        if axis < 0:
            axis = len(input_shape) + axis
        if axis < 0 or axis >= len(input_shape):
            raise ValueError(
                f"LayerNormalization axis {config.get('axis', -1)} is out of "
                f"range for input rank {len(input_shape)}"
            )

        # PyTorch expresses ONNX shape[axis:] through normalized_shape.
        normalized_shape = input_shape[axis:]

        self.layer_norm = nn.LayerNorm(
            normalized_shape=normalized_shape,
            eps=epsilon,
            elementwise_affine=True,
        )
        if not bool(config.get("bias", True)):
            # Compatible with PyTorch versions without the bias keyword.
            self.layer_norm.bias = None

        torch.nn.init.normal_(self.layer_norm.weight, mean=1.0, std=0.02)
        if self.layer_norm.bias is not None:
            torch.nn.init.uniform_(self.layer_norm.bias, a=-0.1, b=0.1)

    def forward(self, input):
        # Create large-mean, small-variance inputs when requested.
        if self.input_gain != 1.0:
            input = input * self.input_gain
        if self.input_offset != 0.0:
            input = input + self.input_offset
        return self.layer_norm(input)


class TANH_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.op = nn.Tanh()

    def forward(self, input):
        return self.op(input)


class RELU_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.op = nn.ReLU()

    def forward(self, input):
        return self.op(input)


class LEAKYRELU_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.op = nn.LeakyReLU(config["slope"])

    def forward(self, input):
        return self.op(input)


class PRELU_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.op = nn.PReLU(config["num_parameters"])

    def forward(self, input):
        return self.op(input)


class HARDSIGMOID_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.op = nn.Hardsigmoid()

    def forward(self, input):
        return self.op(input)


class HARDSWISH_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.op = nn.Hardswish()

    def forward(self, input):
        return self.op(input)


class CONCAT_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, *inputs):
        inputs = list(inputs)
        if self.config.get("relu", False):
            relu_inputs = [nn.ReLU()(i) for i in inputs]
            inputs += relu_inputs

        return torch.cat(inputs, dim=self.config["axis"])


class CLIP_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, inputs):
        output = torch.clip(inputs, min=self.config["min"], max=self.config["max"])
        return output


class FLATTEN_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.flatten = nn.Flatten(config["start_dim"], config["end_dim"])
        self.config = config

    def forward(self, inputs):
        output = self.flatten(inputs)
        return output


class RESHAPE_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, inputs):
        output = torch.reshape(inputs, self.config["shape"])
        return output


class TRANSPOSE_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, input):
        return torch.permute(input, dims=self.config["perm"])


class SOFTMAX_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.op = nn.Softmax(config["dim"])
        self.config = config
        self.input_gain = float(config.get("input_gain", 1.0))

    def forward(self, inputs):
        # Widen the input range when requested, so calibration lands on a
        # coarser activation exponent. Only a gain is offered: softmax is
        # shift-invariant, and an offset would raise the exponent without
        # changing max - x, which is the quantity that decides how far the
        # exponent table is indexed.
        if self.input_gain != 1.0:
            inputs = inputs * self.input_gain
        if self.config["relu"]:
            inputs = nn.ReLU()(inputs)
        output = self.op(inputs)
        return output


class LOGSOFTMAX_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.op = nn.LogSoftmax(config["dim"])
        self.config = config

    def forward(self, inputs):
        if self.config["relu"]:
            inputs = nn.ReLU()(inputs)
        output = self.op(inputs)
        return output


class SQUEEZE_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, inputs):
        if self.config["dim"]:
            output = torch.squeeze(inputs, self.config["dim"])
        else:
            output = torch.squeeze(inputs)
        return output


class UNSQUEEZE_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, inputs):
        output = torch.unsqueeze(inputs, self.config["dim"])
        return output


class EXP_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, input):
        return torch.exp(input)


class LOG_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, input):
        return torch.log(input)


class SQRT_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, input):
        return torch.sqrt(input)


class POW_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, input1, input2):
        input1 = torch.exp(input1 * 0.5)
        output = torch.pow(input1, input2)
        return output


class NEG_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, input):
        return torch.neg(input)


class SLICE_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.starts = self.config["starts"]
        self.ends = self.config["ends"]
        self.axes = self.config["axes"]
        self.steps = self.config["steps"]
        self.flip = self.config.get("flip", 0)

    def forward(self, input):
        input = nn.ReLU()(input)
        if self.flip:
            output = torch.flip(input, self.axes)
        else:
            # aten.slice.Tensor exports only the specified axes to ONNX.
            # PyTorch indexing (input[array_idx]) expands ALL dims, which
            # esp-ppq merges into axes=[0..ndim-1], hiding bugs where the
            # sliced axis is not the last dimension (issue #315).
            output = input
            for idx, axis in enumerate(self.axes):
                start = self.starts[idx]
                end = self.ends[idx]
                step = self.steps[idx] if self.steps else 1
                output = torch.ops.aten.slice.Tensor(output, axis, start, end, step)
        return output


class DEPTHTOSPACE_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, input):
        input = nn.PixelShuffle(self.config["blocksize"])(input)
        return input


class PAD_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.pads = [int(i) for i in self.config["pads"]]
        print(self.pads)

    def forward(self, input):
        input = nn.ReLU()(input)
        return F.pad(input, self.pads, self.config["mode"], self.config["const_value"])


class MATMUL_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config["activation_func"] == "ReLU":
            self.act = nn.ReLU()
        if config["input1_is_weight"] and config["input_weight_shape"]:
            self.static_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )

    def forward(self, input1, *args):
        # By applying squeeze, the input is transformed to adapt the dimensions of matmul.
        input1 = torch.squeeze(input1, 0)
        input2 = None
        if len(args) > 0:
            input2 = args[0]
            input2 = torch.squeeze(input2, 0)
        elif hasattr(self, "static_weight"):
            input2 = self.static_weight
        else:
            raise ValueError("Config of MatMul is error.")

        output = torch.matmul(input1, input2)
        if hasattr(self, "act"):
            output = self.act(output)
        return output


class SPLIT_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, input):
        input = nn.ReLU()(input)
        output = torch.split(
            input, self.config["split_size_or_sections"], self.config["dim"]
        )
        return output


class GATHER_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.indices = torch.LongTensor(self.config["indices"])

    def forward(self, input):
        input = torch.squeeze(input, 0)
        array_idx = [
            self.indices if self.config["axis"] == i else slice(dim)
            for i, dim in enumerate(input.shape)
        ]
        output = input[array_idx]
        return output


class REQUANTIZE_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, input):
        amp = 0
        if self.config["shift_left"] == True:
            amp = 20

        input = nn.Sigmoid()(input) - 0.5
        input = input + amp
        output1 = (
            input[:, :, 0 : input.shape[2] // 2, 0 : input.shape[3] // 2]
            + input[:, :, input.shape[2] // 2 :, input.shape[3] // 2 :]
        )
        output2 = (
            input[:, :, 0 : input.shape[2] // 2, 0 : input.shape[3] // 2]
            - input[:, :, input.shape[2] // 2 :, input.shape[3] // 2 :]
        )
        output1 = output1 - 2 * amp
        output = torch.cat([output1, output2], dim=1)

        return output


class GREATER_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config["input0_is_weight"] and config["input_weight_shape"]:
            self.input0_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )
        elif config["input1_is_weight"] and config["input_weight_shape"]:
            self.input1_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )

    def forward(self, *args):
        input0 = None
        input1 = None
        if len(args) == 2:
            input0 = args[0]
            input1 = args[1]
        elif len(args) == 1 and hasattr(self, "input0_weight"):
            input0 = self.input0_weight
            input1 = args[0]
        elif len(args) == 1 and hasattr(self, "input1_weight"):
            input0 = args[0]
            input1 = self.input1_weight
        else:
            raise ValueError("Config of MatMul is error.")

        output = torch.gt(input0, input1)
        return output


class GREATEROREQUAL_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config["input0_is_weight"] and config["input_weight_shape"]:
            self.input0_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )
        elif config["input1_is_weight"] and config["input_weight_shape"]:
            self.input1_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )

    def forward(self, *args):
        input0 = None
        input1 = None
        if len(args) == 2:
            input0 = args[0]
            input1 = args[1]
        elif len(args) == 1 and hasattr(self, "input0_weight"):
            input0 = self.input0_weight
            input1 = args[0]
        elif len(args) == 1 and hasattr(self, "input1_weight"):
            input0 = args[0]
            input1 = self.input1_weight
        else:
            raise ValueError("Config of MatMul is error.")

        output = torch.ge(input0, input1)
        return output


class EQUAL_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config["input0_is_weight"] and config["input_weight_shape"]:
            self.input0_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )
        elif config["input1_is_weight"] and config["input_weight_shape"]:
            self.input1_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )

    def forward(self, *args):
        input0 = None
        input1 = None
        if len(args) == 2:
            input0 = args[0]
            input1 = args[1]
        elif len(args) == 1 and hasattr(self, "input0_weight"):
            input0 = self.input0_weight
            input1 = args[0]
        elif len(args) == 1 and hasattr(self, "input1_weight"):
            input0 = args[0]
            input1 = self.input1_weight
        else:
            raise ValueError("Config of MatMul is error.")

        output = torch.eq(input0, input1)
        return output


class LESS_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config["input0_is_weight"] and config["input_weight_shape"]:
            self.input0_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )
        elif config["input1_is_weight"] and config["input_weight_shape"]:
            self.input1_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )

    def forward(self, *args):
        input0 = None
        input1 = None
        if len(args) == 2:
            input0 = args[0]
            input1 = args[1]
        elif len(args) == 1 and hasattr(self, "input0_weight"):
            input0 = self.input0_weight
            input1 = args[0]
        elif len(args) == 1 and hasattr(self, "input1_weight"):
            input0 = args[0]
            input1 = self.input1_weight
        else:
            raise ValueError("Config of MatMul is error.")

        output = torch.lt(input0, input1)
        return output


class LESSOREQUAL_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config["input0_is_weight"] and config["input_weight_shape"]:
            self.input0_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )
        elif config["input1_is_weight"] and config["input_weight_shape"]:
            self.input1_weight = nn.Parameter(
                torch.randn(size=config["input_weight_shape"])
            )

    def forward(self, *args):
        input0 = None
        input1 = None
        if len(args) == 2:
            input0 = args[0]
            input1 = args[1]
        elif len(args) == 1 and hasattr(self, "input0_weight"):
            input0 = self.input0_weight
            input1 = args[0]
        elif len(args) == 1 and hasattr(self, "input1_weight"):
            input0 = args[0]
            input1 = self.input1_weight
        else:
            raise ValueError("Config of LessOrEqual is error.")

        output = torch.le(input0, input1)
        return output


class AND_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, input0, input1):
        return torch.logical_and(input0, input1)


class OR_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, input0, input1):
        return torch.logical_or(input0, input1)


class XOR_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, input0, input1):
        return torch.logical_xor(input0, input1)


class ELU_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, input):
        output = nn.ELU(alpha=self.config["alpha"])(input)
        return output


class IDENTITY_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, input):
        output = input
        return output


class SWISH_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.op = nn.SiLU()

    def forward(self, input):
        return self.op(input)


class REDUCEL1_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.axes_trans_test = self.config.get("axes_trans_test", False)
        if self.axes_trans_test:
            self.conv = nn.Conv2d(
                in_channels=self.config["in_channels"],
                out_channels=self.config["out_channels"],
                kernel_size=[1, 1],
                stride=[1, 1],
                padding=[0, 0],
                dilation=[1, 1],
                groups=1,
                bias=True,
            )

    def forward(self, input):
        if self.axes_trans_test:
            input = self.conv(input)
        else:
            input = input.squeeze(0)
        return torch.linalg.vector_norm(
            input, ord=1, dim=self.config["dim"], keepdim=self.config["keepdim"]
        )


class REDUCEL2_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.axes_trans_test = self.config.get("axes_trans_test", False)
        if self.axes_trans_test:
            self.conv = nn.Conv2d(
                in_channels=self.config["in_channels"],
                out_channels=self.config["out_channels"],
                kernel_size=[1, 1],
                stride=[1, 1],
                padding=[0, 0],
                dilation=[1, 1],
                groups=1,
                bias=True,
            )

    def forward(self, input):
        if self.axes_trans_test:
            input = self.conv(input)
        else:
            input = input.squeeze(0)
        return torch.linalg.vector_norm(
            input, ord=2, dim=self.config["dim"], keepdim=self.config["keepdim"]
        )


class REDUCEMAX_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.axes_trans_test = self.config.get("axes_trans_test", False)
        if self.axes_trans_test:
            self.conv = nn.Conv2d(
                in_channels=self.config["in_channels"],
                out_channels=self.config["out_channels"],
                kernel_size=[1, 1],
                stride=[1, 1],
                padding=[0, 0],
                dilation=[1, 1],
                groups=1,
                bias=True,
            )

    def forward(self, input):
        if self.axes_trans_test:
            input = self.conv(input)
        else:
            input = input.squeeze(0)
        return torch.amax(input, dim=self.config["dim"], keepdim=self.config["keepdim"])


class REDUCEMIN_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.axes_trans_test = self.config.get("axes_trans_test", False)
        if self.axes_trans_test:
            self.conv = nn.Conv2d(
                in_channels=self.config["in_channels"],
                out_channels=self.config["out_channels"],
                kernel_size=[1, 1],
                stride=[1, 1],
                padding=[0, 0],
                dilation=[1, 1],
                groups=1,
                bias=True,
            )

    def forward(self, input):
        if self.axes_trans_test:
            input = self.conv(input)
        else:
            input = input.squeeze(0)
        return torch.amin(input, dim=self.config["dim"], keepdim=self.config["keepdim"])


class REDUCEPROD_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.reduceall = self.config.get("reduceall", False)
        self.axes_trans_test = self.config.get("axes_trans_test", False)
        if self.axes_trans_test:
            self.conv = nn.Conv2d(
                in_channels=self.config["in_channels"],
                out_channels=self.config["out_channels"],
                kernel_size=[1, 1],
                stride=[1, 1],
                padding=[0, 0],
                dilation=[1, 1],
                groups=1,
                bias=True,
            )

    def forward(self, input):
        if self.axes_trans_test:
            input = self.conv(input)
        else:
            input = input.squeeze(0)

        if self.reduceall:
            return torch.prod(input)
        else:
            return torch.prod(
                input, dim=self.config["dim"], keepdim=self.config["keepdim"]
            )


class REDUCESUM_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.axes_trans_test = self.config.get("axes_trans_test", False)
        if self.axes_trans_test:
            self.conv = nn.Conv2d(
                in_channels=self.config["in_channels"],
                out_channels=self.config["out_channels"],
                kernel_size=[1, 1],
                stride=[1, 1],
                padding=[0, 0],
                dilation=[1, 1],
                groups=1,
                bias=True,
            )

    def forward(self, input):
        if self.axes_trans_test:
            input = self.conv(input)
        else:
            input = input.squeeze(0)
        return torch.sum(input, dim=self.config["dim"], keepdim=self.config["keepdim"])


class REDUCEMEAN_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.axes_trans_test = self.config.get("axes_trans_test", False)
        if self.axes_trans_test:
            self.conv = nn.Conv2d(
                in_channels=self.config["in_channels"],
                out_channels=self.config["out_channels"],
                kernel_size=[1, 1],
                stride=[1, 1],
                padding=[0, 0],
                dilation=[1, 1],
                groups=1,
                bias=True,
            )

    def forward(self, input):
        if self.axes_trans_test:
            input = self.conv(input)
        else:
            input = input.squeeze(0)
        return torch.mean(input, dim=self.config["dim"], keepdim=self.config["keepdim"])


class REDUCELOGSUMEXP_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.axes_trans_test = self.config.get("axes_trans_test", False)
        if self.axes_trans_test:
            self.conv = nn.Conv2d(
                in_channels=self.config["in_channels"],
                out_channels=self.config["out_channels"],
                kernel_size=[1, 1],
                stride=[1, 1],
                padding=[0, 0],
                dilation=[1, 1],
                groups=1,
                bias=True,
            )

    def forward(self, input):
        if self.axes_trans_test:
            input = self.conv(input)
        else:
            input = input.squeeze(0)
        return torch.logsumexp(
            input, dim=self.config["dim"], keepdim=self.config["keepdim"]
        )


class GRU_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # Extract GRU parameters
        input_size = config["input_shape"][-1]
        hidden_size = config["hidden_size"]
        num_layers = config.get("num_layers", 1)
        bidirectional = config.get("bidirectional", False)
        bias = config.get("bias", True)
        batch_first = config.get("batch_first", False)

        # Create GRU layer
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
            bias=bias,
            batch_first=batch_first,
        )

    def forward(self, *args):
        # Handle different input combinations
        input_tensor = args[0]
        h_0 = None

        if len(args) > 1:
            h_0 = args[1]

        # Ensure input is 3D: (seq_len, batch, input_size) if batch_first=False
        # or (batch, seq_len, input_size) if batch_first=True
        if len(input_tensor.shape) == 2:
            # Add batch dimension
            input_tensor = input_tensor.unsqueeze(1)

        output, hidden = self.gru(input_tensor, h_0)
        return output, hidden


class LSTM_TEST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # Extract GRU parameters
        input_size = config["input_shape"][-1]
        hidden_size = config["hidden_size"]
        num_layers = config.get("num_layers", 1)
        bidirectional = config.get("bidirectional", False)
        bias = config.get("bias", True)
        batch_first = config.get("batch_first", False)

        # Create GRU layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
            bias=bias,
            batch_first=batch_first,
        )

    def forward(self, *args):
        # Handle different input combinations
        input_tensor = args[0]
        initial_h = None

        if len(args) > 1:
            initial_h = args[1]

        # Ensure input is 3D: (seq_len, batch, input_size) if batch_first=False
        # or (batch, seq_len, input_size) if batch_first=True
        if len(input_tensor.shape) == 2:
            # Add batch dimension
            input_tensor = input_tensor.unsqueeze(1)

        output, (h_n, c_n) = self.lstm(input_tensor, initial_h)
        return output, h_n, c_n


class ManualRMSNorm(nn.Module):
    """RMSNorm decomposed into primitive ops for portable ONNX export.

    ``torch.nn.RMSNorm`` lowers to the opset-23 ``RMSNormalization`` op via
    PyTorch's onnxscript torchlib, which requires ``onnx>=1.18`` AND a
    consumer that understands that op (ESP-PPQ, older ORT, onnxsim with old
    onnx, etc. do not). Decomposing into ``Pow / ReduceMean / Add / Rsqrt /
    Mul`` is numerically identical and runs everywhere.
    """

    def __init__(
        self,
        normalized_shape: int,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.normalized_shape = (int(normalized_shape),)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # y = x * rsqrt(mean(x^2, dim=-1) + eps) * weight
        ms = x.pow(2).mean(dim=-1, keepdim=True)
        x = x / torch.sqrt(ms + self.eps)
        x = x * self.weight
        return x

    def extra_repr(self) -> str:
        return (
            f"{self.normalized_shape[0]}, eps={self.eps}, "
            f"elementwise_affine={self.weight is not None}"
        )


class RMSNORMALIZATION_TEST(nn.Module):
    """RMSNormalization test model using decomposed ManualRMSNorm.

    Computes: y = x / sqrt(mean(x^2) + epsilon) * weight

    Normalizes over the axis-to-end slice of ``input_shape``, matching the
    ONNX ``RMSNormalization`` custom op semantics in ``onnx_ops_test.py``.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        input_shape = config["input_shape"]
        axis = config.get("axis", -1)
        epsilon = config.get("epsilon", 1e-5)

        if axis < 0:
            axis = len(input_shape) + axis

        inner_shape = input_shape[axis:]
        inner_dim = 1
        for d in inner_shape:
            inner_dim *= d

        self.axis = axis
        self.input_shape = input_shape
        self.rms_norm = ManualRMSNorm(inner_dim, eps=epsilon)
        torch.nn.init.normal_(self.rms_norm.weight, mean=1.0, std=0.02)

    def forward(self, x):
        outer_dim = 1
        for d in self.input_shape[: self.axis]:
            outer_dim *= d
        inner_dim = self.rms_norm.normalized_shape[0]

        x = F.relu(x)
        x_flat = x.reshape(outer_dim, inner_dim)
        y_flat = self.rms_norm(x_flat)
        return y_flat.reshape(self.input_shape)


if __name__ == "__main__":
    print(f"Test {os.path.basename(sys.argv[0])} Module Start...")

    parser = argparse.ArgumentParser(description="Module Test")
    parser.add_argument(
        "-c", "--config", required=True, type=str, help="Config (*.toml)."
    )
    parser.add_argument(
        "-t", "--target", type=str, default="esp32p4", help="esp32p4 or esp32s3."
    )
    parser.add_argument(
        "-b", "--bits", type=int, default=8, help="the number of bits, support 8 or 16"
    )
    args = parser.parse_args()

    # get config
    config = toml.load(args.config)

    # get model
    conv_cfg = config["ops_test"]["Conv"]["cfg"][0]
    add2d_cfg = config["ops_test"]["add2d"]["cfg"][0]
    add2d_relu_cfg = config["ops_test"]["add2d"]["cfg"][1]
    mul2d_cfg = config["ops_test"]["mul2d"]["cfg"][0]
    mul2d_relu_cfg = config["ops_test"]["mul2d"]["cfg"][1]
    global_average_pooling_cfg = config["ops_test"]["global_average_pooling"]["cfg"][0]
    average_pooling_cfg = config["ops_test"]["average_pooling"]["cfg"][0]
    resize_cfg = config["ops_test"]["resize"]["cfg"][0]
    conv = CONV_TEST(conv_cfg)
    add2d = ADD2D_TEST(add2d_cfg)
    add2d_relu = ADD2D_TEST(add2d_relu_cfg)
    mul2d = MUL2D_TEST(mul2d_cfg)
    mul2d_relu = ADD2D_TEST(mul2d_relu_cfg)
    global_average_pooling = GLOBAL_AVERAGE_POOLING_TEST(global_average_pooling_cfg)
    average_pooling = AVERAGE_POOLING_TEST(average_pooling_cfg)
    resize = RESIZE_TEST(resize_cfg)

    # get inputs
    conv_inputs = torch.randn(conv_cfg["input_shape"])
    add2d_inputs = [
        torch.randn(add2d_cfg["input_shape"][0]),
        torch.randn(add2d_cfg["input_shape"][1]),
    ]
    mul2d_inputs = [
        torch.randn(mul2d_cfg["input_shape"][0]),
        torch.randn(mul2d_cfg["input_shape"][1]),
    ]
    global_average_pooling_inputs = torch.randn(
        global_average_pooling_cfg["input_shape"]
    )
    average_pooling_inputs = torch.randn(average_pooling_cfg["input_shape"])
    resize_inputs = torch.randn(resize_cfg["input_shape"])
    # print network
    # summary(conv, input_data=conv_inputs, col_names=("input_size", "output_size", "num_params"), device=torch.device('cpu'))
    # forward
    conv_outputs = conv(conv_inputs)
    add2d_outputs = add2d(*add2d_inputs)
    add2d_relu_outputs = add2d_relu(*add2d_inputs)
    mul2d_outputs = mul2d(*mul2d_inputs)
    mul2d_relu_outputs = mul2d_relu(*mul2d_inputs)
    global_average_pooling_outputs = global_average_pooling(
        global_average_pooling_inputs
    )
    average_pooling_outputs = average_pooling(average_pooling_inputs)
    resize_outputs = resize(resize_inputs)

    print(f"Test {os.path.basename(sys.argv[0])} Module End...")
    pass
