import argparse
import os
import pathlib
import sys

import numpy as np
import torch
from torch import nn

GI_ROOT = pathlib.Path(
    os.environ.get(
        "DOANET_GI_ROOT",
        pathlib.Path(__file__).resolve().parents[4] / "third_party" / "GI-DOAEnet",
    )
)
sys.path.insert(0, str(GI_ROOT))

from model.main import GI_DOAEnet

FS = 16000
R_IDEAL = 0.05
MIC_IDEAL = R_IDEAL * np.array(
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
    dtype=np.float32,
)
R_MEASURED = 0.0495
MIC_MEASURED = R_MEASURED * np.array(
    [
        [1.0, 0.0, 0.0],
        [np.cos(np.deg2rad(87.564)), np.sin(np.deg2rad(87.564)), 0.0],
        [-1.0, 0.0, 0.0],
        [np.cos(np.deg2rad(-92.436)), np.sin(np.deg2rad(-92.436)), 0.0],
    ],
    dtype=np.float32,
)


class ExportConvSTFT(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.register_buffer("weight", source.weight.detach().clone())
        self.stride = source.stride
        self.win_len = source.win_len

    def forward(self, inputs, cplx=True):
        batch, channels, length = inputs.shape
        pad_size = (self.stride - length) % self.stride
        if pad_size:
            inputs = nn.functional.pad(inputs, (0, pad_size))
        outputs = nn.functional.conv2d(
            inputs.reshape(batch, 1, channels, -1),
            self.weight.unsqueeze(2),
            stride=(1, self.stride),
        )
        frames = outputs.shape[-1]
        outputs = outputs.permute(0, 2, 1, 3).reshape(batch, channels, 2, -1, frames)
        return outputs[:, :, 0], outputs[:, :, 1]


class ExportMultiheadAttention(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.in_proj_weight = source.in_proj_weight
        self.in_proj_bias = source.in_proj_bias
        self.out_proj = source.out_proj
        self.num_heads = source.num_heads
        self.head_dim = source.head_dim

    def forward(self, query, key, value):
        sequence, batch, embed = query.shape
        q = nn.functional.linear(
            query, self.in_proj_weight[:embed], self.in_proj_bias[:embed]
        )
        k = nn.functional.linear(
            key,
            self.in_proj_weight[embed : 2 * embed],
            self.in_proj_bias[embed : 2 * embed],
        )
        v = nn.functional.linear(
            value, self.in_proj_weight[2 * embed :], self.in_proj_bias[2 * embed :]
        )
        q = q.reshape(sequence, batch * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.reshape(sequence, batch * self.num_heads, self.head_dim).transpose(0, 1)
        v = v.reshape(sequence, batch * self.num_heads, self.head_dim).transpose(0, 1)
        weights = torch.softmax(
            torch.bmm(q, k.transpose(1, 2)) * self.head_dim**-0.5, dim=-1
        )
        output = torch.bmm(weights, v).transpose(0, 1).reshape(sequence, batch, embed)
        return self.out_proj(output), None


def conv2d_1d(module, x):
    batched_channels = x.dim() == 3
    if batched_channels:
        x = x.unsqueeze(2)
    outputs = nn.functional.conv2d(
        x,
        module.weight.unsqueeze(2),
        module.bias,
        (1, module.stride[0]),
        (0, 0),
        (1, module.dilation[0]),
        module.groups,
    )
    return outputs.squeeze(2) if batched_channels else outputs


class ExportCIFE(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.init_BN = source.init_BN
        self.init_ConvBlock = source.init_ConvBlock
        self.ResidualConvBlocks = source.ResidualConvBlocks

    def forward(self, x):
        x = x.permute(0, 2, 1, 3)
        x = self.init_BN(x)
        x = self.init_ConvBlock(x)
        for block in self.ResidualConvBlocks:
            x = block(x)
        return x.permute(0, 2, 1, 3)


class ExportConvBlock(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.conv1d = source.conv1d
        self.conv1d.padding = (0,)
        self.norm = source.norm
        self.activation = source.activation
        self.padding = source.padding

    def forward(self, x):
        x = nn.functional.pad(x, (self.padding, 0))
        return self.norm(self.activation(conv2d_1d(self.conv1d, x)))


class ExportResidualBlock(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.pw_conv1d = source.pw_conv1d
        self.dw_conv1d = source.dw_conv1d
        self.dw_conv1d.padding = (0,)
        self.pw_norm = source.pw_norm
        self.dw_norm = source.dw_norm
        self.activation = source.activation
        self.padding = source.padding

    def forward(self, x):
        out = self.pw_norm(self.activation(conv2d_1d(self.pw_conv1d, x)))
        out = nn.functional.pad(out, (self.padding, 0))
        out = self.dw_norm(self.activation(conv2d_1d(self.dw_conv1d, out)))
        return out + x


class ExportBatchNorm(nn.Module):
    def __init__(self, source):
        super().__init__()
        scale = source.weight / torch.sqrt(source.running_var + source.eps)
        shift = source.bias - source.running_mean * scale
        self.register_buffer("scale", scale.detach())
        self.register_buffer("shift", shift.detach())

    def forward(self, x):
        scale = self.scale.unsqueeze(0).unsqueeze(-1)
        shift = self.shift.unsqueeze(0).unsqueeze(-1)
        if x.dim() == 4:
            batch, features, channels, frames = x.shape
            x = x.permute(0, 2, 1, 3).reshape(batch * channels, features, frames)
            x = x * scale + shift
            return x.reshape(batch, channels, features, frames).permute(0, 2, 1, 3)
        return x * scale + shift


class ExportLayerNorm(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.gamma = source.gamma
        self.beta = source.beta
        self.feature_size = source.feature_size

    def forward(self, x):
        x = x.transpose(1, -1)
        x = nn.functional.layer_norm(
            x, (self.feature_size,), self.gamma, self.beta, 1e-8
        )
        return x.transpose(1, -1)


def export_rnn_forward(self, x):
    from model.util import channelwise_softmax_aggregation

    batch, channels, features, frames = x.shape
    out = channelwise_softmax_aggregation(x.clone(), std=True)
    out = out.permute(2, 0, 1)
    out = self.rnn(out)[0]
    out = out.reshape(frames, batch, features).permute(1, 2, 0)
    out = self.activation(out)
    out = self.linear(out.transpose(-2, -1))
    out = self.norm_rnn(out.transpose(-2, -1))
    return out.reshape(batch, 1, features, frames)


class ExportSpatialSpectrumMapping(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.ResidualConvBlocks = source.ResidualConvBlocks
        self.mapping_layers = source.mapping_layers

    def forward(self, x):
        from model.util import channelwise_softmax_aggregation

        x = channelwise_softmax_aggregation(x, std=True)
        for residual, mapping in zip(self.ResidualConvBlocks, self.mapping_layers):
            x = residual(x)
            output = mapping(x.transpose(1, 2)).transpose(1, 2)
        return output.sigmoid()


class GiDoaDeployment(nn.Module):
    def __init__(self, model):
        super().__init__()
        import os
        import types

        self.stop_after = os.environ.get("DOANET_STOP_AFTER", "ssmb")
        model.STFT = ExportConvSTFT(model.STFT)
        model.CIFE.init_BN = ExportBatchNorm(model.CIFE.init_BN)
        model.CIFE.init_ConvBlock = ExportConvBlock(model.CIFE.init_ConvBlock)
        model.CIFE.init_ConvBlock.norm = ExportBatchNorm(model.CIFE.init_ConvBlock.norm)
        for index, block in enumerate(model.CIFE.ResidualConvBlocks):
            block = ExportResidualBlock(block)
            block.pw_norm = ExportBatchNorm(block.pw_norm)
            block.dw_norm = ExportBatchNorm(block.dw_norm)
            model.CIFE.ResidualConvBlocks[index] = block
        model.CIFE = ExportCIFE(model.CIFE)
        for block in model.STDPBs.dualpath_block_list:
            block.mhsa = ExportMultiheadAttention(block.mhsa)
            block.norm_mhsa = ExportLayerNorm(block.norm_mhsa)
            block.norm_rnn = ExportLayerNorm(block.norm_rnn)
            block.rnn_forward = types.MethodType(export_rnn_forward, block)
        for index, block in enumerate(model.SSMBs.ResidualConvBlocks):
            block = ExportResidualBlock(block)
            block.pw_norm = ExportLayerNorm(block.pw_norm)
            block.dw_norm = ExportLayerNorm(block.dw_norm)
            model.SSMBs.ResidualConvBlocks[index] = block
        model.SSMBs = ExportSpatialSpectrumMapping(model.SSMBs)
        self.model = model

    def finish_features(self, x, mpe):
        batch, channels, features, frames = x.shape
        mpe = mpe.unsqueeze(-1)
        for index, block in enumerate(self.model.STDPBs.dualpath_block_list):
            x = block(x, mpe)
            x = x.reshape(batch, channels, features, frames)
            if self.stop_after == f"block{index}":
                return x
        return self.model.SSMBs(x)

    def forward(self, audio, mpe=None):
        if self.stop_after == "no_stft":
            return self.finish_features(self.model.CIFE(audio), mpe)
        stft_r, stft_i = self.model.STFT(audio)
        if self.stop_after == "stft_real":
            return stft_r
        x = torch.cat([stft_r, stft_i], dim=2)
        if self.stop_after == "stft":
            return x + mpe.mean(dim=2, keepdim=True).unsqueeze(-1) * 0.0
        x = self.model.CIFE(x)
        if self.stop_after == "cife":
            return x + mpe.unsqueeze(-1) * 0.0
        return self.finish_features(x, mpe)


def load_models(checkpoint=None):
    checkpoint = checkpoint or GI_ROOT / "pretrained" / "GI_DOAEnet_PM.tar"
    original = GI_DOAEnet(MPE_type="PM")
    original.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    original.eval()
    import copy

    deployment = GiDoaDeployment(copy.deepcopy(original))
    deployment.eval()
    return original, deployment


def microphone_positions(variant):
    if variant == "ideal":
        return MIC_IDEAL.copy()
    if variant == "measured":
        return MIC_MEASURED.copy()
    raise ValueError(variant)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--samples", type=int, default=16000)
    parser.add_argument("--variant", choices=["ideal", "measured"], default="ideal")
    parser.add_argument("--checkpoint", type=pathlib.Path)
    args = parser.parse_args()

    original, deployment = load_models(args.checkpoint)
    mic = microphone_positions(args.variant)
    audio = torch.randn(1, 4, args.samples)
    mic_tensor = torch.from_numpy(mic).unsqueeze(0)
    with torch.no_grad():
        mpe = original.MPE(mic_tensor)
        reference = original(audio, mic_tensor)[:, -1]
        exported = deployment(audio, mpe)
    error = (reference - exported).abs().max().item()
    if error > 1e-5:
        raise RuntimeError(f"Deployment wrapper mismatch: {error}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    traced = torch.jit.trace(deployment, (audio, mpe), strict=False)
    torch.onnx.export(
        traced,
        (audio, mpe),
        args.output,
        input_names=["audio", "mpe"],
        output_names=["spatial_spectrum"],
        opset_version=18,
        dynamo=False,
    )
    print(f"Wrapper max error: {error}")
    print(f"Output shape: {tuple(exported.shape)}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
