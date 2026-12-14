import argparse
import json
import os
import pathlib

import numpy as np
import pandas as pd
import torch
import esp_ppq.lib as PFL
from esp_ppq import QuantizationSettingFactory
from esp_ppq.api import (
    espdl_quantize_torch,
    generate_test_value,
    insert_streaming_cache_on_var,
)
from esp_ppq.core import (
    DataType,
    TargetPlatform,
    convert_any_to_numpy,
    convert_any_to_torch_tensor,
)
from esp_ppq.executor.torch import TorchExecutor
from esp_ppq.quantization.quantizer.EspdlQuantizer import BaseEspdlQuantizer

from calibration import make_loader
from gi_doaenet_export import load_models

EXAMPLE = pathlib.Path(__file__).resolve().parents[1]
MODEL_ROOT = EXAMPLE.parents[1] / "models" / "doanet" / "models"
GI_OFFSET = 357.4093


def circ_diff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def use_per_tensor_weights():
    original = BaseEspdlQuantizer.create_espdl_quant_config

    def create_config(self, operation, *args, **kwargs):
        config = original(self, operation, *args, **kwargs)
        if operation.type in {"Conv", "ConvTranspose", "Gemm"}:
            for index in range(1, operation.num_of_input):
                parameter_config = config.input_quantization_config[index]
                parameter_config.channel_axis = None
                parameter_config.policy = self.quantize_policy
        return config

    BaseEspdlQuantizer.create_espdl_quant_config = create_config


def stft_frame_count(samples, hop):
    if hop <= 0 or samples < 512:
        raise ValueError("hop must be positive and samples must be at least 512")
    return (samples - 512) // hop + 1


def model_frame_count(samples, hop, feature_pool):
    frames = stft_frame_count(samples, hop)
    if feature_pool <= 0 or frames % feature_pool != 0:
        raise ValueError("STFT frame count must be divisible by feature_pool")
    return frames // feature_pool


def sanitize_streaming_shapes(graph, chunk_samples, stft_hop=128, feature_pool=1):
    stream_frames = model_frame_count(chunk_samples, stft_hop, feature_pool)
    if stream_frames < 1:
        raise ValueError("chunk_samples and hop produce no STFT frames")
    attention_frames = stream_frames * 16
    for variable in graph.variables.values():
        original_shape = (
            list(variable.shape) if isinstance(variable.shape, list) else variable.shape
        )
        value = convert_any_to_numpy(variable.value)
        if value is not None and list(value.shape) == original_shape:
            for axis, size in enumerate(original_shape):
                if size == 497:
                    value = np.take(value, indices=range(stream_frames), axis=axis)
                elif size == 64000:
                    value = np.take(value, indices=range(chunk_samples), axis=axis)
                elif size == 7952:
                    value = np.take(value, indices=range(attention_frames), axis=axis)
            if list(value.shape) != original_shape:
                variable.value = convert_any_to_torch_tensor(value.copy())
        if isinstance(variable.shape, list):
            variable.shape = [
                (
                    chunk_samples
                    if size == 64000
                    else (
                        stream_frames
                        if size == 497
                        else attention_frames if size == 7952 else size
                    )
                )
                for size in variable.shape
            ]
        if variable.dtype == DataType.INT64:
            value = convert_any_to_numpy(variable.value)
            if value is not None:
                value = np.where(value == 64000, chunk_samples, value)
                value = np.where(value == 497, stream_frames, value)
                value = np.where(value == 7952, attention_frames, value)
                variable.value = convert_any_to_torch_tensor(value.astype(np.int64))
    return graph


def causal_streaming_table(graph):
    table = []
    conv_names = ["/CIFE/init_ConvBlock/Conv"] + [
        f"/CIFE/ResidualConvBlocks.{block}/Conv_1" for block in range(4)
    ]
    for op_name, window in zip(conv_names, (3, 3, 5, 9, 17)):
        op = graph.operations[op_name]
        table.append(
            insert_streaming_cache_on_var(op.inputs[0].name, window, op_name, 2)
        )
    for block, window in enumerate((3, 5, 9)):
        op_name = f"/SSMBs/ResidualConvBlocks.{block}/Unsqueeze_1"
        op = graph.operations[op_name]
        table.append(
            insert_streaming_cache_on_var(op.inputs[0].name, window, op_name, 2)
        )
    return table


def fuse_channel_aggregations(graph):
    targets = [(f"/dualpath_block_list.{block}", "Concat_4") for block in range(4)]
    targets.append(("/SSMBs", "Concat"))
    for prefix, concat_name in targets:
        first = graph.operations[f"{prefix}/Softmax"]
        last = graph.operations[f"{prefix}/{concat_name}"]
        ordered_names = [op.name for op in graph.topological_sort()]
        op_names = ordered_names[
            ordered_names.index(first.name) : ordered_names.index(last.name) + 1
        ]
        input_var = first.inputs[0]
        output_var = last.outputs[0]
        created = graph.create_operation(
            op_type="ChannelAggregation",
            name=f"{prefix}/ChannelAggregation",
            attributes={"quant_type": "F32"},
            platform=last.platform,
            inputs=[input_var],
            outputs=[output_var],
        )
        for name in op_names:
            graph.remove_operation(graph.operations[name])
        input_var.dest_ops[:] = [
            op for op in input_var.dest_ops if op.name != created.name
        ]
        input_var.dest_ops.append(created)
        output_var.source_op = created


def prepare_causal_streaming_graph(
    graph, chunk_samples, fuse_aggregation=False, stft_hop=128, feature_pool=1
):
    from esp_ppq.parser.espdl.espdl_streaming import StreamingTable

    sanitize_streaming_shapes(graph, chunk_samples, stft_hop, feature_pool)
    if fuse_aggregation:
        fuse_channel_aggregations(graph)
    stream_frames = model_frame_count(chunk_samples, stft_hop, feature_pool)
    if os.environ.get("DOANET_DUMP_GRAPH") == "1":
        lines = [
            f"{op.name} {op.type} inputs={[(v.name, v.shape) for v in op.inputs]} "
            f"outputs={[(v.name, v.shape) for v in op.outputs]} attrs={op.attributes}"
            for op in graph.topological_sort()
        ]
        (EXAMPLE / "quantize" / "output" / "stream_prepare_graph.txt").write_text(
            "\n".join(lines)
        )
    for op in graph.operations.values():
        if op.type == "Conv" and op.name.startswith("/CIFE/"):
            op.attributes["pads"] = [0, 0, 0, 0]
    for block, window in enumerate((3, 5, 9)):
        prefix = f"/SSMBs/ResidualConvBlocks.{block}"
        cached_frames = stream_frames + window - 1
        graph.remove_operation(graph.operations[f"{prefix}/Pad"], keep_coherence=True)
        unsqueeze = graph.operations[f"{prefix}/Unsqueeze_1"]
        unsqueeze.outputs[0].shape = [1, 256, 1, cached_frames]
        transpose = unsqueeze.outputs[0].dest_ops[0]
        perm = transpose.attributes["perm"]
        transpose.outputs[0].shape = [
            unsqueeze.outputs[0].shape[index] for index in perm
        ]
    StreamingTable().append(causal_streaming_table(graph))
    return graph


def evaluate(model, graph, dataset):
    executor = TorchExecutor(graph=graph, device="cpu")
    rows = []
    with torch.no_grad():
        for index, (audio, mpe) in enumerate(dataset):
            audio = audio.unsqueeze(0)
            mpe = mpe.unsqueeze(0)
            reference = model(audio, mpe).numpy()
            quantized = executor.forward([audio, mpe])[0].numpy()
            ref_az = reference.argmax(axis=1)[0].astype(float)
            quant_az = quantized.argmax(axis=1)[0].astype(float)
            gt = dataset.records[index]["speech_doa_deg"]
            keep = np.arange(ref_az.size) >= 46
            ref_err = np.abs(circ_diff((ref_az[keep] - GI_OFFSET) % 360.0, gt))
            quant_err = np.abs(circ_diff((quant_az[keep] - GI_OFFSET) % 360.0, gt))
            agreement = np.abs(circ_diff(quant_az[keep], ref_az[keep]))
            noise = float(np.sum((reference - quantized) ** 2))
            signal = float(np.sum(reference**2))
            rows.append(
                {
                    "file": dataset.records[index]["name"],
                    "snr_db": dataset.records[index]["snr_db"],
                    "noise_type": dataset.records[index]["noise_type"],
                    "frames": int(keep.sum()),
                    "spectrum_snr_db": float(
                        10 * np.log10((signal + 1e-12) / (noise + 1e-12))
                    ),
                    "reference_mae": float(ref_err.mean()),
                    "int16_mae": float(quant_err.mean()),
                    "reference_w10": float(100 * (ref_err <= 10).mean()),
                    "int16_w10": float(100 * (quant_err <= 10).mean()),
                    "reference_w20": float(100 * (ref_err <= 20).mean()),
                    "int16_w20": float(100 * (quant_err <= 20).mean()),
                    "argmax_agreement": float(100 * (agreement == 0).mean()),
                    "argmax_within_1deg": float(100 * (agreement <= 1).mean()),
                }
            )
    return rows


def summarize(rows):
    df = pd.DataFrame(rows)
    result = {}
    for key, group in df.groupby("snr_db", dropna=False):
        weights = group.frames
        name = "quiet" if pd.isna(key) else str(int(key))
        result[name] = {
            "files": len(group),
            "frames": int(weights.sum()),
            "spectrum_snr_db": float(group.spectrum_snr_db.mean()),
            "reference_mae": float(np.average(group.reference_mae, weights=weights)),
            "int16_mae": float(np.average(group.int16_mae, weights=weights)),
            "reference_w10": float(np.average(group.reference_w10, weights=weights)),
            "int16_w10": float(np.average(group.int16_w10, weights=weights)),
            "reference_w20": float(np.average(group.reference_w20, weights=weights)),
            "int16_w20": float(np.average(group.int16_w20, weights=weights)),
            "argmax_agreement": float(
                np.average(group.argmax_agreement, weights=weights)
            ),
            "argmax_within_1deg": float(
                np.average(group.argmax_within_1deg, weights=weights)
            ),
        }
    return result


def evaluate_cmu_chunks(model, graph, mpe, chunk_samples, source_dir):
    import soundfile as sf

    if not source_dir:
        raise ValueError("Provide --cmu-dir or set DOANET_CMU_DIR")
    source = pathlib.Path(source_dir)
    executor = TorchExecutor(graph=graph, device="cpu")
    rows = []
    with torch.no_grad():
        for angle in range(0, 360, 30):
            audio, sample_rate = sf.read(
                source / f"cmu_arctic_us_aew_a0001_angle_{angle:03d}deg.wav",
                dtype="float32",
                always_2d=True,
            )
            if sample_rate != 16000:
                raise ValueError("CMU audio must be 16 kHz")
            for chunk, start in enumerate(
                range(0, len(audio) - chunk_samples + 1, chunk_samples)
            ):
                samples = torch.from_numpy(
                    audio[start : start + chunk_samples, :4].T.copy()
                ).unsqueeze(0)
                reference = model(samples, mpe).numpy()
                quantized = executor.forward([samples, mpe])[0].numpy()
                rows.append(
                    {
                        "angle": angle,
                        "chunk": chunk,
                        "reference_bin": int(reference.argmax(axis=1)[0, -1]),
                        "int16_bin": int(quantized.argmax(axis=1)[0, -1]),
                    }
                )
    output = EXAMPLE / "output" / f"cmu_pc_int16_mf{chunk_samples}.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Wrote {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target", choices=["esp32p4", "esp32s31", "esp32s3"], required=True
    )
    parser.add_argument("--variant", choices=["ideal", "measured"], default="ideal")
    parser.add_argument("--samples", type=int, default=64000)
    parser.add_argument("--chunk-samples", type=int, default=128)
    parser.add_argument("--stft-hop", type=int, default=128)
    parser.add_argument("--feature-pool", type=int, default=1)
    parser.add_argument("--calib-steps", type=int, default=32)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--stateless", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument(
        "--quant-type", choices=["w8a8", "w8a16", "w16a16", "none"], default="w16a16"
    )
    parser.add_argument("--fp32-gru", action="store_true")
    parser.add_argument("--fp32-sigmoid", action="store_true")
    parser.add_argument("--feature-input", action="store_true")
    parser.add_argument("--fuse-aggregation", action="store_true")
    parser.add_argument("--full-quant", action="store_true")
    parser.add_argument("--per-tensor", action="store_true")
    parser.add_argument("--checkpoint", type=pathlib.Path)
    parser.add_argument(
        "--dataset",
        type=pathlib.Path,
        default=os.environ.get("DOANET_CALIBRATION_DATASET"),
    )
    parser.add_argument(
        "--cmu-dir",
        type=pathlib.Path,
        default=os.environ.get("DOANET_CMU_DIR"),
    )
    args = parser.parse_args()

    if args.per_tensor:
        use_per_tensor_weights()
    if os.environ.get("DOANET_DISABLE_TRANSPOSE_FUSE") == "1":
        from esp_ppq.parser.espdl.layout_patterns import FuseTransposePattern

        FuseTransposePattern.export = lambda self, op, graph, **kwargs: op
    original, model = load_models(args.checkpoint)
    loader, eval_dataset, steps = make_loader(
        original,
        args.variant,
        args.samples,
        args.calib_steps,
        feature_input=args.feature_input,
        dataset=args.dataset,
    )
    if steps < 8:
        raise ValueError("At least eight calibration clips are required")
    output_dir = MODEL_ROOT / args.target
    output_dir.mkdir(parents=True, exist_ok=True)
    first_audio, first_mpe = eval_dataset[0]
    stop_after = os.environ.get("DOANET_STOP_AFTER", "ssmb")
    input_shape = [[1, 4, args.samples], [1, 4, 128]]
    inputs = [first_audio.unsqueeze(0), first_mpe.unsqueeze(0)]
    if args.feature_input:
        input_shape = [[1, 4, 514, stft_frame_count(args.samples, 128)], [1, 4, 128]]
    if stop_after == "stft_real":
        input_shape = input_shape[:1]
        inputs = inputs[:1]
    common = dict(
        model=model,
        calib_dataloader=loader,
        calib_steps=steps,
        input_shape=input_shape,
        inputs=inputs,
        target=args.target,
        quant_type=args.quant_type,
        device="cpu",
        error_report=False,
        skip_export=False,
        export_config=False,
        export_test_values=True,
        verbose=1,
    )
    if stop_after == "stft_real":
        common["collate_fn"] = lambda batch: batch[0].to("cpu")
    dispatching = common.setdefault("dispatching_override", {})
    bn_adds = ["/CIFE/init_BN/Add", "/CIFE/init_ConvBlock/norm/Add"]
    bn_adds += [
        f"/CIFE/ResidualConvBlocks.{block}/{norm}/Add"
        for block in range(4)
        for norm in ("pw_norm", "dw_norm")
    ]
    bn_adds += [f"/CIFE/ResidualConvBlocks.{block}/Add" for block in range(4)]
    bn_adds += [
        f"/dualpath_block_list.{block}/{name}"
        for block in range(4)
        for name in ("Add", "Add_1", "Add_2")
    ]
    bn_adds += [f"/SSMBs/ResidualConvBlocks.{block}/Add" for block in range(3)]
    bn_adds += [f"/dualpath_block_list.{block}/mhsa/out_proj/Add" for block in range(4)]
    bn_adds += [f"/dualpath_block_list.{block}/linear/Add" for block in range(4)]
    bn_adds += [
        f"/dualpath_block_list.{block}/mhsa/{name}"
        for block in range(4)
        for name in ("Add", "Add_1", "Add_2")
    ]
    if not args.full_quant:
        dispatching.update({name: TargetPlatform.FP32 for name in bn_adds})
    sensitive = []
    for block in range(4):
        prefix_name = f"/dualpath_block_list.{block}"
        sensitive += [
            f"{prefix_name}/norm_mhsa/LayerNormalization",
            f"{prefix_name}/norm_rnn/LayerNormalization",
            f"{prefix_name}/Softmax",
            f"{prefix_name}/ReduceSum",
            f"{prefix_name}/ReduceMean",
            f"{prefix_name}/ReduceMean_1",
            f"{prefix_name}/Mul_2",
            f"{prefix_name}/Sub",
            f"{prefix_name}/Mul_3",
            f"{prefix_name}/Mul_4",
            f"{prefix_name}/Div",
            f"{prefix_name}/Sqrt",
            f"{prefix_name}/Concat_4",
        ]
    for block in range(3):
        sensitive += [
            f"/SSMBs/ResidualConvBlocks.{block}/{norm}/LayerNormalization"
            for norm in ("pw_norm", "dw_norm")
        ]
    sensitive += [
        f"/SSMBs/{name}"
        for name in (
            "Softmax",
            "ReduceSum",
            "ReduceMean",
            "ReduceMean_1",
            "Mul_2",
            "Sub",
            "Mul_3",
            "Mul_4",
            "Div",
            "Sqrt",
            "Concat",
        )
    ]
    if not args.full_quant:
        dispatching.update({name: TargetPlatform.FP32 for name in sensitive})
    else:
        dispatching.update(
            {
                "/CIFE/ResidualConvBlocks.0/dw_norm/Mul_1": TargetPlatform.FP32,
                "/CIFE/ResidualConvBlocks.3/dw_norm/Mul_1": TargetPlatform.FP32,
            }
        )
    if args.fp32_gru:
        dispatching.update(
            {
                f"/dualpath_block_list.{block}/rnn/GRU{suffix}": TargetPlatform.FP32
                for block in range(4)
                for suffix in ("", "_1")
            }
        )
    if args.fp32_sigmoid:
        dispatching["/SSMBs/Sigmoid"] = TargetPlatform.FP32
    prefix = (
        {"w8a8": "int8", "w8a16": "w8a16", "w16a16": "int16"}[args.quant_type]
        if args.quant_type != "none"
        else "fp32"
    )
    if args.fuse_aggregation:
        prefix += "_aggfuse"
    if args.stft_hop != 128:
        prefix += f"_hop{args.stft_hop}"
    if args.feature_pool != 1:
        prefix += f"_pool{args.feature_pool}"
    if args.full_quant:
        prefix += "_fullq"
    if args.per_tensor:
        prefix += "_pertensor"
    if args.fp32_gru:
        prefix += "_gru_fp32"
    if args.fp32_sigmoid:
        prefix += "_sigmoid_fp32"
    if args.quant_type == "none":
        prefix = "fp32"
    stop_after = os.environ.get("DOANET_STOP_AFTER", "ssmb")
    if stop_after != "ssmb":
        prefix += f"_{stop_after}"
    offline_path = output_dir / f"doanet_{prefix}_offline.espdl"
    graph = espdl_quantize_torch(espdl_export_file=str(offline_path), **common)
    print(f"Wrote {offline_path}")
    if os.environ.get("DOANET_DUMP_GRAPH") == "1":
        lines = []
        for op in graph.topological_sort():
            lines.append(
                f"{op.name} {op.type} inputs={[(v.name, v.shape) for v in op.inputs]} "
                f"outputs={[(v.name, v.shape) for v in op.outputs]} attrs={op.attributes}"
            )
        (EXAMPLE / "quantize" / "output" / "exported_graph.txt").write_text(
            "\n".join(lines)
        )

    if args.streaming:
        suffix = "" if args.chunk_samples == 512 else f"_mf{args.chunk_samples}"
        stream_path = output_dir / f"doanet_{prefix}_streaming{suffix}.espdl"
        streaming_common = dict(common)
        streaming_common["export_test_values"] = False
        streaming_setting = QuantizationSettingFactory.espdl_setting()
        streaming_setting.fusion_setting.align_quantization = False
        streaming_common["setting"] = streaming_setting
        streaming_input = {"onnx::Reshape_0": [1, 4, args.chunk_samples]}
        if args.feature_input:
            streaming_input = {
                "onnx::Reshape_0": [
                    1,
                    4,
                    514,
                    model_frame_count(
                        args.chunk_samples, args.stft_hop, args.feature_pool
                    ),
                ]
            }
        stream_graph = espdl_quantize_torch(
            espdl_export_file=str(stream_path),
            auto_streaming=True,
            streaming_input_shape=streaming_input,
            streaming_custom_passes=lambda graph: prepare_causal_streaming_graph(
                graph,
                args.chunk_samples,
                args.fuse_aggregation,
                args.stft_hop,
                args.feature_pool,
            ),
            **streaming_common,
        )
        if os.environ.get("DOANET_DUMP_GRAPH") == "1":
            lines = []
            for op in stream_graph.topological_sort():
                lines.append(
                    f"{op.name} {op.type} inputs={[(v.name, v.shape) for v in op.inputs]} "
                    f"outputs={[(v.name, v.shape) for v in op.outputs]} attrs={op.attributes}"
                )
            (EXAMPLE / "quantize" / "output" / "exported_stream_graph.txt").write_text(
                "\n".join(lines)
            )
        print(f"Wrote {stream_path}")

    if args.stateless:
        suffix = "" if args.chunk_samples == 512 else f"_mf{args.chunk_samples}"
        stateless_path = output_dir / f"doanet_{prefix}_stateless{suffix}.espdl"
        stateless_common = dict(common)
        stateless_common["export_test_values"] = False
        stateless_common["skip_export"] = True
        stateless_setting = QuantizationSettingFactory.espdl_setting()
        stateless_setting.fusion_setting.align_quantization = False
        stateless_common["setting"] = stateless_setting
        stateless_graph = espdl_quantize_torch(
            espdl_export_file=str(stateless_path), **stateless_common
        )
        sanitize_streaming_shapes(
            stateless_graph, args.chunk_samples, args.stft_hop, args.feature_pool
        )
        executor = TorchExecutor(graph=stateless_graph, device="cpu")
        executor.tracing_operation_meta(
            inputs=[
                first_audio[:, : args.chunk_samples].unsqueeze(0),
                first_mpe.unsqueeze(0),
            ]
        )
        if os.environ.get("DOANET_EVAL_CMU") == "1":
            evaluate_cmu_chunks(
                model,
                stateless_graph,
                first_mpe.unsqueeze(0),
                args.chunk_samples,
                args.cmu_dir,
            )
        values_for_test = None
        if os.environ.get("DOANET_STATELESS_TEST") == "1":
            output_names = [
                "/STFT/Gather_output_0",
                "/CIFE/init_BN/Reshape_output_0",
                "/CIFE/init_BN/Mul_output_0",
                "/CIFE/init_BN/Add_output_0",
                "/CIFE/init_ConvBlock/Conv_output_0",
                *(
                    f"/CIFE/ResidualConvBlocks.{block}/Add_output_0"
                    for block in range(4)
                ),
                "/dualpath_block_list.0/Add_output_0",
                "/dualpath_block_list.0/Add_1_output_0",
                "/dualpath_block_list.0/mhsa/out_proj/Add_output_0",
                "/dualpath_block_list.0/rnn/GRU_output_0",
                "/dualpath_block_list.0/rnn/GRU_1_output_0",
                "/dualpath_block_list.0/linear/Add_output_0",
                *(f"/dualpath_block_list.{block}/Add_2_output_0" for block in range(4)),
                "/SSMBs/Concat_output_0",
                *(
                    f"/SSMBs/ResidualConvBlocks.{block}/Add_output_0"
                    for block in range(3)
                ),
                *stateless_graph.outputs.keys(),
            ]
            if os.environ.get("DOANET_TEST_FINAL_ONLY") == "1":
                output_names = list(stateless_graph.outputs.keys())
            test_inputs = [
                first_audio[:, : args.chunk_samples].unsqueeze(0),
                first_mpe.unsqueeze(0),
            ]
            if "DOANET_TEST_CMU_ANGLE" in os.environ:
                import soundfile as sf

                angle = int(os.environ["DOANET_TEST_CMU_ANGLE"])
                if not args.cmu_dir:
                    raise ValueError("Provide --cmu-dir or set DOANET_CMU_DIR")
                cmu_path = (
                    args.cmu_dir / f"cmu_arctic_us_aew_a0001_angle_{angle:03d}deg.wav"
                )
                cmu_audio, sample_rate = sf.read(
                    cmu_path, dtype="float32", always_2d=True
                )
                if sample_rate != 16000:
                    raise ValueError("CMU audio must be 16 kHz")
                test_inputs[0] = torch.from_numpy(
                    cmu_audio[: args.chunk_samples, :4].T.copy()
                ).unsqueeze(0)
            values_for_test = generate_test_value(
                stateless_graph,
                "cpu",
                test_inputs,
                output_names,
            )
        if args.target == "esp32s3":
            export_platform = {
                "w8a8": TargetPlatform.ESPDL_S3_INT8,
                "w8a16": TargetPlatform.ESPDL_S3_W8A16,
                "w16a16": TargetPlatform.ESPDL_S3_INT16,
                "none": TargetPlatform.FP32,
            }[args.quant_type]
        else:
            export_platform = {
                "w8a8": TargetPlatform.ESPDL_INT8,
                "w8a16": TargetPlatform.ESPDL_W8A16,
                "w16a16": TargetPlatform.ESPDL_INT16,
                "none": TargetPlatform.FP32,
            }[args.quant_type]
        PFL.Exporter(platform=export_platform).export(
            file_path=str(stateless_path),
            graph=stateless_graph,
            export_config=False,
            values_for_test=values_for_test,
            metadata_props={"test_max_error": "0.05"} if values_for_test else None,
        )
        print(f"Wrote {stateless_path}")

    if args.evaluate:
        rows = evaluate(model, graph, eval_dataset)
        report = {
            "target": args.target,
            "variant": args.variant,
            "quant_type": args.quant_type,
            "feature_input": args.feature_input,
            "full_quant": args.full_quant,
            "samples_per_clip": args.samples,
            "calibration_clips": steps,
            "warmup_frames_excluded": 46,
            "summary": summarize(rows),
            "files": rows,
        }
        report_path = output_dir / f"doanet_{prefix}_accuracy.json"
        report_path.write_text(json.dumps(report, indent=2))
        pd.DataFrame(rows).to_csv(
            output_dir / f"doanet_{prefix}_accuracy.csv", index=False
        )
        print(json.dumps(report["summary"], indent=2))
        print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
