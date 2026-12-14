import argparse
import hashlib
import json
import pathlib
import struct
import sys

from esp_ppq.parser import espdl

FLATBUFFERS = pathlib.Path(espdl.__file__).resolve().parent
sys.path.insert(0, str(FLATBUFFERS))
sys.path.insert(0, str(FLATBUFFERS / "FlatBuffers"))

from Dl.Model import Model
from esp_ppq.parser.espdl.helper import printable_attribute, printable_value_info

MODEL_NAME = "doanet_int16_no_stft_streaming_mf1536.espdl"
EXPECTED_CACHE_WINDOWS = [3, 3, 5, 9, 17, 3, 5, 9]


def inspect(path):
    raw = path.read_bytes()
    if raw[:4] != b"EDL2" or len(raw) < 16 or len(raw) % 16:
        raise ValueError(f"Invalid unencrypted EDL2 container: {path}")
    mode, size = struct.unpack_from("<II", raw, 4)
    if mode != 0 or size != len(raw) - 16:
        raise ValueError(f"Unexpected encryption or payload size: {path}")
    model = Model.GetRootAs(raw[16:])
    graph = model.Graph()
    result = {
        "file_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "inputs": [
            printable_value_info(graph.Input(i)) for i in range(graph.InputLength())
        ],
        "outputs": [
            printable_value_info(graph.Output(i)) for i in range(graph.OutputLength())
        ],
        "streaming_caches": [],
    }
    if graph.InputLength() != 2 or graph.OutputLength() != 1:
        raise ValueError(
            f"Expected two inputs and one output, got {graph.InputLength()} and {graph.OutputLength()}"
        )
    value_infos = [graph.Input(0), graph.Input(1), graph.Output(0)]
    exponents = [
        [value.Exponents(index) for index in range(value.ExponentsLength())]
        for value in value_infos
    ]
    result["input_exponents"] = exponents[:2]
    result["output_exponents"] = exponents[2:]
    expected = (
        ("INT16", "1x4x514x9", -11),
        ("INT16", "1x4x128", -17),
        ("INT16", "1x360x9", -15),
    )
    actual = (*result["inputs"], *result["outputs"])
    if len(actual) != 3:
        raise ValueError(f"Expected two inputs and one output, got {actual}")
    for values, actual_exponents, (dtype, shape, exponent) in zip(
        actual, exponents, expected
    ):
        if dtype not in values or shape not in values or actual_exponents != [exponent]:
            raise ValueError(
                f"Model contract mismatch: expected {(dtype, shape, exponent)}, "
                f"got {values} with exponents {actual_exponents}"
            )
    for index in range(graph.NodeLength()):
        node = graph.Node(index)
        if node.OpType() != b"StreamingCache":
            continue
        attributes = [
            printable_attribute(node.Attribute(i))
            for i in range(node.AttributeLength())
        ]
        if not any(value.startswith("frame_axis = 2") for value in attributes):
            raise ValueError(f"Unexpected StreamingCache axis: {attributes}")
        if not any(value == "quant_type = 'S16'" for value in attributes):
            raise ValueError(f"Unexpected StreamingCache precision: {attributes}")
        result["streaming_caches"].append(
            {"name": node.Name().decode(), "attributes": attributes}
        )
    windows = [
        int(attribute.split("=")[1])
        for cache in result["streaming_caches"]
        for attribute in cache["attributes"]
        if attribute.startswith("window_size = ")
    ]
    if windows != EXPECTED_CACHE_WINDOWS:
        raise ValueError(
            f"Expected {EXPECTED_CACHE_WINDOWS} cache windows, got {windows}"
        )
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Validate the production DOAnet EDL2 model contract"
    )
    parser.add_argument(
        "--model-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[3]
        / "models"
        / "doanet"
        / "models",
    )
    parser.add_argument("--targets", default="esp32p4,esp32s31,esp32s3")
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()
    report = {
        target: inspect(args.model_root / target / MODEL_NAME)
        for target in args.targets.split(",")
    }
    if len(set(item["sha256"] for item in report.values())) != len(report):
        raise ValueError(
            "Target models must be independently exported, not identical binary copies"
        )
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
