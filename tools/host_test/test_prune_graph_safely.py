#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Host test for prune_graph_safely() of the YOLO26 quantization example.

Needs esp-ppq, torch and onnx. Runs on CPU.
"""

import pathlib
import sys
import types

import pytest
import torch
from esp_ppq.api import load_onnx_graph
from esp_ppq.executor import TorchExecutor
from onnx import TensorProto, helper, save

SCRIPTS_DIR = (
    pathlib.Path(__file__).resolve().parents[2]
    / "examples/tutorial/how_to_quantize_model/quantize_yolo26/scripts"
)


@pytest.fixture
def prune_graph_safely(monkeypatch):
    # notebook_helpers imports modules which this function does not use.
    for name, attrs in {
        "cv2": (),
        "config": ("QATConfig",),
        "export": ("apply_export_patches", "ESP_YOLO"),
    }.items():
        module = types.ModuleType(name)
        module.__dict__.update(dict.fromkeys(attrs))
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    from notebook_helpers import prune_graph_safely

    return prune_graph_safely


def _value_info(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


@pytest.mark.parametrize(
    "pruned, kept, expected",
    [("yb", "ya", [[1.0, 2.0]]), ("ya", "yb", [[3.0, 4.0]])],
)
def test_prune_one_split_output(prune_graph_safely, tmp_path, pruned, kept, expected):
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Split", ["x"], ["a", "b"], name="split", axis=1),
                helper.make_node("Relu", ["a"], ["ya"], name="relu_a"),
                helper.make_node("Relu", ["b"], ["yb"], name="relu_b"),
            ],
            "split_graph",
            [_value_info("x", [1, 4])],
            [_value_info("ya", [1, 2]), _value_info("yb", [1, 2])],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=8,
    )
    path = str(tmp_path / "split.onnx")
    save(model, path)
    graph = load_onnx_graph(path)

    graph.outputs.pop(pruned)
    prune_graph_safely(graph)
    cloned = graph.copy()

    assert len(cloned.operations) == 2
    assert pruned not in cloned.variables
    assert list(cloned.outputs) == [kept]
    executor = TorchExecutor(cloned, device="cpu")
    output = executor.forward(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))[0]
    assert output.tolist() == expected
