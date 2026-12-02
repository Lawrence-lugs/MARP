from copy import deepcopy

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from marp.compile import traverse_and_compile_nx_graph
from marp.mapping import NxModelMapping, QRAccModel


CORE_SIZE = (32, 32)
LOAD_ANALOG = "LOAD 00000010 00000002"
LOAD_WSACC = "LOAD 00000010 00000006"
LOAD_SCALER = "LOAD 00000010 00000007"
WSACC_WORDS = (0x04030201, 0x08070605, 0, 0, 0, 0, 0, 0)


@pytest.fixture
def chain():
    initializers = {
        "scale": np.array(0.25, dtype=np.float32),
        "activation_zero": np.array(0, dtype=np.uint8),
        "weight_zero": np.array(0, dtype=np.int8),
        "start": np.array([0], dtype=np.int64),
        "end": np.array([8], dtype=np.int64),
        "axis": np.array([1], dtype=np.int64),
    }

    def conv(name, source, weights, group=1):
        initializers[f"{name}_weights"] = weights.reshape(*weights.shape, 1, 1)
        return helper.make_node(
            "QLinearConv",
            [source, "scale", "activation_zero", f"{name}_weights", "scale", "weight_zero",
             "scale", "activation_zero"],
            [f"{name}_out"],
            name=name,
            group=group,
            kernel_shape=[1, 1],
        )

    # Three 8x32 matrices share bin A. B fills a 32x32 bin by itself.
    a_weights = (np.arange(256).reshape(32, 8) % 3 == 0).astype(np.int8)
    nodes = [
        conv("a_first", "x", a_weights),
        helper.make_node("Slice", ["a_first_out", "start", "end", "axis"], ["a_slice"], name="slice_a"),
        conv("wsacc", "a_slice", np.arange(1, 9, dtype=np.int8).reshape(8, 1), group=8),
        conv("a_second", "wsacc_out", a_weights),
        conv("b", "a_second_out", np.ones((32, 32), dtype=np.int8)),
        helper.make_node("Slice", ["b_out", "start", "end", "axis"], ["b_slice"], name="slice_b"),
        conv("a_last", "b_slice", a_weights),
    ]
    graph = helper.make_graph(
        nodes,
        "weight_replay",
        [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 8, 1, 1])],
        [helper.make_tensor_value_info("a_last_out", TensorProto.UINT8, [1, 32, 1, 1])],
        [numpy_helper.from_array(value, name=name) for name, value in initializers.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    return model, {"x": np.full((1, 8, 1, 1), 32, dtype=np.uint8)}


def assert_emitted_payloads(commands, expected_loads):
    loads = []
    for i, command in enumerate(commands):
        if command in (LOAD_ANALOG, LOAD_WSACC):
            scaler = commands.index(LOAD_SCALER, i + 1)
            load_lines = commands[i + 1:scaler]
            assert all(line.startswith("LOAD 00000100 ") for line in load_lines)
            loads.append((command, tuple(int(line.split()[-1], 16) for line in load_lines)))
    assert loads == expected_loads


def test_ordered_bin_replay_matches_compiler_words(chain):
    model, inputs = chain
    mapping = NxModelMapping(deepcopy(model), imc_core_size=CORE_SIZE)
    cost_model = QRAccModel(mapping)
    trace = []
    commands = traverse_and_compile_nx_graph(model, inputs, imc_core_size=CORE_SIZE, weight_trace=trace)

    assert [row.decision.node_id for row in trace] == [0, 2, 3, 4, 6]
    assert [row.decision.node_name for row in trace] == ["a_first", "wsacc", "a_second", "b", "a_last"]
    first, wsacc, reuse, evict, reload = trace
    a, b = first.decision.bin_id, evict.decision.bin_id
    assert a is not None and b is not None and a != b
    assert [row.decision.bin_id for row in trace] == [a, None, a, b, a]
    assert [row.decision.previous_bin_id for row in trace] == [None, a, a, a, b]
    assert [row.decision.load_weights for row in trace] == [True, True, False, True, True]
    assert len(first.payload_words) == 32
    assert first.payload_words == reload.payload_words
    assert first.payload_words != evict.payload_words
    assert evict.payload_words == (0xFFFFFFFF,) * 32
    assert reuse.payload_words == ()
    assert wsacc.payload_words == WSACC_WORDS
    assert cost_model.predict_weight_rewrites() == 3
    assert cost_model.weight_times_written == {a: 2, b: 1}
    assert cost_model.weight_write_list == {1: a, 2: b, 3: a}
    assert_emitted_payloads(commands, [
        (LOAD_ANALOG, first.payload_words),
        (LOAD_WSACC, WSACC_WORDS),
        (LOAD_ANALOG, evict.payload_words),
        (LOAD_ANALOG, reload.payload_words),
    ])


def test_cold_wsacc_loads_its_own_weights(chain):
    model, inputs = chain
    trace = []
    commands = traverse_and_compile_nx_graph(
        model, inputs, imc_core_size=CORE_SIZE, starting=2, until=3, weight_trace=trace,
    )
    row, = trace
    assert row.decision.node_id == 2
    assert row.decision.previous_bin_id is None
    assert row.payload_words == WSACC_WORDS
    assert_emitted_payloads(commands, [(LOAD_WSACC, WSACC_WORDS)])
