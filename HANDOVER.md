# MARP ZigZag integration handover

Resume on `Lawrence-lugs/MARP`, branch `zigzag_integ`. This checkpoint starts from `d78de23` and pins the ZigZag fork at `edd68595dbafdb1c705eff7b33df6f0448953721`. The cold single-array weight trace is ready to use. The split-graph equivalence and ZigZag join gates are open, so the first integration PR is still pending.

## What shipped in this checkpoint

- [`marp/mapping/core.py`](marp/mapping/core.py) replays a cold AIMC array in split-graph order. `QRAccModel.predict_weight_rewrites(num_cores=1)` counts actual analog loads and records their order.
- [`marp/compile/compile.py`](marp/compile/compile.py) uses the same replay to drive weight loads. Supply a list via `weight_trace` to `traverse_and_compile_nx_graph` to collect one row per compiled node, including hits. Each `WeightLoadTrace` contains the split-graph node ID and name, requested and previous AIMC bin, load decision, and exact emitted 32-bit payload words. WSAcc issues its own load even when it is first in a cold run and preserves the resident AIMC bin. Partial compilation retains the original split-graph indices.
- [`tests/test_weight_replay.py`](tests/test_weight_replay.py) exercises `A, WSAcc, A, B, A` through actual ONNX mapping and compiler assembly. It checks the three full AIMC loads, the byte-exact WSAcc payload, eviction and full reload, the single-array prediction, and a standalone cold WSAcc invocation. WSAcc byte packing widens to `uint32` before shifting so NumPy 2 preserves the upper bytes.

## First task for the local agent

Make input-channel splitting numerically auditable before feeding split workloads into the ZigZag join. The current [`onnx_splitter.py`](marp/onnx_tools/onnx_splitter.py) requantizes each C tile to the final output scale and then combines tiles with `com.microsoft::QLinearAdd`. This permits per-tile rounding and saturation. The C-only path also copies the original bias into every tile.

Both discrepancies were reproduced with ONNX Runtime CPU using one `QLinearConv` with a 1×1 kernel, `x` and `w` equal to `[1, 1]` across the two input channels, one output channel, and all zero points zero. Clone the model, call `split_model_to_per_channel(..., C_max=1, K_max=1)` on the clone, and compare model outputs by position. Use ONNX opset 13 with `com.microsoft` opset 1 for the current split graph.

| Case | Input scale | Weight and output scales | Bias | Original | Current split |
| --- | --- | --- | --- | --- | --- |
| Bias applied to every tile | 1 | 1 | 1 | 3 | 4 |
| Per-tile rounding | 0.5 | 1 | absent | 1 | 0 |

1. Turn these cases into ORT regressions. Cover C-only, C+K, K-only and unsplit cases. Check nonzero zero points, per-output-channel weights/scales, and saturation boundaries wherever supported. The equivalence reference is a sum in the accumulator domain with bias applied once, followed by a single requantization. Check QRAcc's accumulator and scaler interfaces before promising that lowering on hardware. If an exact split cannot be emitted on the current interface, report that configuration explicitly as unsupported for the equivalence gate.
2. Carry original node identity and tile ranges through the graph transformation. Join each compiled split compute node to exactly one ZigZag CME, with explicit coverage for glue and zero-copy operations. Use the compiler trace's split-graph IDs on the MARP side and validate missing or duplicate matches. The existing [`zigzag_bridge.py`](marp/accelerator/zigzag_bridge.py) wraps ZigZag's API and has no split-graph join yet. The existing ZigZag tests exercise unsplit workloads.
3. Close the first PR at the single-array M2 gate after the equivalence and join checks pass. Treat compiler emission as the source for traffic and RTL as the source for measured cycles. Label energy from characterization or stated assumptions. Record model and configuration hashes, execution order, bins, hits, misses and reloads, payload words, activation spills, energy and cycle breakdowns, and coverage. Audit activation traffic from the emitted program before assigning spill counts. The weight trace covers only weight payloads.

## Reproduce this checkpoint

Fetch and fast-forward `zigzag_integ` in your MARP checkout, then initialize the pinned submodule.

```sh
git fetch origin zigzag_integ
git switch zigzag_integ
git merge --ff-only origin/zigzag_integ
git submodule update --init --recursive
```

Use the repository devcontainer or a fresh Python 3.11+ environment. The pinned ZigZag package imports `six` but omits it from its dependency list. If the environment lacks it, install it alongside the project dependencies.

```sh
python -m pip install -e third_party/zigzag -e '.[viz,ml]' pytest six
python -m pytest -q tests/test_weight_replay.py
python -m pytest -q tests/test_zigzag_workloads.py -k 'ad_quantized_int8_conv and (eyeriss_like or aimc)'
```

Verification used Python 3.12.16, NumPy 2.3.5, ONNX 1.23.2, ONNX Runtime 1.32.0, and CPU PyTorch 2.15. `test_marp.py` plus `test_weight_replay.py` passed all 46 cases. Run those tests from a scratch working directory with paths to the checkout if you want to keep their generated `images/` out of the checkout. Both selected unsplit ZigZag smoke cases passed. The other 22 ZigZag cases and RTL were outside this checkpoint's verification.
