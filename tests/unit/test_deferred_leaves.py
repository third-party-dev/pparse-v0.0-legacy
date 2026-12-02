"""Deferred byte leaves in flatbuffers/protobuf (PLAN-checkpoints-3-paths §3)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.tflite import TFLite


class _Eager(TFLite):
    def parser_options(self, fname: str) -> dict:
        return {**super().parser_options(fname), "defer_bytes": 1 << 60}


class _DeferAll(TFLite):
    def parser_options(self, fname: str) -> dict:
        return {**super().parser_options(fname), "defer_bytes": 1024}


def _data_nodes(view: TFLite) -> list:
    return [t._buffer["data"] for t in view._tensors.values() if "data" in t._buffer]


def test_tflite_large_byte_vectors_stay_unloaded_and_load_identically(yolo: Callable[[str], Path]) -> None:
    path = str(yolo("yolov5su_float32.tflite"))
    eager = _Eager().open_fpath(path)
    lazy = _DeferAll().open_fpath(path)

    eager_nodes, lazy_nodes = _data_nodes(eager), _data_nodes(lazy)
    assert len(eager_nodes) == len(lazy_nodes) and eager_nodes

    big = [i for i, n in enumerate(eager_nodes) if len(n.value) > 1024]
    assert big, "fixture should have large buffers"
    for i in big:
        assert lazy_nodes[i]._value is pparse.UNLOADED_VALUE, f"buffer {i} was read during the parse"
    for i in big[:5] + big[-5:]:
        assert bytes(lazy_nodes[i].value) == bytes(eager_nodes[i].value)  # self-loading: restarts at its own range
        assert lazy_nodes[i]._value is not pparse.UNLOADED_VALUE
    # small vectors are still read eagerly
    small = [i for i, n in enumerate(eager_nodes) if 0 < len(n.value) <= 1024]
    assert all(lazy_nodes[i]._value is not pparse.UNLOADED_VALUE for i in small)


# ----- protobuf bytes (ONNX raw_data) -----


def test_onnx_raw_data_stays_unloaded_and_loads_identically(yolo: Callable[[str], Path]) -> None:
    from thirdparty.pparse.view.onnx import Onnx

    class Eager(Onnx):
        def parser_options(self, fname: str) -> dict:
            return {**super().parser_options(fname), "defer_bytes": 1 << 60}

    path = str(yolo("yolov5su.onnx"))
    eager, lazy = Eager().open_fpath(path), Onnx().open_fpath(path)
    e_init, l_init = eager.initializers, lazy.initializers
    assert len(e_init) == len(l_init) and e_init
    checked = 0
    for e, lz in zip(e_init, l_init):
        raw = e.value.get("raw_data")
        if raw is None or len(raw.value) <= 64 * 1024:
            continue
        lraw = lz.value["raw_data"]
        assert lraw._value is pparse.UNLOADED_VALUE
        if checked < 5:
            assert bytes(lraw.value) == bytes(raw.value)
        checked += 1
    assert checked
