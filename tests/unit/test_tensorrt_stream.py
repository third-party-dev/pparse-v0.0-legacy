"""The tagged object stream of raw ``ptrt`` revision-0 plans: layers, tensors and connections."""

import io
import os
import struct
from pathlib import Path

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tensorrt import configure_pparser, stream
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.view.tensorrt import TensorRT, TensorRTPayload

from fixtures_tensorrt import (
    STREAM_BLOB,
    MODERN_ORIGINS,
    STREAM_LAYERS,
    array,
    close,
    modern_tagged_plan,
    ptrt,
    stream_layer,
    string,
    tag,
    tagged_plan,
    wrapped,
)
from load_harness import growing_extraction
from pparse_fixtures import bytes_extraction

LAYERS = b"".join(stream_layer(*layer) for layer in STREAM_LAYERS)


def payload(data):
    return TensorRTPayload(tolerant=False).from_bytesio(io.BytesIO(data))


def test_layers_tensors_and_connections():
    obj_ = payload(tagged_plan())
    graph = obj_.graph()
    assert [(layer["kind"], layer["name"]) for layer in graph["layers"]] == [
        (kind, name) for kind, name, _, _ in STREAM_LAYERS
    ]
    first = graph["layers"][0]
    assert first["inputs"][0]["name"] == "images" and first["inputs"][0]["shape_raw"] == [1, 3, -28, -29]
    assert first["inputs"][0]["ints_0"] == [0, 0, 0, 0]
    assert graph["inputs"] == ["images"] and graph["outputs"] == ["output0"]
    # Both halves of the in-place concat "c" feed the head.
    assert sorted(graph["edges"]) == [[0, 1, "a"], [0, 2, "a"], [1, 3, "c"], [2, 3, "c"]]
    coverage = graph["coverage"]
    assert coverage["complete"] and coverage["layers"] == 4 and coverage["tensors"] == 4
    assert coverage["connections"] == 4 and coverage["opaque_blob_bytes"] == len(STREAM_BLOB)
    found = obj_.root_node().value["graph"]
    assert found["blobs"] == [{"offset": 24 + 16, "length": len(STREAM_BLOB)}]
    assert found["markers"] == [[0x800F, 4]]
    assert found["open_tags"] == []
    assert audit(obj_._extraction).ok


def test_graph_is_opt_in_and_keeps_regions():
    raw = tagged_plan()
    plain = TensorRT(tolerant=False).from_bytesio(io.BytesIO(raw)).root_node().value
    assert "graph" not in plain
    inspected = payload(raw).root_node().value
    assert inspected["regions"] == plain["regions"]
    assert payload(ptrt(0)).root_node().value["graph"]["complete"] is False  # an opaque body is not a stream
    assert payload(ptrt(0x60)).graph() is None


def test_modern_ngne_section_layers_and_origins():
    obj_ = payload(modern_tagged_plan())
    graph = obj_.graph()
    conv, copy = graph["layers"]
    assert (conv["kind"], conv["tensor_tag"], copy["kind"]) == (0x8082, 0x8069, 0x807C)
    assert conv["origins"] == ["/m/conv/Conv", "/m/act/Sigmoid"] and conv["origin_raw"] == MODERN_ORIGINS[0]
    assert copy["origins"] == []
    assert conv["inputs"][0]["shape_raw"] == [1, 3, 8, 8]
    assert graph["edges"] == [[0, 1, "a"]] and graph["inputs"] == ["images"] and graph["outputs"] == ["output0"]
    assert graph["coverage"]["complete"] and graph["coverage"]["layers_with_origins"] == 1
    assert "graph" not in TensorRT(tolerant=False).from_bytesio(io.BytesIO(modern_tagged_plan())).root_node().value
    assert audit(obj_._extraction).ok


def test_origin_text_of_another_form_is_kept_raw():
    assert stream.origins("[ONNX Layer: a]\x1e[ONNX Layer: b]") == ["a", "b"]
    assert stream.origins("") == []
    assert stream.origins("[ONNX Layer: a] trailing") is None


def test_wrapped_plan_reads_at_the_plan_offset():
    graph = payload(wrapped(tagged_plan())).graph()
    assert graph["coverage"]["complete"] and len(graph["layers"]) == 4


def test_unknown_scalar_array_size_is_learned():
    walked = stream.walk(lambda offset, length: tagged_plan()[offset : offset + length], 24, len(tagged_plan()))
    guessed = walked["items"][1]["items"][0]
    assert (guessed["element"], guessed["count"], guessed["size"], guessed["guessed"]) == (0x80C1, 2, 4, True)


def _depth(count):
    return b"".join(tag(0x8100 + index) for index in range(count)) + b"".join(
        close(0x8100 + index) for index in reversed(range(count))
    )


HOSTILE = {
    "no token": b"\x00\x00" + LAYERS,
    "close without open": close(0x8123) + LAYERS,
    "string count differs": string("abc", count=4),
    "array leaves stream": array(0x8007, 1 << 60),
    "unknown array fits no size": array(0x80C1, 1) + b"\xaa" * 24,
    "array without element tag": b"\x01\x80\x07\x00\x01\x00",
    "huge string": tag(0x8018) + struct.pack("<Q", 1 << 40),
    "too deep": _depth(stream.MAX_DEPTH + 2),
}


@pytest.mark.parametrize("case", sorted(HOSTILE))
def test_hostile_streams_are_reported_not_raised(case):
    raw = tagged_plan(HOSTILE[case])
    obj_ = payload(raw)
    found = obj_.root_node().value["graph"]
    assert found["complete"] is False and found["error"]["reason"]
    assert obj_.errors == []
    assert (
        obj_.root_node().value["regions"]
        == TensorRT(tolerant=False).from_bytesio(io.BytesIO(raw)).root_node().value["regions"]
    )
    assert audit(obj_._extraction).ok


def test_a_consumer_joins_only_earlier_producers_of_an_in_place_concat():
    inner = b"".join(
        stream_layer(*layer)
        for layer in (
            (0x8094, "first", [("images", [1])], [("c", [2])]),
            (0x8089, "reader", [("c", [2])], [("d", [1])]),
            (0x8089, "copy", [("d", [1])], [("c", [2])]),
            (0x808A, "head", [("c", [2])], [("output0", [1])]),
        )
    )
    graph = payload(tagged_plan(inner)).graph()
    assert sorted(graph["edges"]) == [[0, 1, "c"], [0, 3, "c"], [1, 2, "d"], [2, 3, "c"]]


def test_records_that_disagree_with_their_counts_are_not_layers():
    broken = stream_layer(0x8094, "conv", [("images", [1, 3])], [("a", [1])], inputs_declared=2)
    graph = payload(tagged_plan(broken + LAYERS)).graph()
    assert graph["coverage"]["complete"] and [layer["name"] for layer in graph["layers"]] == [
        "conv",
        "left",
        "right",
        "head",
    ]
    assert graph["layers"][0]["offset"] > 24 + len(broken)


def test_resume_at_every_byte():
    raw = tagged_plan()
    expected = configure_pparser(inspect_payload=True)(bytes_extraction(raw, "x.trt")).new_result_root()
    expected.load()
    for cut in range(len(raw)):
        buffer, part = growing_extraction(raw, cut, "x.trt")
        root = configure_pparser(inspect_payload=True)(part).new_result_root()
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        buffer.seek(0, io.SEEK_END)
        buffer.write(raw[cut:])
        root.load()
        assert root.value == expected.value, cut


def test_xml_roundtrip():
    ex = bytes_extraction(tagged_plan(), "x.trt")
    root = configure_pparser(inspect_payload=True)(ex).new_result_root()
    root.load()
    restored = pparse.load_xml(pparse.save_xml_string(ex, fidelity="resume").encode())
    assert restored.results()["tensorrt"].value == root.value


SAMPLES = {
    # file name: (layers, distinct tensors, connections, blob bytes); public Ultralytics exports, see FORMAT-tensorrt.md
    "yolov8n.engine": (187, 149, 228, 3_442_692),
    "yolov8s-fp32-imgsz320.engine": (263, 232, 303, 44_657_360),
    "model.engine": (158, 128, 195, 0),  # PCB baseline: ftrt, NGNE ptrt revision 0xF0, weights in THGW
}


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_public_samples(name):
    root = os.environ.get("PPARSE_TENSORRT_SAMPLES")
    path = Path(root or ".") / name
    if not root or not path.is_file():
        pytest.skip("set PPARSE_TENSORRT_SAMPLES to a folder holding " + name)
    obj_ = TensorRTPayload(tolerant=False).open_fpath(str(path))
    graph = obj_.graph()
    coverage = graph["coverage"]
    assert (coverage["layers"], coverage["tensors"], coverage["connections"], coverage["opaque_blob_bytes"]) == SAMPLES[
        name
    ]
    assert coverage["complete"] and graph["inputs"] == ["images"] and graph["outputs"] == ["output0"]
    assert all(source < target for source, target, _ in graph["edges"])
    if name == "model.engine":
        assert coverage["layers_with_origins"] == 128
    assert audit(obj_._extraction).ok
