"""MediaPipe bundles and calculator graphs. See docs/formats/FORMAT-mediapipe.md.

``tests/data/mediapipe`` was encoded by protoc. PPARSE_MEDIAPIPE_SAMPLES may name a directory with the public bundles.
"""

import io
import os
import struct
import zipfile
from pathlib import Path

import pytest
from fixtures_mediapipe import BUNDLE, DATA, MODEL, bundle
from format_checks import check_probe, check_truncation, sample

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.mediapipe import MODULE, probe
from thirdparty.pparse.lib import Rank
from thirdparty.pparse.view.mediapipe import MediaPipe, split_port

BINARY, TEXT, GEOMETRY, MANIFEST = (
    (DATA / name).read_bytes() for name in ("graph.binarypb", "graph.pbtxt", "geometry.binarypb", "manifest.pb")
)
PUBLIC = os.environ.get("PPARSE_MEDIAPIPE_SAMPLES")


def view(data, name="m.task"):
    found = MediaPipe().from_bytesio(io.BytesIO(data), name)
    assert found.errors == []
    return found


def test_probe():
    check_probe(probe, {"mediapipe-bundle", "mediapipe-graph", "mediapipe-text"}, [BINARY, TEXT, GEOMETRY], "x.binarypb")
    assert probe(sample(BUNDLE, "m.task")).rank == Rank.STRUCTURE
    assert probe(sample(BUNDLE, "m.zip")).rank == Rank.STRUCTURE  # manifest.pb
    assert probe(sample(MANIFEST, "manifest.pb")).rank == Rank.MAGIC
    assert probe(sample(BINARY, "blob")).rank == Rank.MAGIC


def test_other_zips_text_and_protobufs_are_left_alone():
    assert probe(sample(bundle([("a.tflite", MODEL), ("b.txt", b"x")]), "m.zip")) is None
    assert probe(sample(b'node { name: "a" op: "Const" }\ninput: "x"\n', "g.pbtxt")) is None
    # TensorFlow GraphDef: node { name op input attr { key value } }
    node = b"\x0a\x01a\x12\x05Const\x1a\x01b\x2a\x07\x0a\x01T\x12\x02\x30\x01"
    assert probe(sample(b"\x0a" + bytes([len(node)]) + node, "g.pb")) is None


def test_bundle_members_and_models():
    found = view(BUNDLE)
    members = found.members()
    with zipfile.ZipFile(io.BytesIO(BUNDLE)) as archive:
        assert [(m["name"], m["length"], m["crc32"]) for m in members] == [(i.filename, i.file_size, i.CRC) for i in archive.infolist()]
        assert all(found.member_bytes(m["name"]) == archive.read(m["name"]) for m in members)
    assert all(m["offset"] % 4 == 0 for m in members)
    assert found.models() == ["detector.tflite", "landmarks.tflite"]
    assert set(found.graph()["subgraphs"]) == set(found.models())
    assert found.metadata()["manifest"] == dict(publisher="pparse", bundle_id="example", license="Apache-2.0")


def test_tensor_offsets_are_relative_to_the_bundle():
    found = view(BUNDLE)
    stored = [t for t in found.tensors() if t["offset"] is not None and t["nbytes"]]
    assert stored
    for tensor in stored:
        model = found.model(tensor["model"])
        inner = next(t for sub in model.subgraphs() for t in sub.tensors if t.name == tensor["name"])
        assert BUNDLE[tensor["offset"] : tensor["offset"] + tensor["nbytes"]] == bytes(inner.get_data_bytes())


def test_geometry_member():
    message = view(BUNDLE).message("geometry.binarypb").config()
    assert view(GEOMETRY, "g.binarypb").kind == "geometry"
    assert [ref["landmark_id"] for ref in message["procrustes_landmark_basis"]] == [4]


@pytest.mark.parametrize("data", [BINARY, TEXT])
def test_graph(data):
    graph = view(data, "g.binarypb").graph()
    assert [n["op_type"] for n in graph["nodes"]] == ["ConstantSidePacketCalculator", "FlowLimiterCalculator", "TrackerSubgraph"]
    assert [(e["producer"], e["tensor"], e["consumer"], e["kind"], e["back_edge"]) for e in graph["edges"]] == [
        (2, "output_video", 1, "stream", True),
        (1, "throttled_input_video", 2, "stream", False),
        (0, "num_hands", 2, "side_packet", False),
    ]
    assert graph["errors"] == [] and graph["undeclared_side_packets"] == []
    assert [p["name"] for p in graph["inputs"]] == ["input_video"]
    options = graph["nodes"][2]["attributes"]["node_options"][0]
    assert b"TrackerOptions" in (options["type_url"][0] if data is TEXT else options["type_url"].encode())
    assert view(data, "g.binarypb").metadata()["type"] == "ExampleGraph"


def test_ports():
    assert split_port("a") == dict(name="a", tag="", index=None)
    assert split_port("T:a") == dict(name="a", tag="T", index=None)
    assert split_port("T:2:a") == dict(name="a", tag="T", index=2)


def test_missing_producers():
    text = b'node { calculator: "A" input_stream: "gone" input_side_packet: "path" output_stream: "x" }\noutput_stream: "y"\n'
    graph = view(text, "g.pbtxt").graph()
    assert graph["errors"] == ["node 0: stream 'gone' has no producer", "graph output stream 'y' has no producer"]
    assert graph["undeclared_side_packets"] == ["path"]


@pytest.mark.parametrize("data", [BUNDLE, BINARY, TEXT, GEOMETRY])
def test_every_byte_is_named(data):
    regions = view(data, "x.binarypb").regions()
    assert regions[0]["offset"] == 0 and regions[-1]["offset"] + regions[-1]["length"] == len(data)
    assert all(a["offset"] + a["length"] == b["offset"] for a, b in zip(regions, regions[1:]))


def test_deflated_and_oversized_members_are_refused():
    deflated = MediaPipe().from_bytesio(io.BytesIO(bundle([("a.tflite", MODEL)], zipfile.ZIP_DEFLATED)), "m.task")
    assert isinstance(deflated.errors[0], pparse.UnsupportedFormatException)
    data = bytearray(BUNDLE)
    at = data.index(b"PK\x03\x04")
    struct.pack_into("<II", data, at + 18, 1 << 31, 1 << 31)
    huge = MediaPipe().from_bytesio(io.BytesIO(bytes(data)), "m.task")
    assert isinstance(huge.errors[0], pparse.EndOfDataException) and huge.members() == []


@pytest.mark.parametrize("data", [BUNDLE, BINARY, TEXT, GEOMETRY])
def test_truncated(data):
    check_truncation(MediaPipe, data, "g.binarypb")


def test_scan_opens_the_members(tmp_path):
    from thirdparty.pparse.scan import scan

    (tmp_path / "m.task").write_bytes(BUNDLE)
    found = scan(str(tmp_path)).extractions
    parsers = {path.rsplit("/", 1)[-1]: set(item.results()) for path, item in found.items()}
    assert "mediapipe" in parsers["m.task"] and "mediapipe" in parsers["geometry.binarypb"], parsers
    assert any("flatbuffers" in keys or "tflite" in keys for name, keys in parsers.items() if name.endswith(".tflite")), parsers


@pytest.mark.skipif(not PUBLIC, reason="PPARSE_MEDIAPIPE_SAMPLES is not set")
@pytest.mark.parametrize("name,operators", [("face_landmarker.task", [164, 471, 182]), ("hand_landmarker.task", [272, 165])])
def test_public_bundles(name, operators):
    found = MediaPipe().open_fpath(str(Path(PUBLIC) / name))
    assert found.errors == [] and found.coverage()["fraction"] == 1.0
    assert [len(g["subgraphs"][0]["nodes"]) for g in found.graph()["subgraphs"].values()] == operators
