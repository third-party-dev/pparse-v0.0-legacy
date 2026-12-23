"""Samsung Circle: probe, signed types and opcodes, external data, training metadata, file map.

Layout and evidence: docs/formats/FORMAT-circle.md. The public samples are checked when PPARSE_CIRCLE_SAMPLES names
a directory that holds them (tests/labs/circle/README.md).
"""

import io
import os
import struct
from pathlib import Path

import pytest
from fixtures_circle import EXTERNAL, OPTIONS_BLOB, WEIGHTS, classic, modern
from fixtures_tflite import tiny_tflite
from format_checks import check_truncation, sample

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import probe
from thirdparty.pparse.lib import Rank
from thirdparty.pparse.view import circle
from thirdparty.pparse.view.circle import Circle

PUBLIC = os.environ.get("PPARSE_CIRCLE_SAMPLES")


def view(data, name="m.circle"):
    found = Circle().from_bytesio(io.BytesIO(data), name)
    assert found.errors == []
    return found


def test_probe_goes_by_content():
    from test_load_order import CASES

    for data in (classic(), modern()):
        for name in ("m.circle", "m.tflite", "blob"):
            match = probe(sample(data, name))
            assert match.rank == Rank.STRUCTURE and match.label == "Circle model" and "version 0" in match.reason
    assert probe(sample(tiny_tflite(), "m.circle")).label == "TFLite model"
    broken = bytearray(classic())
    broken[0:4] = struct.pack("<I", 1 << 30)
    assert probe(sample(bytes(broken))).rank == Rank.MAGIC
    assert probe(sample(classic()[:8])).rank == Rank.MAGIC
    assert probe(sample(b"CIR0")) is None
    for name, case in CASES.items():
        match = probe(sample(case.doc, case.name))
        assert name.startswith("circle") or match is None or match.label != "Circle model", name


def test_every_schema_type_has_an_entry():
    assert set(circle._Schema.get().enum("TensorType").values()) <= set(circle.TENSOR_TYPES)


def test_graph_with_an_omitted_input():
    found = view(classic())
    op = found.subgraphs()[0].operators[0]
    assert (op.op_type, op.inputs, op.outputs) == ("FULLY_CONNECTED", [0, 1, -1], [2])
    assert [edge["tensor"] for edge in found.graph()["subgraphs"][0]["edges"]] == [0, 1, 2]
    assert found.check_graph() == [] and found.check_tensors() == []
    assert found.tensor("w").get_data_bytes() == WEIGHTS and found.tensor("w").as_numpy().tolist() == [[0.5, -0.5]]


def test_signed_types_storage_rules_and_external_ranges():
    found = view(modern())
    tensors = found._tensors
    assert [t.type_name for t in tensors.values()] == ["UINT4", "GGML_Q4_0", "FLOAT32", "MXFP4", "FLOAT32", "FLOAT32"]
    assert tensors["x"].get_type() == "U4" and tensors["x"].nbytes == 2  # odd count of nibbles
    assert tensors["ggml"].nbytes == 18 and tensors["mx"].nbytes is None
    assert tensors["huff"].compression == "HUFFMAN" and tensors["huff"].nbytes is None
    assert tensors["huff"].get_data_bytes() == b"\xab\xcd"
    with pytest.raises(NotImplementedError):
        tensors["huff"].as_numpy()
    assert (tensors["a"].get_data_bytes(), tensors["b"].get_data_bytes()) == EXTERNAL
    assert tensors["b"].as_numpy().tolist() == [2.0, 3.0, 4.0]
    assert found.check_tensors() == []


def test_opcodes_unions_and_dependencies():
    found = view(modern())
    ops = found.subgraphs()[0].operators
    assert [op.op_type for op in ops] == ["INSTANCE_NORM", "RUN_MODEL", "STABLEHLO_CONCATENATE", "Mine"]
    assert [op.options_type for op in ops] == ["InstanceNormOptions", "RunModelOptions", "StablehloConcatenateOptions", None]
    assert ops[2].options == {"dimension": 1}
    assert found.custom_options(ops[3]) == OPTIONS_BLOB
    assert found.graph()["dependencies"] == [{"subgraph": 0, "operator": 1, "location": "sub.circle", "signature": None}]


def test_training_metadata_is_decoded_and_the_rest_stays_opaque():
    found = view(classic())
    training = found.metadata()["training"]
    assert (training["version"], training["optimizer"], training["epochs"], training["batch_size"]) == (1, "SGD", 2, 64)
    assert training["optimizer_options"]["learning_rate"] == pytest.approx(0.001)
    assert training["loss_options"] == {"type": "SparseCategoricalCrossentropyOptions", "from_logits": True}
    assert "training" not in view(classic(False)).metadata()
    kinds = {region["name"]: region["kind"] for region in found.file_map()}
    assert kinds["buffer[3]"] == "opaque" and kinds["buffer[4] metadata CIRCLE_TRAINING"] == "embedded"


@pytest.mark.parametrize("data", [classic(), classic(False), modern()])
def test_file_map_tiles_the_file(data):
    regions = view(data).file_map()
    assert regions[0]["offset"] == 0 and regions[-1]["offset"] + regions[-1]["length"] == len(data)
    assert all(a["offset"] + a["length"] == b["offset"] for a, b in zip(regions, regions[1:]))
    assert not [r for r in regions if r["name"] == "unparsed"]


def test_a_tail_without_an_owner_is_opaque():
    regions = view(classic() + b"junk!").file_map()
    assert (regions[-1]["kind"], regions[-1]["length"]) == ("opaque", 5)


def test_offsets_are_relative_to_a_nested_model():
    data = modern()
    outer = pparse.BytesIoData(bytes_io=io.BytesIO(b"\xee" * 37 + data + b"\xee" * 5))
    found = Circle()
    extraction = pparse.BytesExtraction(name="in.circle", reader=pparse.Range(outer.open(37), len(data)))
    factory = pparse.default_registry().parser(found.PARSER_MODULE)
    factory(**found.parser_options("in.circle"))(extraction, found.RESULT_KEY).new_result_root().load()
    found._extraction = extraction
    found._after_load()
    assert found.tensor("b").get_data_bytes() == EXTERNAL[1]
    assert found.file_map() == view(data).file_map()


def test_hostile_ranges_are_reported():
    data = bytearray(modern())
    at = data.index(struct.pack("<QQ", len(data) - 5 - 16, 12))
    data[at : at + 16] = struct.pack("<QQ", 1 << 60, 1 << 50)
    found = view(bytes(data))
    assert any("outside the file" in problem for problem in found.check_tensors())
    with pytest.raises(pparse.EndOfDataException):
        found.tensor("b").get_data_bytes()
    assert found.file_map()


def test_truncated_files():
    check_truncation(Circle, modern(), "m.circle")


def test_index_out_of_range_is_a_problem_not_a_crash():
    data = classic().replace(struct.pack("<Iiii", 3, 0, 1, -1), struct.pack("<Iiii", 3, 0, 77, -1))
    assert any("77 out of range" in problem for problem in view(data).check_graph())


EXPECTED = {  # structure, padding, payload bytes and operators (FORMAT-circle.md)
    "conv2d.circle": (528, 16, 12, ["CONV_2D"]),
    "explorer.circle": (647, 25, 0, ["ADD", "SQRT", "SQRT"]),
    "sample.circle": (608, 20, 740, ["FULLY_CONNECTED"]),
    "tparam.circle": (674, 22, 832, ["FULLY_CONNECTED"]),
}


@pytest.mark.skipif(not PUBLIC, reason="PPARSE_CIRCLE_SAMPLES is not set")
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_public_samples(name):
    found = Circle().open_fpath(str(Path(PUBLIC) / name))
    kinds = found.coverage()["by_kind"]
    rest = sum(size for kind, size in kinds.items() if kind not in ("structure", "padding"))
    assert (kinds["structure"], kinds["padding"], rest, [op.op_type for op in found.subgraphs()[0].operators]) == EXPECTED[name]
    assert found.errors == found.check_graph() == found.check_tensors() == []
