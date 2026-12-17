"""NNabla specialization, graph/tensor access and progressive behaviour."""

import hashlib
import io
import json
import os
import struct
import zipfile
from pathlib import Path

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.nnabla import probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import scan
from thirdparty.pparse.view.nnabla import Nnabla

from fixtures_nnabla import TEXT, archive, nnb_bytes, weights
from pparse_fixtures import bytes_extraction, pytorch_zip_bytes


def view(raw, name):
    return Nnabla(tolerant=False).from_bytesio(io.BytesIO(raw), fname=name)


def match(raw, name):
    return probe(
        ProbeInput(
            name,
            name,
            len(raw),
            raw[:4096],
            raw[-4096:] if len(raw) > 4096 else b"",
            read_at=lambda offset, n: raw[offset : offset + n],
        )
    )


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_nnp_archive(compression):
    raw = archive(compression=compression)
    assert match(raw, "model.zip").rank == Rank.STRUCTURE
    model = view(raw, "model.nnp")
    assert model.metadata() == {"archive_version": "0.1"}
    (graph,) = model.graphs()
    assert graph["inputs"] == ["x"] and graph["outputs"] == ["y"]
    assert graph["tensors"][0]["shape"] == [-1, 2]
    assert graph["nodes"][0]["op_type"] == "Add2"
    assert graph["nodes"][0]["attributes"]["add2_param"] == [{"inplace": [False]}]
    assert graph["issues"] == []
    tensor = model.tensor("w")
    assert all(not node.is_complete() for node in tensor.chunks)
    assert tensor.get_type() == "F32"
    assert tensor.as_array() == [2.5, -1.0]
    assert audit(model._extraction).ok


@pytest.mark.parametrize("packed", [True, False])
def test_standalone_binary_parameters(packed):
    raw = weights(packed)
    assert match(raw, "parameter.protobuf").options == {"encoding": "binary"}
    tensor = view(raw, "weights.protobuf").tensor("w")
    assert tensor.as_array() == [2.5, -1.0]
    assert len(tensor.record["spans"]) == (1 if packed else 2)


def test_text_inline_and_missing_parameters():
    bare = view(TEXT, "graph.nntxt")
    assert bare.tensor("w").record["kind"] == "missing"
    with pytest.raises(ValueError, match="no stored data"):
        bare.tensor("w").get_data_bytes()
    text = TEXT + b'parameter { variable_name: "w" shape { dim: 2 } data: [2.5, -1] }\n'
    assert view(text, "graph.nntxt").tensor("w").as_array() == [2.5, -1.0]


def test_file_and_scanner_companions(tmp_path):
    path = tmp_path / "network.nntxt"
    path.write_bytes(TEXT)
    (tmp_path / "parameter.protobuf").write_bytes(weights())
    (tmp_path / "nnp_version.txt").write_bytes(b"0.1\n")
    model = Nnabla(tolerant=False).open_fpath(str(path))
    assert model.tensor("w").as_array() == [2.5, -1.0]
    result = scan(str(tmp_path))
    (group,) = result.groups.values()
    assert Nnabla(extraction=group.extraction).tensor("w").as_array() == [2.5, -1.0]
    assert audit(model._extraction).ok


@pytest.mark.parametrize("version,order", [(2, "<"), (3, "<"), (3, ">")])
@pytest.mark.parametrize("dtype", [0, 1, 2, 3])
def test_nnb_graph_and_tensors(version, order, dtype):
    raw = nnb_bytes(version, order, dtype)
    assert match(raw, "model.bin").reason.endswith(f"v{version}")
    model = view(raw, "model.nnb")
    assert model.metadata() == {"version": version, "api_level": 44, "byte_order": order}
    (graph,) = model.graphs()
    assert graph["nodes"][0]["op_type"] == "Identity"
    assert graph["edges"] == [{"producer": None, "tensor": 0, "consumer": 0, "input": 0}]
    assert graph["issues"] == []
    tensor = model.tensor("1")
    assert not tensor.chunks[0].is_complete()
    expected = [1, 0, 1, 0, 1, 1, 0, 1] if dtype == 3 else list(range(8))
    assert tensor.as_array() == expected
    assert audit(model._extraction).ok


@pytest.mark.parametrize("offset,value", [(48, 1 << 31), (56, 1), (60, 0xFFFF_FFFC), (52, 4)])
def test_hostile_nnb_header_and_index(offset, value):
    raw = bytearray(nnb_bytes())
    struct.pack_into("<I", raw, offset, value)
    with pytest.raises(pparse.UnsupportedFormatException):
        view(raw, "bad.nnb")


def test_hostile_binary_float_count():
    raw = b"\xc2\x0c\x04\xa2\x06\x01\0"
    with pytest.raises(pparse.UnsupportedFormatException, match="float field"):
        view(raw, "bad.protobuf")


def test_nnabla_probe_does_not_claim_other_formats():
    from test_load_order import CASES

    assert match(pytorch_zip_bytes(), "unrelated.nnp") is None
    for key, case in CASES.items():
        if not key.startswith("nnabla"):
            assert match(case.doc, case.name) is None, key


def test_bounded_resume_nnb():
    from load_harness import growing_extraction

    raw = nnb_bytes()
    for cut in [1, 53, 63, 117, len(raw) - 2]:
        buf, extraction = growing_extraction(raw, cut, "cut.nnb")
        factory = pparse.default_registry().parser(Nnabla.PARSER_MODULE)
        root = factory()(extraction).new_result_root()
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        buf.seek(0, io.SEEK_END)
        buf.write(raw[cut:])
        root.load()
        assert Nnabla(extraction=extraction).tensor("1").as_array() == list(range(8))


@pytest.mark.skipif(
    "PPARSE_NNABLA_ORACLE" not in os.environ, reason="Sony sample and generated lab vectors unavailable"
)
def test_public_nnabla_oracles():
    directory = Path(os.environ["PPARSE_NNABLA_ORACLE"])
    model = Nnabla(tolerant=False).open_fpath(str(directory / "lenet.nnp"))
    (graph,) = model.graphs()
    assert (len(graph["nodes"]), len(graph["tensors"]), len(model.tensors())) == (10, 19, 8)
    assert graph["issues"] == []
    expected = "9b637b5b25a3e651d13035ab1400e17db3c848d1cefbfab5a2c39b261bdb421c"
    oracle = json.loads((directory / "lenet.oracle.json").read_text())
    for name, tensor in model.tensors().items():
        assert tensor.get_shape() == oracle[name]["shape"]
        assert hashlib.sha256(tensor.get_data_bytes()).hexdigest() == oracle[name]["sha256"]
    hdf_model = view(archive({"parameter.h5": (directory / "parameter.h5").read_bytes()}), "hdf.nnp")
    tensor = hdf_model.tensor("conv1/conv/W")
    assert hashlib.sha256(tensor.get_data_bytes()).hexdigest() == expected
    assert tensor.record["index"] == 0 and tensor.record["need_grad"]
    assert len(hdf_model.tensors()) == 3  # two HDF5 datasets plus unresolved 'w'
    for path in sorted(directory.glob("v?-*.nnb")):
        binary = Nnabla(tolerant=False).open_fpath(str(path))
        (graph,) = binary.graphs()
        assert graph["nodes"][0]["op_type"] == "Identity"
        tensor = binary.tensor("1")
        assert tensor.as_array() == ([0, 4, 8, 12, 16, 20, 24, 28] if tensor.get_type() == "I8" else list(range(8)))


def test_nnabla_nested_nnp_uses_member_relative_offsets():
    raw = archive()
    prefix = b"extraction-prefix"
    outer = bytes_extraction(prefix + raw + b"suffix", "container")
    inner = pparse.BytesExtraction.child_of(
        outer,
        "nested.nnp",
        pparse.Range(outer.data().open(len(prefix)), len(raw)),
    )
    pparse.default_registry().parser(Nnabla.PARSER_MODULE)()(inner).new_result_root().load()
    nested = Nnabla(extraction=inner)
    flat = view(raw, "flat.nnp")
    assert nested.graphs() == flat.graphs()
    assert nested.tensor("w").get_data_bytes() == flat.tensor("w").get_data_bytes()
    assert nested.tensor("w").record["spans"] == flat.tensor("w").record["spans"]
    assert nested.root_node().value["regions"] == flat.root_node().value["regions"]


def test_nnabla_graph_reports_unresolved_input():
    text = TEXT.replace(b'input: "w"', b'input: "bogus"')
    (graph,) = view(text, "graph.nntxt").graphs()
    assert graph["issues"] == ["sum: unresolved input 'bogus'"]
