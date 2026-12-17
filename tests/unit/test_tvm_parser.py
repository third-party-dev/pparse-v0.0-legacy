"""TVM CPU fixtures produced by tests/labs/tvm."""

import io
import os
import struct

import pytest

import thirdparty.pparse.lib as pp
from pparse_fixtures import DATA_DIR, bytes_extraction, roundtrip
from thirdparty.pparse.lazy.tvm import MODULE, configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.view.tvm import Tvm

FIXTURES = DATA_DIR / "tvm"
PARAMS = (FIXTURES / "modern.params").read_bytes()
VM = (FIXTURES / "constant.ro").read_bytes()


def test_tvm_params_and_graph():
    t = Tvm(tolerant=False).open_fpath(str(FIXTURES / "legacy.json"))
    tensor, = t.tensors()
    assert tensor.name == "p0"
    assert tensor.record["offset"] == 98
    assert tensor.get_type() == "F32"
    assert not tensor.record["data"].is_complete()
    assert tensor.as_array() == [[0, 1, 2], [3, 4, 5]]
    graph = t.graph()
    assert graph["errors"] == []
    assert graph["inputs"] == [0] and graph["outputs"][0]["tensor"] == 2
    assert graph["nodes"][2]["op_type"].endswith("fused_add")
    assert [entry["tensor"] for entry in graph["edges"]] == [0, 1]
    report = audit(t._extraction)
    assert report.ok, str(report)


def test_tvm_cache_data_and_missing():
    path = FIXTURES / "cache" / "tensor-cache.json"
    t = Tvm(tolerant=False).open_fpath(str(path))
    tensor, = t.tensors()
    assert tensor.record["nbytes"] == 12
    assert tensor.as_array() == [[0, 1, 2], [3, 4, 5]]
    t = Tvm(tolerant=False).from_bytesio(io.BytesIO(path.read_bytes()), path.name)
    tensor, = t.tensors()
    assert tensor.record["data"]["kind"] == "missing"


def test_tvm_relax_vm_oracle():
    t = Tvm(tolerant=False).from_bytesio(io.BytesIO(VM), "constant.ro")
    assert t.metadata() == {"version": "0.14", "layout": 2}
    tensor, = t.tensors()
    assert tensor.as_array() == [0, 1, 2, 3, 4, 5]
    vm = t.graph()
    assert vm["errors"] == []
    assert [f["name"] for f in vm["functions"]] == ["main", "vm.builtin.copy"]
    assert [op["op_type"] for op in vm["instructions"]] == ["Call", "Ret"]
    assert vm["instructions"][0]["function"] == "vm.builtin.copy"


def test_tvm_probe_scopes():
    assert probe(ProbeInput("data.bin", "data.bin", len(PARAMS), PARAMS)).rank == Rank.MAGIC
    assert "0.14" in probe(ProbeInput("constant.ro", "constant.ro", len(VM), VM)).reason
    for path in DATA_DIR.rglob("*"):
        if path.is_file() and FIXTURES not in path.parents:
            with path.open("rb") as reader:
                head = reader.read(4096)
            assert probe(ProbeInput(path.name, str(path), path.stat().st_size, head)) is None
    result = Scanner(ScanConfig()).scan(str(FIXTURES))
    group = next(group for group in result.groups.values() if "legacy.json" in group.claim.anchor)
    assert group.claim.parser == MODULE and group.result["status"] == "matched"


@pytest.mark.parametrize("body", [PARAMS, VM], ids=["params", "vm"])
def test_tvm_resume_every_cut(body):
    for cut in range(len(body)):
        stream = pp.SplicedData(bytes_extraction(body).data())
        stream.add(0, cut)
        source = pp.BytesExtraction("model", reader=pp.Range.open_ended(stream.open()))
        root = configure_pparser()(source).new_result_root()
        with pytest.raises(pp.EndOfDataException):
            root.load()
        stream.add(cut, len(body) - cut)
        stream.finalize()
        root.load()
        assert Tvm(extraction=source).tensors()[0].get_data_bytes()[-4:] == struct.pack("<f", 5)


@pytest.mark.parametrize("body", [PARAMS, VM], ids=["params", "vm"])
def test_tvm_nested_xml(body):
    raw = bytes_extraction(b"head" + body + b"tail").data()
    source = pp.BytesExtraction("model", reader=pp.Range(raw.open(4), len(body)))
    root = configure_pparser()(source).new_result_root()
    root.load()
    report = audit(source)
    assert report.ok, str(report)
    first, _, second = roundtrip(source, fidelity="resume")
    assert first == second
    assert Tvm(extraction=source).tensors()[0].get_data_bytes()[-4:] == struct.pack("<f", 5)


def test_tvm_bad_rank_and_unavailable_tensor_range():
    body = bytearray(PARAMS)
    struct.pack_into("<i", body, 65, 1 << 30)
    assert isinstance(Tvm().from_bytesio(io.BytesIO(body)).errors[0], pp.UnsupportedFormatException)
    body = bytearray(PARAMS)
    struct.pack_into("<q", body, 89, 1 << 43)
    assert isinstance(Tvm().from_bytesio(io.BytesIO(body)).errors[0], pp.EndOfDataException)


def test_tvm_elf_oracle():
    path = os.environ.get("TVM_LEGACY_ELF")
    if not path:
        pytest.skip("CPU TVM ELF lab fixture not installed")
    t = Tvm(tolerant=False).open_fpath(path)
    assert t.graph()["inputs"] == [0]
    assert t.tensors()[0].get_shape() == [2, 3]
    assert t.module_blob().root_node().value["modules"][1]["key"] == "_lib"
    report = audit(t._extraction)
    assert report.ok, str(report)
