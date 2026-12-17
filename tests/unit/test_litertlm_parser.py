"""Offline LiteRT-LM fixtures from the pinned upstream commit."""

import hashlib
import io
import json
import os
import struct
from pathlib import Path

import pytest

import thirdparty.pparse.lib as pparse
from pparse_fixtures import DATA_DIR, bytes_extraction, roundtrip
from thirdparty.pparse.lazy.litertlm import configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.litertlm import LiteRtLm

FIXTURES = DATA_DIR / "litertlm"
HF = (FIXTURES / "test_hf_tokenizer.litertlm").read_bytes()
AUDIO = (FIXTURES / "dummy_audio_no_mask.litertlm").read_bytes()


@pytest.mark.parametrize(("body", "version", "kind", "length"), [
    (HF, [1, 2, 0], "HF_Tokenizer_Zlib", 163),
    (AUDIO, [1, 5, 0], "TFLiteModel", 2040),
])
def test_litertlm_producer(body, version, kind, length):
    match = probe(ProbeInput("bundle", "bundle", len(body), body[:4096]))
    assert match.rank == Rank.STRUCTURE
    obj = LiteRtLm(tolerant=False).from_bytesio(io.BytesIO(body))
    assert obj.root_node().value["version"] == version
    section, = obj.sections()
    assert (section["type"], section["offset"], section["length"]) == (kind, 16384, length)
    assert all(gap["kind"] == "padding" for gap in obj.regions())
    if kind == "TFLiteModel":
        assert obj.model(0).subgraphs()
        assert obj.graph(0)["subgraphs"]
    else:
        payload = obj.section(0).children()[0]
        assert isinstance(json.loads(payload.open().read(4096)), dict)


def test_litertlm_no_false_positives():
    for path in DATA_DIR.rglob("*"):
        if path.is_file() and path.suffix != ".litertlm":
            with path.open("rb") as stream:
                head = stream.read(4096)
            assert probe(ProbeInput(path.name, str(path), path.stat().st_size, head)) is None


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_litertlm_window_and_xml(fidelity):
    raw = bytes_extraction(b"head" + HF + b"tail").data()
    source = pparse.BytesExtraction(name="part.litertlm", reader=pparse.Range(raw.open(4), len(HF)))
    root = configure_pparser()(source).new_result_root()
    root.load()
    assert source.children()[1].open().read(200) == HF[16384:16547]
    report = audit(source)
    assert report.ok, str(report)
    first, _, second = roundtrip(source, fidelity=fidelity)
    assert first == second


@pytest.mark.parametrize("cut", [2, 40, 239, 240, 16384, 16546])
def test_litertlm_resume(cut):
    spliced = pparse.SplicedData(bytes_extraction(HF).data())
    spliced.add(0, cut)
    source = pparse.BytesExtraction(name="part.litertlm", reader=pparse.Range.open_ended(spliced.open()))
    root = configure_pparser()(source).new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    spliced.add(cut, len(HF) - cut)
    spliced.finalize()
    root.load()
    assert len(source.children()) == 2
    assert root.value["sections"][0]["length"] == 163


@pytest.mark.parametrize(("old", "new"), [(16384, 33), (16547, 500)])
def test_litertlm_rejects_bad_ranges(old, new):
    body = bytearray(HF)
    offset = body.index(struct.pack("<Q", old), 32, 240)
    struct.pack_into("<Q", body, offset, new)
    obj = LiteRtLm().from_bytesio(io.BytesIO(body))
    assert isinstance(obj.errors[0], pparse.UnsupportedFormatException)
    assert len(obj._extraction.children()) == 1


def test_litertlm_external_weights_fixture():
    path = os.environ.get("LITERTLM_WEIGHTS_FIXTURE")
    if not path:
        pytest.skip("public upstream lab fixture not installed")
    body = Path(path).read_bytes()
    assert hashlib.sha256(body).hexdigest() == "7d531e3b27ee02391aced3f2fc94d47e73a677f9b00bfd4135bc2f4cd2f365a4"
    obj = LiteRtLm(tolerant=False).open_fpath(path)
    assert obj.complete
    assert "llm_model_type" in obj.protobuf(0).value
    assert len(obj.sections()) == 8
    model = obj.model(2)
    tensors = [tensor for graph in model.subgraphs() for tensor in graph.tensors if tensor.external_buffer_index]
    ref = obj.weight_ref(2, tensors[0])
    assert ref["section"] == 5 and ref["offset"] == 884736 and ref["length"] == 32000
    assert obj.tensor_data(2, tensors[0]) == body[884736:916736]
    ref = obj.weight_ref(2, tensors[1])
    assert ref["section"] == 6 and ref["offset"] == 917504 and ref["length"] == 256
    assert obj.tensor_data(2, tensors[1]) == body[917504:917760]


@pytest.mark.parametrize(("bundle", "suffix", "module"), [
    ("test_hf_tokenizer.litertlm", "-tokenizer.json", "json"),
    ("dummy_audio_no_mask.litertlm", "-TFLiteModel.tflite", "flatbuffers"),
])
def test_litertlm_scan_reaches_payloads(bundle, suffix, module):
    from thirdparty.pparse.scan import ScanConfig, Scanner

    result = Scanner(ScanConfig()).scan(str(FIXTURES / bundle))
    child, = [row for row in result.report if row["path"].endswith(suffix)]
    assert child["status"] == "matched"
    assert "thirdparty.pparse.lazy." + module in child["results"]
