import io
import os
import struct

import pytest
from fixtures_qnn import CONTEXT, WRAPPED, net, weights
from format_checks import check_probe, check_truncation

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.qnn import probe
from thirdparty.pparse.view.qnn import Qnn, dtype


def load(raw, name="m_net.json", **options):
    return Qnn(tolerant=False, **options).from_bytesio(io.BytesIO(raw), name)


def test_probe_and_no_false_positives():
    check_probe(probe, {"qnn-net", "qnn-context"}, [net()], name="m_net.json")
    check_probe(probe, {"qnn-net", "qnn-context"}, [CONTEXT, WRAPPED], name="m.serialized.bin")


def test_dtypes():
    assert [dtype(c)[0] for c in (0x232, 0x216, 0x8, 0x132, 0x408, 0x304, 0x508, 0x999)] == [
        "F32", "F16", "I8", "U32", "UFIXED8", "SFIXED4", "BOOL", None,
    ]


def test_net_with_and_without_weights():
    view = load(net(), weights=weights())
    tensors = {t["name"]: t for t in view.tensors()}
    assert tensors["w"]["errors"] == [] and tensors["w"]["type"] == "F32"
    assert view.tensor_data(tensors["w"]) == struct.pack("<6f", *range(6))
    assert tensors["fc_stride"]["inline"] == [2, 2]
    graph = view.graph()
    assert graph["errors"] == [] and graph["edges"] == [dict(producer=0, tensor="h", consumer=1)]
    assert graph["inputs"] == ["x"] and graph["outputs"] == ["y"]
    assert graph["nodes"][0]["attributes"] == dict(keep=1, stride=[2, 2])
    assert view.metadata()["converter_command"] == "qnn-onnx-converter"
    bare = load(net())
    assert bare.tensors()[1]["nbytes"] == 24 and bare.tensor_data(bare.tensors()[1]) is None


def test_files_beside_each_other(tmp_path):
    (tmp_path / "m_net.json").write_bytes(net())
    (tmp_path / "m.bin").write_bytes(weights())
    view = Qnn(tolerant=False).open_fpath(str(tmp_path / "m_net.json"))
    assert view.tensors()[1]["data_file"] == "weights"


def test_damaged_weights_and_json_truncation():
    view = load(net(), weights=weights()[:520])
    assert view.tensors()[1]["offset"] is None
    assert load(net(), weights=b"junk").members() == {}
    check_truncation(Qnn, net(), "m_net.json")


def test_context_binary():
    view = load(CONTEXT, "m.serialized.bin")
    assert view.tensors() == [] and view.regions()[0]["offset"] == 16 and view.regions()[0]["length"] == 64
    wrapped = load(WRAPPED, "m.bin")
    assert [r["offset"] for r in wrapped.regions()] == [0, 272]
    assert wrapped.metadata()["executorch"] == dict(signature=7, size=len(CONTEXT))
    short = load(WRAPPED[:-8], "m.bin")
    assert short.regions()[-1]["kind"] == "missing"
    with pytest.raises(pparse.UnsupportedFormatException):
        load(bytes(64), "m.bin")


@pytest.mark.skipif(not os.environ.get("QNN_SAMPLE_DIR"), reason="set QNN_SAMPLE_DIR to the public resnet18 pair")
def test_public_sample():
    view = Qnn(tolerant=False).open_fpath(os.path.join(os.environ["QNN_SAMPLE_DIR"], "resnet18_fp32_net.json"))
    stored = [t for t in view.tensors() if t["data_file"]]
    assert stored and not any(t["errors"] for t in view.tensors())
    assert {t["name"] for t in view.tensors() if t["role"] == "static" and t["inline"] is None} == {t["name"] for t in stored}
    assert view.graph()["errors"] == []
