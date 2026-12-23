import io
import os
import shutil
import struct

import pytest
from fixtures_batch import DATA
from format_checks import check_probe, check_truncation

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.coreml import probe
from thirdparty.pparse.view.coreml import CoreMl

LAB = DATA / "coreml"
PACKAGE = LAB / "program.mlpackage"
MODEL = PACKAGE / "Data" / "com.apple.CoreML" / "model.mlmodel"
WEIGHTS = MODEL.parent / "weights" / "weight.bin"
NAMES = {"coreml-network", "coreml-program", "coreml-weights", "coreml-manifest"}


def load(raw, name, **options):
    return CoreMl(tolerant=False, **options).from_bytesio(io.BytesIO(raw), name)


def test_probe_and_no_false_positives():
    check_probe(probe, NAMES, [(LAB / "network.mlmodel").read_bytes(), MODEL.read_bytes()], name="m.mlmodel")
    check_probe(probe, NAMES, [WEIGHTS.read_bytes()], name="weight.bin")
    check_probe(probe, NAMES, [(PACKAGE / "Manifest.json").read_bytes()], name="Manifest.json")


def test_neural_network():
    view = CoreMl(tolerant=False).open_fpath(str(LAB / "network.mlmodel"))
    metadata = view.metadata()
    assert metadata["author"] == "pparse" and metadata["user_defined"] == {"tool": "make_samples"}
    assert metadata["model_type"] == "neuralNetwork" and metadata["inputs"][0]["shape"] == [3]
    weights, bias = view.tensors()
    assert weights["name"] == "fc.innerProduct.weights" and view.tensor_data(weights) == struct.pack("<6f", *range(6))
    assert bias["type"] == "F16" and view.tensor_data(bias) == struct.pack("<2e", 1, 2)
    graph = view.graph()
    assert [n["op_type"] for n in graph["nodes"]] == ["innerProduct", "activation"]
    assert graph["edges"] == [dict(producer=0, tensor="h", consumer=1)]


@pytest.mark.parametrize("path", [PACKAGE, PACKAGE / "Manifest.json", MODEL])
def test_package_with_weights(path):
    view = CoreMl(tolerant=False).open_fpath(str(path))
    w, b = view.tensors()
    assert (w["type"], w["shape"], w["errors"]) == ("F32", [2, 3], [])
    assert view.tensor_data(w) == struct.pack("<6f", *range(6))
    assert view.tensor_data(b) == struct.pack("<3e", 1, 2, 3)
    assert view.graph()["edges"] == [dict(producer=0, tensor="w", consumer=2)]


def test_missing_and_bad_weights():
    view = load(MODEL.read_bytes(), "model.mlmodel")
    assert [t["errors"] for t in view.tensors()] == [["weight blob unavailable"]] * 2
    short = load(MODEL.read_bytes(), "model.mlmodel", weights={"weights/weight.bin": WEIGHTS.read_bytes()[:100]})
    assert all(t["errors"] for t in short.tensors())


def test_weight_file_covers_every_byte():
    raw = WEIGHTS.read_bytes()
    view = load(raw, "weight.bin")
    tensors = view.tensors()
    covered = 64 + sum(64 + t["nbytes"] for t in tensors) + sum(r["length"] for r in view.regions())
    assert covered == len(raw) and [t["type"] for t in tensors] == ["F32", "F16"]
    assert tensors[0]["data"].value == struct.pack("<6f", *range(6))
    check_truncation(CoreMl, raw, "weight.bin", cuts=1000)


def test_hostile_blob_files():
    raw = WEIGHTS.read_bytes()
    for at, value in ((0, 1 << 30), (4, 3), (64, 0), (80, 1 << 62)):
        broken = bytearray(raw)
        struct.pack_into("<I" if at < 72 else "<Q", broken, at, value)
        with pytest.raises(pparse.UnsupportedFormatException):
            CoreMl(tolerant=False).from_bytesio(io.BytesIO(bytes(broken)), "weight.bin")


def test_paths_cannot_leave_the_package(tmp_path):
    shutil.copytree(PACKAGE, tmp_path / "p")
    manifest = tmp_path / "p" / "Manifest.json"
    manifest.write_text(manifest.read_text().replace('"com.apple.CoreML/model.mlmodel"', '"../../x"'))
    with pytest.raises(pparse.UnsupportedFormatException):
        CoreMl().open_fpath(str(tmp_path / "p"))
    view = CoreMl(tolerant=False).open_fpath(str(MODEL))
    assert view._storage("@model_path/../../../Manifest.json") is None


def test_mil_text_and_truncated_model():
    view = load(b"program(1.3)\n{ }\n", "model.mil")
    assert view.regions() == [dict(kind="opaque", name="MIL program text", offset=0, length=17,
                                   evidence="starts with program(")]
    check_truncation(CoreMl, MODEL.read_bytes(), "model.mlmodel")


@pytest.mark.skipif(not os.environ.get("COREML_SAMPLE"), reason="set COREML_SAMPLE to a coremltools .mlpackage")
def test_public_package():
    path = os.environ["COREML_SAMPLE"]
    view = CoreMl(tolerant=False).open_fpath(path)
    tensors = view.tensors()
    assert not any(t["errors"] for t in tensors)
    weights = CoreMl(tolerant=False).open_fpath(os.path.join(path, "Data/com.apple.CoreML/weights/weight.bin"))
    assert sorted(t["metadata_offset"] for t in tensors if t["data_file"]) == [
        b["metadata_offset"] for b in weights.root_node().value["blobs"]
    ]
