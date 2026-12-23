"""TFLite Model.metadata entries decoded with their own schemas: TFLITE_METADATA (M001) and CONVERSION_METADATA."""

import io
import os
from pathlib import Path

import pytest
from fixtures_tflite import tiny_tflite

from thirdparty.pparse.lazy.flatbuffers import CONVERSION_METADATA_OPTIONS, TFLITE_METADATA_OPTIONS
from thirdparty.pparse.view import fbs
from thirdparty.pparse.view.tflite import TFLite

LAB = Path(__file__).resolve().parent.parent / "labs" / "tflite" / "metadata"
M001 = (LAB / "model_metadata.tflitemeta").read_bytes()
CONVERSION = (LAB / "conversion_metadata.bin").read_bytes()


def entries(raw):
    view = TFLite().from_bytesio(io.BytesIO(raw), fname="m.tflite")
    assert view.errors == []
    return view.metadata()["entries"]


def test_model_metadata_is_decoded():
    found = entries(tiny_tflite(extra_metadata={"TFLITE_METADATA": M001}))["TFLITE_METADATA"]
    assert found["identifier"] == "M001" and "problems" not in found
    meta = found["decoded"]
    assert (meta["name"], meta["author"], meta["version"], meta["min_parser_version"]) == ("pparse test classifier", "pparse", "v1", "1.0.0")
    image = meta["subgraph_metadata"][0]["input_tensor_metadata"][0]
    assert image["name"] == "image"
    # unions keep their member name; enums are names
    assert image["content"]["content_properties"] == {"type": "ImageProperties", "color_space": "RGB"}
    assert image["process_units"][0]["options"] == {"type": "NormalizationOptions", "mean": [127.5], "std": [127.5]}
    assert image["stats"] == {"max": [1.0], "min": [-1.0]}
    label = meta["subgraph_metadata"][0]["output_tensor_metadata"][0]["associated_files"][0]
    assert label == {"name": "labels.txt", "description": "Labels.", "type": "TENSOR_AXIS_LABELS"}
    # a union tag written without its table (as MediaPipe's efficientnet_lite0 does) stays a tag, by name
    assert meta["subgraph_metadata"][0]["output_tensor_metadata"][1]["content"] == {"content_properties_type": "FeatureProperties"}


def test_conversion_metadata_is_decoded():
    found = entries(tiny_tflite(extra_metadata={"CONVERSION_METADATA": CONVERSION}))["CONVERSION_METADATA"]
    assert found["decoded"] == {
        "environment": {"tensorflow_version": "2.99.0", "api_version": 2, "model_type": "KERAS_MODEL", "model_hash": 12345},
        "options": {"model_optimization_modes": ["PTQ_FLOAT16", "PTQ_DYNAMIC_RANGE"], "allow_custom_ops": True},
    }


def test_other_entries_are_left_raw():
    found = entries(tiny_tflite())
    assert "decoded" not in found["min_runtime_version"] and found["min_runtime_version"]["text"] == "1.5.0"


@pytest.mark.parametrize("cut", [4, 8, 16, 40, 100, 300, len(M001) - 1])
def test_a_cut_metadata_buffer_is_a_problem_not_a_crash(cut):
    found = entries(tiny_tflite(extra_metadata={"TFLITE_METADATA": M001[:cut]}))["TFLITE_METADATA"]
    assert found.get("problems") or found.get("decoded") is not None or cut < 8


def test_hostile_nested_buffers_finish():
    junk = M001[:8] + b"\xff" * 64
    decoded, errors = fbs.decode(junk, TFLITE_METADATA_OPTIONS)
    assert errors or decoded is not None
    decoded, errors = fbs.decode(b"\x00" * 8, CONVERSION_METADATA_OPTIONS)
    assert errors or decoded == {}


def test_to_plain_is_bounded():
    decoded, _ = fbs.decode(M001, TFLITE_METADATA_OPTIONS)
    assert decoded["name"] == "pparse test classifier"
    from thirdparty.pparse.lib.registry import default_registry  # noqa: F401  (registry already loaded)

    limited = fbs.to_plain({"a": [1] * 50}, schema=type("S", (), {"enums": []})(), limit=10)
    assert "..." in limited["a"]


@pytest.mark.skipif(not os.environ.get("TFLITE_SAMPLE"), reason="set TFLITE_SAMPLE to a converter-made .tflite")
def test_real_conversion_metadata():
    view = TFLite().open_fpath(os.environ["TFLITE_SAMPLE"])
    found = view.metadata()["entries"]["CONVERSION_METADATA"]["decoded"]
    assert found["environment"]["tensorflow_version"] and found["environment"]["model_type"]


@pytest.mark.skipif(not os.environ.get("TFLITE_METADATA_SAMPLE"), reason="set TFLITE_METADATA_SAMPLE to a .tflite with M001 metadata")
def test_real_model_metadata():
    view = TFLite().open_fpath(os.environ["TFLITE_METADATA_SAMPLE"])
    found = view.metadata()["entries"]["TFLITE_METADATA"]
    assert "problems" not in found and found["decoded"]["subgraph_metadata"][0]["input_tensor_metadata"]
