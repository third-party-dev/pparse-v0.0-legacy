"""Weka view over the Java serialization parser: header, classifier config, tensors and coverage."""

from __future__ import annotations

import io
import os
import struct
from pathlib import Path

import numpy
import pytest

from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.lazy.java_serialization import probe
from thirdparty.pparse.view.weka import Weka

SAMPLES = Path(os.environ.get("WEKA_SAMPLES", "/tmp/yannt-java-phase-b/samples"))


def _utf(text: str) -> bytes:
    raw = text.encode()
    return struct.pack(">H", len(raw)) + raw


def _stream() -> bytes:
    """Hand-built stream: weka.test.Sample {int n; double[] a} with a = [1.5, 2.5]."""
    array_desc = b"\x72" + _utf("[D") + struct.pack(">qBH", 1, 2, 0) + b"\x78\x70"
    desc = b"\x72" + _utf("weka.test.Sample") + struct.pack(">qBH", 7, 2, 2)
    desc += b"I" + _utf("n") + b"[" + _utf("a") + b"\x74" + _utf("[D") + b"\x78\x70"
    body = struct.pack(">i", 3) + b"\x75" + array_desc + struct.pack(">i", 2) + struct.pack(">dd", 1.5, 2.5)
    return b"\xac\xed\x00\x05\x73" + desc + body


def test_synthetic_weka_stream() -> None:
    raw = _stream()
    match = probe(ProbeInput("m.model", "m.model", len(raw), raw))
    assert match.rank == Rank.STRUCTURE and "weka.test.Sample" in match.label
    obj = Weka(tolerant=False).from_bytesio(io.BytesIO(raw))
    assert obj.classifier()["class_name"] == "weka.test.Sample"
    assert obj.classifier()["config"] == {"n": 3}
    assert obj.header() is None
    (tensor,) = obj.tensors()
    assert tensor.name == "0:Sample/a" and tensor.get_type() == "F64" and tensor.get_shape() == [2]
    assert tensor.get_offsets()[1] - tensor.get_offsets()[0] == 16
    assert list(tensor.as_numpy()) == [1.5, 2.5]
    assert tensor.get_data_bytes() == raw[tensor.get_offsets()[0]:tensor.get_offsets()[1]]
    assert obj.coverage()["interpreted"] == len(raw)


def test_truncated_stream_keeps_partial_result() -> None:
    raw = _stream()
    for cut in (5, 40, len(raw) - 3):
        obj = Weka().from_bytesio(io.BytesIO(raw[:cut]))
        obj.tensors(), obj.metadata()


needs_samples = pytest.mark.skipif(not (SAMPLES / "j48.model").exists(), reason="Weka lab samples absent")


@needs_samples
def test_j48_pair() -> None:
    obj = Weka(tolerant=False).open_fpath(str(SAMPLES / "j48.model"))
    assert [r["class_name"] for r in obj.roots_info()] == ["weka.classifiers.trees.J48", "weka.core.Instances"]
    assert [r["offset"] for r in obj.roots_info()] == [4, 3162]
    header = obj.header()
    assert header["relation"] == "tiny" and header["class_index"] == 1
    assert header["attributes"][1] == {"name": "class", "index": 1, "type": "nominal", "values": ["left", "right"]}
    config = obj.classifier()["config"]
    assert config["m_CF"] == 0.25 and config["m_minNumObj"] == 2
    tensors = obj.tensors()
    assert len(tensors) == 10 and all(t.get_type() == "F64" for t in tensors)
    assert list(obj.tensor("0:J48/m_root/m_sons/[1]/m_localModel/m_distribution/m_perClass").as_numpy()) == [0.0, 4.0]
    assert obj.coverage()["interpreted"] == 3176 and obj.coverage()["size"] == 3208


@needs_samples
def test_j48_only_and_bsi() -> None:
    only = Weka(tolerant=False).open_fpath(str(SAMPLES / "j48-only.model"))
    assert only.header() is None and only.coverage()["size"] == 3162
    bsi = Weka(tolerant=False).open_fpath(str(SAMPLES / "tiny.bsi"))
    assert bsi.classifier() is None and bsi.header()["rows"] == 8
    values = numpy.concatenate([t.as_numpy() for t in bsi.tensors()])
    assert list(values[:4]) == [0.0, 0.0, 1.0, 0.0]
    assert bsi.coverage()["interpreted"] == 1440


@needs_samples
def test_probe_no_false_positive_on_other_streams() -> None:
    raw = (SAMPLES / "j48.model").read_bytes()
    assert "weka.classifiers.trees.J48" in probe(ProbeInput("j48.model", "j48.model", len(raw), raw[:4096])).label
    other = (SAMPLES / "handles.ser").read_bytes()
    assert "weka" not in probe(ProbeInput("h.ser", "h.ser", len(other), other)).label
