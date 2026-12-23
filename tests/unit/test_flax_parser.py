import io
import json
import shutil
import struct

import pytest
from fixtures_batch import DATA
from format_checks import check_probe, check_truncation

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flax import probe
from thirdparty.pparse.view.flax import Flax

LAB = DATA / "flax"
STATE = (LAB / "state.msgpack").read_bytes()
NAMES = {"flax-state", "flax-chunked", "flax-metadata"}


def load(raw, name="flax_model.msgpack"):
    return Flax(tolerant=False).from_bytesio(io.BytesIO(raw), name)


def test_probe_and_no_false_positives():
    check_probe(probe, NAMES, [STATE, (LAB / "chunked.msgpack").read_bytes()], name="m.msgpack")
    check_probe(probe, NAMES, [(LAB / "orbax" / "_METADATA").read_bytes()], name="_METADATA")


def test_state_dict():
    view = load(STATE)
    tensors = {t["name"]: t for t in view.tensors()}
    assert [(n, t["type"], t["shape"]) for n, t in tensors.items()] == [
        ("params/dense/kernel", "F32", [2, 3]), ("params/dense/bias", "F16", [3]), ("params/half", "BF16", [2]),
        ("params/z", "C64", [1]), ("step", "I32", []),
    ]
    kernel = tensors["params/dense/kernel"]
    assert view.tensor_data(kernel) == struct.pack("<6f", *range(6))
    assert STATE[kernel["offset"] : kernel["offset"] + 24] == struct.pack("<6f", *range(6))
    assert view.metadata()["values"] == {"c": 3 + 4j, "name": "toy", "count": 5}


def test_chunked_array_is_one_tensor():
    view = load((LAB / "chunked.msgpack").read_bytes())
    (big,) = view.tensors()
    assert (big["name"], big["type"], big["shape"], len(big["chunks"])) == ("big", "I32", [2, 5], 3)
    assert view.tensor_data(big) == struct.pack("<10i", *range(10))


def test_large_leaf_stays_unread():
    data = bytes(200000)
    body = b"\x93\x91\xce" + struct.pack(">I", len(data)) + b"\xa5uint8" + b"\xc6" + struct.pack(">I", len(data)) + data
    raw = b"\x81\xa1w\xc9" + struct.pack(">Ib", len(body), 1) + body
    view = load(raw)
    (tensor,) = view.tensors()
    assert tensor["shape"] == [len(data)] and view.tensor_data(tensor) == data


def test_orbax_checkpoint():
    view = Flax(tolerant=False).open_fpath(str(LAB / "orbax"))
    oracle = json.loads((LAB / "oracle.json").read_text())["orbax"]
    found = {t["name"]: t for t in view.tensors()}
    names = dict(float32="F32", bfloat16="BF16", int64="I64")
    assert {n: (t["type"], t["shape"], t["errors"]) for n, t in found.items()} == {
        n: (names[d], s, []) for n, (d, s) in oracle.items()
    }
    assert view.tensor_data(found["params/kernel"]) == struct.pack("<6f", *range(6))
    assert view.tensor_data(found["params/bias"]) == bytes(6)


def test_shard_index(tmp_path):
    shutil.copy(LAB / "state.msgpack", tmp_path / "flax_model-00001-of-00001.msgpack")
    index = tmp_path / "flax_model.msgpack.index.json"
    index.write_text(json.dumps(dict(metadata=dict(total_size=1), weight_map={
        "step": "flax_model-00001-of-00001.msgpack", "gone": "other.msgpack", "bad": "../x.msgpack"})))
    view = Flax(tolerant=False).open_fpath(str(index))
    step, gone, bad = view.tensors()
    assert step["errors"] == [] and view.tensor_data(step) == struct.pack("<i", 7)
    assert gone["errors"] and bad["errors"]


def test_hostile_and_truncated():
    broken = bytearray(STATE)
    at = broken.index(b"float32") - 3
    broken[at : at + 2] = b"\x7f\x7f"
    assert any(t["errors"] for t in load(bytes(broken)).tensors())
    with pytest.raises(pparse.UnsupportedFormatException):
        load(b"\x00abc")
    check_truncation(Flax, STATE, "flax_model.msgpack", cuts=80)
