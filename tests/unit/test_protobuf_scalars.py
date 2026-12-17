"""lazy/protobuf scalar decoding (Paddle plan phase 1): signed varints, fixed-width and packed fields,
non-UTF-8 strings, enum names and proto2 defaults, and the Paddle ``ProgramDesc`` probe.
"""

from __future__ import annotations

import struct
from typing import Any, Optional

import pytest

import thirdparty.pparse.lib as pparse
from load_harness import fixed_extraction, new_root
from pparse_fixtures import quiet, unwrap
from test_load_order import _field, _varint
from thirdparty.pparse.lazy.protobuf import PADDLE_PROGRAM_OPTIONS, probe
from thirdparty.pparse.lazy.protobuf.meta import Field, PbImport
from thirdparty.pparse.lazy.protobuf.state import decode_varint
from thirdparty.pparse.lib.identify import ProbeInput, Rank

PROTOBUF = "thirdparty.pparse.lazy.protobuf"
NS = ".paddle.framework.proto."


def _neg(n: int) -> bytes:
    """A negative int32/int64 as protobuf writes it: a 10-byte varint."""
    return _varint(n + (1 << 64))


def _parse(doc: bytes, msgtype: str, name: str = "m.bin") -> Any:
    options = dict(PADDLE_PROGRAM_OPTIONS, init_msgtype=NS + msgtype)
    root = new_root(fixed_extraction(doc, name), PROTOBUF, "pb", options)
    with quiet():
        root.load()
        return unwrap(root)


def _values(node: Any) -> Any:
    value = node.value if isinstance(node, pparse.Node) else node
    if isinstance(value, dict):
        return {k: _values(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_values(v) for v in value]
    return value


@pytest.mark.parametrize(
    "field_type,raw,expected",
    [
        (Field.TYPE_INT64, (1 << 64) - 1, -1),
        (Field.TYPE_INT64, 5, 5),
        (Field.TYPE_INT32, (1 << 64) - 1, -1),
        (Field.TYPE_INT32, 0x80000000, -(1 << 31)),
        (Field.TYPE_ENUM, 3, 3),
        (Field.TYPE_SINT32, 1, -1),
        (Field.TYPE_SINT64, 4, 2),
        (Field.TYPE_UINT64, (1 << 64) - 1, (1 << 64) - 1),
        (Field.TYPE_BOOL, 1, 1),
    ],
)
def test_decode_varint(field_type: int, raw: int, expected: int) -> None:
    assert decode_varint(field_type, raw) == expected


def test_negative_int32_and_int64_fields_are_signed() -> None:
    block = _field(1, 0) + _varint(2 << 3) + _neg(-1) + _field(5, 3)
    value = _values(_parse(_field(1, block), "ProgramDesc"))
    assert value["blocks"][0]["parent_idx"] == -1
    tensor = _field(1, 5) + _varint(2 << 3) + _neg(-1) + _varint(2 << 3) + _varint(24)
    assert _values(_parse(tensor, "VarType.TensorDesc")) == {"data_type": 5, "dims": [-1, 24]}


def test_packed_signed_varints() -> None:
    attr = _field(6, _neg(-2) + _varint(7))  # ints: packed int32
    assert _values(_parse(attr, "OpDesc.Attr"))["ints"] == [[-2, 7]]  # one list per packed run


def test_fixed_width_double_outside_strict_mode() -> None:
    attr = _varint(19 << 3 | 1) + struct.pack("<d", 2.5)  # float64
    assert _values(_parse(attr, "OpDesc.Attr"))["float64"] == 2.5
    packed = _field(16, struct.pack("<3d", 1.0, -2.0, 0.5))  # float64s, packed
    assert _values(_parse(packed, "OpDesc.Attr"))["float64s"] == [[1.0, -2.0, 0.5]]


def test_a_fixed_wire_type_that_disagrees_with_the_schema_is_an_unknown_field() -> None:
    attr = _varint(3 << 3 | 1) + bytes(8)  # ``i`` is int32: not an I64
    value = _values(_parse(attr, "OpDesc.Attr"))
    assert "i" not in value
    assert value["_unknown_fields"][0]["number"] == 3


def test_a_string_that_is_not_utf8_survives() -> None:
    attr = _field(1, b"ab\xff\xfecd")
    name = _values(_parse(attr, "OpDesc.Attr"))["name"]
    assert name.encode("utf-8", errors="surrogateescape") == b"ab\xff\xfecd"


def test_field_three_of_a_paddle_1_8_program_is_op_compatible_map() -> None:
    info = _field(1, b"1.8.0") + _field(2, 0)
    pair = _field(1, b"conv2d") + _field(2, info)
    compat = _field(1, pair) + _field(2, b"1.5.0")
    value = _values(_parse(_field(3, compat) + _field(4, _field(1, 1008000)), "ProgramDesc"))
    assert "_unknown_fields" not in value
    assert value["op_compatible_map"]["default_required_version"] == "1.5.0"
    assert value["op_compatible_map"]["pair"][0]["op_name"] == "conv2d"
    assert value["version"]["version"] == 1008000


def test_enum_names_and_defaults_come_from_the_schema() -> None:
    schema = PbImport(pparse.default_registry() and _schema_path())
    assert schema.enum_name(NS + "VarType.Type", 5) == "FP32"
    assert schema.enum_name(NS + "AttrType", 11) == "LONGS"
    assert schema.enum_name(NS + "VarType.Type", 999) is None
    assert schema.by_type_name(NS + "Version").by_name("version").default == 0
    assert schema.by_type_name(NS + "BlockDesc").by_name("idx").default is None


def _schema_path() -> Any:
    from importlib import resources

    return resources.files("thirdparty.pparse.data") / "proto/paddle_framework.pb"


def _program_head() -> bytes:
    block = _field(1, 0) + _varint(2 << 3) + _neg(-1) + _field(4, _field(3, b"feed"))
    return _field(1, block) + _field(4, _field(1, 3002000))


def _probe(name: str, data: bytes, size: Optional[int] = None) -> Any:
    return probe(ProbeInput(name, name, len(data) if size is None else size, data))


def test_program_probe_reads_the_version() -> None:
    match = _probe("a.pdmodel", _program_head())
    assert match.rank == Rank.STRUCTURE and "3.2.0" in match.reason
    assert match.options["init_msgtype"] == NS + "ProgramDesc"
    assert _probe("__model__", _program_head()).rank == Rank.STRUCTURE


def test_program_probe_is_only_by_name_and_structure() -> None:
    assert _probe("a.bin", _program_head()) is None
    assert _probe("__model__", b"\x08\x07\x12\x03abc") is None  # ONNX-shaped: no match without .pdmodel
    onnx_like = _probe("a.pdmodel", b"\x08\x07\x12\x03abc")
    assert onnx_like.rank == Rank.EXTENSION
    graph_def = _field(1, _field(1, b"node") + _field(2, b"Op"))  # TF GraphDef: first NodeDef starts 0a
    assert _probe("a.pdmodel", graph_def).rank == Rank.EXTENSION
    assert _probe("a.pdmodel", _program_head(), size=3).rank == Rank.EXTENSION  # length past the file


def test_a_non_utf8_string_round_trips_through_xml() -> None:
    options = dict(PADDLE_PROGRAM_OPTIONS, init_msgtype=NS + "OpDesc.Attr")
    extraction = fixed_extraction(_field(1, b"ab\xffcd"), "m.bin")
    root = new_root(extraction, PROTOBUF, "pb", options)
    with quiet():
        root.load()
    for fidelity in ("index", "values", "resume"):
        text = pparse.save_xml_string(extraction, fidelity=fidelity)
        assert pparse.load_xml(text.encode()).results()["pb"].value["name"] == "ab\udcffcd"
