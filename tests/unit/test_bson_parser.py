"""TASK-18.3: the BSON parser."""

from __future__ import annotations

import argparse
import ast
import io
import struct
import tracemalloc
from pathlib import Path
from typing import Any

import pytest
from fixtures_bson import Bin, E, doc, i32, string
from pparse_fixtures import bytes_extraction, deep, parse_with, roundtrip, unwrap

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.cli.formats import run_view, view_command
from thirdparty.pparse.lazy.bson import meta, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.container import sample_reader
from thirdparty.pparse.view.bson import Bson

MODULE = "thirdparty.pparse.lazy.bson"
OID = bytes(range(12))
SCOPE = doc({"x": 1, "d": {"y": [2]}})
CODE_W_S = E(0x0F, i32(4 + len(string("f()")) + len(SCOPE)) + string("f()") + SCOPE)


def parse(data: bytes, **options: Any) -> Any:
    return parse_with(MODULE, bytes_extraction(data, "d.bson"), "bson", **options)


def first(data: bytes) -> Any:
    return unwrap(parse(data))[0]


# (element value, expected value, ctx().kind of its node or None for a plain value)
TYPES = {
    "double": (-2.5, -2.5, None),
    "string": ("hé\x00!", "hé\x00!", None),
    "document": ({"a": 1}, {"a": 1}, "document"),
    "array": ([1, "b"], [1, "b"], "array"),
    "binary": (b"\x00\xff", b"\x00\xff", None),
    "binary-uuid": (Bin(4, b"u" * 16), {"subtype": 4, "data": b"u" * 16}, "binary"),
    "binary-old": (Bin(2, i32(1) + b"z"), {"subtype": 2, "data": i32(1) + b"z"}, "binary"),
    "undefined": (E(0x06), None, "undefined"),
    "objectid": (E(0x07, OID), OID, "objectid"),
    "false": (False, False, None),
    "true": (True, True, None),
    "datetime": (E(0x09, struct.pack("<q", -5)), -5, "datetime"),
    "null": (None, None, None),
    "regex": (E(0x0B, b"a+\x00im\x00"), ["a+", "im"], "regex"),
    "dbpointer": (E(0x0C, string("db.c") + OID), ["db.c", OID], "dbpointer"),
    "javascript": (E(0x0D, string("f()")), "f()", "javascript"),
    "symbol": (E(0x0E, string("sym")), "sym", "symbol"),
    "code_w_s": (CODE_W_S, {"code": "f()", "scope": {"x": 1, "d": {"y": [2]}}}, "code_w_s"),
    "int32": (-(2**31), -(2**31), None),
    "timestamp": (E(0x11, struct.pack("<Q", 2**64 - 1)), 2**64 - 1, "timestamp"),
    "int64": (-(2**63), -(2**63), None),
    "decimal128": (E(0x13, bytes(range(16))), bytes(range(16)), "decimal128"),
    "minkey": (E(0xFF), None, "minkey"),
    "maxkey": (E(0x7F), None, "maxkey"),
}


def test_cases_cover_every_type() -> None:
    assert set(meta.TYPES.values()) <= {name.split("-")[0] for name in TYPES} | {"bool"}


@pytest.mark.parametrize("name", sorted(TYPES))
def test_every_type(name: str) -> None:
    value, expected, kind = TYPES[name]
    data = doc({"v": value, "after": 7})
    root = parse(data)
    assert root.is_complete()
    assert unwrap(root) == [{"v": expected, "after": 7}]
    item = root.value[0].value["v"]
    if kind is None:
        assert type(item) is type(expected)
    else:
        assert item.ctx().kind == kind and item.is_complete()


def test_nodes_cover_their_bytes() -> None:
    data = doc({"a": [{"b": 1}]})
    outer = parse(data).value[0]
    array = outer.value["a"]
    inner = array.value[0]
    assert (outer.tell(), outer.length()) == (0, len(data))
    assert (array.tell(), array.length()) == (7, len(data) - 8)
    assert (inner.tell(), inner.length()) == (14, len(data) - 16)


def test_invalid_utf8_keeps_the_bytes() -> None:
    node = parse(doc([(b"\xff", E(0x02, string(b"\xfe")))])).value[0]
    assert node.value[b"\xff"].value == b"\xfe"


def test_concatenated_documents() -> None:
    docs = [{"a": 1}, {}, {"b": [None]}]
    assert unwrap(parse(b"".join(doc(d) for d in docs))) == docs


def test_empty_input_is_incomplete() -> None:
    with pytest.raises(pparse.EndOfDataException):
        parse(b"")


def test_duplicate_keys_keep_every_entry() -> None:
    node = parse(doc([("a", 1), ("b", 2), ("a", {"c": 3}), ("d", 4)])).value[0]
    assert node.ctx().pairs
    assert unwrap(node) == [["a", 1], ["b", 2], ["a", {"c": 3}], ["d", 4]]


@pytest.mark.parametrize("keys", [["1"], ["0", "0"], ["0", "2", "x"], ["00"]])
def test_irregular_array_keys_keep_every_entry(keys: list) -> None:
    array = doc([(key, i) for i, key in enumerate(keys)])
    node = parse(doc({"a": E(0x04, array)})).value[0].value["a"]
    assert node.ctx().pairs and unwrap(node) == [[k, i] for i, k in enumerate(keys)]


def test_embedded_in_a_larger_range() -> None:
    data = doc({"a": [1, "two", CODE_W_S]})
    source = bytes_extraction(b"HEAD" + data + b"TAIL")
    reader = source.open()
    reader.skip(4)
    parser = pparse.default_registry().parser(MODULE)().from_reader(pparse.Range(reader, len(data)), parent=source)
    root = parser.new_result_root()
    root.load()
    assert root.is_complete() and unwrap(root) == unwrap(parse(data))
    assert (root.value[0].tell(), root.value[0].length()) == (4, len(data))


# ----- truncation and XML -----


SMALL = doc(
    [
        ("nested", {"a": [1, [], {}, 2**40]}),
        *((name, value) for name, (value, _, _) in TYPES.items()),
        ("dup", 1),
        ("dup", [2]),
        ("odd", E(0x04, doc({"5": "s"}))),
    ]
)


def _from_file(path: Path, **options: Any) -> Any:
    data = pparse.FileData(path=str(path))
    extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(data.open(), data.length))
    return extraction, pparse.default_registry().parser(MODULE)(**options)(extraction, "bson").new_result_root()


@pytest.mark.parametrize("options", [{}, {"defer_bytes": 0}, {"defer_bytes": 4}], ids=["eager", "all", "some"])
def test_truncated_at_every_byte_resumes_to_the_full_tree(options: dict, tmp_path: Path) -> None:
    path = tmp_path / "doc.bson"
    expected = deep(parse(SMALL, **options))
    for cut in range(len(SMALL)):
        path.write_bytes(SMALL[:cut])
        extraction, root = _from_file(path, **options)
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        state = pparse.save_xml_string(extraction, fidelity="resume")
        path.write_bytes(SMALL)  # the file is completed in place
        resumed = pparse.load_xml(state.encode(), allow_append=True).results()["bson"]
        resumed.load()
        assert deep(resumed) == expected, f"cut at {cut}"


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
@pytest.mark.parametrize("options", [{}, {"defer_bytes": 4}], ids=["eager", "deferred"])
def test_xml_round_trip(fidelity: str, options: dict, tmp_path: Path) -> None:
    path = tmp_path / "d.bson"
    path.write_bytes(SMALL)
    extraction, root = _from_file(path, **options)
    root.load()
    first_xml, imported, second_xml = roundtrip(extraction, fidelity=fidelity)
    assert first_xml == second_xml
    assert deep(imported.results()["bson"]) == deep(root)


def test_audit_is_clean() -> None:
    for options in ({}, {"defer_bytes": 2}):
        report = audit(parse(SMALL, **options).ctx().parser().source())
        assert report.ok, report


# ----- deferred payloads -----


def test_large_payloads_stay_unloaded_and_load_like_an_eager_parse() -> None:
    text, blob, other = "é" * 50_000, bytes(range(256)) * 300, b"\x07" * 70_000
    data = doc({"text": text, "blob": blob, "other": Bin(128, other)})
    root = parse(data)
    value = root.value[0].value
    leaves = [value["text"], value["blob"], value["other"].value["data"]]
    for leaf, raw in zip(leaves, (text.encode(), blob, other)):
        assert leaf._value is pparse.UNLOADED_VALUE
        assert data[leaf.tell() : leaf.tell() + leaf.length()] == raw
    assert audit(root.ctx().parser().source()).ok
    assert unwrap(root) == unwrap(parse(data, defer_bytes=1 << 30))
    assert [leaf.value for leaf in leaves] == [text, blob, other]


# ----- hostile input -----


def _element(type_byte: int, payload: bytes, size: int = 0) -> bytes:
    body = bytes([type_byte]) + b"k\x00" + payload
    return i32(size or len(body) + 5) + body + b"\x00"


@pytest.mark.parametrize(
    "data",
    [
        i32(4) + b"\x00",
        i32(-1) + b"\x00",
        i32(5) + b"\x01",  # no terminator at the declared end
        i32(9) + b"\x00" + bytes(4),  # terminator too early
        i32(8) + b"\x10ab\x00",  # key not terminated inside the document
        _element(0x20, b""),
        _element(0x02, i32(0)),
        _element(0x02, i32(-3) + b"ab\x00"),
        _element(0x02, i32(2) + b"ab"),
        _element(0x02, i32(1000) + b"a\x00"),
        _element(0x05, i32(-1) + b"\x00"),
        _element(0x05, i32(1000) + b"\x00"),
        _element(0x03, i32(1000) + b"\x00"),
        _element(0x03, i32(4)),
        _element(0x08, b"\x02"),
        _element(0x10, b"\x00\x00"),
        _element(0x0F, i32(13) + bytes(9)),
        _element(0x0F, i32(15) + string("") + doc({}) + b"\x00"),
    ],
)
def test_malformed_documents(data: bytes) -> None:
    with pytest.raises(pparse.UnsupportedFormatException):
        parse(data)


@pytest.mark.parametrize("type_byte", [0x02, 0x03, 0x05, 0x0F])
def test_huge_sizes_wait_without_a_large_read(type_byte: int) -> None:
    huge = 2**31 - 100
    data = i32(huge + 50) + bytes([type_byte]) + b"k\x00" + i32(huge) + (b"\x10abc" if type_byte == 0x03 else b"\x00abc")
    tracemalloc.start()
    try:
        with pytest.raises(pparse.EndOfDataException):
            parse(data)
        assert tracemalloc.get_traced_memory()[1] < 4 << 20
    finally:
        tracemalloc.stop()


def _nested(depth: int) -> bytes:
    value: Any = {"a": 1}
    for _ in range(depth):
        value = {"a": value}
    return doc(value)


def test_deep_nesting() -> None:
    depth = 100_000
    data = _nested(depth)
    root = parse(data)
    assert root.is_complete()
    node, levels = root._value[0], 0
    while isinstance(node, pparse.Node):
        node, levels = node._value["a"], levels + 1
    assert (levels, node) == (depth + 1, 1)
    obj = view(data)
    assert obj.coverage()["unparsed"] == 0 and list(obj.payloads()) == []


def test_no_function_calls_itself() -> None:
    import thirdparty.pparse.lazy.bson as package

    for source in Path(package.__file__).parent.glob("*.py"):
        for func in ast.walk(ast.parse(source.read_text())):
            if isinstance(func, ast.FunctionDef):
                calls = {n.func.id for n in ast.walk(func) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
                assert func.name not in calls, (source.name, func.name)


# ----- probe -----


def _probe(data: bytes, name: str = "d.bson", head: int = 1 << 16) -> Any:
    reader = pparse.BytesIoData(io.BytesIO(data)).open()
    match = probe(sample_reader(name, name, reader, len(data), head, 0))
    return match and match.rank


def test_probe() -> None:
    one = doc({"a": 1, "s": "x"})
    long = doc({"b": b"x" * 100, "c": 1})
    structure, extension = pparse.Rank.STRUCTURE, pparse.Rank.EXTENSION
    assert _probe(one) == _probe(one, "d.bin") == structure
    assert _probe(one + one) == structure
    assert _probe(one + one, "d.bin") is None
    assert _probe(long, "d.bin", head=16) == structure
    assert _probe(long[:-1] + b"x", "d.bin", head=16) is None
    assert _probe(one[:-1]) == _probe(b"junk") == _probe(b"") == extension
    assert _probe(one[:-1], "d.bin") is None
    assert _probe(i32(8) + b"\x20a\x00\x00", "d.bin") is None


# ----- view and CLI -----


def view(data: bytes, **options: Any) -> Any:
    return Bson(**options).from_bytesio(io.BytesIO(data))


def test_view_payloads_and_coverage() -> None:
    text, blob = b"t" * 20, b"b" * 20
    data = doc({"s": text.decode(), "l": [blob, Bin(3, blob), "inline"]}) + doc({"z": 1})
    obj = view(data, defer_bytes=8)
    assert obj.complete and len(obj.documents) == 2 and obj.document is obj.documents[0]
    found = list(obj.payloads())
    assert [(p.path, p.kind, p.subtype, p.length) for p in found] == [
        ((0, "s"), "str", None, 20),
        ((0, "l", 0), "binary", 0, 20),
        ((0, "l", 1), "binary", 3, 20),
    ]
    assert [data[p.offset : p.offset + p.length] for p in found] == [text, blob, blob]
    assert not obj.document.value["s"].is_loaded()
    assert obj.coverage() == {"total": len(data), "parsed": len(data), "unparsed": 0}


def test_view_partial() -> None:
    data = doc({"a": 1, "b": 2})
    obj = view(data[:-3])
    assert not obj.complete and unwrap(obj.document) == {"a": 1}
    assert obj.coverage()["unparsed"] > 0
    assert view(b"").document is None


def test_cli_view(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    path = tmp_path / "d.bson"
    path.write_bytes(doc({"a": 1}))
    args = argparse.Namespace(path=str(path), print=True, save_xml=None, breakpoint=False, verbose=0, log_level=[])
    obj = run_view(view_command("bson"), args)
    assert obj.complete and unwrap(obj.document) == {"a": 1}
    assert "Parsing bson from:" in capsys.readouterr().out


def test_no_bson_library_imported() -> None:
    root = Path(pparse.__file__).parent.parent
    files = [*root.rglob("*bson*.py"), *(root / "lazy" / "bson").glob("*.py"), *Path(__file__).parent.glob("*bson*.py")]
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert not any(alias.name.split(".")[0] == "bson" for alias in node.names), path
            elif isinstance(node, ast.ImportFrom) and not node.level:
                assert (node.module or "").split(".")[0] != "bson", path


def test_probe_leaves_other_fixtures_alone() -> None:
    from test_load_order import CASES

    others = {name: case for name, case in CASES.items() if not name.startswith("bson")}
    assert others
    for name, case in others.items():
        assert _probe(case.doc, "data.bin") is None, name
