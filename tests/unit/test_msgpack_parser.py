"""TASK-18.4: the MessagePack parser."""

from __future__ import annotations

import argparse
import ast
import io
import math
import struct
import tracemalloc
import zlib
from pathlib import Path
from typing import Any

import pytest
from fixtures_msgpack import As, Ext, Pairs, Raw, pack
from pparse_fixtures import bytes_extraction, deep, parse_with, roundtrip, unwrap

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.cli.formats import run_view, view_command
from thirdparty.pparse.lazy.msgpack import meta, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.container import sample_reader
from thirdparty.pparse.view.msgpack import Msgpack

MODULE = "thirdparty.pparse.lazy.msgpack"


def parse(data: bytes, **options: Any) -> Any:
    return parse_with(MODULE, bytes_extraction(data, "d.msgpack"), "msgpack", **options)


def objects(data: bytes) -> Any:
    return unwrap(parse(data))


def ext(kind: int, data: bytes) -> dict:
    return {"ext_type": kind, "data": data}


# One encoding per row of the first-byte table (0xc1 has its own test).
ROWS = [
    (pack(5), 5),
    (pack({"a": 1}), {"a": 1}),
    (pack([1]), [1]),
    (pack("hi"), "hi"),
    (b"\xc0", None),
    (b"\xc2", False),
    (b"\xc3", True),
    *((pack(As(f"bin {w}", b"\x00\xff")), b"\x00\xff") for w in (8, 16, 32)),
    *((pack(As(f"ext {w}", Ext(5, b"abc"))), ext(5, b"abc")) for w in (8, 16, 32)),
    (pack(As("float 32", 1.5)), 1.5),
    (pack(-2.25), -2.25),
    *((pack(As(f"uint {w}", 7)), 7) for w in (8, 16, 32, 64)),
    *((pack(As(f"int {w}", -7)), -7) for w in (8, 16, 32, 64)),
    *((pack(Ext(-1, bytes(n))), ext(-1, bytes(n))) for n in (1, 2, 4, 8, 16)),
    *((pack(As(f"str {w}", "é")), "é") for w in (8, 16, 32)),
    *((pack(As(f"array {w}", [1, 2])), [1, 2]) for w in (16, 32)),
    *((pack(As(f"map {w}", {"k": 2})), {"k": 2}) for w in (16, 32)),
    (pack(-32), -32),
]


def test_rows_cover_every_format() -> None:
    names = {meta.FORMATS[data[0]].name for data, _ in ROWS}
    assert names | {"never used"} == {f.name for f in meta.FORMATS}


@pytest.mark.parametrize("data,expected", ROWS, ids=[data[:1].hex() for data, _ in ROWS])
def test_every_format(data: bytes, expected: Any) -> None:
    root = parse(data)
    assert root.is_complete()
    value = unwrap(root)
    assert value == [expected] and type(value[0]) is type(expected)


def test_integer_boundaries() -> None:
    values = [0, 127, 128, 255, 256, 65535, 65536, 2**32 - 1, 2**32, 2**63 - 1, 2**64 - 1]
    values += [-1, -32, -33, -128, -129, -32768, -32769, -(2**31), -(2**31) - 1, -(2**63)]
    assert objects(pack(values)) == [values]


def test_floats() -> None:
    values = [0.0, -0.0, 1.5, float("inf"), float("-inf")]
    for forced in ("float 32", "float 64"):
        (parsed,) = objects(pack([As(forced, v) for v in values]))
        assert parsed == values and math.copysign(1, parsed[1]) == -1
        (nan,) = objects(pack(As(forced, float("nan"))))
        assert math.isnan(nan)


def test_empty_values() -> None:
    assert objects(pack([[], {}, "", b"", Ext(1, b"")])) == [[[], {}, "", b"", ext(1, b"")]]


def test_nodes_cover_their_bytes() -> None:
    data = pack({"a": [1, Ext(3, b"xyz")]})
    outer = parse(data).value[0]
    inner = outer.value["a"]
    extension = inner.value[1]
    assert (outer.tell(), outer.length()) == (0, len(data))
    assert (inner.tell(), inner.length()) == (3, len(data) - 3)
    assert (extension.tell(), extension.length()) == (5, 6)
    payload = extension.value["data"]
    assert (payload.tell(), payload.length()) == (data.index(b"xyz"), 3)
    assert [n.ctx().kind for n in (outer, inner, extension)] == ["map", "array", "ext"]


def test_invalid_utf8_str_keeps_the_bytes() -> None:
    data = pack([Raw(b"\xa2\xff\xfe"), 1])
    items = parse(data).value[0].value
    assert items[0].ctx().kind == "str" and items[0].value == b"\xff\xfe" and items[1] == 1
    assert (items[0].tell(), items[0].length()) == (2, 2)


# ----- D3: maps that cannot be dicts -----


def test_simple_keys_stay_a_dict() -> None:
    doc = {"s": 1, 2: 3, b"b": 4, None: 5, 1.5: 6, True: 7}
    node = parse(pack(doc)).value[0]
    assert unwrap(node) == doc and not node.ctx().pairs


@pytest.mark.parametrize(
    "items",
    [
        [("a", 1), ([1, 2], 3), ("b", 4)],  # array key
        [({"k": 1}, 2)],  # map key
        [(Ext(1, b"x"), 2), ("a", 3)],  # ext key
        [(Raw(b"\xa1\xff"), 2)],  # str that is not UTF-8
        [("a", 1), ("b", 2), ("a", 3)],  # duplicate
        [(1, "int"), (True, "bool"), (1.0, "float")],  # Python collisions
    ],
    ids=["array", "map", "ext", "bad-utf8", "duplicate", "collision"],
)
def test_pairs_form_keeps_every_entry(items: list) -> None:
    node = parse(pack(Pairs(items))).value[0]
    assert node.ctx().pairs
    expected = [[objects(pack(k))[0], v] for k, v in items]
    assert unwrap(node) == expected
    assert [type(k) for k, _ in unwrap(node)] == [type(k) for k, _ in expected]


# ----- streams, errors, embedding -----


@pytest.mark.parametrize("docs", [[1, "two"], [{"a": 1}, [2], None]], ids=["two", "three"])
def test_several_top_level_objects(docs: list) -> None:
    assert objects(b"".join(pack(d) for d in docs)) == docs


def test_empty_input_is_incomplete() -> None:
    with pytest.raises(pparse.EndOfDataException):
        parse(b"")


@pytest.mark.parametrize(
    "data,kept",
    [(b"\xc1", []), (pack([1]) + b"\xc1junk", [[1]]), (b"\x92\x01\xc1", [[1]])],
    ids=["first", "trailing", "inside"],
)
def test_invalid_byte_keeps_the_tree_so_far(data: bytes, kept: list) -> None:
    extraction = bytes_extraction(data, "d.msgpack")
    root = pparse.default_registry().parser(MODULE)()(extraction, "msgpack").new_result_root()
    with pytest.raises(pparse.UnsupportedFormatException):
        root.load()
    assert [unwrap(v._value) if isinstance(v, pparse.Node) else v for v in root._value] == kept


def test_embedded_in_a_larger_range() -> None:
    doc = pack({"a": [1, "two", Ext(2, b"zz")]})
    source = bytes_extraction(b"HEAD" + doc + b"\xc1TAIL")
    reader = source.open()
    reader.skip(4)
    window = pparse.Range(reader, len(doc))
    parser = pparse.default_registry().parser(MODULE)().from_reader(window, parent=source)
    root = parser.new_result_root()
    root.load()
    assert root.is_complete() and unwrap(root) == objects(doc)
    assert (root.value[0].tell(), root.value[0].length()) == (4, len(doc))


# ----- truncation and XML -----


SMALL = pack(
    {
        "a": [1, -200, 65536, 1.5, None, True],
        "str": "text é",
        "bin": b"\x00\x01\x02",
        "ext": Ext(7, b"payload"),
        "nested": [[], {}, [{"k": [2**40]}]],
        "pairs": Pairs([([1], 2), ("d", 3), ("d", 4)]),
        "dup": Pairs([("a", 1), ("a", [2])]),
        5: Raw(b"\xa2\xff\xfe"),
    }
)


@pytest.mark.parametrize("options", [{}, {"defer_bytes": 0}, {"defer_bytes": 4}], ids=["eager", "all", "some"])
def test_truncated_at_every_byte_resumes_to_the_full_tree(options: dict, tmp_path: Path) -> None:
    path = tmp_path / "doc.msgpack"
    path.write_bytes(SMALL)
    factory = pparse.default_registry().parser(MODULE)

    def open_root() -> Any:
        data = pparse.FileData(path=str(path))
        extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(data.open(), data.length))
        return extraction, factory(**options)(extraction, "msgpack").new_result_root()

    expected = deep(parse(SMALL, **options))
    for cut in range(len(SMALL)):
        path.write_bytes(SMALL[:cut])
        extraction, root = open_root()
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        state = pparse.save_xml_string(extraction, fidelity="resume")
        path.write_bytes(SMALL)  # the file is completed in place
        resumed = pparse.load_xml(state.encode(), allow_append=True).results()["msgpack"]
        resumed.load()
        assert deep(resumed) == expected, f"cut at {cut}"


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_round_trip(fidelity: str) -> None:
    doc = pack([Raw(SMALL), {None: "n", b"\x00": 1, 1.5: 2, False: "\x00\x01"}])
    root = parse(doc)
    first, imported, second = roundtrip(root.ctx().parser().source(), fidelity=fidelity)
    assert first == second
    assert unwrap(imported.results()["msgpack"]) == unwrap(root)


def test_nesting_adds_no_recursion() -> None:
    """No function in the parser package, the view or the test encoder calls itself."""
    import fixtures_msgpack
    import thirdparty.pparse.lazy.msgpack as package
    import thirdparty.pparse.view.msgpack as view_module

    sources = [*Path(package.__file__).parent.glob("*.py"), Path(view_module.__file__), Path(fixtures_msgpack.__file__)]
    assert len(sources) >= 6
    for source in sources:
        for func in ast.walk(ast.parse(source.read_text())):
            if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                calls = set()
                for n in ast.walk(func):
                    if not isinstance(n, ast.Call):
                        continue
                    if isinstance(n.func, ast.Name):
                        calls.add(n.func.id)
                    elif isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name):
                        if n.func.value.id in ("self", "cls"):  # not struct.pack() or super().__init__()
                            calls.add(n.func.attr)
                assert func.name not in calls, (source.name, func.name)


def test_encoder_adds_no_call_depth() -> None:
    """pack() of 100,000 nested arrays, and of maps nested as keys, at the default recursion limit."""
    depth = 100_000
    arrays: Any = 1
    maps: Any = 1
    for _ in range(depth):
        arrays = [arrays]
        maps = Pairs([(maps, 2)])
    assert pack(arrays) == b"\x91" * depth + b"\x01"
    assert pack(maps) == b"\x81" * depth + b"\x01" + b"\x02" * depth


def test_deep_nesting() -> None:
    depth = 100_000
    for data in (b"\x91" * depth + b"\x01", b"\x81" * depth + b"\x01" + b"\x02" * depth):
        root = parse(data)
        assert root.is_complete()
        node, levels = root._value[0], 0
        while isinstance(node, pparse.Node):
            assert node.is_complete()
            if node.ctx().kind == "array":
                first = node._value[0]
            else:  # follow the key: a map keyed by a map is in pairs form
                first = node._value[0][0] if node.ctx().pairs else next(iter(node._value))
            node, levels = first, levels + 1
        assert (levels, node) == (depth, 1)
        sample = sample_reader("d.msgpack", "d.msgpack", pparse.BytesIoData(io.BytesIO(data)).open(), len(data), 1 << 18, 0)
        assert probe(sample).rank == pparse.Rank.STRUCTURE


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_round_trip_of_nan(fidelity: str) -> None:
    root = parse(pack([float("nan"), {float("nan"): float("-inf")}]))
    first, imported, second = roundtrip(root.ctx().parser().source(), fidelity=fidelity)
    assert first == second
    (nan, mapping) = imported.results()["msgpack"].value[0].value
    ((key, value),) = mapping.value.items()
    assert math.isnan(nan) and math.isnan(key) and value == float("-inf")


def test_audit_is_clean() -> None:
    report = audit(parse(SMALL).ctx().parser().source())
    assert report.ok, report


@pytest.mark.parametrize("first", [b"\xc6", b"\xdb", b"\xc9"], ids=["bin32", "str32", "ext32"])
def test_length_past_the_end_waits_without_a_large_read(first: bytes) -> None:
    class NoLargeReads(pparse.MemoryHook):
        def admit(self, nbytes: int, what: str = "") -> None:
            assert nbytes < 1 << 20, (nbytes, what)

    with pparse.use_memory_hook(NoLargeReads()), pytest.raises(pparse.EndOfDataException):
        parse(b"\x91" + first + b"\xff\xff\xff\xff\x01abc")


@pytest.mark.parametrize("element", [b"abcd", Ext(1, b"abcd")], ids=["bin", "ext"])
def test_resume_cut_at_the_end_of_a_deferred_payload(element: Any, tmp_path: Path) -> None:
    doc = pack([element, "after"])
    cut = doc.index(b"abcd") + 4
    path = tmp_path / "d.msgpack"
    path.write_bytes(doc[:cut])
    data = pparse.FileData(path=str(path))
    extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(data.open(), data.length))
    root = pparse.default_registry().parser(MODULE)(defer_bytes=0)(extraction, "msgpack").new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    state = pparse.save_xml_string(extraction, fidelity="resume")
    path.write_bytes(doc)
    resumed = pparse.load_xml(state.encode(), allow_append=True).results()["msgpack"]
    resumed.load()
    first = resumed.value[0].value[0]
    leaf = first.value["data"] if isinstance(element, Ext) else first
    assert leaf.value == b"abcd" and leaf.length() == 4


# ----- deferred payloads -----


TEXT, BLOB, EXTRA = "é" * 50_000, bytes(range(256)) * 300, b"\x07" * 70_000  # each over 64 KiB
LARGE = pack({"text": TEXT, "blob": BLOB, "ext": Ext(4, EXTRA), "small": b"s", TEXT: 1})


def test_large_payloads_stay_unloaded_and_load_like_an_eager_parse() -> None:
    root = parse(LARGE)
    node = root.value[0]
    assert node.ctx().pairs  # a deferred key cannot be a dict key
    (_, text), (_, blob), (_, extension), (_, small), (key, _) = node.value
    data = extension.value["data"]
    for leaf, raw, kind in ((text, TEXT.encode(), "str"), (blob, BLOB, "bin"), (data, EXTRA, "bin"), (key, TEXT.encode(), "str")):
        assert leaf._value is pparse.UNLOADED_VALUE and leaf.ctx().kind == kind
        assert leaf.length() == len(raw)
        assert LARGE[leaf.tell() : leaf.tell() + leaf.length()] == raw
    assert small == b"s"
    report = audit(root.ctx().parser().source())
    assert report.ok, report
    eager = unwrap(parse(LARGE, defer_bytes=1 << 30))[0]
    assert unwrap(root) == [[[k, v] for k, v in eager.items()]]  # no deferred key there: a dict
    assert text.value == TEXT and blob.value == BLOB and data.value == EXTRA
    blob.unload()
    assert blob.value == BLOB


def test_defer_bytes_zero_defers_every_non_empty_payload() -> None:
    data = pack(["a", b"b", "", b"", Ext(1, b"c"), Ext(2, b""), Raw(b"\xa1\xff")])
    items = parse(data, defer_bytes=0).value[0].value
    assert items[2:4] == ["", b""]
    for leaf in (items[0], items[1], items[4].value["data"], items[6]):
        assert leaf._value is pparse.UNLOADED_VALUE
    assert items[5].value["data"]._value == b""
    assert [items[0].value, items[1].value, items[6].value] == ["a", b"b", b"\xff"]


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_round_trip_with_deferred_payloads(fidelity: str, tmp_path: Path) -> None:
    path = tmp_path / "d.msgpack"
    path.write_bytes(LARGE)
    data = pparse.FileData(path=str(path))
    extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(data.open(), data.length))
    root = pparse.default_registry().parser(MODULE)()(extraction, "msgpack").new_result_root()
    root.load()
    first, imported, second = roundtrip(extraction, fidelity=fidelity)
    assert first == second
    assert deep(imported.results()["msgpack"]) == deep(root)


@pytest.mark.parametrize("element", [b"x" * 100, Ext(3, b"x" * 100)], ids=["bin", "ext"])
@pytest.mark.parametrize("defer", [0, 1000], ids=["deferred", "inline"])
def test_pending_length_range(element: Any, defer: int) -> None:
    """Data of unknown length (decoded on demand): a short payload waits, a whole one parses."""
    doc = pack([element, 1])
    factory = pparse.default_registry().parser(MODULE)(defer_bytes=defer)

    def open_ended(plain: bytes) -> Any:
        c = zlib.compressobj(wbits=-15)
        raw = c.compress(plain) + c.flush()
        data = pparse.DerivedData(pparse.BytesIoData(io.BytesIO(raw)), "deflate-raw", 0, len(raw), None)
        parser = factory.from_reader(pparse.Range.open_ended(data.open()))
        return parser.new_result_root()

    assert unwrap(open_ended(doc).load()) == unwrap(parse(doc))
    short = open_ended(doc[:50])
    with pytest.raises(pparse.EndOfDataException):
        short.load()
    items = short._value[0]
    assert items._value == [] and items.ctx().tell() == 1  # nothing consumed


# ----- ext types and hostile input -----


@pytest.mark.parametrize(
    "payload,expected",
    [
        (struct.pack(">I", 2**32 - 1), (2**32 - 1, 0)),
        (struct.pack(">Q", (999_999_999 << 34) | (2**34 - 1)), (2**34 - 1, 999_999_999)),
        (struct.pack(">Iq", 5, -(2**40)), (-(2**40), 5)),
    ],
    ids=["32", "64", "96"],
)
def test_timestamps(payload: bytes, expected: tuple) -> None:
    (value,) = objects(pack(Ext(-1, payload)))
    assert value["ext_type"] == meta.TIMESTAMP_EXT_TYPE
    assert meta.decode_timestamp(value["data"]) == expected


@pytest.mark.parametrize(
    "payload", [b"", bytes(5), struct.pack(">Iq", 10**9, 0)], ids=["empty", "length", "nanoseconds"]
)
def test_bad_timestamps(payload: bytes) -> None:
    with pytest.raises(ValueError):
        meta.decode_timestamp(payload)


@pytest.mark.parametrize("first", [b"\xdd", b"\xdf"], ids=["array32", "map32"])
def test_huge_count_allocates_nothing_from_it(first: bytes) -> None:
    tracemalloc.start()
    try:
        with pytest.raises(pparse.EndOfDataException):
            parse(first + b"\xff\xff\xff\xff\x01\x02")
        assert tracemalloc.get_traced_memory()[1] < 4 << 20
    finally:
        tracemalloc.stop()


# ----- view -----


def view(data: bytes, **options: Any) -> Any:
    return Msgpack(**options).from_bytesio(io.BytesIO(data))


def test_view_payloads_and_coverage() -> None:
    text, blob, body = b"t" * 20, b"b" * 20, b"e" * 20
    data = pack({"s": text.decode(), "l": [blob, Ext(7, body), "inline"], "p": Pairs([([1], b"\xff" * 9)])})
    data += pack(Ext(-1, bytes(4)))
    obj = view(data, defer_bytes=8)

    assert obj.complete and len(obj.objects) == 2 and obj.document is obj.objects[0]
    found = list(obj.payloads())
    assert [(p.path, p.kind, p.ext_type, p.length) for p in found] == [
        ((0, "s"), "str", None, 20),
        ((0, "l", 0), "bin", None, 20),
        ((0, "l", 1), "ext", 7, 20),
        ((0, "p", 0, 1), "bin", None, 9),
        ((1,), "ext", -1, 4),
    ]
    assert [data[p.offset : p.offset + p.length] for p in found] == [text, blob, body, b"\xff" * 9, bytes(4)]
    # Listing payloads reads none of the deferred ones.
    assert not obj.document.value["s"].is_loaded()
    assert obj.coverage() == {"total": len(data), "parsed": len(data), "unparsed": 0}


def test_view_defer_zero_lists_every_payload() -> None:
    obj = view(pack(["a", b"b", ""]), defer_bytes=0)
    assert [(p.path, p.kind, p.length) for p in obj.payloads()] == [((0, 0), "str", 1), ((0, 1), "bin", 1)]


@pytest.mark.parametrize(
    "data,parsed",
    [
        (b"", 0),
        (b"\xc1", 0),
        (pack([1, 2]) + b"\xc1\x00", 3),
        (b"\x92\x92\x01\xc1\x02", 3),
        (pack([1, "abc"])[:-1], 2),
    ],
)
def test_view_coverage_after_error(data: bytes, parsed: int) -> None:
    obj = view(data)
    assert not obj.complete
    assert obj.coverage() == {"total": len(data), "parsed": parsed, "unparsed": len(data) - parsed}
    assert list(obj.payloads()) == []


def test_view_empty_document() -> None:
    assert view(b"").document is None


def test_view_walks_add_no_call_depth() -> None:
    depth = 100_000
    obj = view(b"\x91" * depth + pack(Ext(1, b"x")))
    (found,) = obj.payloads()
    assert len(found.path) == depth + 1 and found.offset == depth + 2
    assert obj.coverage()["unparsed"] == 0


def test_cli_view(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    path = tmp_path / "d.msgpack"
    path.write_bytes(pack({"a": 1}))
    args = argparse.Namespace(path=str(path), print=True, save_xml=None, breakpoint=False, verbose=0, log_level=[])
    obj = run_view(view_command("msgpack"), args)
    assert obj.complete and unwrap(obj.document) == {"a": 1}
    assert "Parsing msgpack from:" in capsys.readouterr().out


def test_no_msgpack_library_imported() -> None:
    root = Path(pparse.__file__).parent.parent
    files = [*root.rglob("*msgpack*.py"), *(root / "lazy" / "msgpack").glob("*.py")]
    files += Path(__file__).parent.glob("*msgpack*.py")
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert not any(alias.name.split(".")[0] == "msgpack" for alias in node.names), path
            elif isinstance(node, ast.ImportFrom) and not node.level:
                assert (node.module or "").split(".")[0] != "msgpack", path
