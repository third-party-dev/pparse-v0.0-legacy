"""TASK-18.10: the UBJSON parser."""

from __future__ import annotations

import argparse
import ast
import io
import tracemalloc
from pathlib import Path
from typing import Any

import pytest
from fixtures_ubjson import High, Pairs, Raw, Typed, number, typed_data, ubj
from pparse_fixtures import bytes_extraction, deep, parse_with, roundtrip, unwrap

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.cli.formats import run_view, view_command
from thirdparty.pparse.lazy.ubjson import meta, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.container import sample_reader
from thirdparty.pparse.view.ubjson import Ubjson

MODULE = "thirdparty.pparse.lazy.ubjson"

TYPED = {
    "i": [-128, 127],
    "U": [0, 255],
    "I": [-(2**15), 3],
    "l": [-(2**31), 4],
    "L": [-(2**63), 5],
    "d": [1.5, -2.0],
    "D": [2.5, -0.25],
    "C": ["a", "z"],
}


def parse(data: bytes, **options: Any) -> Any:
    return parse_with(MODULE, bytes_extraction(data, "d.ubj"), "ubjson", **options)


def values(data: bytes) -> Any:
    return unwrap(parse(data))


CASES = {
    "null": (b"Z", None),
    "true": (b"T", True),
    "false": (b"F", False),
    **{f"int-{k}": (k.encode() + number(k, TYPED[k][0]), TYPED[k][0]) for k in meta.INTEGERS},
    "float32": (b"d" + number("d", 1.5), 1.5),
    "float64": (b"D" + number("D", -2.25), -2.25),
    "char": (b"Cx", "x"),
    "string": (ubj("hé"), "hé"),
    "empty-string": (ubj(""), ""),
    "bad-utf8": (b"Si\x01\xff", b"\xff"),
    "high": (ubj(High("1e999")), "1e999"),
    "array": (b"[i\x01Z[]{}]", [1, None, [], {}]),
    "object": (b"{i\x01ai\x02}", {"a": 2}),
    "counted-array": (b"[#i\x02i\x01T", [1, True]),
    "counted-object": (b"{#i\x01i\x01aT", {"a": True}),
    "empty-counted": (b"[#i\x00", []),
    "typed-strings": (b"[$S#i\x02i\x01ai\x00", ["a", ""]),
    "typed-high": (b"[$H#i\x01i\x017", ["7"]),
    "typed-arrays": (b"[$[#i\x02i\x01]#i\x00", [[1], []]),
    "typed-typed": (b"[$[#i\x02$U#i\x01\x09]", [b"\x09", []]),
    "typed-objects": (b"[${#i\x02i\x01aT}}", [{"a": True}, {}]),
    "typed-value-object": (b"{$i#i\x02i\x01a\x05i\x01b\x06", {"a": 5, "b": 6}),
    "typed-null-object": (b"{$Z#i\x02i\x01ai\x01b", {"a": None, "b": None}),
    "typed-true-object": (b"{$T#i\x01i\x01a", {"a": True}),
    "typed-object-of-arrays": (b"{$[#i\x01i\x01a#i\x00", {"a": []}),
    "no-op": (b"[Ni\x01NN]", [1]),
    "no-op-counted": (b"[#i\x01Ni\x01", [1]),
    "no-op-object": (b"{Ni\x01aNi\x01N}", {"a": 1}),
    **{f"packed-{k}": (ubj(Typed(k, v)), typed_data(Typed(k, v))) for k, v in TYPED.items()},
    **{f"repeat-{k}": (b"[$" + k.encode() + b"#L" + number("L", 2**62), None) for k in meta.EMPTY},
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_form(name: str) -> None:
    data, expected = CASES[name]
    root = parse(data + ubj(9))
    assert root.is_complete()
    result = unwrap(root)
    assert result == [expected, 9] and type(result[0]) is type(expected)
    assert audit(root.ctx().parser().source()).ok


@pytest.mark.parametrize("kind", list(meta.INTEGERS))
def test_every_length_type(kind: str) -> None:
    length = kind.encode() + number(kind, 2)
    assert values(b"[#" + length + b"S" + length + b"abT") == [["ab", True]]


def test_no_op_between_values_at_the_root() -> None:
    assert values(b"NZNNTN") == [None, True]


def test_node_attributes() -> None:
    data = ubj({"a": Typed("l", [1, 2]), "r": Raw(b"[$Z#i\x03"), "h": High("2")})
    node = parse(data).value[0]
    packed, repeat, high = (node.value[k] for k in "arh")
    assert (packed.ctx().kind, packed.ctx().dtype, packed.ctx().count, packed.length()) == ("typed", "l", 2, 8)
    assert data[packed.tell() : packed.tell() + 8] == typed_data(Typed("l", [1, 2]))
    assert (repeat.ctx().kind, repeat.ctx().dtype, repeat.ctx().count) == ("repeat", "Z", 3)
    assert high.ctx().kind == "H" and high.value == "2"
    assert (node.tell(), node.length()) == (0, len(data))


def test_duplicate_keys_keep_every_entry() -> None:
    node = parse(ubj(Pairs([("a", 1), ("b", 2), ("a", [3])]))).value[0]
    assert node.ctx().pairs and unwrap(node) == [["a", 1], ["b", 2], ["a", [3]]]


def test_several_top_level_values() -> None:
    assert values(ubj({"a": 1}) + ubj([2]) + ubj("s")) == [{"a": 1}, [2], "s"]


def test_empty_input_is_incomplete() -> None:
    with pytest.raises(pparse.EndOfDataException):
        parse(b"")


def test_embedded_in_a_larger_range() -> None:
    data = ubj({"a": [1, "two", Typed("I", [3])]})
    source = bytes_extraction(b"HEAD" + data + b"]TAIL")
    reader = source.open()
    reader.skip(4)
    parser = pparse.default_registry().parser(MODULE)().from_reader(pparse.Range(reader, len(data)), parent=source)
    root = parser.new_result_root()
    root.load()
    assert root.is_complete() and unwrap(root) == values(data)
    assert (root.value[0].tell(), root.value[0].length()) == (4, len(data))


# ----- truncation and XML -----


SMALL = ubj(
    [
        {"nested": {"a": [1, [], {}, 2**40, -200, 1.5, None, True]}},
        Pairs([("d", 1), ("d", 2)]),
        *(Raw(data) for data, _ in CASES.values()),
    ]
)


def _from_file(path: Path, **options: Any) -> Any:
    data = pparse.FileData(path=str(path))
    extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(data.open(), data.length))
    return extraction, pparse.default_registry().parser(MODULE)(**options)(extraction, "ubjson").new_result_root()


@pytest.mark.parametrize("options", [{}, {"defer_bytes": 0}, {"defer_bytes": 4}], ids=["eager", "all", "some"])
def test_truncated_at_every_byte_resumes_to_the_full_tree(options: dict, tmp_path: Path) -> None:
    path = tmp_path / "doc.ubj"
    expected = deep(parse(SMALL, **options))
    for cut in range(len(SMALL)):
        path.write_bytes(SMALL[:cut])
        extraction, root = _from_file(path, **options)
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        state = pparse.save_xml_string(extraction, fidelity="resume")
        path.write_bytes(SMALL)  # the file is completed in place
        resumed = pparse.load_xml(state.encode(), allow_append=True).results()["ubjson"]
        resumed.load()
        assert deep(resumed) == expected, f"cut at {cut}"


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
@pytest.mark.parametrize("options", [{}, {"defer_bytes": 4}], ids=["eager", "deferred"])
def test_xml_round_trip(fidelity: str, options: dict, tmp_path: Path) -> None:
    path = tmp_path / "d.ubj"
    path.write_bytes(SMALL)
    extraction, root = _from_file(path, **options)
    root.load()
    first, imported, second = roundtrip(extraction, fidelity=fidelity)
    assert first == second
    assert deep(imported.results()["ubjson"]) == deep(root)


# ----- deferred payloads -----


def test_large_payloads_stay_unloaded_and_load_like_an_eager_parse() -> None:
    packed, string = Typed("l", list(range(40_000))), "é" * 50_000
    data = ubj({"t": packed, "s": string, "h": High("1" * 70_000)})
    root = parse(data)
    leaves = [root.value[0].value[k] for k in "tsh"]
    for leaf, raw in zip(leaves, (typed_data(packed), string.encode(), b"1" * 70_000)):
        assert leaf._value is pparse.UNLOADED_VALUE
        assert data[leaf.tell() : leaf.tell() + leaf.length()] == raw
    assert audit(root.ctx().parser().source()).ok
    assert unwrap(root) == unwrap(parse(data, defer_bytes=1 << 30))
    assert [leaf.value for leaf in leaves] == [typed_data(packed), string, "1" * 70_000]


# ----- hostile input -----


@pytest.mark.parametrize(
    "data",
    [
        b"x",
        b"]",
        b"[}",
        b"{]",
        b"[u]",
        b"Si\xff",
        b"SS",
        b"C\x80",
        b"[#i\xff",
        b"[#Z",
        b"[$i]",
        b"[$q#i\x01",
        b"{Si\x01aZ}",
        b"[#L" + number("L", 2**63 - 1),
        b"[$D#L" + number("L", 2**62),
    ],
)
def test_malformed(data: bytes) -> None:
    with pytest.raises(pparse.UnsupportedFormatException):
        parse(data)


@pytest.mark.parametrize(
    "head", [b"S", b"H", b"[$U#", b"[$i#", b"[#", b"{#", b"{", b"[$S#"], ids=lambda h: h.decode()
)
def test_huge_counts_wait_without_a_large_read(head: bytes) -> None:
    tracemalloc.start()
    try:
        with pytest.raises(pparse.EndOfDataException):
            parse(head + b"L" + number("L", 2**62) + b"abc"[: 0 if head in (b"[#", b"{#", b"[$S#") else 3])
        assert tracemalloc.get_traced_memory()[1] < 4 << 20
    finally:
        tracemalloc.stop()


def test_deep_nesting() -> None:
    depth = 100_000
    data = b"[" * depth + b"i\x01" + b"]" * depth
    root = parse(data)
    assert root.is_complete()
    node, levels = root._value[0], 0
    while isinstance(node, pparse.Node):
        node, levels = node._value[0], levels + 1
    assert (levels, node) == (depth, 1)
    obj = view(data)
    assert obj.coverage()["unparsed"] == 0 and list(obj.typed_arrays()) == []
    assert _probe(data, head=1 << 18) == pparse.Rank.STRUCTURE


def test_no_function_calls_itself() -> None:
    import thirdparty.pparse.lazy.ubjson as package

    for source in Path(package.__file__).parent.glob("*.py"):
        for func in ast.walk(ast.parse(source.read_text())):
            if isinstance(func, ast.FunctionDef):
                calls = {n.func.id for n in ast.walk(func) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
                assert func.name not in calls, (source.name, func.name)


# ----- probe -----


def _probe(data: bytes, name: str = "d.ubj", head: int = 1 << 16) -> Any:
    reader = pparse.BytesIoData(io.BytesIO(data)).open()
    match = probe(sample_reader(name, name, reader, len(data), head, 0))
    return match and match.rank


def test_probe() -> None:
    one = ubj({"a": [1, "x", Typed("d", [1.0])]})
    long = ubj({"b": "x" * 100, "c": 1})
    structure, extension = pparse.Rank.STRUCTURE, pparse.Rank.EXTENSION
    assert _probe(one) == _probe(one, "d.bin") == structure
    assert _probe(long, head=16) == structure
    assert _probe(long, "d.bin", head=16) is None
    assert _probe(one + one) == _probe(one[:-1]) == _probe(b"junk") == _probe(ubj(1)) == extension
    assert _probe(one + one, "d.bin") is None
    assert _probe(b"[$Z#L" + number("L", 2**62), "d.bin") == structure


@pytest.mark.parametrize("data", [b"[]", b"{}", b"[[]]", b"[{}]", b'{"a": 1}', b"[1, 2]", b"[true]", b'["S"]'])
def test_probe_leaves_json_alone(data: bytes) -> None:
    assert _probe(data, "d.json") is None


def test_probe_leaves_other_fixtures_alone() -> None:
    from test_load_order import CASES as OTHERS

    others = {name: case for name, case in OTHERS.items() if not name.startswith(("ubjson", "xgboost-ubj"))}
    assert {"json", "bson", "msgpack"} <= set(others)
    for name, case in others.items():
        assert _probe(case.doc, "data.bin") is None, name


# ----- view and CLI -----


def view(data: bytes, **options: Any) -> Any:
    return Ubjson(**options).from_bytesio(io.BytesIO(data))


def test_view_typed_arrays_and_coverage() -> None:
    data = ubj({"a": Typed("l", [1, 2, 3]), "l": [Typed(k, v) for k, v in TYPED.items()]})
    obj = view(data, defer_bytes=8)
    assert obj.complete and obj.document is obj.values[0]
    found = list(obj.typed_arrays())
    assert (found[0].path, found[0].dtype, found[0].count, found[0].length) == ((0, "a"), "int32", 3, 12)
    assert data[found[0].offset : found[0].offset + 12] == typed_data(Typed("l", [1, 2, 3]))
    assert [p.dtype for p in found[1:]] == [meta.DTYPES[k] for k in TYPED]
    packed = obj.document.value["a"]
    assert not packed.is_loaded()
    assert obj.coverage() == {"total": len(data), "parsed": len(data), "unparsed": 0}
    assert obj.decode(packed) == [1, 2, 3]
    assert [obj.decode(n) for n in obj.document.value["l"].value] == list(TYPED.values())


def test_view_partial() -> None:
    data = ubj({"a": 1, "b": 2})
    obj = view(data[:-3])
    assert not obj.complete and unwrap(obj.document) == {"a": 1}
    assert obj.coverage()["unparsed"] > 0
    assert view(b"").document is None


def test_cli_view(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    path = tmp_path / "d.ubj"
    path.write_bytes(ubj({"a": 1}))
    args = argparse.Namespace(path=str(path), print=True, save_xml=None, breakpoint=False, verbose=0, log_level=[])
    obj = run_view(view_command("ubjson"), args)
    assert obj.complete and unwrap(obj.document) == {"a": 1}
    assert "Parsing ubjson from:" in capsys.readouterr().out


def test_no_ubjson_library_imported() -> None:
    root = Path(pparse.__file__).parent.parent
    files = [*root.rglob("*ubjson*.py"), *(root / "lazy" / "ubjson").glob("*.py")]
    files += Path(__file__).parent.glob("*ubjson*.py")
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert not any(alias.name.split(".")[0] in ("ubjson", "bjdata") for alias in node.names), path
            elif isinstance(node, ast.ImportFrom) and not node.level:
                assert (node.module or "").split(".")[0] not in ("ubjson", "bjdata"), path
