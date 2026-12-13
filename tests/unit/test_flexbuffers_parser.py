"""TASK-18.12: the FlexBuffers parser."""

from __future__ import annotations

import argparse
import ast
import io
import math
import os
import random
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import pytest
from fixtures_flexbuffers import (
    VECTORS,
    Indirect,
    Key,
    Keys,
    Pairs,
    Typed,
    UInt,
    Wide,
    encode,
    raw_root,
    vector_bytes,
)
from pparse_fixtures import bytes_extraction, parse_with, roundtrip, unwrap

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.cli.formats import run_view, view_command
from thirdparty.pparse.lazy.flexbuffers import meta, probe
from thirdparty.pparse.lib import sparse
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.container import sample_reader
from thirdparty.pparse.view.flexbuffers import Flexbuffers

MODULE = "thirdparty.pparse.lazy.flexbuffers"
SOURCE = Path(__file__).parents[2] / "src/thirdparty/pparse"


def parse(data: bytes, **options: Any) -> Any:
    return parse_with(MODULE, bytes_extraction(data, "d.flexbuffers"), "flexbuffers", **options)


def value(data: bytes, **options: Any) -> Any:
    return unwrap(parse(data, **options))["value"]


def child(root: Any, *path: Any) -> Any:
    """The item at ``path`` below the root value, nodes kept."""
    item = root._value["value"]
    for step in path:
        item = (item._value if isinstance(item, pparse.Node) else item)[step]
    return item


class Recorded(pparse.BytesIoData):
    """Bytes with a record of every read; offsets below ``cut`` are not there."""

    def __init__(self, data: bytes, cut: int = 0) -> None:
        super().__init__(io.BytesIO(data))
        self.cut = cut
        self.reads: list = []

    def data_extent(self, offset: int) -> Any:
        return None if offset < self.cut else (self.cut, self.length)

    def peek(self, cursor: Any, length: int) -> bytes:
        self.reads.append(length)
        assert cursor.tell() >= self.cut, "read of missing data"
        return super().peek(cursor, length)

    def read(self, cursor: Any, length: int) -> bytes:
        return self.peek(cursor, length)


def over(data: Any, **options: Any) -> Any:
    """An unloaded root node over a ``Data``."""
    ex = pparse.BytesExtraction(name="d.flexbuffers", reader=pparse.Range.open_ended(data.open()))
    factory = pparse.default_registry().parser(MODULE)(**options)
    return factory(ex, "flexbuffers").new_result_root()


def view_of(data: Any, **options: Any) -> Flexbuffers:
    return Flexbuffers(**options).from_data(data)


# ----- values -----


@pytest.mark.parametrize("name", list(VECTORS))
def test_documented_vectors(name: str) -> None:
    expected, _ = VECTORS[name]
    assert encode(expected) == vector_bytes(name)
    root = parse(vector_bytes(name))
    assert root.is_complete() and unwrap(root)["value"] == expected


def test_misc_vector() -> None:
    doc = [Indirect("int", 5), Indirect("float", 1.5), Typed("int", [1, 2, 3]),
           Typed("float", [1.0, 2.0], fixed=True), "x" * 300]  # fmt: skip
    data = encode(doc)
    assert len(data) == 344 and data[-3:] == bytes.fromhex("0f2901")
    assert value(data) == [5, 1.5, [1, 2, 3], [1.0, 2.0], "x" * 300]
    found = Flexbuffers().from_bytesio(io.BytesIO(data)).coverage()
    assert [(r.offset, r.length, r.kind) for r in found["opaque"]] == [(1, 3, "opaque"), (323, 1, "opaque")]
    assert found["located"] == 340 and found["total"] == 344


def _ints(width: int, signed: bool) -> list:
    bits = 8 * width
    return [-(1 << (bits - 1)), -1, 0, (1 << (bits - 1)) - 1] if signed else [0, 1, (1 << bits) - 1]


@pytest.mark.parametrize("width", meta.WIDTHS)
def test_every_type_at_every_width(width: int) -> None:
    signed, unsigned = _ints(width, True), _ints(width, False)
    floats = [0.0, -0.0, 1.5, float("inf"), float("-inf")]
    doc = [
        None, True, False,
        *signed,
        *[UInt(v) for v in unsigned],
        Wide("text é", width), Wide(b"\x00\xff", width), Key("a key"),
        *[Indirect("int", v, width) for v in signed],
        *[Indirect("uint", v, width) for v in unsigned],
        Typed("int", signed, width=width),
        Typed("uint", unsigned, width=width),
        Typed("bool", [True, False], width=width),
        Wide(Keys(["x", "y"]), width),
        Wide(Keys(["z"], code=15), width),
        Wide({"m": 1}, width),
        Wide([], width), Wide({}, width),
        *[Typed("int", signed[:n], fixed=True, width=width) for n in (2, 3, 4)],
        *[Typed("uint", (unsigned * 2)[:n], fixed=True, width=width) for n in (2, 3, 4)],
    ]  # fmt: skip
    expected = [
        None, True, False, *signed, *unsigned, "text é", b"\x00\xff", "a key", *signed, *unsigned,
        signed, unsigned, [True, False], ["x", "y"], ["z"], {"m": 1}, [], {},
        *[signed[:n] for n in (2, 3, 4)], *[(unsigned * 2)[:n] for n in (2, 3, 4)],
    ]  # fmt: skip
    if width >= 4:
        doc += [Indirect("float", v, width) for v in floats] + [Typed("float", floats, width=width)]
        doc += [Typed("float", floats[:n], fixed=True, width=width) for n in (2, 3, 4)]
        expected += floats + [floats] + [floats[:n] for n in (2, 3, 4)]
    parsed = value(encode(Wide(doc, width)))
    assert parsed == expected
    assert [type(v) for v in parsed] == [type(v) for v in expected]


def test_every_assigned_type_is_covered() -> None:
    doc = [None, 1, UInt(1), 1.5, Key("k"), "s", Indirect("int", 1), Indirect("uint", 1), Indirect("float", 1.0),
           {}, [], Typed("int", [1]), Typed("uint", [1]), Typed("float", [1.0]), Keys([]), Keys([], code=15),
           *[Typed(k, [1] * n, fixed=True) for n in (2, 3, 4) for k in ("int", "uint", "float")],
           b"", True, Typed("bool", [True])]  # fmt: skip
    data = encode(doc)
    root = parse(data)
    node = child(root)
    types = data[node.ctx().target + len(doc) * node.ctx().byte_width :][: len(doc)]
    assert {t >> 2 for t in types} == set(meta.NAMES)
    assert unwrap(root)["value"] == value(data, defer_bytes=0) and len(list(unwrap(root)["value"])) == len(doc)


def test_scalar_roots_and_float_values() -> None:
    for item in (None, True, -5, 2**64 - 1, 1.5, 0.1, "hi", b""):
        got = value(encode(item))
        assert got == item and type(got) is type(item)
    assert math.isnan(value(encode(float("nan"))))
    assert math.isnan(value(encode([Indirect("float", float("nan"))]))[0])


def test_context_describes_nodes() -> None:
    data = vector_bytes("map")
    root = parse(data)
    node = child(root)
    ctx = node.ctx()
    assert (ctx.kind, ctx.ftype, ctx.byte_width, ctx.target, ctx.count) == ("map", meta.MAP, 1, 24, 3)
    assert (ctx.keys_target, ctx.keys_width, ctx.keys_count) == (18, 1, 3)
    assert (node.tell(), node.length()) == (21, 9)
    assert node._value == {"a": 1, "b": node._value["b"], "s": "hi"}
    assert [(k, n.tell(), n.length(), n._value) for k, n in ctx.key_ref_info] == [
        ("a", 0, 2, "a"), ("b", 2, 2, "b"), ("s", 11, 2, "s")
    ]  # fmt: skip


# ----- sharing and load order -----


def _all_nodes(root: Any) -> list:
    found, stack = [], [root]
    while stack:
        node = stack.pop()
        found.append(node)
        stack.extend(node.child_nodes())
    return found


def test_shared_values_appear_under_each_parent() -> None:
    shared = {"k": [1, 2]}
    doc = [shared, shared, {"other": shared}]
    root = parse(encode(doc))
    assert unwrap(root)["value"] == doc
    first, second = child(root, 0), child(root, 1)
    assert first is not second and first.tell() == second.tell()
    pooled = encode(["same", "same"], share_strings=True)
    assert value(pooled) == ["same", "same"] and len(pooled) < len(encode(["same", "same"]))


def test_load_order_gives_one_tree() -> None:
    shared = {"k": [1, 2, {"z": b"abcdefgh"}]}
    data = encode({"a": shared, "b": [shared, "long text here", Typed("int", [1, 2, 3, 4])]})
    full = unwrap(parse(data, defer_bytes=4))
    for seed in range(5):
        pick = random.Random(seed).choice
        root = over(pparse.BytesIoData(io.BytesIO(data)), defer_bytes=4)
        root.load(pparse.RecursionControl(max_depth=0))
        while True:
            unloaded = [n for n in _all_nodes(root) if not n.is_loaded()]
            if not unloaded:
                break
            pick(unloaded).load(pparse.RecursionControl(max_depth=0))
        assert unwrap(root) == full


# ----- deferred payloads -----


def test_large_payloads_stay_unloaded() -> None:
    doc = ["s" * 100, b"b" * 100, Typed("uint", list(range(100)), width=2), "ok"]
    data = encode(doc)
    eager = value(data, defer_bytes=1 << 30)
    root = parse(data, defer_bytes=64)
    text, blob, typed = (child(root, i) for i in range(3))
    for node, offset, length in (
        (text, data.index(b"s" * 100), 100),
        (blob, data.index(b"b" * 100), 100),
        (typed, data.index(bytes([100, 0, 0, 0, 1, 0])), 202),
    ):
        assert not node.is_loaded()
        assert (node.tell(), node.length()) == (offset, length)
    assert [text.value, blob.value, typed.value] == eager[:3]
    assert child(root, 3) == "ok"


def test_defer_everything() -> None:
    root = parse(encode(["a", b"", Typed("int", [1])]), defer_bytes=0)
    assert [type(i).__name__ for i in child(root)._value] == ["Node", "bytes", "Node"]
    assert unwrap(root)["value"] == ["a", b"", [1]]


def test_text_that_is_not_utf8() -> None:
    data = encode([Key(b"\xff\xfe"), "ok"]).replace(b"ok", b"\xc3(")
    root = parse(data)
    assert unwrap(root)["value"] == [b"\xff\xfe", b"\xc3("]
    assert isinstance(child(root, 0), pparse.Node) and child(root, 0).is_loaded()


# ----- maps -----


def test_repeated_and_non_text_keys_keep_every_entry() -> None:
    root = parse(encode(Pairs([("a", 1), ("a", 2), (b"\xff", 3), ("b", 4)])))
    assert unwrap(root)["value"] == [["a", 1], ["a", 2], [b"\xff", 3], ["b", 4]]
    assert [k for k, _ in child(root).ctx().key_ref_info] == ["a", "a", b"\xff", "b"]


def _fewer_values_than_keys() -> bytes:
    data = encode({"a": 1, "b": 2, "c": 3})
    at = child(parse(data)).ctx().keys_target - 1
    return data[:at] + b"\x04" + data[at + 1 :]  # the keys vector now says 4


@pytest.mark.parametrize(
    "data",
    [encode(Pairs([("a", 1), ("b", 2)], keys_count=1)), _fewer_values_than_keys()],
    ids=["fewer-keys", "more-keys"],
)
def test_keys_vector_of_another_size_is_reported(data: bytes) -> None:
    view = Flexbuffers().from_bytesio(io.BytesIO(data))
    node = view.document
    assert node.ctx().count != node.ctx().keys_count
    assert len(node._value) == min(node.ctx().count, node.ctx().keys_count)
    assert [m for _, m in view.issues() if "keys" in m]


# ----- hostile input -----


def _reason(item: Any) -> str:
    assert item.ctx().kind == "invalid", item._value
    return item._value["invalid"]


def _vector(slots: list, types: list, target_prefix: bytes = b"") -> bytes:
    """``prefix``, then a width-1 vector with raw slot bytes and packed types, as the root."""
    body = target_prefix + bytes([len(slots)]) + bytes(slots) + bytes(types)
    return raw_root(body, len(target_prefix) + 1, meta.VECTOR)


@pytest.mark.parametrize(
    "slot,ftype,reason",
    [
        (0, meta.STRING, "backwards"),
        (200, meta.STRING, "before the data"),
        (1, 30, "unassigned"),
        (1, 63, "unassigned"),
        (7, meta.FLOAT, "float of width"),
        (2, meta.INDIRECT_FLOAT, "float of width"),
        (2, meta.VECTOR_FLOAT, "float of width"),
    ],
)
def test_bad_reference_is_a_node_and_siblings_parse(slot: int, ftype: int, reason: str) -> None:
    root = parse(_vector([slot, 7], [ftype << 2, meta.INT << 2], b"\x01a\x00"))
    assert reason in _reason(child(root, 0))
    assert child(root, 1) == 7
    assert child(root, 0)._value["slot"] == bytes([slot])


def test_forward_references() -> None:
    # An offset can only be subtracted, so "forwards" means at or after the container's target.
    data = _vector([0, 7], [meta.VECTOR << 2, meta.INT << 2])
    assert "backwards" in _reason(child(parse(data), 0))
    # The second slot reaching the first slot's own address is not past its container.
    data = _vector([7, 1], [meta.INT << 2, meta.VECTOR << 2])
    assert "backwards" in _reason(child(parse(data), 1))


@pytest.mark.parametrize("ftype", [meta.STRING, meta.BLOB, meta.VECTOR, meta.VECTOR_INT, meta.MAP, meta.VECTOR_KEY])
def test_huge_sizes(ftype: int) -> None:
    body = bytes(8) * 2 + (2**64 - 1).to_bytes(8, "little") + b"abc"
    data = raw_root(body, 24, ftype, width=8)
    started = time.monotonic()
    root = parse(data)
    assert time.monotonic() - started < 1
    assert "invalid" in unwrap(root)["value"]


def test_map_with_bad_keys() -> None:
    good = encode({"a": 1, "b": 2})
    node = child(parse(good))
    keys = node.ctx().keys_target
    root = parse(good[:keys] + b"\x00" + good[keys + 1 :])
    pairs = child(root)._value
    assert pairs[0][0].ctx().kind == "invalid" and pairs[0][1] == 1 and pairs[1] == ["b", 2]
    width_at = node.tell() + 1
    assert "width" in unwrap(parse(good[:width_at] + b"\x03" + good[width_at + 1 :]))["value"]["invalid"]


def test_key_without_nul() -> None:
    # A vector of one key, and no NUL anywhere in the buffer.
    assert "NUL" in _reason(child(parse(raw_root(b"abc\x01\x04\x10", 4, meta.VECTOR)), 0))


@pytest.mark.parametrize("data", [b"", b"\x01", b"\x00\x01", b"\x00\x00\x03", b"\x04\x04", b"\x00\x04\x08"])
def test_impossible_trailer(data: bytes) -> None:
    with pytest.raises(pparse.UnsupportedFormatException):
        parse(data)


def test_bad_root_value_is_not_an_error() -> None:
    assert "unassigned" in unwrap(parse(b"\x00\xc0\x01"))["value"]["invalid"]


def _doubling(levels: int) -> bytes:
    inner: Any = [1]
    for _ in range(levels):
        inner = [inner, inner]
    return encode(inner)


def test_doubling_buffer_stops_at_max_nodes() -> None:
    data = _doubling(60)
    tracemalloc.start()
    started = time.monotonic()
    root = parse(data, max_nodes=5000)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert time.monotonic() - started < 20 and peak < 100_000_000
    nodes = _all_nodes(root)
    assert len(nodes) < 20_000
    assert any(n.ctx().kind == "invalid" and "limit" in n._value["invalid"] for n in nodes)


def test_shared_inline_values_and_strings_are_bounded() -> None:
    wide = list(range(100)) * 20
    data = encode([wide] * 2000)
    root = parse(data, max_nodes=2000)
    lists = [n for n in _all_nodes(root) if n.ctx().kind == "vector"]
    assert sum(len(n._value) for n in lists) <= 16 * 2000


@pytest.mark.parametrize("seed", range(200))
def test_random_damage_never_crashes(seed: int) -> None:
    rng = random.Random(seed)
    data = bytearray(encode({"a": [1, "two", {"c": Typed("float", [1.0, 2.0])}], "b": b"xyz", "d": Keys(["e"])}))
    for _ in range(rng.randint(1, 4)):
        data[rng.randrange(len(data))] = rng.randrange(256)
    try:
        parse(bytes(data), max_nodes=1000)
    except (pparse.UnsupportedFormatException, pparse.EndOfDataException):
        pass


# ----- depth -----


def test_deep_nesting() -> None:
    assert sys.getrecursionlimit() <= 10_000
    inner: Any = 1
    for _ in range(100_000):
        inner = [inner]
    data = encode(inner)
    root = parse(data)
    depth, item = 0, child(root)
    while isinstance(item, pparse.Node):
        depth, item = depth + 1, item._value[0]
    assert (depth, item) == (100_000, 1)
    view = Flexbuffers().from_bytesio(io.BytesIO(data))
    assert view.coverage()["total"] == len(data)
    assert view.to_python() is not None
    assert _probe(data) is not None


def test_nesting_adds_no_recursion() -> None:
    """No function of the parser, probe, view or test encoder calls itself, directly or through another."""
    files = [SOURCE / "lazy/flexbuffers" / n for n in ("__init__.py", "meta.py", "state.py")]
    files += [SOURCE / "view/flexbuffers.py", Path(__file__).parent / "fixtures_flexbuffers.py"]
    for path in files:
        functions = [n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.FunctionDef)]
        names = {f.name for f in functions}
        calls: dict = {}
        for f in functions:
            for call in (c for c in ast.walk(f) if isinstance(c, ast.Call)):
                func = call.func
                local = isinstance(func, ast.Name) or (
                    isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id in ("self", "builder")
                )
                name = getattr(func, "id", getattr(func, "attr", None))
                if local and name in names:
                    calls.setdefault(f.name, set()).add(name)
        for start in calls:
            seen, stack = set(), list(calls[start])
            while stack:
                name = stack.pop()
                assert name != start, f"{path.name}: {start} can call itself"
                if name not in seen:
                    seen.add(name)
                    stack.extend(calls.get(name, ()))


# ----- truncation, missing data, resume -----


def test_every_cut_is_safe() -> None:
    data = encode({"a": [1, "hi", 2.5], "b": {"c": b"xy"}})
    for end in range(len(data)):
        try:
            parse(data[:end], max_nodes=100)
        except (pparse.UnsupportedFormatException, pparse.EndOfDataException):
            pass


def test_pending_length_waits() -> None:
    data = vector_bytes("map")
    spliced = pparse.SplicedData(pparse.BytesIoData(io.BytesIO(data)))
    spliced.add(0, len(data))
    root = over(spliced)
    for _ in range(2):
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        assert root._value == {} and root.ctx().tell() == 0
    spliced.finalize()
    root.load()
    assert unwrap(root)["value"] == VECTORS["map"][0]


def test_every_front_cut() -> None:
    data = encode({"a": [1, "hi", Indirect("int", 3)], "b": {"c": b"x" * 20}, "d": Typed("int", [5, 6])})
    full = unwrap(parse(data, defer_bytes=8))
    partial = 0
    for cut in range(len(data)):
        source = Recorded(data, cut)
        view = view_of(source, defer_bytes=8)
        view.coverage()
        list(view.issues())
        view.to_python(load=True)
        root = view.root_node()
        if not view.errors and isinstance(view.document, pparse.Node) and view.document.is_loaded():
            partial += 1
        source.cut = 0
        if view.errors:
            root.load()
        while True:
            unloaded = [n for n in _all_nodes(root) if not n.is_loaded()]
            if not unloaded:
                break
            for node in unloaded:
                node.load()
        assert unwrap(root) == full, cut
    assert partial > 5


def test_missing_node_raises_only_when_loaded_itself() -> None:
    data = encode([["first"], [2]])
    source = Recorded(data, cut=child(parse(data), 1).tell())
    root = over(source)
    root.load()
    first = child(root, 0)
    assert not first.is_loaded() and child(root, 1)._value == [2]
    for _ in range(2):
        with pytest.raises(pparse.EndOfDataException):
            first.load()
    source.cut = 0
    assert unwrap(first.value) == ["first"]


def test_limited_load_resumes_through_xml() -> None:
    data = encode({"a": [1, {"b": [2, "x" * 40]}], "c": Pairs([("d", [Typed("int", [3])]), ("d", {})])})
    full = unwrap(parse(data, defer_bytes=16))
    root = over(pparse.BytesIoData(io.BytesIO(data)), defer_bytes=16)
    root.load(pparse.RecursionControl(max_depth=1))
    assert any(not n.is_loaded() for n in _all_nodes(root))
    _, imported, _ = roundtrip(root.ctx().parser().source(), fidelity="resume")
    again = imported._result["flexbuffers"]
    while True:
        unloaded = [n for n in _all_nodes(again) if not n.is_loaded()]
        if not unloaded:
            break
        for node in unloaded:
            node.load()
    assert unwrap(again) == full
    assert audit(imported).ok, audit(imported)


# ----- embedding, reads -----


def test_over_a_range_of_a_larger_file() -> None:
    data = vector_bytes("map")
    outer = pparse.BytesIoData(io.BytesIO(b"\x07" * 100 + data + b"\x01" * 50))
    factory = pparse.default_registry().parser(MODULE)()
    parser = factory.from_reader(pparse.Range(outer.open(100), len(data)))
    root = parser.new_result_root()
    root.load()
    assert unwrap(root)["value"] == VECTORS["map"][0]
    assert child(root).tell() == 121 and child(root).ctx().target == 24
    assert audit(parser.source()).ok, audit(parser.source())


def test_reads_are_small() -> None:
    size = 16 << 20
    data = encode({"blob": b"\x05" * size, "typed": Typed("uint", [7] * (size // 4), width=4), "n": [1]})
    source = Recorded(data)
    root = over(source)
    root.load(pparse.RecursionControl(max_depth=2))
    assert child(root, "n")._value == [1]
    assert sum(source.reads) < 4096
    source.reads.clear()
    root = over(source)
    root.load()
    assert max(source.reads) <= 64 * 1024
    source.reads.clear()
    assert len(child(root, "blob").value) == size
    assert [r for r in source.reads if r > 64] == [size]


# ----- sparse files -----


def _fake_ioctl(ranges: list, ok: bool = True, error: int = 0) -> Any:
    calls: list = []

    def ioctl(fd: int, code: int, request: bytes, room: int) -> Any:
        calls.append((code, sparse.RANGE_BUFFER.unpack(request), room))
        return ok, b"".join(sparse.RANGE_BUFFER.pack(*r) for r in ranges)[:room], error

    ioctl.calls = calls  # type: ignore[attr-defined]
    return ioctl


def test_windows_backend_against_a_fake() -> None:
    ioctl = _fake_ioctl([(100, 50)])
    assert sparse.windows_extent(3, 120, 1000, ioctl) == (120, 150)
    assert ioctl.calls == [(sparse.FSCTL_QUERY_ALLOCATED_RANGES, (120, 880), 16)]
    assert sparse.windows_extent(3, 10, 1000, ioctl) is None
    more = _fake_ioctl([(0, 50), (90, 10)], ok=False, error=sparse.ERROR_MORE_DATA)
    assert sparse.windows_extent(3, 0, 1000, more) == (0, 50)
    assert sparse.windows_extent(3, 0, 1000, _fake_ioctl([])) is None
    assert sparse.windows_extent(3, 0, 1000, _fake_ioctl([], ok=False, error=5)) == (0, 1000)

    def broken(*args: Any) -> Any:
        raise OSError("no")

    assert sparse.windows_extent(3, 0, 1000, broken) == (0, 1000)


BLOCK = 1 << 16
FILE_CLASSES = [pparse.FileData, pparse.LazyFileData, pparse.FileMmapData]


def _sparse_file(path: Path, size: int, pieces: dict) -> Path:
    with open(path, "wb") as f:
        f.truncate(size)
        for offset, data in pieces.items():
            f.seek(offset)
            f.write(data)
    return path


@pytest.fixture
def holes(tmp_path: Path) -> Path:
    path = _sparse_file(tmp_path / "probe", 4 * BLOCK, {2 * BLOCK: b"x" * BLOCK})
    fd = os.open(path, os.O_RDONLY)
    try:
        if sparse.extent(fd, 0, 4 * BLOCK) is not None:
            pytest.skip("this filesystem reports no holes")
    finally:
        os.close(fd)
    return tmp_path


@pytest.mark.parametrize("cls", FILE_CLASSES)
def test_data_extent_of_files(holes: Path, cls: Any) -> None:
    # hole, data, hole, data, hole
    path = _sparse_file(holes / "f", 5 * BLOCK, {BLOCK: b"a" * BLOCK, 3 * BLOCK: bytes(BLOCK)})
    data = cls(str(path))
    for block, stored in enumerate((False, True, False, True, False)):
        found = data.data_extent(block * BLOCK + 5)
        assert (found is not None) == stored
        if stored:
            assert found[1] == (block + 1) * BLOCK
    assert bytes(data.open(BLOCK).peek(3)) == b"aaa"
    full = _sparse_file(holes / "g", 100, {0: b"y" * 100})
    assert cls(str(full)).data_extent(50) == (0, 100)


def test_data_extent_of_bytes() -> None:
    assert pparse.BytesIoData(io.BytesIO(bytes(10))).data_extent(3) == (0, 10)


def test_huge_sparse_file(holes: Path) -> None:
    small_doc = Wide([Wide("tail text", 8), 5], 8)
    buffer = encode(small_doc)
    size = 100 * 10**9
    path = _sparse_file(holes / "big", size, {size - BLOCK: bytes(BLOCK - len(buffer)) + buffer})
    small = holes / "small"
    small.write_bytes(buffer)

    reads = {}
    for name, source in (("big", path), ("small", small)):
        data = pparse.FileData(str(source))
        sizes: list = []
        original = data.peek
        data.peek = lambda c, n, original=original, sizes=sizes: (sizes.append(n), original(c, n))[1]
        started = time.monotonic()
        root = over(data)
        root.load()
        assert time.monotonic() - started < 5
        assert unwrap(root)["value"] == ["tail text", 5]
        reads[name] = sizes
    assert reads["big"] == reads["small"]


def test_reference_into_a_hole(holes: Path) -> None:
    text = "stored far away"
    head = len(text).to_bytes(8, "little") + text.encode() + b"\0"
    size = 8 * BLOCK
    tail_at = size - BLOCK
    # [string in a hole, 0, stored zeros]: width-8 vector, then the root.
    zeros_at = tail_at + 100
    body_at = tail_at + 200
    target = body_at + 8
    slots = [target - 8, target + 8 - (zeros_at + 8)]
    body = (2).to_bytes(8, "little") + b"".join(s.to_bytes(8, "little") for s in slots)
    body += bytes([meta.STRING << 2 | 3, meta.BLOB << 2 | 3])
    trailer = (size - 10 - target).to_bytes(8, "little") + bytes([meta.VECTOR << 2 | 3, 8])
    tail = bytearray(BLOCK)
    tail[zeros_at - tail_at : zeros_at - tail_at + 16] = (8).to_bytes(8, "little") + bytes(8)
    tail[body_at - tail_at : body_at - tail_at + len(body)] = body
    tail[-len(trailer) :] = trailer
    path = _sparse_file(holes / "ref", size, {tail_at: bytes(tail)})

    data = pparse.FileData(str(path))
    root = over(data)
    root.load()
    missing = child(root, 0)
    assert [n for n in _all_nodes(root) if not n.is_loaded()] == [missing]
    assert child(root, 1) == bytes(8)  # stored zeros are data
    with pytest.raises(pparse.EndOfDataException):
        missing.load()
    with open(path, "r+b") as f:
        f.write(head)
    assert missing.value == text


# ----- probe -----


def _sample(data: Any, size: int) -> Any:
    return sample_reader("d.bin", "d.bin", data.open(), size, 1 << 16, 1 << 16)


def _probe(data: bytes) -> Any:
    return probe(_sample(pparse.BytesIoData(io.BytesIO(data)), len(data)))


@pytest.mark.parametrize("name", ["vec", "big", "mixed", "map", "maps"])
def test_probe_matches_containers(name: str) -> None:
    data = vector_bytes(name)
    match = _probe(data)
    assert match is not None and match.rank == pparse.Rank.STRUCTURE
    # The same buffer at the end of a file larger than the sample.
    assert _probe(bytes(1 << 20) + data) is not None


@pytest.mark.parametrize("name", ["int13", "f32", "dbl", "blob"])
def test_probe_ignores_scalar_roots(name: str) -> None:
    assert _probe(vector_bytes(name)) is None


def test_probe_budget() -> None:
    data = encode({f"k{i:05}": [i, "x" * 50] for i in range(5000)})
    source = Recorded(data)
    sample = _sample(source, len(data))
    source.reads.clear()
    assert probe(sample) is not None
    assert sum(source.reads) <= 4096


def test_probe_without_the_end() -> None:
    assert probe(pparse.ProbeInput("d", "d", None, vector_bytes("map"))) is None


def _other_fixtures() -> list:
    from test_load_order import CASES
    from test_scan import test_other_formats_are_not_msgpack, test_probes

    found = [(name, case.doc) for name, case in CASES.items() if not name.startswith("flexbuffers")]
    found += [(row[0], row[1]) for row in test_probes.pytestmark[0].args[1]]
    others = test_other_formats_are_not_msgpack.pytestmark[0].args[1]
    return found + [(f"scan-{i}", data) for i, data in enumerate(others)]


def test_probe_claims_no_other_fixture() -> None:
    claimed = [name for name, data in _other_fixtures() if _probe(data) is not None]
    assert claimed == []


@pytest.mark.parametrize("name", ["vec", "big", "mixed", "map", "maps"])
def test_no_other_parser_outranks(name: str) -> None:
    from test_scan import probe_all

    found = probe_all("data.bin", vector_bytes(name))
    assert found.pop("flexbuffers") == pparse.Rank.STRUCTURE
    assert all(rank < pparse.Rank.STRUCTURE for rank in found.values()), found


# ----- view, CLI -----


def test_view_regions_and_coverage() -> None:
    view = Flexbuffers().from_bytesio(io.BytesIO(vector_bytes("map")))
    found = view.coverage()
    assert found == {"total": 33, "located": 33, "opaque": []}
    kinds = {(r.offset, r.length, r.kind) for r in view.regions()}
    assert {(30, 3, "root"), (21, 9, "map"), (17, 4, "keys"), (13, 4, "string"), (4, 7, "vector")} <= kinds
    assert view.to_python() == VECTORS["map"][0]


def test_view_does_not_count_unreferenced_bytes() -> None:
    # Zero bytes that nothing points at stay opaque.
    data = raw_root(bytes(4) + b"\x01\x07\x04", 5, meta.VECTOR)
    found = Flexbuffers().from_bytesio(io.BytesIO(data)).coverage()
    assert [(r.offset, r.length, r.kind) for r in found["opaque"]] == [(0, 4, "opaque")]


def test_cli(tmp_path: Path, capsys: Any) -> None:
    path = tmp_path / "d.bin"
    path.write_bytes(vector_bytes("map"))
    args = argparse.Namespace(path=str(path), print=True, save_xml=None, breakpoint=False, verbose=0, log_level=[])
    obj = run_view(view_command("flexbuffers"), args)
    assert obj.complete and unwrap(obj.document) == VECTORS["map"][0]
    assert "Parsing flexbuffers from:" in capsys.readouterr().out


def test_no_flatbuffers_import() -> None:
    files = list((SOURCE / "lazy/flexbuffers").glob("*.py")) + [SOURCE / "view/flexbuffers.py"]
    files += [Path(__file__), Path(__file__).parent / "fixtures_flexbuffers.py"]
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not any(n.split(".")[0] == "flatbuffers" for n in names), path


ORACLE = Path(__file__).parents[1] / "labs/flexbuffers/samples"


@pytest.mark.parametrize("sample", sorted(ORACLE.glob("*.bin")) or [None], ids=str)
def test_oracle(sample: Any) -> None:
    import json

    if sample is None or not sample.with_suffix(".oracle.json").exists():
        pytest.skip("run tests/labs/flexbuffers/gen.py to make samples")
    view = Flexbuffers().open_fpath(str(sample))
    got = view.to_python(load=True)
    plain = json.loads(json.dumps(got, default=lambda b: {"blob": b.hex()}))
    assert plain == json.loads(sample.with_suffix(".oracle.json").read_text())
