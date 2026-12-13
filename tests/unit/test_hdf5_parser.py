"""TASK-18.1.1: the HDF5 parser, old-style files."""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import random
import struct
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest
from fixtures_hdf5 import FIRST, GROUP, OLD_STYLE, UNDEF, chain, oracle, patch, sample, u64
from pparse_fixtures import bytes_extraction, deep, parse_with, roundtrip

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.cli.formats import run_view, view_command
from thirdparty.pparse.lazy.hdf5 import meta, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.container import sample_reader
from thirdparty.pparse.view.hdf5 import Hdf5

MODULE = "thirdparty.pparse.lazy.hdf5"
CLASSES = {name: number for number, name in enumerate(meta.TYPE_CLASSES)}


def parse(data: bytes, **options: Any) -> Any:
    return parse_with(MODULE, bytes_extraction(data, "d.h5"), "hdf5", **options)


def view(data: bytes, **options: Any) -> Any:
    return Hdf5(**options).from_bytesio(io.BytesIO(data), "d.h5")


def node_at(obj: Any, path: str) -> Any:
    node = obj.get(path)
    assert node is not None, path
    return node


# ----- the oracle: what h5py reads from the same files -----


def _dtype_matches(dtype: Dict[str, Any], expected: Dict[str, Any]) -> bool:
    if expected["class"] == CLASSES["string"] and expected["vlen"]:
        # The HDF5 library calls a variable-length string a string; in the file it is a vlen type.
        return dtype["class"] == "vlen" and dtype["kind"] == "string"
    if CLASSES[dtype["class"]] != expected["class"] or dtype["size"] != expected["size"]:
        return False
    return all(dtype[key] == expected[key] for key in ("order", "signed") if key in expected)


@pytest.mark.parametrize("name", OLD_STYLE)
def test_matches_the_oracle(name: str) -> None:
    data, expected = sample(name), oracle()[name]
    obj = view(data, defer_bytes=64)
    assert obj.complete and obj.problems() == [] and obj.unsupported() == []
    assert obj.superblock["offset"] == expected["userblock"]
    base = expected["userblock"]

    for path, want in expected["objects"].items():
        node = node_at(obj, path)
        value = node.value
        assert (value["kind"], value["address"]) == (want["kind"], want["address"]), path
        assert node.tell() == base + want["address"]
        assert obj.attrs(path) == want["attrs"], path
        if want["kind"] == "group":
            assert list(value["links"]) == sorted(want["links"]), path
            for link, target in want["links"].items():
                got = value["links"][link]
                if "address" in target:
                    address = got.ctx().address if isinstance(got, pparse.Node) else got["hard"]
                    assert address == target["address"], (path, link)
                else:
                    assert got == target, (path, link)
            continue
        assert (value["shape"], value["maxshape"]) == (want["shape"], want["maxshape"]), path
        assert _dtype_matches(value["dtype"], want["dtype"]), (path, value["dtype"])
        assert value["layout"]["class"] == want["layout"], path
        assert [item["id"] for item in value["filters"]] == want["filters"], path
        if want["layout"] == "contiguous":
            # h5py gives the offset in the file, user block included.
            assert (value["layout"]["address"] is None) == (want["offset"] is None), path
            assert want["offset"] is None or value["data"].tell() == want["offset"], path
        if want["layout"] == "chunked":
            assert value["layout"]["chunk"] == want["chunk"], path
            chunks = [] if value["data"] is None else value["data"].value
            got = sorted([c.ctx().offset, c.ctx().mask, c.tell(), c.ctx().size] for c in chunks)
            assert got == [[offset, mask, base + where, size] for offset, mask, where, size in want["chunks"]], path
        if want["sha256"] is not None:
            raw = obj.read(path)
            assert len(raw) == want["nbytes"] and hashlib.sha256(raw).hexdigest() == want["sha256"], path

    # Every object has exactly one node, and walk() gives each once.
    walked = [node.ctx().address for _, node in obj.walk()]
    assert sorted(walked) == sorted({want["address"] for want in expected["objects"].values()})


def test_documented_values() -> None:
    obj = view(sample("earliest.h5"))
    kernel = node_at(obj, "/model_weights/dense/dense/kernel:0").value
    assert kernel["dtype"]["name"] == "F32" and kernel["shape"] == [3, 4]
    assert (kernel["data"].tell(), kernel["data"].ctx().size) == (9056, 48)
    assert node_at(obj, "/model_weights/dense/dense/bias:0").value["dtype"]["order"] == ">"
    assert obj.attrs("/")["keras_version"] == "2.5.0"
    gz = node_at(obj, "/gz").value
    assert [f["name"] for f in gz["filters"]] == ["shuffle", "deflate", "fletcher32"]
    assert [(c.tell(), c.ctx().size) for c in gz["data"].value][0] == (19832, 835)
    assert node_at(obj, "/empty").value["data"] is None and obj.read("/empty") == b""
    assert node_at(obj, "/unalloc").value["data"] is None and obj.read("/unalloc") == bytes(10)
    assert node_at(obj, "/resizable").value["maxshape"] == [None]
    assert node_at(obj, "/scalar").value["shape"] == []
    bools = node_at(obj, "/bools").value["dtype"]
    assert bools["class"] == "enum" and bools["members"] == [["FALSE", 0], ["TRUE", 1]]
    cplx = node_at(obj, "/cplx").value["dtype"]
    assert [(m["name"], m["offset"], m["dtype"]["name"]) for m in cplx["members"]] == [("r", 0, "F32"), ("i", 4, "F32")]
    assert node_at(obj, "/ref").value["dtype"]["reference"] == "object"
    # The reference dataset holds the address of the group it points to.
    assert int.from_bytes(obj.read("/ref"), "little") == node_at(obj, "/model_weights/dense/dense").ctx().address
    root = obj.root.value
    assert root["links"]["soft"] == {"soft": "/chunked"}
    assert root["links"]["hard"] == {"hard": root["links"]["chunked"].ctx().address}
    assert obj.get("/hard") is obj.get("/soft") is obj.get("/chunked")
    assert obj.get("/soft", follow=False) == {"soft": "/chunked"}
    assert all(len(m) == 4 for m in root["messages"]) and meta.MSG_SYMBOL_TABLE in [m[0] for m in root["messages"]]


def test_data_is_located_and_stays_unloaded() -> None:
    data = sample("earliest.h5")
    root = parse(data)
    assert root.is_complete()
    seen = {"data": 0, "chunk": 0}
    stack = [root.value["root"]]
    while stack:
        value = stack.pop().value
        stack.extend(item for item in value.get("links", {}).values() if isinstance(item, pparse.Node))
        item = value.get("data")
        if isinstance(item, pparse.Node):
            leaves = [item] if item.ctx().kind == "data" else item.value
            assert item.ctx().kind == "data" or item.is_complete()
            for leaf in leaves:
                assert leaf._value is pparse.UNLOADED_VALUE and leaf.length() == leaf.ctx().size
                seen[leaf.ctx().kind] += 1
    assert seen == {"data": 9, "chunk": 12}
    compact = parse(sample("compact.h5")).value["root"].value["links"]["c"].value
    assert compact["data"] == struct.pack("<4i", 0, 1, 2, 3) and compact["layout"]["class"] == "compact"
    assert sample("compact.h5")[compact["layout"]["address"] :][:16] == compact["data"]


def test_long_attribute_strings_are_deferred() -> None:
    data = sample("earliest.h5")
    config = parse(data).value["root"].value["attributes"]["model_config"]
    assert isinstance(config, str) and len(config) > 300
    node = parse(data, defer_bytes=64).value["root"].value["attributes"]["model_config"]
    assert node._value is pparse.UNLOADED_VALUE and node.ctx().kind == "value"
    assert data[node.tell() : node.tell() + node.length()].decode() == config == node.value
    everything = parse(data, defer_bytes=0).value["root"].value["attributes"]
    assert [type(everything[name]) for name in ("backend", "keras_version", "nums")] == [pparse.Node, str, list]
    assert view(data, defer_bytes=0).attrs("/") == view(data).attrs("/")


def test_user_block_shifts_every_address() -> None:
    obj = view(sample("userblock.h5"))
    assert obj.superblock["offset"] == obj.superblock["base_address"] == 512
    assert obj.superblock["eof_address"] == len(sample("userblock.h5"))  # from the start of the file
    x = node_at(obj, "/x").value
    assert x["layout"]["address"] == 2048 and x["data"].tell() == 2560
    assert obj.read("/x") == struct.pack("<3q", 0, 1, 2)
    assert obj.regions()[0] == (0, 512, "user block")


# ----- coverage -----


# What each old-style fixture has in located structures and data ranges; the rest is unknown.
PARSED = {"compact.h5": 1416, "earliest.h5": 26359, "earliest-many.h5": 93791, "userblock.h5": 1936}


@pytest.mark.parametrize("name", OLD_STYLE)
def test_every_byte_is_located_or_reported_as_unknown(name: str) -> None:
    data = sample(name)
    obj = view(data)
    cover = obj.coverage()
    assert cover == {"total": len(data), "parsed": PARSED[name], "unparsed": len(data) - PARSED[name]}
    regions = obj.gap_regions()
    assert [(r["offset"], r["length"]) for r in regions] == obj.gaps()
    assert sum(r["length"] for r in regions) == cover["unparsed"]
    # Unknown stays unknown: a gap is opaque even when its bytes are zero now.
    assert all(r["kind"] == "opaque" and r["name"] == "unknown" and r["zero"] is True for r in regions)
    for offset, length, _ in obj.regions():
        assert 0 <= offset and offset + length <= len(data)


def test_unknown_regions_record_what_their_bytes_are() -> None:
    data = sample("paged.h5")
    obj = view(data)
    assert obj.coverage()["unparsed"] == 7721  # the superblock extension and the paged file space are not read
    assert [(r["offset"], r["length"], r["zero"]) for r in obj.gap_regions()] == [(48, 156, False), (603, 3493, False), (4120, 4072, True)]
    marked = view(patch(sample("userblock.h5"), 2000, b"x"))
    assert [(r["kind"], r["offset"], r["length"], r["zero"]) for r in marked.gap_regions()] == [("opaque", 1912, 648, False)]
    cut = view(sample("earliest.h5")[:4096])
    assert cut.coverage()["unparsed"] == sum(r["length"] for r in cut.gap_regions()) > 0


# ----- embedded, truncation, XML -----


def test_embedded_in_a_larger_range() -> None:
    data = sample("earliest.h5")
    source = bytes_extraction(b"HEAD" * 25 + data + b"TAIL" * 100)
    reader = source.open()
    reader.skip(100)
    parser = pparse.default_registry().parser(MODULE)().from_reader(pparse.Range(reader, len(data)), parent=source)
    root = parser.new_result_root()
    root.load()
    assert root.is_complete() and deep(root) == deep(parse(data))
    kernel = root.value["root"].value["links"]["model_weights"].value["links"]["dense"].value["links"]["dense"]
    assert kernel.value["links"]["kernel:0"].value["data"].tell() == 100 + 9056


def test_embedded_file_cannot_reach_past_its_range() -> None:
    data = sample("compact.h5")
    eof = 40  # end-of-file address of a version 0 superblock with 8-byte offsets
    assert struct.unpack_from("<Q", data, eof)[0] == len(data)
    lying = patch(data, eof, u64(1 << 40))
    target = parse(data).value["root"].value["links"]["c"].ctx().address
    at = lying.index(u64(target), 96)
    lying = patch(lying, at, u64(len(data) + 8))
    source = bytes_extraction(lying + bytes(4096))
    parser = pparse.default_registry().parser(MODULE)().from_reader(pparse.Range(source.open(), len(data)), parent=source)
    root = parser.new_result_root()
    root.load()
    assert root.is_complete() and root.value["root"].value["links"] == {}
    assert "outside the file" in root.value["root"].ctx().problems[0]
    # The same file on its own may still be growing: the parse waits for the object.
    with pytest.raises(pparse.EndOfDataException):
        parse(lying)


def _from_file(path: Path, **options: Any) -> Any:
    data = pparse.FileData(path=str(path))
    extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(data.open(), data.length))
    return extraction, pparse.default_registry().parser(MODULE)(**options)(extraction, "hdf5").new_result_root()


def _resumes(data: bytes, cuts: Any, tmp_path: Path, **options: Any) -> int:
    """Parse ``data`` cut at each of ``cuts``, save, complete the file, resume; return how many cuts waited.

    A cut does not wait when only bytes that the parse never reads are missing:
    dataset data, unused B-tree and symbol table entries, the rest of a heap.
    """
    path = tmp_path / "d.h5"
    expected = deep(parse(data, **options))
    waited = 0
    for cut in cuts:
        path.write_bytes(data[:cut])
        extraction, root = _from_file(path, **options)
        try:
            root.load()
        except pparse.EndOfDataException:
            waited += 1
        state = pparse.save_xml_string(extraction, fidelity="resume")
        path.write_bytes(data)  # the file is completed in place
        resumed = pparse.load_xml(state.encode(), allow_append=True).results()["hdf5"]
        resumed.load()
        assert deep(resumed) == expected, f"cut at {cut}"
    return waited


def test_truncated_at_every_byte_resumes_to_the_full_tree(tmp_path: Path) -> None:
    data = sample("compact.h5")
    assert _resumes(data, range(len(data)), tmp_path) > len(data) * 3 // 4


@pytest.mark.parametrize("name,options", [("earliest.h5", {"defer_bytes": 64}), ("earliest-many.h5", {}), ("userblock.h5", {})])
def test_truncated_resumes_to_the_full_tree(name: str, options: dict, tmp_path: Path) -> None:
    data = sample(name)
    start = 520 if name == "userblock.h5" else 0  # before that, nothing says a user block is there
    rng = random.Random(1)
    cuts = sorted({start, len(data) - 1, *(rng.randrange(start, len(data)) for _ in range(40))})
    assert _resumes(data, cuts, tmp_path, **options) > len(cuts) // 2


def test_a_cut_file_gives_a_partial_tree() -> None:
    data = sample("earliest.h5")
    obj = view(data[:4096])
    assert not obj.complete and isinstance(obj.errors[0], pparse.EndOfDataException)
    assert obj.superblock["eof_address"] == len(data)
    assert obj.attrs("/")["keras_version"] == "2.5.0"
    # The root's links are in structures past the cut.
    assert [path for path, _ in obj.walk()] == ["/"] and not obj.root.is_complete()
    assert obj.coverage()["total"] == 4096 and obj.gaps()


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
@pytest.mark.parametrize("options", [{}, {"defer_bytes": 64}], ids=["eager", "deferred"])
def test_xml_round_trip(fidelity: str, options: dict, tmp_path: Path) -> None:
    path = tmp_path / "d.h5"
    path.write_bytes(sample("earliest.h5"))
    extraction, root = _from_file(path, **options)
    root.load()
    first_xml, imported, second_xml = roundtrip(extraction, fidelity=fidelity)
    assert first_xml == second_xml
    assert deep(imported.results()["hdf5"]) == deep(root)


def test_a_node_parsed_again_gives_the_same_tree() -> None:
    root = parse(sample("earliest-many.h5"))
    before = deep(root)
    many = root.value["root"].value["links"]["many"]
    many.unload()
    assert deep(root) == before and many.ctx().problems == []
    root.unload()
    assert deep(root) == before


def test_a_chunk_index_parsed_again_lists_its_chunks() -> None:
    obj = view(sample("earliest.h5"))
    expected = obj.read("/gz")
    chunks = node_at(obj, "/gz").value["data"]
    chunks.unload()
    assert len(chunks.value) == 4 and chunks.ctx().problems == [] and obj.read("/gz") == expected


def test_deferred_strings_inside_a_list_attribute_are_read() -> None:
    data = sample("earliest.h5")
    plain = view(data).attrs("/")
    deferred = view(data, defer_bytes=0)
    names = deferred.root.value["attributes"]["layer_names"]
    assert names == ["dense", "dense_1"]  # fixed strings: never deferred
    assert deferred.attrs("/") == plain
    vlen = {"class": "vlen", "kind": "string", "size": 16, "base": {}}
    assert meta.decodable(vlen) and not meta.decodable({"class": "array", "dims": [2], "size": 32, "base": vlen})


def test_audit_is_clean() -> None:
    for name, options in (("earliest.h5", {}), ("earliest.h5", {"defer_bytes": 0}), ("earliest-many.h5", {})):
        report = audit(parse(sample(name), **options).ctx().parser().source())
        assert report.ok, report


# ----- hostile input -----


def _problems(data: bytes) -> List[str]:
    obj = view(data)
    assert obj.complete, obj.errors
    return [text for _, text in obj.problems()]


def _message(data: bytes, path: str, kind: int) -> Tuple[int, int]:
    """``(address, length)`` of the first message of ``kind`` in the object at ``path``."""
    for found, _flags, address, length in node_at(view(data), path).value["messages"]:
        if found == kind:
            return address, length
    raise KeyError(kind)


def test_deep_group_chain() -> None:
    depth = 100_000
    root = parse(chain(depth))
    assert root.is_complete()
    node, levels = root.value["root"], 1
    while node.value["links"]:
        node, levels = node.value["links"]["a"], levels + 1
    assert levels == depth and node.ctx().problems == []


def test_links_that_form_a_cycle_end() -> None:
    for target in (FIRST, FIRST + GROUP):
        obj = view(chain(3, last=target))
        assert obj.complete and obj.problems() == []
        last = node_at(obj, "/a/a")
        assert last.value["links"] == {"a": {"hard": target}}
        assert [path for path, _ in obj.walk()] == ["/", "/a", "/a/a"]
        assert obj.get("/a/a/a/a/a/a/a") is not None


def test_shared_structures_are_read_once() -> None:
    data = chain(3)
    tree = FIRST + 2 * GROUP + 40
    shared = patch(data, FIRST + GROUP + 24, u64(FIRST + 40))  # group 2 uses the B-tree of group 1
    assert _problems(shared) == [f"B-tree node at {FIRST + 40} is referenced more than once"]
    own = patch(data, tree, b"TREE\x00\x01\x01\x00" + u64(UNDEF) * 2 + u64(0) + u64(tree))  # its own child
    assert _problems(own) == [f"B-tree node at {tree} is not below its parent"]
    deep_tree = patch(data, FIRST + 40 + 5, b"\x07")  # level 7: the child must then be a B-tree node
    assert _problems(deep_tree) == [f"group structure at {FIRST + 104}: no TREE signature at a B-tree node address"]


def test_continuation_block_pointing_at_itself() -> None:
    data = sample("earliest.h5")
    address, _ = _message(data, "/", meta.MSG_CONTINUATION)
    block = struct.unpack_from("<Q", data, address)[0]
    # The block's first message becomes a continuation message naming the block.
    again = patch(data, block, struct.pack("<HHB3x", meta.MSG_CONTINUATION, 16, 0) + u64(block) + u64(64))
    problems = _problems(again)
    assert f"object header continuation at {block} is referenced more than once" in problems


def test_bad_counts_and_addresses_are_recorded() -> None:
    data = sample("earliest.h5")
    clean = view(data)
    root = clean.root.ctx().address
    assert "messages missing" in _problems(patch(data, root + 2, b"\xff\xff"))[0]
    assert "outside the file" in _problems(patch(data, root + 8, b"\xff\xff\xff\x7f"))[0]

    kernel = "/model_weights/dense/dense/kernel:0"
    layout, _ = _message(data, kernel, meta.MSG_LAYOUT)
    moved = view(patch(data, layout + 2, u64(1 << 50)))
    assert moved.complete and node_at(moved, kernel).value["data"] is None
    assert moved.problems() == [(kernel, f"dataset data at {1 << 50} (+48) is outside the file")]
    resized = view(patch(data, layout + 10, u64(40)))
    assert resized.problems() == [(kernel, "layout size 40 is not the 48 bytes of the shape and datatype")]
    with pytest.raises(pparse.UnsupportedFormatException, match="stores 40 bytes"):
        resized.read(kernel)

    space, _ = _message(data, kernel, meta.MSG_DATASPACE)
    ranked = view(patch(data, space + 1, b"\xff"))
    assert view(patch(data, space, b"\x02\x00\x00\x09")).complete  # dataspace version 2 with a bad type
    assert ranked.problems() == [(kernel, f"dataspace message at {space}: dataspace rank 255 is more than 32")]

    symbols = next(address for name, address, _ in clean.root.ctx().regions if name == "symbol table node")
    assert "more than 2K" in _problems(patch(data, symbols + 6, b"\xff\xff"))[0]
    tree = next(address for name, address, _ in clean.root.ctx().regions if name == "group B-tree node")
    assert "more than 2K" in _problems(patch(data, tree + 6, b"\xff\xff"))[0]

    chunks = node_at(clean, "/chunked").value["data"]
    index = chunks.ctx().address
    assert "more than 2K" in _problems(patch(data, index + 6, b"\xff\xff"))[0]
    first_child = index + 24 + 8 + 8 * 3
    lost = view(patch(data, first_child, u64(1 << 50)))
    assert len(node_at(lost, "/chunked").value["data"].value) == len(chunks.value) - 1
    assert lost.problems() == [("/chunked", f"chunk at {1 << 50} (+800) is outside the file")]


def test_bad_superblocks_are_rejected() -> None:
    data = sample("compact.h5")
    for offset, value in ((8, b"\x09"), (13, b"\x03"), (14, b"\x10"), (0, b"\x88")):
        with pytest.raises(pparse.UnsupportedFormatException):
            parse(patch(data, offset, value))
    with pytest.raises(pparse.EndOfDataException):
        parse(b"")
    with pytest.raises(pparse.EndOfDataException):
        parse(data[:5])
    undefined = view(patch(data, 64, u64(UNDEF)))  # the root object header address
    assert undefined.complete and undefined.root is None
    assert undefined.problems() == [("", "root object header: the address is undefined")]


def test_huge_sizes_wait_without_a_large_read() -> None:
    data = sample("earliest.h5")
    layout, _ = _message(data, "/model_weights/dense/dense/kernel:0", meta.MSG_LAYOUT)
    huge = patch(patch(data, 40, u64(1 << 60)), layout + 10, u64(1 << 50))  # end-of-file address, data size
    tracemalloc.start()
    try:
        obj = view(huge)
        assert obj.complete and tracemalloc.get_traced_memory()[1] < 8 << 20
        with pytest.raises(pparse.UnsupportedFormatException, match="max_bytes"):
            Hdf5(max_bytes=10).from_bytesio(io.BytesIO(data)).read("/gz")
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("name", ["compact.h5", "earliest.h5", "times.h5", "new-latest.h5"])
def test_damaged_files_never_raise_anything_else(name: str) -> None:
    data = sample(name)
    rng = random.Random(7)
    for _ in range(150):
        damaged = bytearray(data)
        for _ in range(rng.choice((1, 1, 2, 8))):
            at = rng.randrange(len(data))
            damaged[at : at + rng.choice((1, 2, 8))] = bytes(rng.randrange(256) for _ in range(rng.choice((1, 2, 8))))
        obj = Hdf5(tolerant=False, max_bytes=1 << 20)
        try:
            obj.from_bytesio(io.BytesIO(bytes(damaged)), "d.h5")
        except pparse.UnsupportedFormatException:
            continue
        assert all(isinstance(error, pparse.EndOfDataException) for error in obj.errors)
        obj.regions(), obj.coverage(), obj.problems(), obj.unsupported()
        for item in list(obj.datasets()):
            try:
                obj.read(item.path)
            except (pparse.UnsupportedFormatException, pparse.EndOfDataException, KeyError):
                pass


def test_no_function_calls_itself() -> None:
    import thirdparty.pparse.lazy.hdf5 as package

    recursive = set()
    for source in [*Path(package.__file__).parent.glob("*.py"), Path(pparse.__file__).parent.parent / "view" / "hdf5.py"]:
        for func in ast.walk(ast.parse(source.read_text())):
            if isinstance(func, ast.FunctionDef):
                calls = {n.func.id for n in ast.walk(func) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
                if func.name in calls:
                    recursive.add((source.name, func.name))
    # A datatype holds its member types; the decoder stops at MAX_TYPE_DEPTH.
    assert recursive == {("meta.py", "datatype")}


def test_nested_datatypes_stop_at_a_depth() -> None:
    f32 = b"\x11\x20\x1f\x00\x04\x00\x00\x00" + struct.pack("<HHBBBBI", 0, 32, 23, 8, 0, 23, 127)
    assert meta.datatype(f32)[0]["name"] == "F32"

    def arrays(depth: int) -> bytes:
        return (b"\x3a\x00\x00\x00\x04\x00\x00\x00" + b"\x01" + struct.pack("<I", 1)) * depth + f32

    dtype, end = meta.datatype(arrays(meta.MAX_TYPE_DEPTH))
    assert end == len(arrays(meta.MAX_TYPE_DEPTH)) and meta.decodable(dtype)
    value = meta.decode(dtype, struct.pack("<2f", 1.5, 2.5), 2, 8)[1]
    for _ in range(meta.MAX_TYPE_DEPTH):
        [value] = value
    assert value == 2.5
    with pytest.raises(ValueError, match="nested deeper"):
        meta.datatype(arrays(5000))


# ----- what is not parsed yet is reported -----


def test_other_filters_and_shared_messages_are_reported() -> None:
    data = sample("earliest.h5")
    filters, _ = _message(data, "/gz", meta.MSG_FILTERS)
    assert data[filters + 8 : filters + 10] == b"\x02\x00"  # the first filter id: shuffle
    obj = view(patch(data, filters + 8, struct.pack("<H", 32001)))
    assert obj.complete and len([d for d in obj.datasets() if d.path == "/gz"][0].ranges) == 4
    with pytest.raises(pparse.UnsupportedFormatException, match="filter 32001"):
        obj.read("/gz")

    space, length = _message(data, "/scalar", meta.MSG_DATASPACE)
    obj = view(patch(data, space - 4, b"\x02"))  # the message's flags: shared
    assert obj.unsupported() == [("/scalar", "shared dataspace message", space, length)]

    layout, length = _message(data, "/scalar", meta.MSG_LAYOUT)
    obj = view(patch(data, layout, b"\x02"))
    assert obj.unsupported() == [("/scalar", "data layout version 2", layout, length)]
    assert node_at(obj, "/scalar").value["data"] is None
    with pytest.raises(pparse.UnsupportedFormatException):
        obj.read("/scalar")


def test_virtual_and_external_storage_are_reported() -> None:
    # No sample has either: a layout is patched to the virtual class, an empty message to External Data Files.
    data = sample("earliest.h5")
    layout, length = _message(data, "/scalar", meta.MSG_LAYOUT)
    assert data[layout : layout + 2] == b"\x03\x01"  # version 3, contiguous
    obj = view(patch(data, layout + 1, b"\x03"))
    assert obj.complete and obj.problems() == []
    assert obj.unsupported() == [("/scalar", "data layout version 3 (virtual)", layout, length)]
    assert node_at(obj, "/scalar").value["data"] is None
    with pytest.raises(pparse.UnsupportedFormatException):
        obj.read("/scalar")

    empty, length = _message(data, "/scalar", 0)
    obj = view(patch(data, empty - 8, struct.pack("<H", meta.MSG_EXTERNAL_FILES)))
    assert obj.complete and obj.unsupported() == [("/scalar", "external_files message", empty, length)]


def test_damaged_chunks_are_detected() -> None:
    data = sample("earliest.h5")
    offset, size = [d for d in view(data).datasets() if d.path == "/gz"][0].ranges[1]
    flipped = view(patch(data, offset + size - 1, bytes([data[offset + size - 1] ^ 1])))
    with pytest.raises(pparse.UnsupportedFormatException, match="fletcher32"):
        flipped.read("/gz")
    assert len(flipped.read("/gz", verify=False)) == 16000
    broken = view(patch(data, offset, b"\xff\xff"))
    with pytest.raises(pparse.UnsupportedFormatException):
        broken.read("/gz", verify=False)


def test_chunks_off_the_grid_or_repeated_are_not_decoded() -> None:
    data = sample("earliest.h5")
    clean = view(data)
    index = node_at(clean, "/gz").value["data"].ctx().address
    key = 8 + 8 * 2  # size, mask, one offset and the trailing zero
    second = index + 24 + key + 8
    assert struct.unpack_from("<Q", data, second + 8)[0] == 1000
    expected = clean.read("/gz")
    # The second chunk now claims the first one's place: the first stays, the second is left out.
    repeated = view(patch(data, second + 8, u64(0)))
    assert repeated.read("/gz") == expected[:4000] + bytes(4000) + expected[8000:]
    for offset in (500, 4000, 1 << 40):
        moved = view(patch(data, second + 8, u64(offset)))
        assert moved.read("/gz") == expected[:4000] + bytes(4000) + expected[8000:], offset


def test_global_heap_walks_are_limited() -> None:
    data = sample("earliest.h5")
    root = parse(data)
    parser = root.ctx().parser()
    # One collection, walked once for all the strings in it.
    assert 0 < (1 << 22) - parser._heap_walk < 20
    limited = pparse.default_registry().parser(MODULE)()(bytes_extraction(data, "d.h5"), "hdf5")
    limited._heap_walk = 1
    root = limited.new_result_root()
    root.load()
    attributes = root.value["root"].value["attributes"]
    assert "backend" in attributes and "model_config" not in attributes and attributes["nums"] == [0, 1, 2]
    assert "too many global heap objects" in root.value["root"].ctx().problems[0]


def test_checksums_and_shuffle() -> None:
    assert meta.lookup3(b"") == 0xDEADBEEF and meta.lookup3(b"Four score and seven years ago") == 0x17770551
    assert meta.fletcher32(b"") == 0 and meta.fletcher32(b"\x01") == 0x01000100
    assert meta.unshuffle(b"acegbdfh!", 2) == b"abcdefgh!" and meta.unshuffle(b"abc", 1) == b"abc"


# ----- probe -----


def _probe(data: bytes, name: str = "d.bin", head: int = 1 << 16, size: Optional[int] = None) -> Any:
    reader = pparse.BytesIoData(io.BytesIO(data)).open()
    return probe(sample_reader(name, name, reader, len(data) if size is None else size, head, 0))


def test_probe() -> None:
    structure, magic, extension = pparse.Rank.STRUCTURE, pparse.Rank.MAGIC, pparse.Rank.EXTENSION
    versions = {"latest.h5": 3, "new-v18.h5": 2, "new-v110.h5": 3, "new-latest.h5": 3, "times.h5": 3, "paged.h5": 3}
    for name in [*OLD_STYLE, "earliest-extlink.h5", *versions]:
        match = _probe(sample(name))
        version = versions.get(name, 0)
        assert (match.rank, match.reason) == (structure, f"HDF5 superblock v{version}"), name
    data = sample("compact.h5")
    assert _probe(data[:200], size=len(data)).rank == structure  # a head of a larger file
    assert _probe(bytes(1024) + data).reason == "HDF5 superblock v0"  # user block of 1024
    assert _probe(bytes(700) + data) is None  # not where a user block can end
    assert _probe(data[:100]).rank == magic  # the end-of-file address is past the size
    assert _probe(sample("userblock.h5")[512:]).rank == magic  # the same, with the user block cut off
    assert _probe(patch(data, 13, b"\x03")).rank == magic
    assert _probe(patch(sample("latest.h5"), 20, b"\x01")).rank == magic  # checksum
    assert _probe(bytes(512) + data[:100]) is None
    for suffix in meta.EXTENSIONS:
        assert _probe(b"junk", "w" + suffix).rank == extension
    assert _probe(b"junk", "w.hdf") is None and _probe(b"") is None


def test_probe_leaves_other_fixtures_alone() -> None:
    from test_load_order import CASES

    others = {name: case for name, case in CASES.items() if not name.startswith("hdf5")}
    assert others
    for name, case in others.items():
        assert _probe(case.doc, "data.bin") is None, name


# ----- view and CLI -----


def test_view() -> None:
    data = sample("earliest.h5")
    obj = view(data)
    paths = [path for path, _ in obj.walk()]
    assert paths[0] == "/" and "/model_weights/dense/dense/bias:0" in paths and "/hard" not in paths
    found = {item.path: item for item in obj.datasets()}
    assert len(found) == 14
    kernel = found["/model_weights/dense/dense/kernel:0"]
    assert (kernel.dtype["name"], kernel.shape, kernel.layout, kernel.filters) == ("F32", [3, 4], "contiguous", [])
    assert kernel.ranges == [(9056, 48)] and data[9056 : 9056 + 48] == obj.read(kernel.path)
    assert found["/gz"].layout == "chunked" and found["/gz"].filters == [2, 1, 3] and len(found["/gz"].ranges) == 4
    assert found["/empty"].ranges == [] and found["/strs"].dtype["kind"] == "string"
    assert obj.read("/chunked") == struct.pack("<1000i", *range(1000))
    assert obj.read("/gz") == struct.pack("<4000f", *range(4000))
    assert obj.read("/resizable") == struct.pack("<6H", *range(6))
    assert obj.array("/chunked").shape == (10, 100) and obj.array("/chunked")[9, 99] == 999
    assert obj.array("/model_weights/dense/dense/bias:0").tolist() == [0.0, 1.0, 2.0, 3.0]
    assert obj.attrs("/scalar") == {"big": [0.0, 1.0, 2.0, 3.0]}
    assert obj.attrs("/")["layer_names"] == ["dense", "dense_1"] and obj.attrs("/")["nums"] == [0, 1, 2]
    assert obj.get("/nothing") is None and obj.get("/gz/below") is None
    for call in (obj.attrs, obj.read):
        with pytest.raises(KeyError):
            call("/nothing")
    with pytest.raises(KeyError):
        obj.read("/model_weights")
    with pytest.raises(pparse.UnsupportedFormatException):
        obj.array("/strs")
    names = {name for _, _, name in obj.regions()}
    assert {"superblock", "object header", "local heap", "symbol table node", "chunk", "dataset data"} <= names
    assert "global heap collection" in names and "chunk B-tree node" in names


def test_view_with_a_depth_limit_loads_on_demand() -> None:
    data = sample("earliest.h5")
    obj = Hdf5().from_bytesio(io.BytesIO(data), "d.h5", recursion=pparse.RecursionControl(max_depth=1))
    assert obj.complete and [path for path, _ in obj.walk() if _.is_loaded()] == ["/"]
    assert [d for d in obj.datasets()] == []
    assert obj.read("/model_weights/dense/dense/kernel:0") == data[9056 : 9056 + 48]
    assert obj.read("/gz") == struct.pack("<4000f", *range(4000))


def test_view_of_something_else() -> None:
    obj = view(b"not an HDF5 file at all")
    assert not obj.complete and obj.superblock is None and obj.root is None
    assert obj.regions() == [] and obj.unsupported() == [] and list(obj.walk()) == [] and obj.get("/x") is None


def test_cli_view(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    path = tmp_path / "d.h5"
    path.write_bytes(sample("compact.h5"))
    args = argparse.Namespace(path=str(path), print=True, save_xml=None, breakpoint=False, verbose=0, log_level=[])
    obj = run_view(view_command("hdf5"), args)
    assert obj.complete and [path for path, _ in obj.walk()] == ["/", "/c"]
    assert "Parsing hdf5 from:" in capsys.readouterr().out


def test_no_hdf5_library_imported() -> None:
    root = Path(pparse.__file__).parent.parent
    files = [*root.rglob("*hdf5*.py"), *(root / "lazy" / "hdf5").glob("*.py"), *Path(__file__).parent.glob("*hdf5*.py")]
    assert len(files) >= 8
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert not any(alias.name.split(".")[0] in ("h5py", "tables", "netCDF4") for alias in node.names), path
            elif isinstance(node, ast.ImportFrom) and not node.level:
                assert (node.module or "").split(".")[0] not in ("h5py", "tables", "netCDF4"), path
