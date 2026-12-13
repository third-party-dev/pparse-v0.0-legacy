"""TASK-18.1.3: the HDF5 parser, dense storage and the remaining chunk indexes.

Links and attributes in a fractal heap indexed by version 2 B-trees, and the
extensible array and version 2 B-tree chunk indexes. The helpers are those of
``test_hdf5_parser`` and ``test_hdf5_new_style``.
"""

from __future__ import annotations

import io
import random
import struct
import time
from pathlib import Path
from typing import Any, List, Tuple

import pytest
from fixtures_hdf5 import DENSE_STYLE, LAB, UNDEF, lab_oracle, oracle, patch, sample, u64
from pparse_fixtures import bytes_extraction, deep, roundtrip
from test_hdf5_new_style import _flip, compare
from test_hdf5_parser import MODULE, _from_file, _resumes, node_at, parse, view

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.hdf5 import meta, state
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.view.hdf5 import Hdf5

# h5py gives wrong chunk offsets for an extensible array whose unlimited dimension is not the first
# (they run past the dataset's shape); such a dataset is checked by where its chunks are and by its data.
LOOSE = ("/idx/ea_last", "/last")
LAB_SAMPLES = [
    "deep-v110.h5",
    "deep-latest.h5",
    "earray-v110.h5",
    "earray-latest.h5",
    "btree2-v110.h5",
    "btree2-latest.h5",
    "v110-many.h5",
    "latest-many.h5",
    "tracked.h5",
    "earliest-extlink.h5",
    "earliest-many.h5",
]
PARSED = {"dense-v110.h5": 85652, "dense-latest.h5": 86348, "latest.h5": 16892, "v110.h5": 16872}


def _regions(obj: Any, path: str, name: str, index: bool = False) -> List[Tuple[int, int]]:
    """``(address, length)`` of every region called ``name`` of the object at ``path`` (of its chunk index with ``index``)."""
    node = node_at(obj, path)
    ctx = node.value["data"].ctx() if index else node.ctx()
    return [(address, length) for found, address, length in ctx.regions if found == name]


def _names(obj: Any, path: str, index: bool = False) -> List[str]:
    node = node_at(obj, path)
    return [name for name, _, _ in (node.value["data"].ctx() if index else node.ctx()).regions]


# ----- the oracle -----


@pytest.mark.parametrize("options", [{}, {"defer_bytes": 64}], ids=["eager", "deferred"])
@pytest.mark.parametrize("name", DENSE_STYLE)
def test_matches_the_oracle(name: str, options: dict) -> None:
    obj = view(sample(name), **options)
    assert obj.complete and obj.problems() == [] and obj.unsupported() == []
    compare(obj, oracle()[name]["objects"], LOOSE)


@pytest.mark.parametrize("name", LAB_SAMPLES)
def test_lab_samples_match_the_oracle(name: str) -> None:
    if name not in lab_oracle() or not (LAB / name).exists():
        pytest.skip("lab sample not generated (tests/labs/hdf5/gen.py)")
    data = (LAB / name).read_bytes()
    obj = view(data)
    assert obj.complete and obj.problems() == [] and obj.unsupported() == []
    compare(obj, lab_oracle()[name]["objects"], LOOSE)
    # Every byte is in a located structure or in a region reported as unknown.
    cover = obj.coverage()
    regions = obj.gap_regions()
    assert cover["total"] == len(data) and cover["unparsed"] == sum(region["length"] for region in regions)
    assert all(region["kind"] == "opaque" and region["name"] == "unknown" for region in regions)
    assert all(0 <= offset and offset + length <= len(data) for offset, length, _ in obj.regions())


@pytest.mark.parametrize("name", ["dense-v110.h5", "dense-latest.h5"])
def test_dense_links(name: str) -> None:
    data = sample(name)
    obj = view(data)
    many = node_at(obj, "/many")
    target = node_at(obj, "/target")
    links = many.value["links"]
    assert sorted(links) == [f"l{n:04d}" for n in range(1200)]
    # One object, 1201 links: its node is under the first of them that was read, the others are the 'hard' form.
    held = [link for link in [*links.values(), obj.root.value["links"]["target"]] if link != {"hard": target.ctx().address}]
    assert held == [target]
    assert obj.get("/many/l0777") is obj.get("/many/l0000") is target
    names = _names(obj, "/many")
    assert names.count(state.HEAP_HEADER) == names.count(state.TREE2_HEADER) == names.count(state.HEAP_INDIRECT) == 1
    assert names.count(state.HEAP_DIRECT) > 8 and names.count(state.TREE2_NODE) > 30
    (tree, length), = _regions(obj, "/many", state.TREE2_HEADER)
    header = meta.btree2_header(data[tree : tree + length], 8, 8)
    assert (header.type, header.record_size, header.depth, header.total, header.checksum_ok) == (5, 11, 2, 1200, True)
    # The hash of each record is that of the link's name.
    (leaf, _) = _regions(obj, "/many", state.TREE2_NODE)[2]
    assert data[leaf : leaf + 4] == b"BTLF"
    hashes = {meta.lookup3(link.encode()) for link in links}
    assert struct.unpack_from("<I", data, leaf + 6)[0] in hashes and struct.unpack_from("<I", data, leaf + 17)[0] in hashes
    # The state of the walk is gone once the storage is read.
    assert "d" not in many.ctx().walk and "dense" not in many.ctx().walk and many.ctx().work == []

    # Creation order is tracked: a second B-tree for the links and one for the attributes.
    tracked = node_at(obj, "/tracked")
    assert _names(obj, "/tracked").count(state.TREE2_HEADER) == 4 and _names(obj, "/tracked").count(state.HEAP_HEADER) == 2
    kinds = sorted(data[address + 5] for address, _ in _regions(obj, "/tracked", state.TREE2_HEADER))
    assert kinds == [meta.TREE_LINK_NAME, meta.TREE_LINK_ORDER, meta.TREE_ATTRIBUTE_NAME, meta.TREE_ATTRIBUTE_ORDER]
    found = tracked.value["links"]
    assert found["s3"] == {"soft": "/many/l0003"} and found["ext"] == {"external": ["o.h5", "/x"]}
    assert isinstance(found["sub"], pparse.Node) and found["sub"].value["kind"] == "group"
    assert obj.get("/tracked/s3") is node_at(obj, "/target")
    assert obj.attrs("/tracked")["a11"] == [11, 12, 13]


def test_dense_attributes() -> None:
    data = sample("dense-latest.h5")
    obj = view(data)
    attrs = obj.attrs("/attrs")
    assert len(attrs) == 44 and attrs["a39"] == 39 and attrs["text"] == "x" * 300
    assert attrs["fixed"] == "2.5.0" and attrs["names"] == ["dense", "dense_1"]
    assert attrs["huge"] == [float(n) for n in range(1100)]
    # The largest is past what the heap manages: stored on its own, found through the heap's B-tree.
    (where, length), = _regions(obj, "/attrs", "fractal heap huge object")
    assert length > 4400 and struct.pack("<4f", 0, 1, 2, 3) in data[where : where + length]
    kinds = sorted(data[address + 5] for address, _ in _regions(obj, "/attrs", state.TREE2_HEADER))
    assert kinds == [1, meta.TREE_ATTRIBUTE_NAME]
    # A long attribute stays an unloaded node over its bytes until it is asked for.
    deferred = view(data, defer_bytes=64)
    raw = node_at(deferred, "/attrs").value["attributes"]["huge"]
    assert raw["shape"] == [1100] and raw["dtype"]["name"] == "F32"
    assert raw["raw"]._value is pparse.UNLOADED_VALUE and raw["raw"].ctx().size == 4400
    assert deferred.attrs("/attrs") == attrs
    assert node_at(deferred, "/attrs").value["attributes"]["a00"] == 0


def test_extensible_arrays() -> None:
    for name, version in (("dense-v110.h5", 4), ("dense-latest.h5", 5)):
        obj = view(sample(name))
        assert obj.read("/idx/ea") == bytes(n % 256 for n in range(600))
        names = _names(obj, "/idx/ea", index=True)
        # 4 elements in the index block, 6 data blocks named by it, then super blocks with their own.
        assert names[:2] == [state.ARRAY_HEADER, state.ARRAY_INDEX]
        assert names.count(state.ARRAY_SUPER) == 2 and names.count(state.ARRAY_DATA) == 6 + 4 + 1
        assert len(node_at(obj, "/idx/ea").value["data"].value) == 600
        assert obj.read("/idx/ea_gz") == struct.pack("<5000f", *range(5000))
        layout = node_at(obj, "/idx/ea_gz").value["layout"]
        assert (layout["version"], layout["index"], layout["earray"]) == (version, "extensible_array", [32, 4, 4, 16, 10])
        # A filtered element holds the chunk's stored size: 2 bytes wide in layout 4 here, 8 in layout 5.
        assert node_at(obj, "/idx/ea_gz").value["data"].ctx().walk["entry"] == (14 if version == 4 else 20)
        # The unlimited dimension is the second: elements are numbered with it first.
        assert obj.read("/idx/ea_last") == struct.pack("<30h", *range(30))
        chunks = node_at(obj, "/idx/ea_last").value["data"].value
        assert sorted(c.ctx().offset for c in chunks) == [[row, column] for row in range(3) for column in range(0, 10, 2)]
        # One chunk of twenty is written: the others hold the fill value.
        assert len(node_at(obj, "/idx/ea_sparse").value["data"].value) == 1
        assert obj.read("/idx/ea_sparse") == struct.pack("<40h", *([7] * 30 + [1, 2] + [7] * 8))


def test_btree_chunk_indexes() -> None:
    for name, version in (("dense-v110.h5", 4), ("dense-latest.h5", 5)):
        data = sample(name)
        obj = view(data)
        assert obj.read("/idx/bt2") == bytes(n % 256 for n in range(900))
        index = node_at(obj, "/idx/bt2").value["data"]
        assert len(index.value) == 225 and index.ctx().walk["tree"]["type"] == meta.TREE_CHUNK
        names = _names(obj, "/idx/bt2", index=True)
        assert names[0] == state.TREE2_HEADER and names.count(state.TREE2_NODE) > 2  # a root and its leaves
        assert obj.read("/idx/bt2_gz") == struct.pack("<1600f", *range(1600))
        filtered = node_at(obj, "/idx/bt2_gz").value["data"]
        tree = filtered.ctx().walk["tree"]
        # Address, stored size (3 bytes in layout 4 here, 8 in layout 5), filter mask, two scaled offsets.
        assert (tree["type"], tree["record"]) == (meta.TREE_CHUNK_FILTERED, 8 + (3 if version == 4 else 8) + 4 + 16)
        assert len(filtered.value) == 16 and all(0 < chunk.ctx().size < 400 for chunk in filtered.value)


# ----- decoders -----


def test_btree_levels() -> None:
    # Link names in 512-byte nodes: 45 records in a leaf; a child's record count takes one byte at every level.
    assert meta.btree2_levels(512, 11, 2, 8) == [[45, 0, 0], [24, 1, 0], [22, 1, 2]]
    assert meta.btree2_levels(2048, 24, 1, 8) == [[84, 0, 0], [61, 1, 0]]
    for node, record, depth in ((512, 0, 0), (1 << 25, 11, 0), (512, 11, 17), (16, 11, 0), (30, 11, 1)):
        with pytest.raises(ValueError):
            meta.btree2_levels(node, record, depth, 8)
    assert [meta.enc_size(value) for value in (0, 1, 255, 256, 65535, 65536)] == [1, 1, 1, 2, 2, 3]


def test_heap_ids() -> None:
    links = [7, 4, 2, 0]  # the heap of a group: 7-byte IDs, 4-byte offsets, 2-byte lengths
    assert meta.heap_id(bytes([0]) + struct.pack("<IH", 1000, 21), links, 8, 8) == ("managed", 1000, 21)
    # A tiny object is inside its ID: the length, less one, is in the low bits of the first byte.
    assert meta.heap_id(bytes([0x22]) + b"abcdef", links, 8, 8) == ("tiny", 1, 3)
    with pytest.raises(ValueError):
        meta.heap_id(bytes([0x2F]) + b"abcdef", links, 8, 8)
    # Longer IDs hold a 12-bit length in two bytes.
    assert meta.heap_id(bytes([0x20, 0x13]) + bytes(30), [32, 4, 2, 0], 8, 8) == ("tiny", 2, 20)
    # A huge object: the number of its record in the heap's B-tree, or, when the ID has room, where it is.
    assert meta.heap_id(bytes([0x10]) + struct.pack("<Q", 5)[:7], [8, 4, 2, 0], 8, 8) == ("key", 5)
    assert meta.heap_id(bytes([0x10]) + struct.pack("<QQ", 4096, 77), [17, 4, 2, 0], 8, 8) == ("huge", 4096, 77)
    for ident, heap in ((bytes([0x40]) + bytes(6), links), (bytes([0x30]) + bytes(6), links), (bytes(3), links), (bytes([0x10]) + bytes(6), [7, 4, 2, 1])):
        with pytest.raises(ValueError):
            meta.heap_id(ident, heap, 8, 8)
    assert meta.heap_row(512, 4, 0) == (0, 512) and meta.heap_row(512, 4, 1) == (2048, 512) and meta.heap_row(512, 4, 3) == (8192, 2048)
    assert meta.heap_child_rows(512, 4, 131072) == 7
    assert meta.extensible_array_super(0, 16) == (1, 16, 0) and meta.extensible_array_super(13, 16) == (64, 2048, 131056)


def test_a_tiny_heap_object_is_read_from_its_id() -> None:
    # Nothing writes one for a link (a link message is longer than its 7-byte ID), so a record is patched:
    # the object is then the 6 bytes in the ID, which is not a link message.
    data = sample("dense-latest.h5")
    clean = view(data)
    (leaf, _) = _regions(clean, "/tracked", state.TREE2_NODE)[0]
    assert data[leaf : leaf + 6] == b"BTLF\x00\x05"
    obj = view(patch(data, leaf + 10, bytes([0x25]) + b"\x01\x00\x03abc"))
    problems = [text for path, text in obj.problems() if path == "/tracked"]
    assert len(problems) == 2 and "dense storage record" in problems[0] and "checksum" in problems[1]
    assert len(node_at(obj, "/tracked").value["links"]) == 13


# ----- checksums -----


def _checksum_end(data: bytes, address: int, length: int) -> int:
    """Where the checksum of the structure at ``address`` ends (it may be shorter than the ``length`` it has room for)."""
    for size in range(length, 9, -1):
        if meta.checksum_ok(data[address : address + size]):
            return address + size
    raise AssertionError(f"no checksum found at {address}")


def test_a_checksum_mismatch_is_reported_on_its_node() -> None:
    data = sample("dense-latest.h5")
    clean = view(data)
    before = deep(clean.root_node())
    cases = [
        ("/many", state.HEAP_HEADER, False, "fractal heap header"),
        ("/many", state.HEAP_INDIRECT, False, "fractal heap indirect block"),
        ("/many", state.TREE2_HEADER, False, "name B-tree"),
        ("/many", state.TREE2_NODE, False, "version 2 B-tree node"),
        ("/attrs", state.TREE2_HEADER, False, "huge object B-tree"),
        ("/idx/bt2", state.TREE2_HEADER, True, "chunk B-tree"),
        ("/idx/bt2", state.TREE2_NODE, True, "version 2 B-tree node"),
        ("/idx/ea", state.ARRAY_HEADER, True, "extensible array header"),
        ("/idx/ea", state.ARRAY_INDEX, True, "extensible array index block"),
        ("/idx/ea", state.ARRAY_SUPER, True, "extensible array super block"),
        ("/idx/ea", state.ARRAY_DATA, True, "extensible array data block"),
    ]
    for path, name, index, what in cases:
        address, length = _regions(clean, path, name, index)[0]
        obj = view(_flip(data, _checksum_end(data, address, length) - 1))  # the last byte of the stored checksum
        assert obj.complete and obj.problems() == [(path, f"{what} checksum at {address} does not match")], (path, name)
        # Nothing else changes: the structure is still read.
        assert deep(obj.root_node()) == before, (path, name)


def test_lab_checksums_of_pages_and_heap_blocks() -> None:
    name = "earray-latest.h5"
    if not (LAB / name).exists():
        pytest.skip("lab sample not generated (tests/labs/hdf5/gen.py)")
    data = (LAB / name).read_bytes()
    clean = view(data)
    names = _names(clean, "/sparse", index=True)
    # Two paged data blocks, one page written in each; the pages never written are not read.
    assert names.count("extensible array page") == 2 and names.count(state.ARRAY_SUPER) == 1
    assert clean.read("/sparse")[131098:131102] == bytes([9, 9, 2, 9])
    address, length = _regions(clean, "/sparse", "extensible array page", index=True)[0]
    assert length == 1024 * 8 + 4
    obj = view(_flip(data, address + length - 1))
    assert obj.problems() == [("/sparse", f"extensible array page block checksum at {address} does not match")]
    assert obj.read("/sparse") == clean.read("/sparse")


# ----- truncation, resume, XML, audit -----


@pytest.mark.parametrize("name,options", [("dense-latest.h5", {"defer_bytes": 64}), ("dense-v110.h5", {})])
def test_truncated_resumes_to_the_full_tree(name: str, options: dict, tmp_path: Path) -> None:
    data = sample(name)
    rng = random.Random(3)
    clean = view(data)
    # Cuts inside the structures of this phase, and anywhere.
    inside = [
        address + rng.randrange(1, length)
        for path, index in (("/many", False), ("/attrs", False), ("/tracked", False), ("/idx/ea", True), ("/idx/bt2_gz", True))
        for _, address, length in (node_at(clean, path).value["data"].ctx() if index else node_at(clean, path).ctx()).regions[::7]
    ]
    cuts = sorted({*rng.sample(inside, 14), *(rng.randrange(len(data)) for _ in range(10))})
    assert _resumes(data, cuts, tmp_path, **options) > len(cuts) // 2


def test_a_cut_file_gives_a_partial_tree() -> None:
    data = sample("dense-latest.h5")
    clean = view(data)
    # A cut before the root block of the heap of /many, which is the last thing in the file.
    (block, _), = _regions(clean, "/many", state.HEAP_INDIRECT)
    obj = view(data[: block - 100])
    assert not obj.complete and all(isinstance(error, pparse.EndOfDataException) for error in obj.errors)
    many = obj.root._value["links"]["many"]
    # The heap is read before the B-tree, and its first block is at the end of the file: the group waits
    # there, with the state of its walk kept, and has no links yet.
    assert not many.is_complete() and "links" not in many._value
    assert many.ctx().walk["d"]["step"] == "blocks" and many.ctx().work[-1][0] == "indirect"
    assert _names(clean, "/many")[:2] == [many.ctx().regions[0][0], state.HEAP_HEADER] == ["object header", state.HEAP_HEADER]
    # What does not depend on the cut part is there.
    assert obj.root._value["attributes"]["backend"] == "tensorflow" and obj.coverage()["total"] == block - 100


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_round_trip(fidelity: str, tmp_path: Path) -> None:
    path = tmp_path / "d.h5"
    path.write_bytes(sample("dense-latest.h5"))
    extraction, root = _from_file(path, defer_bytes=64)
    root.load()
    first_xml, imported, second_xml = roundtrip(extraction, fidelity=fidelity)
    assert first_xml == second_xml
    assert deep(imported.results()["hdf5"]) == deep(root)


def test_a_node_parsed_again_gives_the_same_tree(tmp_path: Path) -> None:
    data = sample("dense-latest.h5")
    root = parse(data)
    before = deep(root)
    links = root.value["root"].value["links"]
    for name in ("many", "tracked", "attrs"):
        links[name].unload()
        assert deep(root) == before and links[name].ctx().problems == [], name
    for name in ("ea", "ea_gz", "bt2", "bt2_gz"):
        dataset = links["idx"].value["links"][name]
        chunks = dataset.value["data"]
        count = len(chunks.value)
        chunks.unload()
        assert len(chunks.value) == count and chunks.ctx().problems == [], name
        dataset.unload()
        assert deep(root) == before and dataset.ctx().problems == [], name
    # The same after the claims are rebuilt from a saved tree.
    path = tmp_path / "d.h5"
    path.write_bytes(data)
    extraction, loaded = _from_file(path)
    loaded.load()
    resumed = pparse.load_xml(pparse.save_xml_string(extraction, fidelity="resume").encode()).results()["hdf5"]
    for name in ("many", "attrs"):
        node = resumed.value["root"].value["links"][name]
        node.unload()
        assert node.value["kind"] in ("group", "dataset") and node.ctx().problems == [], name
    assert deep(resumed) == before


def test_audit_is_clean() -> None:
    for name in DENSE_STYLE:
        report = audit(parse(sample(name), defer_bytes=64).ctx().parser().source())
        assert report.ok, (name, report)


def test_embedded_in_a_larger_range() -> None:
    data = sample("dense-latest.h5")
    source = bytes_extraction(b"HEAD" * 25 + data + b"TAIL" * 100)
    reader = source.open()
    reader.skip(100)
    parser = pparse.default_registry().parser(MODULE)().from_reader(pparse.Range(reader, len(data)), parent=source)
    root = parser.new_result_root()
    root.load()
    assert root.is_complete() and deep(root) == deep(parse(data))
    index = root.value["root"].value["links"]["idx"].value["links"]
    want = oracle()["dense-latest.h5"]["objects"]
    for name in ("ea", "ea_gz", "bt2", "bt2_gz"):
        got = sorted(chunk.tell() for chunk in index[name].value["data"].value)
        assert got == sorted(100 + chunk[2] for chunk in want[f"/idx/{name}"]["chunks"]), name


@pytest.mark.parametrize("name", DENSE_STYLE)
def test_every_byte_is_located_or_reported_as_unknown(name: str) -> None:
    data = sample(name)
    obj = view(data)
    cover = obj.coverage()
    assert cover == {"total": len(data), "parsed": PARSED[name], "unparsed": len(data) - PARSED[name]}
    regions = obj.gap_regions()
    assert [(region["offset"], region["length"]) for region in regions] == obj.gaps()
    assert sum(region["length"] for region in regions) == cover["unparsed"]
    assert all(region["kind"] == "opaque" and region["name"] == "unknown" for region in regions)
    for offset, length, _ in obj.regions():
        assert 0 <= offset and offset + length <= len(data)


# ----- hostile files -----


def _damaged(data: bytes) -> Any:
    """Parse ``data``: it must finish, quickly, whatever is wrong with it."""
    start = time.monotonic()
    obj = view(data)
    assert obj.complete, obj.errors
    assert time.monotonic() - start < 20
    for path, node in obj.walk():
        assert "d" not in node.ctx().walk and "dense" not in node.ctx().walk, path
    return obj


def test_bad_fractal_heaps() -> None:
    data = sample("dense-latest.h5")
    clean = view(data)
    heap = _regions(clean, "/many", state.HEAP_HEADER)[0][0]
    block = _regions(clean, "/many", state.HEAP_INDIRECT)[0][0]
    first = struct.unpack_from("<Q", data, block + 17)[0]
    assert data[heap : heap + 4] == b"FRHP" and data[block : block + 4] == b"FHIB" and data[first : first + 4] == b"FHDB"

    def links(damaged: bytes) -> Tuple[int, List[str]]:
        obj = _damaged(damaged)
        return len(node_at(obj, "/many").value["links"]), [text for path, text in obj.problems() if path == "/many"]

    # An indirect block that names itself, and one that names a block twice: each block is read once.
    count, problems = links(patch(data, block + 17, u64(block)))
    assert 0 < count < 1200 and any(f"fractal heap direct block at {block}" in text or f"no FHDB signature at {block}" in text for text in problems)
    count, problems = links(patch(data, block + 25, u64(first)))
    assert 0 < count < 1200 and f"fractal heap direct block at {first} is referenced more than once" in problems
    # The root block is the heap header, or outside the file.
    for target in (heap, len(data) + 8, UNDEF - 1):
        count, problems = links(patch(data, heap + 132, u64(target)))
        assert count == 0 and len(problems) > 1200
    # More rows than there are: the entries past the real ones are whatever follows the block.
    for rows in (9, 60, 0xFFFF):
        count, problems = links(patch(data, heap + 140, struct.pack("<H", rows)))
        assert problems and count <= 1200
    # Table width, block sizes and address bits that cannot be.
    for offset, value in ((110, b"\x03\x00"), (110, b"\x00\x00"), (112, u64(0)), (112, u64(3)), (120, u64(64)), (128, b"\x00\x00"), (128, b"\xc8\x00")):
        count, problems = links(patch(data, heap + offset, value))
        assert count == 0 and "dense link storage" in problems[-1], (offset, value)
    count, problems = links(patch(data, heap + 110, b"\x00\x80"))  # 32768 entries a row
    assert count == 0 and "outside the file" in problems[1]
    # IDs of another length than the 7 bytes a link record holds.
    count, problems = links(patch(data, heap + 5, b"\x03\x00"))
    assert count == 0 and problems == [f"fractal heap at {heap} has IDs of 3 bytes"]
    # A heap that says it is filtered is reported, not read.
    obj = _damaged(patch(data, heap + 7, b"\x08\x00"))
    assert [(path, what, length) for path, what, _, length in obj.unsupported()][:2] == [
        ("/many", "dense link storage (filtered heap)", 18),
        ("/many", "dense link storage (filtered heap): fractal heap header", 0),
    ]
    assert node_at(obj, "/many").value["links"] == {} and node_at(obj, "/many").value["kind"] == "group"

    # The heap of the attributes: without its B-tree of huge objects only the huge attribute is lost.
    heap = _regions(clean, "/attrs", state.HEAP_HEADER)[0][0]
    for target in (UNDEF, heap, len(data)):
        obj = _damaged(patch(data, heap + 22, u64(target)))
        assert len(node_at(obj, "/attrs").value["attributes"]) == 43
        assert any("huge heap object 1 is not in the heap's B-tree" in text for _, text in obj.problems())


def test_bad_version_2_btrees() -> None:
    data = sample("dense-latest.h5")
    clean = view(data)
    tree = _regions(clean, "/many", state.TREE2_HEADER)[0][0]
    root, count = struct.unpack_from("<QH", data, tree + 16)
    assert data[tree : tree + 4] == b"BTHD" and data[root : root + 4] == b"BTIN"
    pointers = root + 6 + count * 11  # the root's child pointers: address, records (1 byte), total (2 bytes)
    child = struct.unpack_from("<Q", data, pointers)[0]

    def links(damaged: bytes) -> Tuple[int, List[str]]:
        obj = _damaged(damaged)
        return len(node_at(obj, "/many").value["links"]), [text for path, text in obj.problems() if path == "/many"]

    # A node that names itself, its parent, or a node twice: each is read once.
    count_, problems = links(patch(data, pointers, u64(root)))
    assert 0 < count_ < 1200 and f"version 2 B-tree node at {root} is referenced more than once" in problems
    count_, problems = links(patch(data, pointers + 11, u64(child)))
    assert 0 < count_ < 1200 and f"version 2 B-tree node at {child} is referenced more than once" in problems
    count_, problems = links(patch(data, pointers, u64(tree)))
    assert 0 < count_ < 1200 and any("no BTIN signature" in text for text in problems)
    # A child with more records than a node holds, and a child outside the file.
    count_, problems = links(patch(data, pointers + 8, b"\xff"))
    assert 0 < count_ < 1200 and any("has 255 records, more than 24" in text for text in problems)
    count_, problems = links(patch(data, pointers, u64(len(data) - 4)))
    assert 0 < count_ < 1200 and any("outside the file" in text for text in problems)
    # Header values that cannot be: nothing of the tree is read.
    cases = [
        (5, b"\x0a"),  # records of another type
        (6, struct.pack("<I", 0xFFFFFFFF)),  # node size
        (6, struct.pack("<I", 8)),
        (10, b"\x0c\x00"),  # record size
        (10, b"\x00\x00"),
        (12, b"\xff\xff"),  # depth
        (16, u64(tree)),  # the root is the header
        (16, u64(len(data))),
        (24, b"\xff\xff"),  # records in the root
    ]
    for offset, value in cases:
        count_, problems = links(patch(data, tree + offset, value))
        assert count_ == 0 and problems, (offset, value)
    # One level too many, one too few: the nodes are not what the walk expects.
    for depth in (1, 3):
        count_, problems = links(patch(data, tree + 12, struct.pack("<H", depth)))
        assert count_ < 1200 and len(problems) >= 2
    # A record that names no heap object is one problem; the others are read.
    leaf = next(address for address, _ in _regions(clean, "/many", state.TREE2_NODE) if data[address : address + 4] == b"BTLF")
    count_, problems = links(patch(data, leaf + 6 + 4 + 1, b"\xff\xff\xff\x7f"))
    assert count_ == 1199 and any("is in no direct block" in text or "not inside a direct block" in text for text in problems)

    # The chunk index of a dataset.
    index = node_at(clean, "/idx/bt2").value["data"].ctx().address
    for offset, value in ((10, b"\x19\x00"), (5, b"\x05"), (16, u64(index)), (6, struct.pack("<I", 0)), (12, b"\x00\x01")):
        obj = _damaged(patch(data, index + offset, value))
        assert node_at(obj, "/idx/bt2").value["data"].value == [] and [path for path, _ in obj.problems()][-1] == "/idx/bt2"
        assert len(obj.read("/idx/bt2")) == 900
    # A chunk outside the file is left out; the others are read.
    node = _regions(clean, "/idx/bt2", state.TREE2_NODE, index=True)[1][0]
    obj = _damaged(patch(data, node + 6, u64(len(data))))
    assert len(node_at(obj, "/idx/bt2").value["data"].value) == 224


def test_bad_extensible_arrays() -> None:
    data = sample("dense-latest.h5")
    clean = view(data)
    header = _regions(clean, "/idx/ea", state.ARRAY_HEADER, index=True)[0][0]
    index = _regions(clean, "/idx/ea", state.ARRAY_INDEX, index=True)[0][0]
    blocks = index + 14 + 4 * 8  # the data block addresses of the index block
    supers = blocks + 6 * 8
    first, second = struct.unpack_from("<QQ", data, blocks)
    assert data[header : header + 4] == b"EAHD" and data[index : index + 4] == b"EAIB" and data[first : first + 4] == b"EADB"

    def chunks(damaged: bytes) -> Tuple[int, List[str]]:
        obj = _damaged(damaged)
        assert len(obj.read("/idx/ea")) == 600
        return len(node_at(obj, "/idx/ea").value["data"].value), [text for path, text in obj.problems() if path == "/idx/ea"]

    # Blocks that are the index block again, or named twice.
    count, problems = chunks(patch(data, blocks, u64(index)))
    assert count == 600 - 16 and f"no EADB signature at {index}" in problems
    # The first entry reads 16 elements of the second block; the second entry then finds its block taken.
    count, problems = chunks(patch(data, blocks, u64(second)))
    assert count == 600 - 32 and f"extensible array data block at {second} is referenced more than once" in problems
    count, problems = chunks(patch(data, supers, u64(index)))
    assert count < 600 and f"no EASB signature at {index}" in problems
    count, problems = chunks(patch(data, supers, u64(len(data) - 2)))
    assert count < 600 and any("outside the file" in text for text in problems)
    # The index block is the header, or nowhere.
    count, problems = chunks(patch(data, header + 60, u64(header)))
    assert count == 0 and any("no EAIB signature" in text for text in problems)
    count, problems = chunks(patch(data, header + 60, u64(UNDEF)))
    assert count == 0
    # Parameters that cannot be.
    for offset, value in ((6, 9), (6, 7), (7, 65), (7, 2), (9, 3), (9, 0), (10, 0), (10, 1), (10, 3), (11, 200), (5, 2), (4, 1)):
        count, problems = chunks(patch(data, header + offset, bytes([value])))
        assert count == 0 and problems, (offset, value)
    # Parameters that could be, and are not this array's: the blocks are not where the walk looks.
    for offset, value in ((7, 64), (8, 200), (9, 128), (10, 128), (11, 0), (11, 2)):
        count, problems = chunks(patch(data, header + offset, bytes([value])))
        assert problems, (offset, value)


@pytest.mark.parametrize("name", ["dense-latest.h5", "dense-v110.h5"])
def test_damaged_files_never_raise_anything_else(name: str) -> None:
    data = sample(name)
    rng = random.Random(11)
    clean = view(data)
    # Damage aimed at the structures of this phase (most of the file is link names), and anywhere.
    targets = [
        (address, length)
        for path, index in (("/many", False), ("/attrs", False), ("/tracked", False), ("/idx/ea", True), ("/idx/ea_gz", True), ("/idx/bt2", True))
        for name_, address, length in (node_at(clean, path).value["data"].ctx() if index else node_at(clean, path).ctx()).regions
        if name_ != state.HEAP_DIRECT
    ]
    for round_ in range(60):
        damaged = bytearray(data)
        for _ in range(rng.choice((1, 1, 2, 8))):
            address, length = rng.choice(targets) if round_ % 4 else (0, len(data))
            at = address + rng.randrange(min(length, 96))
            damaged[at : at + rng.choice((1, 2, 8))] = bytes(rng.randrange(256) for _ in range(rng.choice((1, 2, 8))))
        obj = Hdf5(tolerant=False, max_bytes=1 << 20)
        try:
            obj.from_bytesio(io.BytesIO(bytes(damaged[: len(data)])), "d.h5")
        except pparse.UnsupportedFormatException:
            continue
        assert all(isinstance(error, pparse.EndOfDataException) for error in obj.errors)
        obj.regions(), obj.coverage(), obj.problems(), obj.unsupported()
        for item in list(obj.datasets()):
            try:
                obj.read(item.path)
            except (pparse.UnsupportedFormatException, pparse.EndOfDataException, KeyError):
                pass
        for path, _ in obj.walk():
            try:
                obj.attrs(path)
            except (pparse.UnsupportedFormatException, pparse.EndOfDataException, KeyError):
                pass
