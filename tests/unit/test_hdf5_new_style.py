"""TASK-18.1.2: the HDF5 parser, new-style files.

Superblock 2 and 3, version 2 object headers, link messages and the chunk
indexes of Data Layout version 4 and 5. The helpers are those of
``test_hdf5_parser``.
"""

from __future__ import annotations

import hashlib
import random
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
from fixtures_hdf5 import NEW_STYLE, SIGNATURE, UNDEF, oracle, patch, sample, u64
from pparse_fixtures import bytes_extraction, deep, roundtrip
from test_hdf5_parser import MODULE, _dtype_matches, _from_file, _message, _problems, _resumes, node_at, parse, view

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.hdf5 import meta, state
from thirdparty.pparse.lib.audit import audit

# Per fixture: objects reached / objects in the file, and what is reported as not parsed.
DENSE = [
    ("/dense", "dense link storage"),
    ("/dense", "dense link storage: fractal heap header"),
    ("/dense", "dense link storage: version 2 B-tree header"),
    ("/attrs", "dense attribute storage"),
    ("/attrs", "dense attribute storage: fractal heap header"),
    ("/attrs", "dense attribute storage: version 2 B-tree header"),
]
INDEXES = [
    ("/idx/resizable", "data layout version 4 (chunked, extensible_array index)"),
    ("/idx/resizable", "extensible_array chunk index header"),
    ("/idx/btree2", "data layout version 4 (chunked, btree_v2 index)"),
    ("/idx/btree2", "btree_v2 chunk index header"),
]
EXPECTED: Dict[str, Tuple[int, int, List[Tuple[str, str]]]] = {
    "new-v18.h5": (18, 28, DENSE),
    "new-v110.h5": (19, 29, INDEXES + DENSE),
    "new-latest.h5": (19, 29, INDEXES + DENSE),
    "times.h5": (2, 2, []),
    "paged.h5": (2, 2, [("", "superblock extension")]),
    "earliest-extlink.h5": (2, 2, []),
}
# Signature of the header each reported range must hold.
SIGNATURES = {"fractal heap header": b"FRHP", "B-tree header": b"BTHD", "extensible_array chunk index header": b"EAHD"}


def _signature(what: str) -> bytes:
    return next(sig for name, sig in SIGNATURES.items() if what.endswith(name) or (name == "B-tree header" and "btree_v2 chunk" in what))


@pytest.mark.parametrize("name", NEW_STYLE)
def test_matches_the_oracle(name: str) -> None:
    data, expected = sample(name), oracle()[name]["objects"]
    reached, total, unsupported = EXPECTED[name]
    obj = view(data, defer_bytes=64)
    assert obj.complete and obj.problems() == []
    assert [(path, what) for path, what, _, _ in obj.unsupported()] == unsupported
    unread = {path for path, what in unsupported if "index" in what}
    dense_links = {path for path, what in unsupported if what == "dense link storage"}
    dense_attrs = {path for path, what in unsupported if what == "dense attribute storage"}

    found = {path: node for path, node in obj.walk()}
    assert (len(found), len(expected)) == (reached, total)
    # What was not reached is below a group whose links are in dense storage.
    assert all(path.rsplit("/", 1)[0] in dense_links for path in set(expected) - set(found))
    _compare(obj, found, expected, unread, dense_links, dense_attrs)


def _compare(obj: Any, found: Dict[str, Any], expected: Dict[str, Any], unread: Any, dense_links: Any, dense_attrs: Any) -> None:
    """Compare every object of ``found`` (path -> node) with what h5py read from it."""
    for path, node in found.items():
        want, value = expected[path], node.value
        assert (value["kind"], value["address"]) == (want["kind"], want["address"]), path
        assert obj.attrs(path) == ({} if path in dense_attrs else want["attrs"]), path
        if want["kind"] == "group":
            assert set(value["links"]) == (set() if path in dense_links else set(want["links"])), path
            for link, got in value["links"].items():
                target = want["links"][link]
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
        if path in unread:
            assert value["data"] is None and not value["layout"]["supported"], path
            with pytest.raises(pparse.UnsupportedFormatException):
                obj.read(path)
            continue
        if want["layout"] == "contiguous":
            assert want["offset"] is None or value["data"].tell() == want["offset"], path
        if want["layout"] == "chunked":
            assert value["layout"]["chunk"] == want["chunk"], path
            chunks = [] if value["data"] is None else value["data"].value
            got = sorted([c.ctx().offset, c.ctx().mask, c.tell(), c.ctx().size] for c in chunks)
            assert got == want["chunks"], path
            assert all(c._value is pparse.UNLOADED_VALUE for c in chunks), path
        if want["sha256"] is not None:
            raw = obj.read(path)
            assert len(raw) == want["nbytes"] and hashlib.sha256(raw).hexdigest() == want["sha256"], path


@pytest.mark.parametrize("name", ["latest.h5", "v110.h5"])
def test_objects_below_a_dense_root_match_the_oracle(name: str) -> None:
    # The root of these files has 16 links, in dense storage, which is not read yet. Each object the
    # root links to is parsed at the address h5py gives for it and hung where its link would be, so
    # everything below the root (compact groups, datasets, chunk indexes) is compared as usual.
    data, expected = sample(name), oracle()[name]["objects"]
    obj = view(data, defer_bytes=64)
    root = obj.root
    assert root.value["links"] == {} and obj.attrs("/") == expected["/"]["attrs"]
    seen = set()
    for link, target in sorted(expected["/"]["links"].items()):
        address = target.get("address")
        if address is None:
            root.value["links"][link] = target
        elif address in seen:
            root.value["links"][link] = {"hard": address}
        else:
            seen.add(address)
            root.value["links"][link] = state._child(root, address, state=state.Hdf5ParsingObject, kind="object")
    found: Dict[str, Any] = {}
    while len(found) < len(list(obj.walk())):  # load level by level: the new nodes are not queued
        found = {path: node for path, node in obj.walk()}
        for node in found.values():
            node.load()
    assert len(found) == len(expected) == 18
    _compare(obj, found, expected, {"/resizable"}, set(), set())
    assert [text for _, text in obj.problems()] == []
    layouts = {path: found[path].value["layout"] for path in ("/chunked", "/gz", "/resizable")}
    assert layouts["/chunked"]["index"] == layouts["/gz"]["index"] == "fixed_array"
    assert layouts["/gz"]["version"] == (5 if name == "latest.h5" else 4) and layouts["/resizable"]["index"] == "extensible_array"
    assert found["/cplx"].value["dtype"]["version"] == found["/bools"].value["dtype"]["version"] == (5 if name == "latest.h5" else 3)
    assert obj.get("/soft") is obj.get("/hard") is found["/chunked"] and obj.get("/ext") == {"external": ["o.h5", "/x"]}


def test_every_chunk_index_kind_is_read() -> None:
    v110, latest = view(sample("new-v110.h5")), view(sample("new-latest.h5"))
    kinds = {path: node_at(latest, path).value["layout"] for path, _ in latest.walk() if path.startswith("/chunks/")}
    assert {path[8:]: (layout["version"], layout["index"]) for path, layout in kinds.items()} == {
        "single": (4, "single"),
        "single_gz": (5, "single"),
        "implicit": (4, "implicit"),
        "fixed": (4, "fixed_array"),
        "fixed_gz": (5, "fixed_array"),
        "paged": (4, "fixed_array"),
        "sparse": (4, "fixed_array"),
        "grown": (4, "fixed_array"),
    }
    # Version 4 stores a filtered chunk's size in 3 bytes here, version 5 in 8.
    assert node_at(v110, "/chunks/fixed_gz").value["layout"]["version"] == 4
    for obj in (v110, latest):
        assert obj.read("/chunks/single") == struct.pack("<20i", *range(20))
        assert obj.read("/chunks/single_gz") == struct.pack("<600f", *range(600))
        assert obj.read("/chunks/implicit") == struct.pack("<70h", *range(70))
        assert obj.read("/chunks/fixed") == struct.pack("<1000i", *range(1000))
        assert obj.read("/chunks/fixed_gz") == struct.pack("<4000f", *range(4000))
        assert obj.read("/chunks/paged") == bytes(i % 256 for i in range(1500))
        # Chunks that were never written hold the fill value.
        assert obj.read("/chunks/sparse") == struct.pack("<8h", 7, 7, 1, 2, 7, 7, 7, 7)
        # The index is sized for the largest shape; the chunks past the data are not stored.
        assert obj.read("/chunks/grown") == struct.pack("<10i", *range(10))
        assert len(node_at(obj, "/chunks/grown").value["data"].value) == 3
        paged = node_at(obj, "/chunks/paged").value["data"]
        assert [name for name, _, _ in paged.ctx().regions] == [
            "fixed array header",
            "fixed array data block",
            "fixed array page",
            "fixed array page",
        ]
        single = node_at(obj, "/chunks/single_gz").value
        assert single["layout"]["filtered_size"] == single["data"].value[0].ctx().size == 649
    # Superblock 2 files keep the version 1 chunk B-tree.
    old = view(sample("new-v18.h5"))
    assert old.superblock["version"] == 2 and node_at(old, "/chunks/fixed").value["layout"]["index"] == "btree_v1"


def test_links_and_headers() -> None:
    data = sample("new-latest.h5")
    obj = view(data)
    links = node_at(obj, "/links").value["links"]
    fixed = node_at(obj, "/chunks/fixed")
    assert links == {
        "soft": {"soft": "/chunks/fixed"},
        "hard": {"hard": fixed.ctx().address},
        "ext": {"external": ["o.h5", "/x"]},
    }
    assert obj.get("/links/hard") is obj.get("/links/soft") is fixed
    assert obj.get("/links/ext") == {"external": ["o.h5", "/x"]} and obj.get("/links/ext/below") is None
    assert obj.get("/links/soft", follow=False) == {"soft": "/chunks/fixed"}
    # A header that grew has continuation blocks; its attributes are in them.
    group = node_at(obj, "/g")
    names = [name for name, _, _ in group.ctx().regions]
    assert names.count("object header continuation") == 2 and len(obj.attrs("/g")) == 7
    assert obj.attrs("/g")["later"] == "x" * 200 and obj.attrs("/g")["a5"] == list(range(5, 13))
    for name, address, length in group.ctx().regions:
        if name.startswith("object header"):
            block = data[address : address + length]
            assert block[:4] == (b"OHDR" if name == "object header" else b"OCHK") and meta.checksum_ok(block)
    # Header times, and creation order in every message header.
    times = view(sample("times.h5"))
    stamp = node_at(times, "/t").value["times"]
    assert len(stamp) == 4 and len(set(stamp)) == 1 and stamp[0] > 1_700_000_000
    assert "times" not in times.root.value and times.read("/t") == struct.pack("<3q", 0, 1, 2)
    # An old-style file whose root was converted: link messages in a version 1 header.
    converted = view(sample("earliest-extlink.h5"))
    assert converted.superblock["version"] == 0 and converted.root.value["links"]["ext"] == {"external": ["o.h5", "/x"]}
    assert converted.read("/x") == struct.pack("<3q", 0, 1, 2)


def test_root_with_dense_links_reports_them() -> None:
    data = sample("latest.h5")
    obj = view(data)
    assert obj.complete and obj.problems() == [] and obj.superblock["checksum_ok"]
    assert obj.attrs("/") == oracle()["latest.h5"]["objects"]["/"]["attrs"]
    assert obj.root.value["kind"] == "group" and obj.root.value["links"] == {}
    assert [(path, what) for path, what, _, _ in obj.unsupported()] == [("/", what) for _, what in DENSE[:3]]


@pytest.mark.parametrize("name", ["new-v18.h5", "new-latest.h5", "latest.h5"])
def test_unsupported_parts_have_their_byte_ranges(name: str) -> None:
    data = sample(name)
    obj = view(data)
    reported = obj.unsupported()
    assert reported
    for path, what, offset, length in reported:
        assert 0 < length and offset + length <= len(data), (path, what)
        block = data[offset : offset + length]
        if what.endswith("header"):
            assert block[:4] == _signature(what) and meta.checksum_ok(block), (path, what)
        else:
            # A header message: it is listed among the object's messages.
            assert [offset, length] in [message[2:] for message in node_at(obj, path).value["messages"]], (path, what)
    # None of it is counted as parsed.
    located = {(offset, length) for offset, length, _ in obj.regions()}
    assert not any((offset, length) in located for _, what, offset, length in reported if what.endswith("header"))


def test_a_header_that_is_not_confirmed_has_no_length() -> None:
    data = sample("new-latest.h5")
    clean = view(data)
    heap = next(offset for _, what, offset, _ in clean.unsupported() if what == "dense link storage: fractal heap header")
    for damaged in (patch(data, heap, b"XXXX"), patch(data, heap + 20, b"\xff")):  # signature, then checksum
        found = {what: length for path, what, _, length in view(damaged).unsupported() if path == "/dense"}
        assert found["dense link storage: fractal heap header"] == 0 and found["dense link storage"] == 18


# ----- checksums -----


def _flip(data: bytes, offset: int) -> bytes:
    return patch(data, offset, bytes([data[offset] ^ 0xFF]))


def _region(obj: Any, path: str, name: str, index: bool = False) -> Tuple[int, int]:
    node = node_at(obj, path)
    ctx = node.value["data"].ctx() if index else node.ctx()
    return next((address, length) for found, address, length in ctx.regions if found == name)


def test_a_checksum_mismatch_is_reported_on_its_node() -> None:
    data = sample("new-latest.h5")
    clean = view(data)
    before = deep(clean.root_node())
    cases = [
        ("/", "object header", False, "object header checksum at {} does not match"),
        ("/g", "object header continuation", False, "object header continuation checksum at {} does not match"),
        ("/chunks/fixed", "fixed array header", True, "fixed array header checksum at {} does not match"),
        ("/chunks/fixed", "fixed array data block", True, "fixed array data block checksum at {} does not match"),
        ("/chunks/paged", "fixed array data block", True, "fixed array data block checksum at {} does not match"),
        ("/chunks/paged", "fixed array page", True, "fixed array page checksum at {} does not match"),
    ]
    for path, name, index, text in cases:
        address, length = _region(clean, path, name, index)
        obj = view(_flip(data, address + length - 1))  # the last byte of the stored checksum
        assert obj.complete and obj.problems() == [(path, text.format(address))], (path, name)
        # Nothing else changes: the structure is still read.
        assert deep(obj.root_node()) == before, (path, name)
        assert obj.read("/chunks/paged") == clean.read("/chunks/paged")

    superblock = view(_flip(data, 47))
    assert superblock.problems() == [("", "superblock checksum does not match")]
    assert superblock.superblock["checksum_ok"] is False and len(list(superblock.walk())) == 19
    # A damaged byte inside the structure is found the same way.
    inside = view(_flip(data, _region(clean, "/g", "object header")[0] + 30))
    assert ("/g", "object header checksum at 288 does not match") in inside.problems()


# ----- truncation, resume, XML, audit -----


def test_truncated_at_every_byte_resumes_to_the_full_tree(tmp_path: Path) -> None:
    data = sample("times.h5")
    assert _resumes(data, range(len(data)), tmp_path) > 500


@pytest.mark.parametrize("name,options", [("new-v18.h5", {}), ("new-v110.h5", {"defer_bytes": 64}), ("new-latest.h5", {}), ("paged.h5", {})])
def test_truncated_resumes_to_the_full_tree(name: str, options: dict, tmp_path: Path) -> None:
    data = sample(name)
    rng = random.Random(2)
    cuts = sorted({0, 47, 49, len(data) - 1, *(rng.randrange(len(data)) for _ in range(40))})
    # paged.h5 is 8 KiB of which the parse reads the first 600 bytes: few cuts make it wait.
    assert _resumes(data, cuts, tmp_path, **options) > (5 if name == "paged.h5" else len(cuts) // 3)


def test_a_cut_file_gives_a_partial_tree() -> None:
    data = sample("new-latest.h5")
    obj = view(data[:9000])
    assert not obj.complete and all(isinstance(error, pparse.EndOfDataException) for error in obj.errors)
    # The root's later links are in continuation blocks past the cut.
    assert obj.attrs("/")["keras_version"] == "2.5.0" and list(obj.root.value["links"]) == ["g"]
    assert not obj.root.is_complete() and obj.coverage()["total"] == 9000
    assert obj.read("/g/sub/kernel") == struct.pack("<12f", *range(12))


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
@pytest.mark.parametrize("name", ["new-latest.h5", "new-v18.h5", "times.h5"])
def test_xml_round_trip(fidelity: str, name: str, tmp_path: Path) -> None:
    path = tmp_path / "d.h5"
    path.write_bytes(sample(name))
    extraction, root = _from_file(path, defer_bytes=64)
    root.load()
    first_xml, imported, second_xml = roundtrip(extraction, fidelity=fidelity)
    assert first_xml == second_xml
    assert deep(imported.results()["hdf5"]) == deep(root)


def test_a_node_parsed_again_gives_the_same_tree(tmp_path: Path) -> None:
    data = sample("new-latest.h5")
    root = parse(data)
    before = deep(root)
    for path in ("g", "chunks", "links"):
        node = root.value["root"].value["links"][path]
        node.unload()
        assert deep(root) == before and node.ctx().problems == [], path
    for name in ("paged", "implicit", "single_gz", "fixed_gz"):
        dataset = root.value["root"].value["links"]["chunks"].value["links"][name]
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
    dataset = resumed.value["root"].value["links"]["chunks"].value["links"]["paged"]
    dataset.unload()
    assert len(dataset.value["data"].value) == 1500 and dataset.ctx().problems == []
    assert deep(resumed) == before


def test_audit_is_clean() -> None:
    for name in NEW_STYLE:
        report = audit(parse(sample(name), defer_bytes=64).ctx().parser().source())
        assert report.ok, (name, report)


def test_embedded_in_a_larger_range() -> None:
    data = sample("new-latest.h5")
    source = bytes_extraction(b"HEAD" * 25 + data + b"TAIL" * 100)
    reader = source.open()
    reader.skip(100)
    parser = pparse.default_registry().parser(MODULE)().from_reader(pparse.Range(reader, len(data)), parent=source)
    root = parser.new_result_root()
    root.load()
    assert root.is_complete() and deep(root) == deep(parse(data))
    chunks = root.value["root"].value["links"]["chunks"].value["links"]
    want = oracle()["new-latest.h5"]["objects"]
    for name in ("single", "implicit", "paged", "fixed_gz"):
        first = sorted(want[f"/chunks/{name}"]["chunks"])[0]
        assert chunks[name].value["data"].value[0].tell() == 100 + first[2], name


def test_coverage() -> None:
    for name in NEW_STYLE:
        data = sample(name)
        obj = view(data)
        cover = obj.coverage()
        assert cover["total"] == len(data) and cover["parsed"] + cover["unparsed"] == len(data)
        regions = obj.gap_regions()
        assert sum(region["length"] for region in regions) == cover["unparsed"]
        assert all(region["kind"] == "opaque" and region["name"] == "unknown" for region in regions)
        for offset, length, _ in obj.regions():
            assert 0 <= offset and offset + length <= len(data)
    assert view(sample("new-latest.h5")).coverage()["parsed"] == 30893


# ----- hostile input -----


def test_bad_object_headers() -> None:
    data = sample("times.h5")
    # The size of the first chunk becomes an 8-byte field: a huge chunk.
    huge = view(patch(data, 48 + 5, b"\x0f"))
    assert huge.complete and huge.root.value["kind"] == "unknown" and "outside the file" in huge.problems()[0][1]
    assert "object header version 9" in _problems(patch(data, 48 + 4, b"\x09"))[0]
    # A message longer than its chunk ends the chunk; what was read before it stays.
    link, _ = _message(data, "/", meta.MSG_LINK)
    long = view(patch(data, link - 5, b"\xff\xff"))
    assert f"message at {link - 6} runs past its header block" in [text for _, text in long.problems()]
    assert long.root.value["kind"] == "group" and long.root.value["links"] == {}
    # A name longer than the message.
    name = view(patch(data, link + 10, b"\xc8"))
    assert f"link message at {link}: field runs past the end of its structure" in [text for _, text in name.problems()]


def test_continuation_blocks_that_point_wrong() -> None:
    data = sample("new-v110.h5")
    clean = view(data)
    first, second = [m[2] for m in clean.root.value["messages"] if m[0] == meta.MSG_CONTINUATION][:2]
    block = struct.unpack_from("<Q", data, first)[0]
    assert data[block : block + 4] == b"OCHK"
    # Two messages name one block.
    twice = _problems(patch(data, second, u64(block)))
    assert f"object header continuation at {block} is referenced more than once" in twice
    # The block names itself: its first message becomes a continuation message.
    again = patch(data, block + 4, struct.pack("<BHB", meta.MSG_CONTINUATION, 16, 0) + u64(block) + u64(46))
    assert f"object header continuation at {block} is referenced more than once" in _problems(again)
    # It points at something that is not a continuation block, or is too short, or outside the file.
    assert "no OCHK signature at 48" in _problems(patch(data, second, u64(48)))
    assert f"object header continuation at {block} is too short" in _problems(patch(data, first + 8, u64(7)))
    assert "outside the file" in " ".join(_problems(patch(data, first, u64(1 << 50))))
    for damaged in (patch(data, second, u64(block)), again):
        assert view(damaged).complete


def test_links_that_form_a_cycle_end() -> None:
    data = sample("new-latest.h5")
    group = node_at(view(data), "/g")
    link, length = _message(data, "/g", meta.MSG_LINK)
    # /g/sub now points at /g, and then at the root.
    for target in (group.ctx().address, 48):
        obj = view(patch(data, link + length - 8, u64(target)))
        assert obj.complete and node_at(obj, "/g").value["links"] == {"sub": {"hard": target}}
        assert len(list(obj.walk())) == 17 and obj.get("/g/sub/sub/sub" if target != 48 else "/g/sub/g/sub") is not None


def test_bad_fixed_arrays() -> None:
    data = sample("new-latest.h5")
    clean = view(data)
    index = node_at(clean, "/chunks/fixed").value["data"].ctx().address
    assert data[index : index + 4] == b"FAHD"

    def chunks(damaged: bytes, path: str = "/chunks/fixed") -> Tuple[int, str]:
        obj = view(damaged)
        assert obj.complete
        value = node_at(obj, path).value["data"]
        return len(value.value) if isinstance(value, pparse.Node) else -1, " | ".join(text for _, text in obj.problems())

    assert chunks(data) == (6, "")
    count, text = chunks(patch(data, index + 8, u64(1 << 40)))
    assert count == 0 and "outside the file" in text
    assert chunks(patch(data, index + 7, b"\xff"))[1].endswith("fixed array page bits 255 is out of range")
    assert "entry size 9 does not fit client 0" in chunks(patch(data, index + 6, b"\x09"))[1]
    assert "client 7 is not known" in chunks(patch(data, index + 5, b"\x07"))[1]
    assert "no FAHD signature" in chunks(patch(data, index, b"XXXX"))[1]
    assert f"no FADB signature at {index}" in chunks(patch(data, index + 16, u64(index)))[1]
    # One entry more than the chunk grid has: it is not made into a chunk.
    count, text = chunks(patch(data, index + 8, u64(7)))
    assert count == 6 and "fixed array of 7 entries for 6 chunks" in text
    # A chunk address past the end of the file: that chunk is left out.
    block = _region(clean, "/chunks/fixed", "fixed array data block", True)[0]
    count, text = chunks(patch(data, block + 14, u64(1 << 50)))
    assert count == 5 and f"chunk at {1 << 50} (+800) is outside the file" in text
    # A filtered chunk with a huge stored size.
    gz = _region(clean, "/chunks/fixed_gz", "fixed array data block", True)[0]
    count, text = chunks(patch(data, gz + 14 + 8, u64(1 << 50)), "/chunks/fixed_gz")
    assert count == 3 and "is outside the file" in text
    # Paged: a page marked as not written has no chunks, whatever its bytes hold.
    paged = _region(clean, "/chunks/paged", "fixed array data block", True)[0]
    assert data[paged + 14] == 0xC0
    count, text = chunks(patch(data, paged + 14, b"\x40"), "/chunks/paged")
    assert count == 1500 - 1024 and "fixed array data block checksum" in text
    # Two datasets name one index: it is walked for the first only.
    layout, length = _message(data, "/chunks/sparse", meta.MSG_LAYOUT)
    shared = view(patch(data, layout + length - 8, u64(index)))
    texts = [text for _, text in shared.problems()]
    assert f"chunk index at {index} belongs to another dataset" in texts
    assert sum(1 for item in shared.datasets() if item.ranges and len(item.ranges) == 6) == 1


def test_bad_single_and_implicit_indexes() -> None:
    data = sample("new-latest.h5")
    layout, length = _message(data, "/chunks/single_gz", meta.MSG_LAYOUT)
    assert struct.unpack_from("<Q", data, layout + 10)[0] == 649
    huge = view(patch(data, layout + 10, u64(1 << 50)))
    assert node_at(huge, "/chunks/single_gz").value["data"].value == []
    assert "(+1125899906842624) is outside the file" in " ".join(text for _, text in huge.problems())
    for width in (0, 9):
        assert f"chunk dimension width {width} is out of range" in " ".join(_problems(patch(data, layout + 4, bytes([width]))))
    assert "chunk rank 0 is out of range" in " ".join(_problems(patch(data, layout + 3, b"\x00")))
    unknown = view(patch(data, layout + 9, b"\x09"))
    assert ("/chunks/single_gz", "data layout version 5 (chunked, 9 index)", layout, length) in unknown.unsupported()

    layout, length = _message(data, "/chunks/implicit", meta.MSG_LAYOUT)
    moved = view(patch(data, layout + length - 8, u64(len(data) - 100)))
    assert node_at(moved, "/chunks/implicit").value["data"].value == []
    assert f"implicit chunks at {len(data) - 100} (+216) is outside the file" in [text for _, text in moved.problems()]
    # Only the dataspace says how many chunks an implicit index has: a huge one makes no nodes.
    space, _ = _message(data, "/chunks/implicit", meta.MSG_DATASPACE)
    for dims in (1 << 40, 1 << 62):
        grown = view(patch(patch(data, space + 4, u64(dims)), space + 20, u64(dims)))
        assert grown.complete and node_at(grown, "/chunks/implicit").value["data"].value == []
        assert f"more than {state.MAX_IMPLICIT_CHUNKS}" in " ".join(text for _, text in grown.problems())
    # All implicit indexes of a file share one budget of chunk nodes; an index parsed again is counted once.
    limited = pparse.default_registry().parser(MODULE)()(bytes_extraction(data, "d.h5"), "hdf5")
    limited._implicit_chunks = 9
    root = limited.new_result_root()
    root.load()
    dataset = root.value["root"].value["links"]["chunks"].value["links"]["implicit"]
    assert len(dataset.value["data"].value) == 9
    dataset.value["data"].unload()
    assert len(dataset.value["data"].value) == 9 and dataset.value["data"].ctx().problems == []
    limited._implicit_chunks = 8
    dataset.value["data"].unload()
    assert dataset.value["data"].value == []
    assert dataset.value["data"].ctx().problems == ["too many chunks in implicit chunk indexes; this one is not read"]
    # Chunk dimensions that do not fit the dataspace.
    zero = view(patch(data, layout + 5, b"\x00"))
    assert node_at(zero, "/chunks/implicit").value["data"] is None
    assert ("/chunks/implicit", "chunk dimensions do not fit the dataspace") in zero.problems()


def _new_file(messages: bytes) -> bytes:
    """A superblock 2 file whose root object header holds ``messages``."""
    head = b"OHDR\x02\x02" + struct.pack("<I", len(messages)) + messages
    root = head + struct.pack("<I", meta.lookup3(head))
    block = SIGNATURE + b"\x02\x08\x08\x00" + u64(0) + u64(UNDEF) + u64(48 + len(root)) + u64(48)
    return block + struct.pack("<I", meta.lookup3(block)) + root


def test_a_header_of_empty_messages_is_limited() -> None:
    small = view(_new_file(bytes(4 * 100)))
    assert small.complete and small.problems() == [] and len(small.root.value["messages"]) == 100
    obj = view(_new_file(bytes(4 * 200_000)))
    assert obj.complete and len(obj.root.value["messages"]) == state.MAX_MESSAGES
    assert obj.problems() == [("/", f"object header has more than {state.MAX_MESSAGES} messages; the rest are not read")]


def test_a_deep_chain_of_new_style_groups() -> None:
    depth = 20_000
    link = struct.pack("<BHB", meta.MSG_LINK, 12, 0) + b"\x01\x00\x01a"
    size = 10 + len(link) + 8 + 4
    parts = []
    for index in range(depth):
        target = 48 + (index + 1) * size if index + 1 < depth else 48  # the last group links back to the root
        head = b"OHDR\x02\x02" + struct.pack("<I", len(link) + 8) + link + u64(target)
        parts.append(head + struct.pack("<I", meta.lookup3(head)))
    block = SIGNATURE + b"\x02\x08\x08\x00" + u64(0) + u64(UNDEF) + u64(48 + depth * size) + u64(48)
    root = parse(block + struct.pack("<I", meta.lookup3(block)) + b"".join(parts))
    assert root.is_complete()
    node, levels = root.value["root"], 1
    while isinstance(node.value["links"]["a"], pparse.Node):
        node, levels = node.value["links"]["a"], levels + 1
    assert levels == depth and node.value["links"] == {"a": {"hard": 48}} and node.ctx().problems == []
