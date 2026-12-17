"""PLAN-scanner: probes, containers, the scanner, groups, governor, saving, boundary."""

from __future__ import annotations

import ast
import bz2
import gzip
import io
import json
import lzma
import os
import pathlib
import pickle
import zipfile
import zlib
from pathlib import Path
from typing import Any, Dict

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib import LoadPolicy, Match, ParserInfo, Rank, best_matches
from thirdparty.pparse.lib.container import sample_reader
from thirdparty.pparse.scan import Governor, ScanConfig, Scanner, parse_size
from thirdparty.pparse.scan.governor import Unit

import toy_parsers
from fixtures_hdf5 import sample as hdf5_sample
from fixtures_tar import tar_bytes
from pparse_fixtures import (
    zip64_end_records,
    XML_DOC,
    bytes_extraction,
    deep,
    flatbuffers_bytes,
    make_repo,
    om_bytes,
    parse_with,
    pytorch_zip_bytes,
    safetensors_bytes,
    sevenzip_bytes,
    unwrap,
    zip_bytes,
)

LAZY = "thirdparty.pparse.lazy."


def statuses(result: Any) -> Dict[str, str]:
    return {r["path"]: r["status"] for r in result.report if "path" in r}


def events(result: Any, name: str) -> list:
    return [r for r in result.report if r.get("event") == name]


def toy_registry(greedy: bool = False) -> pparse.TypeRegistry:
    registry = pparse.default_registry().copy()
    toy_parsers.register(registry, greedy=greedy)
    return registry


# ----- probes (§5.1) -----


def probe_all(name: str, data: bytes) -> Dict[str, Rank]:
    registry = pparse.default_registry()
    src = pparse.BytesIoData(io.BytesIO(data))
    sample = sample_reader(name, name, src.open(), len(data), 1 << 16, 1 << 16)
    out = {}
    for module in registry.parsers():
        match = registry.info(module).run_probe(sample)
        if match is not None:
            out[module[len(LAZY) :]] = match.rank
    return out


@pytest.mark.parametrize(
    "name,data,expected",
    [
        ("m.pt", pytorch_zip_bytes(), {"pytorch": Rank.STRUCTURE, "zip": Rank.STRUCTURE}),
        ("x.zip", zip_bytes({"a": b"1"}), {"zip": Rank.STRUCTURE}),
        ("m.safetensors", safetensors_bytes({"t": (2,)}), {"safetensors": Rank.STRUCTURE}),
        (
            "i.safetensors.index.json",
            json.dumps({"weight_map": {"a": "b.safetensors"}}).encode(),
            {"json": Rank.MAGIC, "safetensors.index": Rank.STRUCTURE},
        ),
        ("d.json", b' {"a": 1}', {"json": Rank.MAGIC}),
        ("d.xml", XML_DOC, {"xml": Rank.MAGIC}),
        ("p.pkl", pickle.dumps([1], protocol=2), {"pickle": Rank.MAGIC}),
        ("x.om", om_bytes(), {"om": Rank.EXTENSION}),
        ("g.gguf", b"GGUF" + bytes(20), {"gguf": Rank.MAGIC}),
        ("t.tflite", bytes(4) + b"TFL3" + bytes(16), {"flatbuffers": Rank.STRUCTURE}),
        # msgpack {"a": [1, 2]}: the walk consumes the file, with or without the name.
        ("d.msgpack", b"\x81\xa1a\x92\x01\x02", {"msgpack": Rank.STRUCTURE}),
        ("d.bin", b"\x81\xa1a\x92\x01\x02", {"msgpack": Rank.STRUCTURE}),
        ("e.bin", b"\xdc\x00\x01\xc0", {"msgpack": Rank.STRUCTURE}),
        # The head ends inside the first object: needs the extension.
        ("big.mpk", b"\xdd\x00\x02\x00\x00" + bytes(1 << 17), {"msgpack": Rank.STRUCTURE}),
        ("big.dat", b"\xdd\x00\x02\x00\x00" + bytes(1 << 17), {}),
        # Name only: scalar root, empty map, two objects, truncated, bad UTF-8, length past the end.
        ("s.msgpack", b"\x01", {"msgpack": Rank.EXTENSION}),
        ("z.mpack", b"\x80", {"msgpack": Rank.EXTENSION}),
        ("two.msgpack", b"\x91\x01\x91\x02", {"msgpack": Rank.EXTENSION}),
        ("cut.msgpack", b"\x92\x01", {"msgpack": Rank.EXTENSION}),
        ("u.msgpack", b"\x91\xa1\xff", {"msgpack": Rank.EXTENSION}),
        ("l.msgpack", b"\x91\xc6\xff\xff\xff\xff", {"msgpack": Rank.EXTENSION}),
        ("two.bin", b"\x91\x01\x91\x02", {}),
        ("cut.bin", b"\x92\x01", {}),
        # 0xc1 is never used.
        ("bad.msgpack", b"\xc1", {}),
        ("nested.msgpack", b"\x91\xc1", {}),
        # BSON {"a": 1}: the document size is the file size.
        ("d.bson", b"\x0c\x00\x00\x00\x10a\x00\x01\x00\x00\x00\x00", {"bson": Rank.STRUCTURE}),
        # UBJSON {"a": 1}: the walk consumes the file and outranks the JSON "{" check.
        ("d.ubj", b"{i\x01ai\x01}", {"json": Rank.MAGIC, "ubjson": Rank.STRUCTURE}),
        # HDF5: a valid superblock, the signature alone, the name alone.
        ("w.bin", hdf5_sample("compact.h5"), {"hdf5": Rank.STRUCTURE}),
        ("w.bin", hdf5_sample("compact.h5")[:8] + bytes(100), {"hdf5": Rank.MAGIC}),
        ("w.h5", b"not hdf5", {"hdf5": Rank.EXTENSION}),
        # zlib (TASK-18.13): the stream decodes, with or without a name; a header and the name alone.
        ("d.json.z", zlib.compress(b'{"a": 1}'), {"zlib": Rank.STRUCTURE}),
        ("model.joblib", zlib.compress(pickle.dumps([1], protocol=2)), {"zlib": Rank.STRUCTURE}),
        ("x.z", b"\x78\x9c" + bytes(range(200, 256)), {"zlib": Rank.MAGIC}),
        ("x.bin", b"\x78\x9c" + bytes(range(200, 256)), {}),
        # lz4 (TASK-18.15): frame magic, descriptor and header checksum; the legacy magic.
        ("s.lz4", (Path(__file__).parent.parent / "data" / "lz4" / "small.lz4").read_bytes(), {"lz4": Rank.STRUCTURE}),
        ("s.bin", (Path(__file__).parent.parent / "data" / "lz4" / "small.lz4").read_bytes(), {"lz4": Rank.STRUCTURE}),
        ("s.bin", (Path(__file__).parent.parent / "data" / "lz4" / "small-legacy.lz4").read_bytes(), {"lz4": Rank.MAGIC}),
        ("s.lz4", b"\x04\x22\x4d\x18\x64\x40\x00" + bytes(20), {}),  # bad header checksum
        # lzma-alone (TASK-18.14): decoded without the .lzma name.
        ("m.lzma", lzma.compress(b"hello " * 400, lzma.FORMAT_ALONE), {"xz": Rank.STRUCTURE}),
        ("model.joblib", lzma.compress(b"hello " * 400, lzma.FORMAT_ALONE), {"xz": Rank.STRUCTURE}),
        ("train.py", b"import os\n", {}),
        ("readme.txt", b"hello", {}),
        ("img.png", b"\x89PNG\r\n\x1a\n" + bytes(30), {}),
        ("rand.bin", bytes(range(256)) * 4, {}),
    ],
)
def test_probes(name: str, data: bytes, expected: Dict[str, Rank]) -> None:
    assert probe_all(name, data) == expected


@pytest.mark.parametrize(
    "data",
    [
        *(pickle.dumps({"a": [1, 2]}, protocol=p) for p in (2, 3, 4, 5)),
        zip_bytes({"a": b"1"}),
        gzip.compress(b"hello"),
        bz2.compress(b"hello"),
        lzma.compress(b"hello"),
        tar_bytes([{"path": "a", "data": b"1"}]),
        sevenzip_bytes({"a": b"1"}),
        b'{"a": 1}',
        XML_DOC,
        safetensors_bytes({"t": (2,)}),
        flatbuffers_bytes(),
        om_bytes(),
    ],
)
def test_other_formats_are_not_msgpack(data: bytes) -> None:
    assert "msgpack" not in probe_all("data.bin", data)


def test_best_matches_ranking_and_supersedes() -> None:
    m = lambda r: Match(r, "")  # noqa: E731
    sup = {"pt": ("zip",)}
    assert best_matches({"a": m(Rank.MAGIC), "b": m(Rank.EXTENSION)}, {}) == ["a"]
    assert best_matches({"a": m(Rank.MAGIC), "b": m(Rank.MAGIC)}, {}) == ["a", "b"]  # equal rank: both
    assert best_matches({"pt": m(Rank.STRUCTURE), "zip": m(Rank.STRUCTURE)}, sup) == ["pt"]
    assert best_matches({"pt": m(Rank.MAGIC), "zip": m(Rank.STRUCTURE)}, sup) == ["zip"]
    assert best_matches({}, {}) == [] and best_matches({"a": m(Rank.NONE)}, {}) == []


def test_load_policy() -> None:
    assert LoadPolicy("lazy").depth == 1 and LoadPolicy("depth", max_depth=5).depth == 5
    assert LoadPolicy("full").depth is None and LoadPolicy("identify").depth is None
    with pytest.raises(ValueError):
        LoadPolicy("most")
    with pytest.raises(ValueError):
        LoadPolicy.from_dict({"mode": "full", "speed": 1})


def test_every_parser_has_identification_metadata() -> None:
    registry = pparse.default_registry()
    for module in registry.parsers():
        info = registry.info(module)
        assert info.module == module and (info.probe is not None or info.claim is not None), module


# ----- containers and data (§5.2-5.3) -----


def test_zip_container_matches_zipfile() -> None:
    from thirdparty.pparse.lazy.zip.container import ZipContainer

    files = {"a/x.txt": b"hello" * 1000, "b.bin": bytes(range(256)) * 10, "a/x.txt ": b"dup-ish"}
    for compression, dd in ((zipfile.ZIP_STORED, True), (zipfile.ZIP_DEFLATED, False), (zipfile.ZIP_DEFLATED, True)):
        blob = zip_bytes(files, compression, data_descriptors=dd)
        for prefix in (b"", b"MODEL-BYTES" * 100):  # an archive appended to other data
            extraction = bytes_extraction(prefix + blob, "z.bin")
            container = ZipContainer()
            entries = list(container.entries(extraction))
            assert sorted(e.key.name for e in entries) == sorted(files)
            for entry in entries:
                child = container.open_entry(extraction, entry)
                assert child.open().peek(entry.size) == files[entry.key.name]
                assert container.read(extraction, entry, 1 << 20) == files[entry.key.name]
                assert container.sample(extraction, entry).head == files[entry.key.name][: 1 << 16]
                assert child.source() is extraction


def test_zip_container_duplicate_names() -> None:
    from thirdparty.pparse.lazy.zip.container import ZipContainer

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf, pytest.warns(UserWarning):
        zf.writestr("same.txt", b"1")
        zf.writestr("same.txt", b"2")
    paths = [e.path for e in ZipContainer().entries(bytes_extraction(buf.getvalue(), "d.zip"))]
    assert paths == ["d.zip/same.txt", "d.zip/same.txt#1"]


def test_zip_container_zip64_records() -> None:
    from thirdparty.pparse.lazy.zip.container import ZipContainer, central_directory_names

    files = {"archive/data.pkl": pickle.dumps({"w": 1}, 2), "archive/data/0": bytes(range(256)) * 40}
    for compression in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        blob = zip64_end_records(zip_bytes(files, compression, data_descriptors=True))
        assert sorted(zipfile.ZipFile(io.BytesIO(blob)).namelist()) == sorted(files)  # a valid zip64 archive
        for prefix in (b"", b"P" * 999):
            extraction = bytes_extraction(prefix + blob, "m.pt")
            container = ZipContainer()
            entries = list(container.entries(extraction))
            assert sorted(e.key.name for e in entries) == sorted(files)
            for entry in entries:
                assert container.open_entry(extraction, entry).open().peek(entry.size) == files[entry.key.name]
            sample = sample_reader("m.pt", "m.pt", extraction.open(), len(prefix + blob), 1 << 16, 1 << 16)
            assert sorted(central_directory_names(sample)) == sorted(files)


def test_derived_data_windowed_random_access(monkeypatch: pytest.MonkeyPatch) -> None:
    import random

    from thirdparty.pparse.lib.data import DerivedData

    for name, value in (("BUFFER_MAX", 1 << 14), ("WINDOW", 1 << 13), ("CHECKPOINT", 1 << 12), ("IN_CHUNK", 1 << 10)):
        monkeypatch.setattr(DerivedData, name, value)
    rnd = random.Random(1)
    raw = bytes(rnd.getrandbits(8) for _ in range(60_000)) + b"A" * 80_000
    co = zlib.compressobj(6, zlib.DEFLATED, -15)
    comp = co.compress(raw) + co.flush()
    source = pparse.BytesIoData(io.BytesIO(b"xx" + comp))
    data = DerivedData(source, "zip-inflate", 2, len(comp), len(raw), zlib.crc32(raw))
    assert data.windowed
    for _ in range(200):
        start, size = rnd.randrange(len(raw)), rnd.randrange(20_000)
        assert data.open(start).peek(size) == raw[start : start + size]
    bad = DerivedData(source, "zip-inflate", 2, len(comp), len(raw), zlib.crc32(raw) ^ 1)
    with pytest.raises(ValueError, match="crc32"):
        for pos in range(0, len(raw), 10_000):
            bad.open(pos).peek(10_000)
    stored = DerivedData(pparse.BytesIoData(io.BytesIO(b"zz" + raw)), "zip-stored", 2, len(raw), len(raw))
    assert stored.open(5).peek(3) == raw[5:8] and not stored.is_materialized()


def test_lazy_file_data_lru(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pparse.LazyFileData, "MAX_OPEN", 2)
    datas = []
    for i in range(5):
        (tmp_path / f"{i}").write_bytes(b"abc%d" % i)
        datas.append(pparse.LazyFileData(str(tmp_path / f"{i}")))
    assert not any(d.is_open() for d in datas)
    assert [d.open(0).peek(4) for d in datas] == [b"abc%d" % i for i in range(5)]
    assert sum(d.is_open() for d in datas) == 2
    pparse.LazyFileData.close_all()
    assert not any(d.is_open() for d in datas)


# ----- the scanner (§6) -----


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return make_repo(tmp_path / "repo")


def test_scan_statuses_and_tree(repo: Path) -> None:
    result = Scanner(ScanConfig(exclude=[".git/*"])).scan(str(repo))
    st = statuses(result)
    assert st["repo/README.md"] == st["repo/src/train.py"] == st["repo/src/logo.png"] == "unmatched"
    assert st["repo/.git"] == "skipped" and "repo/.git/objects/ab" not in st
    assert st["repo/broken.json"] == "partial"
    assert st["repo/models/weights.pt"] == "matched"
    assert st["repo/bundle.zip"] == "matched"
    assert st["repo/bundle.zip/bundle/inner.zip/deep/data.json"] == "matched"  # zip in zip
    assert st["repo/bundle.zip/bundle/model.pt"] == "matched"
    assert st["repo/bundle.zip/bundle/p.pkl"] == "matched"
    assert st["repo/bundle.zip/bundle/inner.zip/deep/note.txt"] == "unmatched"
    # Unmatched entries never become extractions.
    assert "repo/README.md" not in result.extractions and "repo/src/logo.png" not in result.extractions
    pt = result.extractions["repo/models/weights.pt"]
    assert list(pt.results()) == ["pt"] and pt.root() is result.root  # pytorch supersedes zip
    assert pt.data().path() == str(repo / "models" / "weights.pt")
    inner_json = result.extractions["repo/bundle.zip/bundle/inner.zip/deep/data.json"]
    assert unwrap(inner_json.results()["json"]) == {"deep": [1, 2, 3]}
    assert isinstance(inner_json.provenance(), pparse.Derived)


def test_equal_rank_parsers_all_produce_results(tmp_path: Path) -> None:
    registry = pparse.default_registry().copy()

    def probe(sample: Any) -> Any:
        return Match(Rank.MAGIC, "also json") if sample.first_byte() == b"{" else None

    registry.register_parser(
        "toy.alsojson", pparse.default_registry().parser(LAZY + "json"), ParserInfo("toy.alsojson", probe=probe)
    )
    (tmp_path / "d.json").write_text('{"a": 1}')
    result = Scanner(ScanConfig(parsers=["json", "toy.alsojson"]), registry=registry).scan(str(tmp_path))
    record = next(r for r in result.report if r.get("path", "").endswith("d.json"))
    assert record["winners"] == [LAZY + "json", "toy.alsojson"]
    assert set(record["results"]) == {LAZY + "json", "toy.alsojson"}


def test_job_restricts_parsers_and_names(repo: Path) -> None:
    result = Scanner(ScanConfig(parsers=["pytorch", "zip"])).scan(str(repo))
    st = statuses(result)
    assert st["repo/models/config.json"] == "unmatched"  # json not in the job
    assert st["repo/bundle.zip/bundle/model.pt"] == "matched"
    with pytest.raises(pparse.RegistryError):
        Scanner(ScanConfig(parsers=["nope"]))


def test_filters_depth_and_single_file(repo: Path) -> None:
    result = Scanner(ScanConfig(include=["models/*", "bundle.zip*"], max_container_depth=1)).scan(str(repo))
    st = statuses(result)
    assert st["repo/README.md"] == "skipped"
    assert st["repo/bundle.zip/bundle/inner.zip"] == "matched"
    assert "repo/bundle.zip/bundle/inner.zip/deep/data.json" not in st  # depth 1: only bundle.zip's members

    size = (repo / "bundle.zip").stat().st_size
    sized = statuses(Scanner(ScanConfig(max_entry_size=size - 1)).scan(str(repo)))
    assert sized["repo/bundle.zip"] == "skipped" and sized["repo/models/weights.pt"] == "matched"

    single = Scanner().scan(str(repo / "models" / "weights.pt"))
    assert [r["path"] for r in single.report if r.get("kind") == "file"] == ["models/weights.pt"]


def test_keep_unmatched_record_and_report_file(repo: Path, tmp_path: Path) -> None:
    report = tmp_path / "r.jsonl"
    result = Scanner(ScanConfig(keep_unmatched="record", report=str(report), exclude=[".git/*"])).scan(str(repo))
    assert {u["path"] for u in result.unmatched} >= {"repo/README.md", "repo/src/train.py"}
    lines = report.read_text().splitlines()
    assert len(lines) == len(list(result.report)) and all(json.loads(line) for line in lines)
    assert result.summary()["statuses"]["unmatched"] >= 3


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
def test_unmatched_and_idle_files_hold_no_descriptors(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pparse.LazyFileData.close_all()
    before = len(os.listdir("/proc/self/fd"))
    result = Scanner(ScanConfig(max_open_files=2)).scan(str(repo))
    assert len(os.listdir("/proc/self/fd")) - before <= 2
    pparse.LazyFileData.close_all()
    assert result.summary()["statuses"]["unmatched"] >= 3


# ----- groups (§7) -----


def test_groups_nested_and_exclusive(repo: Path) -> None:
    result = Scanner(ScanConfig(exclude=[".git/*"]), registry=toy_registry()).scan(str(repo))
    st = statuses(result)
    index_gid = "repo/models/model.safetensors.index.json#group"
    net_gid = "repo/models/net.xml#group"
    repo_gid = "repo/models/config.json#group"
    assert st[index_gid] == st[net_gid] == st[repo_gid] == "group"
    for member in (
        "model-00001.safetensors",
        "model-00002.safetensors",
        "model.safetensors.index.json",
        "net.xml",
        "net.bin",
        "config.json",
    ):
        assert st[f"repo/models/{member}"] == "claimed", member
    assert st["repo/models/weights.pt"] == "matched"  # not part of any group

    groups = result.groups
    shard = result.extractions["repo/models/model-00001.safetensors"]
    # Explicit membership is one group; nesting adds implicit membership.
    assert shard.claimed_by() is groups[index_gid].extraction
    assert shard.groups() == [groups[index_gid].extraction, groups[repo_gid].extraction]
    assert groups[index_gid].extraction.claimed_by() is groups[repo_gid].extraction

    # The safetensors index group parsed the shards it was handed (no second copies).
    index_root = groups[index_gid].extraction.results()["safetensors_index"]
    assert sorted(index_root.value["tensors"]) == ["a", "b", "c"]
    assert set(shard.results()) == {"safetensors"}
    net = groups[net_gid].extraction.results()["xmlbin"].value
    assert net["members"] == {"weights": {"size": 1024}} and "<net" in net["anchor"]
    outer = groups[repo_gid].extraction.results()["repo"].value
    assert set(outer["members"]) == {"index", "xmlbin"}

    record = next(r for r in result.report if r.get("path") == index_gid)
    assert record["parent_group"] == repo_gid and set(record["members"]) == {
        "model-00001.safetensors",
        "model-00002.safetensors",
    }


def test_claim_conflicts_are_recorded(repo: Path) -> None:
    result = Scanner(ScanConfig(exclude=[".git/*"]), registry=toy_registry(greedy=True)).scan(str(repo))
    conflicts = events(result, "claim-conflict")
    assert [(c["parser"], c["winner"]) for c in conflicts] == [("toy.greedy", "repo/models/net.xml#group")]
    assert statuses(result)["repo/models/net.bin"] == "claimed"


def test_missing_required_member_means_no_group(repo: Path) -> None:
    (repo / "models" / "model-00002.safetensors").unlink()
    result = Scanner(ScanConfig(exclude=[".git/*"])).scan(str(repo))
    st = statuses(result)
    assert "repo/models/model.safetensors.index.json#group" not in st
    assert st["repo/models/model-00001.safetensors"] == "matched"


def test_parse_claimed_members_and_no_groups(repo: Path) -> None:
    result = Scanner(ScanConfig(parse_claimed_members=True, exclude=[".git/*"])).scan(str(repo))
    record = next(r for r in result.report if r.get("path") == "repo/models/model-00002.safetensors")
    assert record["group"].endswith("#group") and record["status"] == "matched"
    plain = Scanner(ScanConfig(groups=False, exclude=[".git/*"])).scan(str(repo))
    assert plain.groups == {} and statuses(plain)["repo/models/model-00001.safetensors"] == "matched"


# ----- load policies (§9.1) -----


def test_identify_depth_and_max_nodes(tmp_path: Path) -> None:
    (tmp_path / "d.json").write_text(json.dumps({"a": {"b": {"c": [1, 2]}}, "n": 1}))

    def run(**policy: Any) -> Any:
        result = Scanner(ScanConfig(parsers=["json"], load={"json": policy})).scan(str(tmp_path))
        return result, result.extractions[f"{tmp_path.name}/d.json"].results()["json"]

    _, root = run(mode="identify")
    assert not root.is_loaded()
    assert unwrap(root) == {"a": {"b": {"c": [1, 2]}}, "n": 1}  # loads on access

    _, root = run(mode="depth", max_depth=1)
    obj = root.value
    assert obj.is_loaded() and not obj._value["a"].is_loaded()  # pruned below depth 1, re-parses on access
    assert unwrap(obj._value["a"]) == {"b": {"c": [1, 2]}}

    result, _ = run(mode="full", max_nodes=2)
    assert statuses(result)[f"{tmp_path.name}/d.json"] == "limited"


def test_default_depth_policy_on_json_nested_deeper_than_the_policy(tmp_path: Path) -> None:
    """JSON is sequential: a depth policy cannot skip while loading, so it is applied afterwards.

    The whole document is parsed (every array and object is a required child), then
    the nodes below the policy depth (16 by default) are unloaded; they re-parse on access.
    """
    depth = 40
    doc = '{"a":[' * depth + "1" + "]}" * depth
    (tmp_path / "deep.json").write_text(doc)
    result = Scanner(ScanConfig(parsers=["json"])).scan(str(tmp_path))
    path = f"{tmp_path.name}/deep.json"
    assert statuses(result)[path] == "matched"
    record = next(r for r in result.report if r.get("path") == path)
    assert record["results"][LAZY + "json"]["nodes"] == 2 * depth + 1  # all of it was parsed
    root = result.extractions[path].results()["json"]
    loaded, node = 0, root
    while node.is_loaded():  # follow the single chain of containers down
        loaded += 1
        value = node._value
        node = value["a"] if isinstance(value, dict) else value[0] if isinstance(value, list) else value
    assert loaded == 17  # depths 0 to 16
    assert unwrap(root) == json.loads(doc)


def test_max_nodes_on_a_required_child_ends_limited_not_half_read(tmp_path: Path) -> None:
    """safetensors allows partial loads, but its JSON header is required: the limit stops the load.

    Answering "skip" for a header node would be ignored (TASK-85), and before that it
    left the header half read. The scanner raises its limit instead.
    """
    (tmp_path / "m.safetensors").write_bytes(safetensors_bytes({"x": (3, 4), "y": (5,)}))
    path = f"{tmp_path.name}/m.safetensors"

    def run(**policy: Any) -> Any:
        return Scanner(ScanConfig(parsers=["safetensors"], load={"safetensors": policy})).scan(str(tmp_path))

    assert statuses(run(mode="full"))[path] == "matched"
    limited = run(mode="full", max_nodes=1)
    assert statuses(limited)[path] == "limited"
    record = next(r for r in limited.report if r.get("path") == path)
    assert "max_nodes 1 reached" in record["results"][LAZY + "safetensors"]["error"]


def test_max_nodes_still_skips_children_the_parse_can_do_without(tmp_path: Path) -> None:
    (tmp_path / "m.om").write_bytes(om_bytes())
    path = f"{tmp_path.name}/m.om"

    def run(**policy: Any) -> Any:
        result = Scanner(ScanConfig(parsers=["om"], load={"om": policy})).scan(str(tmp_path))
        return result, result.extractions[path].results()["om"]

    result, root = run(mode="full")
    assert statuses(result)[path] == "matched"
    everything = len([node for node in _nodes(root) if node.is_complete()])
    result, root = run(mode="full", max_nodes=1)
    assert statuses(result)[path] == "matched"
    assert 0 < len([node for node in _nodes(root) if node.is_complete()]) < everything


def _nodes(root: Any) -> list:
    out, stack, seen = [], [root], set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        out.append(node)
        stack.extend(node.child_nodes())
    return out


# ----- governor (§9.2-9.3) -----


def test_governor_admits_evicts_and_refuses() -> None:
    governor = Governor(10_000_000, measure=lambda: None)  # accounting mode
    units = []
    for i in range(3):
        extraction = bytes_extraction(json.dumps({"i": i}).encode(), f"{i}.json")
        root = parse_with(LAZY + "json", extraction, "json")
        unit = governor.register(Unit(f"u{i}", extraction, root, priority=i))
        governor.current = unit
        governor.admit(4_000_000, "test")
        governor.current = None
        units.append(unit)
    # The third admission needed room: the lowest-priority unit was evicted.
    assert [u.evicted for u in units] == [1, 0, 0] and not units[0].root.is_loaded()
    assert unwrap(units[0].root) == {"i": 0}  # evicted results re-parse on access
    governor.current = units[2]
    with pytest.raises(pparse.MemoryBudgetExceeded):
        governor.admit(20_000_000, "too big")
    capped = governor.register(Unit("cap", units[2].extraction, units[2].root, max_bytes=1 << 20))
    governor.current = capped
    with pytest.raises(pparse.MemoryBudgetExceeded, match="max_bytes"):
        governor.admit(2 << 20, "over cap")


def test_scan_defers_what_cannot_fit(tmp_path: Path) -> None:
    (tmp_path / "big.json").write_text(json.dumps({"k": list(range(20_000))}))
    (tmp_path / "small.json").write_text('{"a": 1}')
    result = Scanner(ScanConfig(parsers=["json"], memory_limit=2 << 20), measure=lambda: None).scan(str(tmp_path))
    st = statuses(result)
    assert st[f"{tmp_path.name}/big.json"] == "deferred" and st[f"{tmp_path.name}/small.json"] == "matched"
    assert result.summary()["memory"]["refusals"] == 1


def test_memory_hook_reaches_parsers() -> None:
    class Recorder(pparse.MemoryHook):
        def __init__(self) -> None:
            self.calls: list = []

        def admit(self, nbytes: int, what: str = "") -> None:
            self.calls.append((nbytes, what))

    recorder = Recorder()
    big = safetensors_bytes({"t": (512, 1024)})  # 2 MiB of tensor data
    extraction = bytes_extraction(big, "b.safetensors")
    with pparse.use_memory_hook(recorder):
        root = parse_with(LAZY + "safetensors", extraction, "safetensors")
        root.value["tensors"]["t"].load()
    assert any(n >= 2 << 20 for n, _ in recorder.calls)
    assert pparse.memory.current_hook() is None


# ----- saving (§8.3) -----


def test_scan_round_trips_through_xml_v2(repo: Path, tmp_path: Path) -> None:
    result = Scanner(ScanConfig(exclude=[".git/*"]), registry=toy_registry()).scan(str(repo))
    registry = toy_registry()
    for fidelity in ("index", "values"):
        first = pparse.save_xml_string(result.root, fidelity=fidelity)
        assert '<pparse version="2"' in first
        loaded = pparse.load_xml(first.encode(), registry=registry)
        assert pparse.save_xml_string(loaded, fidelity=fidelity) == first

        def walk(e: Any) -> Any:
            yield e
            for c in e.children():
                yield from walk(c)

        by_name = {e.name(): e for e in walk(loaded)}
        for name, original in result.extractions.items():
            for key, root in original.results().items():
                if root.is_complete():  # (broken.json is partial by design)
                    assert deep(by_name[name].results()[key]) == deep(root), (name, key)
        shard = by_name["repo/models/model-00001.safetensors"]
        assert [g.name() for g in shard.groups()] == [
            "repo/models/model.safetensors.index.json#group",
            "repo/models/config.json#group",
        ]

    result.save_xml(tmp_path / "scan.xml.gz", fidelity="index")
    assert (tmp_path / "scan.xml.gz").stat().st_size > 0


def test_scan_documents_validate_against_xsd(repo: Path) -> None:
    etree = pytest.importorskip("lxml.etree")
    from importlib import resources

    schema = etree.XMLSchema(etree.parse(str(resources.files("thirdparty.pparse.data") / "pparse-1.xsd")))
    result = Scanner(ScanConfig(exclude=[".git/*"]), registry=toy_registry()).scan(str(repo))
    for fidelity in ("index", "resume"):
        doc = pparse.save_xml_string(result.root, fidelity=fidelity)
        assert schema.validate(etree.fromstring(doc.encode())), schema.error_log.last_error


def test_plain_documents_stay_version_1() -> None:
    extraction = bytes_extraction(b'{"a": 1}', "a.json")
    parse_with(LAZY + "json", extraction, "json")
    assert '<pparse version="1"' in pparse.save_xml_string(extraction)


# ----- config and CLI -----


def test_config_parsing(tmp_path: Path) -> None:
    assert parse_size("12G") == 12 << 30 and parse_size("512MiB") == 512 << 20 and parse_size(1024) == 1024
    config_file = tmp_path / "c.json"
    config_file.write_text(
        json.dumps({"parsers": ["json"], "memory_limit": "1G", "load": {"json": {"mode": "identify"}}})
    )
    config = ScanConfig.from_file(str(config_file))
    assert config.memory_limit == 1 << 30 and config.load["json"] == LoadPolicy("identify")
    with pytest.raises(ValueError):
        ScanConfig.from_dict({"parser": ["json"]})


def test_cli(repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    import argparse

    from thirdparty.pparse.scan.cli import register_pparse_scan

    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--verbose", action="count", default=0)
    register_pparse_scan(parser.add_subparsers())
    out = tmp_path / "s.xml"
    args = parser.parse_args(
        ["scan", str(repo), "--exclude", ".git/*", "--parsers", "json,zip", "--save-xml", str(out)]
    )
    args.func(args)
    summary = json.loads(capsys.readouterr().out)
    assert summary["statuses"]["matched"] >= 2 and out.exists()


# ----- package boundary (§10) -----


def test_scan_package_uses_only_public_pparse_api() -> None:
    scan_dir = pathlib.Path(pparse.__file__).parent.parent / "scan"
    public = set(pparse.__all__)
    problems = []
    for path in sorted(scan_dir.glob("*.py")):
        tree = ast.parse(path.read_text())
        aliases = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("thirdparty."):
                        if alias.name != "thirdparty.pparse.lib":
                            problems.append(f"{path.name}: import {alias.name}")
                        aliases.add(alias.asname or alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                if node.module.startswith("thirdparty.pparse.scan"):
                    continue
                if node.module.startswith("thirdparty."):
                    if node.module != "thirdparty.pparse.lib":
                        problems.append(f"{path.name}: from {node.module}")
                    problems += [f"{path.name}: {a.name} is not public" for a in node.names if a.name not in public]
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases:
                if node.attr not in public:
                    problems.append(f"{path.name}: pparse.{node.attr} is not public")
            elif isinstance(node, ast.Attribute) and node.attr.startswith("_") and not node.attr.startswith("__"):
                if not (isinstance(node.value, ast.Name) and node.value.id == "self"):
                    problems.append(f"{path.name}: private attribute .{node.attr}")
    assert problems == []


def test_parsers_do_not_import_scan() -> None:
    lazy = pathlib.Path(pparse.__file__).parent.parent / "lazy"
    lib = pathlib.Path(pparse.__file__).parent
    for path in list(lazy.rglob("*.py")) + list(lib.rglob("*.py")):
        assert "pparse.scan" not in path.read_text(), path


def test_flatbuffers_and_om_scan(tmp_path: Path) -> None:
    (tmp_path / "x.om").write_bytes(om_bytes())
    (tmp_path / "f.bin").write_bytes(flatbuffers_bytes())  # no schema identifier: unmatched
    st = statuses(Scanner().scan(str(tmp_path)))
    assert st[f"{tmp_path.name}/x.om"] == "matched" and st[f"{tmp_path.name}/f.bin"] == "unmatched"
