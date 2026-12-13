"""RAR parser (TASK-1). Archives come from the fixture writer; there is no RAR library and no stored archive."""

from __future__ import annotations

import ast
import hashlib
import io
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, List

import fixtures_rar as fx
import pytest
from pparse_fixtures import bytes_extraction, deep, roundtrip

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.rar import meta, probe
from thirdparty.pparse.lazy.rar.container import RarContainer, logical_files, rar_root
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.rar import Rar

MODULE = "thirdparty.pparse.lazy.rar"
GENERATIONS = [pytest.param(5, id="rar5"), pytest.param(4, id="rar4")]
BIG = bytes(range(256)) * 40


def view(raw: bytes, tolerant: bool = True) -> Rar:
    return Rar(tolerant=tolerant).from_bytesio(io.BytesIO(raw), "a.rar")


def walk(raw: bytes) -> Any:
    ex = bytes_extraction(raw, "a.rar")
    root = pparse.default_registry().parser(MODULE)()(ex, "rar").new_result_root()
    try:
        root.load()
    except pparse.EndOfDataException:
        pass
    return ex, root


def make_file(generation: int, name: str, data: bytes = b"", **kw: Any) -> bytes:
    return (fx.file5 if generation == 5 else fx.file4)(name, data, **kw)


def pack(generation: int, blocks: List[bytes], **kw: Any) -> bytes:
    return (fx.rar5 if generation == 5 else fx.rar4)(blocks, **kw)


def mixed(generation: int) -> bytes:
    """Stored files, a directory, a service block, a compressed solid chain and an encrypted file."""
    f = lambda name, data=b"", **kw: make_file(generation, name, data, **kw)  # noqa: E731
    enc: Dict[str, Any] = {"extra": fx.encryption_record5()} if generation == 5 else {"encrypted": True, "salt": b"S" * 8}
    return pack(
        generation,
        [
            f("CMT", b"a comment", service=True),
            f("a.txt", b"alpha " * 50),
            f("dir", is_dir=True, crc=None if generation == 5 else 0),
            f("dir/b.bin", BIG),
            f("c1.lz", b"\x11" * 40, method=3, size=4000, crc=1),
            f("c2.lz", b"\x22" * 30, method=3, size=3000, crc=2, solid=True),
            f("c3.lz", b"\x33" * 20, method=5, size=500, crc=3),
            f("secret", b"\x99" * 48, size=41, crc=4, **enc),
            f("empty"),
            f("z.txt", b"omega"),
        ],
    )


# ----- listing and member data -----


@pytest.mark.parametrize("generation", GENERATIONS)
def test_stored_archive_lists_and_reads_back(generation: int) -> None:
    v = view(fx.stored(fx.SAMPLE_FILES, generation), tolerant=False)
    assert v.complete and v.status()["complete"] and v.status()["format"] == generation
    assert [e["name"] for e in v.files()] == [name.rstrip("/") for name, _ in fx.SAMPLE_FILES]
    assert [e["status"] for e in v.files()] == ["ok", "dir", "ok", "empty", "ok"]
    for name, data in fx.expected().items():
        entry = v.file(name)
        assert (entry["size"], entry["packed_size"], entry["method"]) == (len(data), len(data), 0)
        assert entry["crc"] == zlib.crc32(data) and entry["host_os"] == "unix" and entry["mode"] == 0o100644
        if data:
            assert v.read(name) == data and v.open(name).read(4) == data[:4]
    assert v.file("models")["kind"] == "dir" and v.file("models")["mode"] == 0o040755
    with pytest.raises(KeyError):
        v.file("missing")
    with pytest.raises(ValueError):
        v.open("models")


@pytest.mark.parametrize("generation", GENERATIONS)
def test_mixed_archive(generation: int) -> None:
    v = view(mixed(generation), tolerant=False)
    status = {e["name"]: e["status"] for e in v.files()}
    assert status == {
        "a.txt": "ok", "dir": "dir", "dir/b.bin": "ok", "c1.lz": "ok", "c2.lz": "ok",
        "c3.lz": "ok", "secret": "encrypted", "empty": "empty", "z.txt": "ok",
    }  # fmt: skip
    assert [e["name"] for e in v.entries()][0] == "CMT" and v.comment() == b"a comment"
    assert v.read("dir/b.bin") == BIG and v.read("z.txt") == b"omega"
    # An encrypted member keeps its data area but offers no readable bytes.
    e = v.file("secret")
    assert e["data_child"] is None and e["packed_child"] is not None
    with pytest.raises(ValueError):
        v.open("secret")
    # A compressed member is decodable as far as the headers say; these data areas are not real
    # packed data, which shows when they are read (test_rar_decode.py has real packed members).
    assert v.file("c1.lz")["data_child"] is None and v.file("c1.lz")["packed_child"] is not None
    with pytest.raises(pparse.UnsupportedFormatException, match="corrupt rar"):
        v.read("c1.lz")
    packed = v._extraction.children()[v.file("c2.lz")["packed_child"]]
    assert bytes(packed.open().peek(100)) == b"\x22" * 30
    runs = v.runs()
    assert [(r["entries"], r["solid"], r["unpacked"]) for r in runs] == [([4, 5], True, 7000), ([6], False, 500)]
    assert all(r["supported"] is True for r in runs)
    assert runs[0]["packed"] == [[v.file("c1.lz")["data_offset"], 40], [v.file("c2.lz")["data_offset"], 30]]
    assert (v.file("c2.lz")["run"], v.file("c2.lz")["offset_in_run"]) == (0, 4000)
    assert runs[0]["codec"] == ("rar5" if generation == 5 else "rar3")
    s = v.status()
    assert s["encrypted"] == ["secret"] and s["unsupported"] == [] and not s["truncated"]
    secret = v.file("secret")
    assert secret["encrypted"] and secret["size"] == 41 and secret["packed_size"] == 48
    if generation == 5:
        assert secret["encryption"] == {
            "cipher": "aes-256-cbc", "kdf_count": 15, "salt": b"S" * 16, "iv": b"I" * 16, "password_check": True,
            "tweaked_checksums": True, "check": b"C" * 12,
        }  # fmt: skip
    else:
        assert secret["encryption"]["cipher"] == "aes-128-cbc" and secret["encryption"]["salt"] == b"S" * 8


def test_an_encrypted_file_in_a_solid_chain_marks_the_run() -> None:
    raw = fx.rar5(
        [
            fx.file5("a", b"1" * 8, method=2, size=100, crc=1),
            fx.file5("b", b"2" * 16, method=2, size=100, crc=2, solid=True, extra=fx.encryption_record5(check=False)),
        ],
        solid=True,
    )
    v = view(raw, tolerant=False)
    # The file before the encrypted one stays decodable: the encrypted file starts a run of its own.
    assert [r["supported"] for r in v.runs()] == [True, "unsupported: encrypted"] and v.status()["main"]["solid"]
    assert [f["status"] for f in v.files()] == ["ok", "encrypted"]
    assert v.file("b")["encryption"]["check"] is None and not v.file("b")["encryption"]["password_check"]


def test_rar5_extra_records() -> None:
    extra = (
        fx.time_record5(mtime=1_700_000_001.25, ctime=1_600_000_000.5, atime=1_650_000_000.0, ns=True)
        + fx.hash_record5()
        + fx.version_record5(7)
        + fx.owner_record5("alice", "staff", 1000, 100)
        + fx.record5(0x55, b"future record")
    )
    raw = fx.rar5(
        [
            fx.file5("t", b"data", mtime=None, extra=extra),
            fx.file5("link", extra=fx.redirect_record5(1, "t")),
            fx.file5("hard", extra=fx.redirect_record5(4, "t")),
            fx.file5("junction", extra=fx.redirect_record5(3, "c:\\x", is_dir=True), host=0),
            fx.file5("win", b"w", mtime=None, extra=fx.time_record5(mtime=1_700_000_000.5, unix=False), host=0),
            fx.file5("unknown-size", b"abc", unknown_size=True, method=1, version=1, dict_exp=3),
        ]
    )
    v = view(raw, tolerant=False)
    t = v.file("t")
    assert (t["mtime"], t["ctime"], t["atime"]) == (1_700_000_001.25, 1_600_000_000.5, 1_650_000_000.0)
    assert t["hash"] == {"blake2sp": bytes(range(32)).hex()} and t["file_version"] == 7
    assert t["owner"] == {"user": "alice", "group": "staff", "uid": 1000, "gid": 100} and t["extra_unparsed"] == [0x55]
    assert (v.file("link")["kind"], v.file("link")["redirect"]) == ("symlink", {"type": "symlink", "target": "t", "dir": False})
    assert v.file("hard")["kind"] == "hardlink" and v.file("junction")["kind"] == "link"
    assert v.file("junction")["redirect"] == {"type": "junction", "target": "c:\\x", "dir": True}
    win = v.file("win")
    assert win["mtime"] == pytest.approx(1_700_000_000.5, abs=1e-6) and win["host_os"] == "windows" and win["mode"] is None
    unknown = v.file("unknown-size")
    assert unknown["size"] is None and unknown["status"] == "unsupported" and unknown["version"] == 1
    assert v.runs()[0]["codec"] == "rar7" and v.runs()[0]["unpacked"] is None


def test_rar5_dictionary_sizes() -> None:
    assert meta.dict_size5(0) == (0, 128 << 10)
    assert meta.dict_size5(15 << 10) == (0, 4 << 30)
    assert meta.dict_size5(1 | 5 << 10) == (1, 4 << 20)
    assert meta.dict_size5(1 | 5 << 10 | 16 << 15) == (1, 6 << 20)  # 4 MiB + 16/32 of it


def test_rar4_fields() -> None:
    ext = struct.pack("<H", 0x8000 | 0x4000 | 0x3000) + bytes([1, 2, 3])  # mtime: present, +1 s, 3-byte remainder
    raw = fx.rar4(
        [
            fx.file4("plain.txt", b"x"),
            fx.file4("\u00fcber/\u4e2d\u6587.txt", b"u", unicode_name=True),
            fx.file4("big", b"", large=True, size=5 << 32, data_size=0, method=3),
            fx.file4("timed", b"t", ext_time=ext[:5]),
            fx.file4("old", b"o", unp_ver=20, method=3, size=10),
            fx.file4("link", b"plain.txt", attributes=0o120777),
            fx.file4("w.txt", b"w", host=2),
        ],
        first=True,
    )
    v = view(raw, tolerant=False)
    assert [e["name"] for e in v.files()][1] == "\u00fcber/\u4e2d\u6587.txt"
    big = v.file("big")
    assert big["size"] == 5 << 32 and big["status"] == "ok" and big["dict_size"] == 64 << 10
    assert v.file("plain.txt")["mtime"] == 1_700_000_000.0  # 2023-11-14 22:13:20 read as UTC
    remainder = (3 << 16 | 2 << 8 | 1) / 1e7
    assert remainder == 0.0197121 and v.file("timed")["mtime"] == pytest.approx(1_700_000_001.0197121, abs=1e-6)
    assert [r["codec"] for r in v.runs()] == ["rar3", "rar-20"]
    assert v.file("link")["kind"] == "symlink" and v.read("link") == b"plain.txt"
    assert v.file("w.txt")["host_os"] == "windows" and v.file("w.txt")["mode"] is None
    assert v.status()["main"]["first_volume"] is True


@pytest.mark.parametrize(
    "packed,expected",
    [
        (b"abc", "abc"),
        (b"abc\0", "abc"),
        (b"ab\0" + bytes([0x04, 0b01_00_10_00, 0x10, 0x62, 0x34, 0x12]), "\u0410b\u1234"),  # modes 1, 0, 2
        (b"abcd\0" + bytes([0x00, 0b11_00_00_00, 0x02]), "abcd"),  # mode 3: copy 4 from the plain name
        (b"ab\0" + bytes([0x01, 0b11_00_00_00, 0x80, 0x01]), "\u0162\u0163"),  # mode 3 with a correction
        (b"ab\0" + bytes([0x00, 0b10_00_00_00, 0x41]), ""),  # cut inside a unit: nothing invented
    ],
)
def test_rar4_packed_unicode_names(packed: bytes, expected: str) -> None:
    assert meta.unicode_name4(packed) == expected


def test_rar4_old_style_blocks_are_stepped_over() -> None:
    old = fx.block4(0x75, 0, b"old comment") + fx.block4(0x78, 0x8000, struct.pack("<I", 6) + b"xx", b"RRDATA")
    v = view(fx.rar4([fx.file4("a", b"1"), old, fx.file4("b", b"2")]), tolerant=False)
    assert [e["name"] for e in v.files()] == ["a", "b"] and v.read("b") == b"2"
    assert [b["type"] for b in v._root()["other_blocks"]] == [0x75, 0x78]


def test_rar5_unknown_block_types_are_stepped_over() -> None:
    future = fx.block5(9, 4, b"future", data=b"payload")
    v = view(fx.rar5([fx.file5("a", b"1"), future, fx.file5("b", b"2")]), tolerant=False)
    assert [e["name"] for e in v.files()] == ["a", "b"] and v._root()["other_blocks"][0]["type"] == 9


@pytest.mark.parametrize("generation", GENERATIONS)
def test_writer_is_deterministic(generation: int) -> None:
    digest = hashlib.sha256(mixed(generation)).hexdigest()
    assert digest == hashlib.sha256(mixed(generation)).hexdigest()
    assert digest[:16] == {5: "3b784160b58b2972", 4: "9380b07bf36967e1"}[generation]


# ----- bad and hostile input -----


@pytest.mark.parametrize("generation", GENERATIONS)
def test_a_damaged_header_is_a_format_error(generation: int) -> None:
    raw = bytearray(fx.stored(fx.SAMPLE_FILES, generation))
    at = raw.index(b"readme.txt")
    raw[at] ^= 1
    v = view(bytes(raw))
    assert len(v.errors) == 1 and isinstance(v.errors[0], pparse.UnsupportedFormatException)
    assert "header crc" in str(v.errors[0]) and v.files() == [] and not v.status()["complete"]


def _damaged(generation: int, name: bytes = b"models/weights.bin") -> bytes:
    raw = bytearray(fx.stored(fx.SAMPLE_FILES, generation))
    raw[raw.index(name)] ^= 1
    return bytes(raw)


@pytest.mark.parametrize("generation", GENERATIONS)
def test_recover_goes_on_after_a_damaged_header(generation: int) -> None:
    raw = _damaged(generation)
    good = view(fx.stored(fx.SAMPLE_FILES, generation))
    lost = good.file("models/weights.bin")
    following = good.file("models/empty")
    # Off by default: the parse stops at the damage and keeps what came before.
    v = view(raw)
    assert [f["name"] for f in v.files()] == ["readme.txt", "models"] and "header crc" in str(v.errors[0])
    assert v.status()["recovered"] == []
    v = Rar(recover=True).from_bytesio(io.BytesIO(raw), "a.rar")
    assert v.errors == [] and v.complete
    assert [f["name"] for f in v.files()] == ["readme.txt", "models", "models/empty", "\u00fcber/\u4e2d\u6587.txt"]
    (rec,) = v.status()["recovered"]
    assert rec["offset"] == lost["header_offset"] and rec["skipped"] == following["header_offset"] - lost["header_offset"]
    assert "header crc" in rec["reason"]
    assert v.read("readme.txt") == b"hello rar\n" and v.read("\u00fcber/\u4e2d\u6587.txt") == "unicode \u2713\n".encode()
    first, _imported, second = roundtrip(v._extraction)
    assert first == second and "recovered" in first


@pytest.mark.parametrize("generation", GENERATIONS)
def test_recover_cut_and_limits(generation: int) -> None:
    raw = _damaged(generation)
    factory = pparse.default_registry().parser(MODULE)

    def parse(data: bytes, **options: Any) -> Any:
        root = factory(recover=True, **options)(bytes_extraction(data, "a.rar"), "rar").new_result_root()
        root.load()
        return root

    # Nothing valid within the limit: the original error.
    with pytest.raises(pparse.UnsupportedFormatException, match="header crc"):
        parse(raw, recover_max=64)
    # Damage in the last header: no valid header follows. The parse waits for more data (a source
    # that is known to have ended gets the header error instead); the listing so far is kept.
    last = bytearray(fx.stored([("a", b"1"), ("b", b"2")], generation, end=b""))
    last[last.rindex(b"b")] ^= 1
    with pytest.raises(pparse.EndOfDataException):
        parse(bytes(last))
    v = Rar(recover=True).from_bytesio(io.BytesIO(bytes(last)), "a.rar")
    assert [f["name"] for f in v.files()] == ["a"] and v.status()["truncated"] and v.status()["recovered"] == []
    # Every prefix either waits for more data or parses; none fails in another way.
    at = raw.index(bytes([b"models/weights.bin"[0] ^ 1]) + b"odels/weights.bin")
    for cut in range(at, len(raw), 97):
        try:
            parse(raw[:cut])
        except (pparse.EndOfDataException, pparse.UnsupportedFormatException) as e:
            assert not isinstance(e, pparse.UnsupportedFormatException) or "header crc" in str(e), cut


def test_recover_does_not_trust_a_lone_crc_match() -> None:
    # A stored member holds a whole file header of its own (CRC valid) that nothing valid follows.
    inner = fx.file4("ghost", b"") + b"junk that is not a header...."
    raw = bytearray(fx.rar4([fx.file4("first", b"1"), fx.file4("holder", inner), fx.file4("after", b"3")]))
    raw[raw.index(b"holder")] ^= 1
    v = Rar(recover=True).from_bytesio(io.BytesIO(bytes(raw)), "a.rar")
    assert [f["name"] for f in v.files()] == ["first", "after"]


def test_recover_breaks_a_solid_run() -> None:
    raw = bytearray(
        fx.rar5(
            [
                fx.file5("a", b"\x01" * 9, method=3, size=50, crc=1),
                fx.file5("b", b"\x02" * 9, method=3, size=50, crc=2, solid=True),
                fx.file5("c", b"\x03" * 9, method=3, size=50, crc=3, solid=True),
                fx.file5("d", b"\x04" * 9, method=3, size=50, crc=4),
            ]
        )
    )
    at = raw.index(b"\x02" * 9) - 1
    assert raw[at:at + 1] == b"b"
    raw[at] ^= 1
    v = Rar(recover=True).from_bytesio(io.BytesIO(bytes(raw)), "a.rar")
    assert [(f["name"], f["status"]) for f in v.files()] == [("a", "ok"), ("c", "unsupported"), ("d", "ok")]
    assert [r["supported"] for r in v.runs()] == [True, "unsupported: solid file after a skipped header", True]


def test_bad_sizes_and_overlong_fields() -> None:
    with pytest.raises(pparse.UnsupportedFormatException):
        meta.read_vint(b"\x80" * 11, 0)
    assert meta.read_vint(b"\x80\x80", 0) is None and meta.read_vint(b"\xff\x01", 0) == (255, 2)
    with pytest.raises(pparse.UnsupportedFormatException):
        meta.frame5(b"\0\0\0\0\x80\x80\x80\x01")  # a 4-byte header size
    with pytest.raises(pparse.UnsupportedFormatException):
        meta.frame5(b"\0\0\0\0\x00")  # size 0
    with pytest.raises(pparse.UnsupportedFormatException):
        meta.frame4(struct.pack("<HBHH", 0, 0x74, 0, 6))
    # A name longer than its header, with a correct CRC.
    body = fx.vint(0) + fx.vint(0) + fx.vint(0) + fx.vint(0) + fx.vint(1) + fx.vint(200) + b"short"
    for raw in (fx.rar5([fx.block5(2, 0, body)]), fx.rar5([fx.block5(2, 1, fx.vint(0))])):
        v = view(raw)
        assert isinstance(v.errors[0], pparse.UnsupportedFormatException) and "too short" in str(v.errors[0])
    v = view(fx.rar4([fx.block4(0x74, 0x8000, b"\0" * 10)]))
    assert isinstance(v.errors[0], pparse.UnsupportedFormatException)


@pytest.mark.parametrize("generation", GENERATIONS)
def test_a_declared_size_far_beyond_the_data_costs_nothing(generation: int) -> None:
    kw: Dict[str, Any] = {"data_size": 1 << 50} if generation == 5 else {"data_size": 1 << 40, "large": True}
    raw = pack(generation, [make_file(generation, "a", b"1"), make_file(generation, "huge", b"abc", **kw)], end=b"")
    v = view(raw)
    assert isinstance(v.errors[0], pparse.EndOfDataException) and v.read("a") == b"1"
    huge = v.file("huge")
    assert huge["status"] == "partial" and huge["known_packed"] == 3 and huge["packed_size"] >= 1 << 40
    assert bytes(v.open("huge").peek(10)) == b"abc" and v.status()["truncated"]


def test_not_rar() -> None:
    for raw in (b"PK\x03\x04" + bytes(100), b"Rar!\x1a\x07\x05\x00" + bytes(40), b"x" * 5000):
        v = view(raw)
        assert isinstance(v.errors[0], pparse.UnsupportedFormatException) and "no rar signature" in str(v.errors[0])


# ----- self-extractors -----


@pytest.mark.parametrize("generation", GENERATIONS)
def test_signature_behind_a_stub(generation: int) -> None:
    # The stub itself contains the signature bytes, followed by something that is not a header.
    stub = b"MZ" + bytes(300) + (fx.SIG5 if generation == 5 else fx.SIG4) + b"\xff" * 40 + bytes(700)
    raw = fx.stored(fx.SAMPLE_FILES, generation, sfx=stub)
    v = view(raw, tolerant=False)
    assert v._root()["sfx_offset"] == len(stub) and v.read("readme.txt") == b"hello rar\n"
    assert v.file("readme.txt")["header_offset"] > len(stub)
    match = probe(ProbeInput("setup.exe", "setup.exe", len(raw), raw[:4096]))
    assert match is not None and match.rank == Rank.MAGIC
    factory = pparse.default_registry().parser(MODULE)
    ex = bytes_extraction(raw, "setup.exe")
    with pytest.raises(pparse.UnsupportedFormatException):
        factory(max_sfx=100)(ex, "rar").new_result_root().load()


# ----- encrypted headers -----


def test_encrypted_headers_are_reported() -> None:
    raw5 = fx.SIG5 + fx.crypt_header5() + bytes(range(64))
    v = view(raw5)
    assert isinstance(v.errors[0], pparse.UnsupportedFormatException) and "encrypted rar headers" in str(v.errors[0])
    s = v.status()
    assert s["headers_encrypted"] and not s["complete"] and v.files() == []
    assert v._root()["header_encryption"] == {"cipher": "aes-256-cbc", "kdf_count": 15, "password_check": True}
    raw4 = fx.SIG4 + fx.main4(encrypted=True) + bytes(range(64))
    v = view(raw4)
    assert "encrypted rar headers" in str(v.errors[0]) and v.status()["headers_encrypted"]
    assert v.status()["main"] is not None


# ----- truncation and resume -----


@pytest.mark.parametrize("generation", GENERATIONS)
def test_truncation_at_every_byte_gives_only_end_of_data_and_a_prefix(generation: int) -> None:
    full = mixed(generation)
    _, full_root = walk(full)
    names = [n._value["name"] for n in full_root._value["entries"]]
    ends = [n._value["data_offset"] + n._value["packed_size"] for n in full_root._value["entries"]]
    for cut in range(len(full)):
        ex = bytes_extraction(full[:cut], "a.rar")
        root = pparse.default_registry().parser(MODULE)()(ex, "rar").new_result_root()
        with pytest.raises(pparse.EndOfDataException) as caught:
            root.load()
        assert "Not enough data" in str(caught.value), cut
        entries = [n._value for n in root._value.get("entries", []) if "name" in n._value]
        assert [e["name"] for e in entries] == names[: len(entries)], cut
        for e, end in zip(entries, ends):
            whole = end <= cut
            assert (e["status"] != "partial") == whole, (cut, e["name"])
            assert e["known_packed"] == (e["packed_size"] if whole else cut - e["data_offset"]), (cut, e["name"])
            if not whole and e["data_child"] is not None:  # the readable prefix is exact
                child = ex.children()[e["data_child"]]
                assert bytes(child.open().peek(e["packed_size"])) == full[e["data_offset"] : cut], cut
        assert root._value.get("end") is None


@pytest.mark.parametrize("generation", GENERATIONS)
def test_a_missing_end_header_is_not_yet(generation: int) -> None:
    v = view(pack(generation, [make_file(generation, "a", b"1")], end=b""))
    assert isinstance(v.errors[0], pparse.EndOfDataException) and not v.status()["complete"]
    assert v.read("a") == b"1" and v.file("a")["status"] == "ok"


@pytest.mark.parametrize("generation", GENERATIONS)
def test_resume_after_append_in_memory(generation: int) -> None:
    from load_harness import growing_extraction, snapshot

    full = mixed(generation)
    _, reference = walk(full)
    for cut in range(0, len(full), 7):
        buf, ex = growing_extraction(full, cut, "a.rar")
        root = pparse.default_registry().parser(MODULE)()(ex, "rar").new_result_root()
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        buf.seek(0, io.SEEK_END)
        buf.write(full[cut:])
        root.load()
        assert snapshot(root) == snapshot(reference), cut
        assert [c.open().length() for c in ex.children()] == [c.open().length() for c in reference.ctx().parser().source().children()]


@pytest.mark.parametrize("generation", GENERATIONS)
def test_resume_through_xml(generation: int, tmp_path: Path) -> None:
    full = mixed(generation)
    path = tmp_path / "a.rar"
    _, reference = walk(full)
    for cut in list(range(3, len(full), 211)) + [len(full) - 1]:
        path.write_bytes(full[:cut])
        data = pparse.FileData(path=str(path))
        ex = pparse.BytesExtraction(name="a.rar", reader=pparse.Range(data.open(), data.length))
        root = pparse.default_registry().parser(MODULE)()(ex, "rar").new_result_root()
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        state = pparse.save_xml_string(ex, fidelity="resume")
        path.write_bytes(full)
        resumed = pparse.load_xml(state.encode(), allow_append=True)
        r = resumed.results()["rar"]
        r.load()
        assert r._value["end"] is not None, cut
        got = [(n._value["name"], n._value["status"], n._value["known_packed"]) for n in r._value["entries"]]
        assert got == [(n._value["name"], n._value["status"], n._value["known_packed"]) for n in reference._value["entries"]], cut
        b = next(n._value for n in r._value["entries"] if n._value["name"] == "dir/b.bin")
        assert bytes(resumed.children()[b["data_child"]].open().peek(len(BIG))) == BIG, cut


def test_no_member_data_is_read_while_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = fx.rar5([fx.file5("big", bytes(2_000_000)), fx.file5("next", b"n")])
    ex = bytes_extraction(raw, "a.rar")
    seen: list = []
    data = ex.data()
    real = data.peek
    monkeypatch.setattr(data, "peek", lambda cursor, n: (seen.append(n), real(cursor, n))[1])
    rar_root(ex)
    assert max(seen) <= 4096, max(seen)  # headers and the last data byte only


# ----- probe, registry, container, scanner, CLI -----


def test_probe() -> None:
    def p(name: str, raw: bytes) -> Any:
        return probe(ProbeInput(name, name, len(raw), raw[:4096]))

    for generation in (5, 4):
        raw = fx.stored(fx.SAMPLE_FILES, generation)
        assert p("a.rar", raw).rank == Rank.STRUCTURE and p("a.bin", raw).rank == Rank.STRUCTURE
        sig = len(fx.SIG5 if generation == 5 else fx.SIG4)
        assert p("a.rar", raw[:sig]).rank == Rank.MAGIC
        at = sig + {5: 6, 4: 8}[generation]  # a content byte of the main header
        damaged = raw[:at] + b"\xff" + raw[at + 1 :]
        assert p("a.rar", damaged) is None  # a signature followed by something that is not a header
    assert p("a.rar", b"not a rar" * 100) is None and p("a.rar", b"") is None


def test_extension_and_magic_matchers() -> None:
    parser = pparse.default_registry().parser(MODULE)()
    for name in ("a.rar", "A.RAR", "a.part01.rar", "a.r00", "a.s12"):
        assert parser.match_extension(name), name
    for name in ("a.tar", "a.rarx", "a.r0", ""):
        assert not parser.match_extension(name), name


@pytest.mark.parametrize("generation", GENERATIONS)
def test_container_lists_readable_files_and_checks_the_crc(generation: int) -> None:
    ex = bytes_extraction(mixed(generation), "a.rar")
    container = RarContainer()
    entries = list(container.entries(ex))
    assert [(e.name, e.path, e.size) for e in entries] == [
        ("a.txt", "a.rar/a.txt", 300), ("b.bin", "a.rar/dir/b.bin", len(BIG)), ("c1.lz", "a.rar/c1.lz", 4000),
        ("c2.lz", "a.rar/c2.lz", 3000), ("c3.lz", "a.rar/c3.lz", 500), ("z.txt", "a.rar/z.txt", 5),
    ]  # fmt: skip
    assert container.read(ex, entries[1], 1 << 20) == BIG
    assert container.open_entry(ex, entries[-1]).open().read(5) == b"omega"
    with pytest.raises(pparse.UnsupportedFormatException, match="corrupt rar"):
        container.read(ex, entries[2], 1 << 20)  # not real packed data
    assert container.sample(ex, entries[0]).head[:6] == b"alpha "
    with pytest.raises(ValueError):
        container.read(ex, entries[1], 10)
    bad = pack(generation, [make_file(generation, "a", b"data", crc=123)])
    ex = bytes_extraction(bad, "a.rar")
    with pytest.raises(pparse.UnsupportedFormatException, match="crc mismatch"):
        container.read(ex, next(iter(container.entries(ex))), 100)
    with pytest.raises(pparse.UnsupportedFormatException, match="crc mismatch"):
        view(bad).read("a")


@pytest.mark.parametrize("generation", GENERATIONS)
def test_scanner_recurses_into_stored_members(generation: int, tmp_path: Path) -> None:
    import json

    from fixtures_tar import tar_bytes
    from pparse_fixtures import unwrap

    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    inner = tar_bytes([{"path": "data/d.json", "data": json.dumps({"k": [1, 2]}).encode()}], "ustar")
    raw = pack(
        generation,
        [make_file(generation, "bundle.tar", inner), make_file(generation, "c.json", b'{"c": 3}'),
         make_file(generation, "packed.json", b"\x01\x02", method=3, size=9, crc=1)],
    )  # fmt: skip
    (tmp_path / "models.rar").write_bytes(raw)
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    names = list(result.extractions)
    assert any(p.endswith("bundle.tar/data/d.json") for p in names), names
    inner_json = next(result.extractions[p] for p in names if p.endswith("data/d.json"))
    assert unwrap(inner_json.results()["json"]) == {"k": [1, 2]}
    assert unwrap(next(result.extractions[p] for p in names if p.endswith("c.json")).results()["json"]) == {"c": 3}
    assert not any(p.endswith("packed.json") for p in names)


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    import argparse

    from thirdparty.pparse.cli.pparse_rar import register_pparse_rar

    path = tmp_path / "a.rar"
    path.write_bytes(mixed(5))
    parser = argparse.ArgumentParser(prog="pparse")
    parser.add_argument("-v", "--verbose", action="count", default=0)
    parser.add_argument("--log-level", action="append", default=[])
    register_pparse_rar(parser.add_subparsers(dest="pparse_command", required=True))

    def run(*argv: str) -> str:
        args = parser.parse_args(list(argv))
        args.func(args)
        return capsys.readouterr().out

    assert run("rar", "list", str(path)).split() == ["a.txt", "dir", "dir/b.bin", "c1.lz", "c2.lz", "c3.lz", "secret", "empty", "z.txt"]
    long = run("rar", "list", str(path), "--long", "--all", "--runs")
    assert "service" in long and "CMT" in long and "encrypted" in long and "run 0: rar5 files=2 solid=True decodable" in long
    out = tmp_path / "b.bin"
    run("rar", "cat", str(path), "dir/b.bin", "-o", str(out))
    assert out.read_bytes() == BIG
    text = run("rar", "view", str(path), "--print")
    assert "Parsing rar from:" in text and "z.txt" in text
    state = tmp_path / "state.xml"
    run("rar", "view", str(path), "--save-xml", str(state))
    assert pparse.load_xml(str(state)).results()["rar"]._value["format"] == 5


# ----- XML and audit -----


@pytest.mark.parametrize("generation", GENERATIONS)
@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_round_trip_and_audit(generation: int, fidelity: str) -> None:
    ex, root = walk(mixed(generation))
    first, imported, second = roundtrip(ex, fidelity=fidelity)
    assert first == second
    assert {k: deep(v) for k, v in imported.results().items()} == {k: deep(v) for k, v in ex.results().items()}
    report = audit(ex)
    assert report.ok, str(report)
    assert len(imported.children()) == len(ex.children()) and imported.children()[0].open().peek(9) == b"a comment"


# ----- rules of the task -----


def test_stdlib_only_and_no_function_calls_itself() -> None:
    root = Path(pparse.__file__).parent.parent
    files = [*(root / "lazy" / "rar").glob("*.py"), root / "view" / "rar.py", root / "cli" / "pparse_rar.py"]
    files.append(Path(__file__).parent / "fixtures_rar.py")
    allowed = {"__future__", "calendar", "logging", "os", "re", "struct", "sys", "typing", "zlib", "thirdparty"}
    for path in files:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert {a.name.split(".")[0] for a in node.names} <= allowed, path
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] in allowed, (path, node.module)
            elif isinstance(node, ast.FunctionDef):
                calls = {n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
                calls |= {
                    n.func.attr
                    for n in ast.walk(node)
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and isinstance(n.func.value, ast.Name) and n.func.value.id in ("self", "cls")
                }  # fmt: skip
                assert node.name not in calls, (path, node.name)


# ----- multi-volume sets -----

SCHEMES = [
    pytest.param(5, True, id="rar5-part"), pytest.param(5, False, id="rar5-r00"),
    pytest.param(4, True, id="rar4-part"), pytest.param(4, False, id="rar4-r00"),
]  # fmt: skip
VOLUME_DATA = dict(fx.VOLUME_FILES)


def write_set(directory: Path, generation: int = 5, new_naming: bool = True, skip: Any = (), **kw: Any) -> List[str]:
    """Write a 4-volume set (1000 data bytes a volume); returns the paths in volume order."""
    paths = []
    for i, (name, raw) in enumerate(fx.volume_set(fx.VOLUME_FILES, 1000, generation, new_naming, **kw).items()):
        if i + 1 not in skip:
            (directory / name).write_bytes(raw)
            paths.append(str(directory / name))
    return paths


def test_volume_names() -> None:
    from thirdparty.pparse.lazy.rar.volumes import volume_key, volume_sets

    assert volume_key("a.part1.rar") == ("a", "new", 1) and volume_key("a.PART012.RAR") == ("a", "new", 12)
    assert volume_key("a.rar") == ("a", "old", 1) and volume_key("a.r00") == ("a", "old", 2)
    assert volume_key("a.r99") == ("a", "old", 101) and volume_key("a.s00") == ("a", "old", 102)
    assert volume_key("a.part0.rar") is None and volume_key("a.zip") is None and volume_key("a.q00") is None
    names = ["b.rar", "a.part1.rar", "a.part3.rar", "a.part2.rar", "c.rar", "c.r00", "c.r02", "d.part2.rar", "x.txt"]
    assert volume_sets(names) == [
        {"first": "a.part1.rar", "members": {2: "a.part2.rar", 3: "a.part3.rar"}, "missing": []},
        {"first": "c.rar", "members": {2: "c.r00"}, "missing": [3]},
    ]


@pytest.mark.parametrize("generation,new_naming", SCHEMES)
def test_complete_volume_set(generation: int, new_naming: bool, tmp_path: Path) -> None:
    paths = write_set(tmp_path, generation, new_naming)
    v = Rar(tolerant=False).open_fpath(paths[0])  # the other volumes are found beside it
    assert v.complete and v.status()["complete"] and v.status()["volumes"] == paths
    assert [(f["name"], f["status"], f["size"], len(f["pieces"])) for f in v.files()] == [
        ("first.txt", "ok", 220, 1), ("big.bin", "ok", 2304, 3), ("small.txt", "ok", 5, 1), ("tail.bin", "ok", 768, 2),
    ]  # fmt: skip
    for name, data in VOLUME_DATA.items():
        assert v.read(name) == data
        assert v.file(name)["crc"] == zlib.crc32(data) and v.file(name)["packed_size"] == len(data)
    assert [p["volume"] for p in v.file("big.bin")["pieces"]] == [0, 1, 2]
    assert v.open("small.txt").read(5) == b"small"  # in one piece, in the third volume
    with pytest.raises(ValueError, match="3 piece"):
        v.open("big.bin")
    assert [(x["volume_number"], x["complete"], x["more_volumes"]) for x in v.volumes()] == [
        (0, True, True), (0 if generation == 4 else 1, True, True), (0 if generation == 4 else 2, True, True),
        (0 if generation == 4 else 3, True, False),
    ]  # fmt: skip
    # The pieces keep the status "split" in their own volume.
    assert [e["status"] for e in v.entries()] == ["ok", "split"]
    # Given in any order, and without looking at the directory.
    again = Rar(tolerant=False).open_volumes([paths[2], paths[0], paths[3], paths[1]])
    assert again.read("big.bin") == VOLUME_DATA["big.bin"] and again.status()["complete"]
    alone = Rar().open_fpath(paths[0], volumes=False)
    assert [f["status"] for f in alone.files()] == ["ok", "missing"] and alone.status()["missing_volumes"] == [2]


@pytest.mark.parametrize("generation", GENERATIONS)
def test_a_later_volume_on_its_own_is_a_headers_only_look(generation: int, tmp_path: Path) -> None:
    paths = write_set(tmp_path, generation)
    v = Rar(tolerant=False).open_fpath(paths[2])
    assert [(f["name"], f["status"], f["reason"]) for f in v.files()] == [
        ("big.bin", "missing", "starts in an earlier volume"),
        ("small.txt", "ok", None),
        ("tail.bin", "missing", "continues in a volume that is not here"),
    ]
    assert v.read("small.txt") == b"small" and not v.status()["complete"] and v.status()["missing"] == ["big.bin", "tail.bin"]
    with pytest.raises(ValueError):
        v.read("big.bin")
    assert v.status()["main"]["volume"] is True


@pytest.mark.parametrize("generation", GENERATIONS)
def test_missing_middle_volume(generation: int, tmp_path: Path) -> None:
    paths = write_set(tmp_path, generation, skip={3})
    v = Rar().open_fpath(paths[0])
    s = v.status()
    assert s["volumes"] == paths[:2] and s["missing_volumes"] == [3] and not s["complete"]
    assert [(f["name"], f["status"]) for f in v.files()] == [("first.txt", "ok"), ("big.bin", "missing")]
    assert v.read("first.txt") == VOLUME_DATA["first.txt"]
    with pytest.raises(ValueError):
        v.read("big.bin")


@pytest.mark.parametrize("generation", GENERATIONS)
def test_short_last_volume(generation: int, tmp_path: Path) -> None:
    paths = write_set(tmp_path, generation)
    whole = Path(paths[3]).read_bytes()
    Path(paths[3]).write_bytes(whole[:-150])
    v = Rar().open_fpath(paths[0])
    assert len(v.errors) == 1 and isinstance(v.errors[0], pparse.EndOfDataException)
    s = v.status()
    assert not s["complete"] and s["truncated"] and s["partial"] == ["tail.bin"]
    assert v.read("big.bin") == VOLUME_DATA["big.bin"] and v.read("small.txt") == b"small"
    tail = v.file("tail.bin")
    assert tail["known_packed"] < tail["packed_size"] == 768
    assert VOLUME_DATA["tail.bin"].startswith(v.read("tail.bin")) and len(v.read("tail.bin")) == tail["known_packed"]


@pytest.mark.parametrize("generation,new_naming", SCHEMES)
def test_scanner_forms_the_volume_claim(generation: int, new_naming: bool, tmp_path: Path) -> None:
    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    paths = write_set(tmp_path, generation, new_naming)
    (tmp_path / "other.rar").write_bytes(fx.stored([("k.json", b'{"k": 1}')], generation))
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    assert len(result.groups) == 1
    group = next(iter(result.groups.values()))
    assert group.claim.parser == MODULE and group.claim.anchor.endswith(Path(paths[0]).name)
    assert sorted(group.claim.members) == ["vol2", "vol3", "vol4"] and group.result["status"] == "matched"
    files = {f["name"]: f for _volumes, f in logical_files(group.extraction)}
    assert {name: f["status"] for name, f in files.items()} == {name: "ok" for name in VOLUME_DATA}
    # The archive that is not part of the set is scanned as usual.
    assert any(p.endswith("other.rar/k.json") for p in result.extractions), list(result.extractions)


def test_scanner_claim_with_a_gap_names_the_missing_volume(tmp_path: Path) -> None:
    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    write_set(tmp_path, 5, skip={3})
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    group = next(iter(result.groups.values()))
    assert sorted(group.claim.members) == ["vol2"] and dict(group.claim.options) == {"missing_volumes": [3]}
    assert group.extraction.results()["rar"]._value["missing_volumes"] == [3]


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_volume_set_scan_round_trips_through_xml(fidelity: str, tmp_path: Path) -> None:
    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    write_set(tmp_path, 5)
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    first = pparse.save_xml_string(result.root, fidelity=fidelity)
    imported = pparse.load_xml(first.encode())
    assert pparse.save_xml_string(imported, fidelity=fidelity) == first
    groups = [c for c in imported.children() if isinstance(c, pparse.GroupExtraction)]
    assert len(groups) == 1
    got = {f["name"]: (f["status"], len(f["pieces"])) for _volumes, f in logical_files(groups[0])}
    assert got == {"first.txt": ("ok", 1), "big.bin": ("ok", 3), "small.txt": ("ok", 1), "tail.bin": ("ok", 2)}


def test_cli_with_volumes(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    import argparse

    from thirdparty.pparse.cli.pparse_rar import register_pparse_rar

    paths = write_set(tmp_path, 4, new_naming=False)
    parser = argparse.ArgumentParser(prog="pparse")
    parser.add_argument("-v", "--verbose", action="count", default=0)
    parser.add_argument("--log-level", action="append", default=[])
    register_pparse_rar(parser.add_subparsers(dest="pparse_command", required=True))

    def run(*argv: str) -> Any:
        args = parser.parse_args(list(argv))
        args.func(args)
        return capsys.readouterr()

    assert run("rar", "list", paths[0]).out.split() == ["first.txt", "big.bin", "small.txt", "tail.bin"]
    single = run("rar", "list", paths[0], "--single", "--long")
    assert "missing" in single.out and "missing_volumes=[2]" in single.err
    out = tmp_path / "big.out"
    run("rar", "cat", paths[0], "big.bin", "-o", str(out))
    assert out.read_bytes() == VOLUME_DATA["big.bin"]
    run("rar", "cat", paths[1], "tail.bin", "--volumes", paths[2], paths[3], "-o", str(out))  # a set starting later
    assert out.read_bytes() == VOLUME_DATA["tail.bin"]


@pytest.mark.parametrize("generation", GENERATIONS)
def test_unloading_and_parsing_again_changes_nothing(generation: int) -> None:
    """The scanner unloads nodes to bound memory: a second parse of an entry reuses its data child and its run."""
    ex, root = walk(mixed(generation))
    before = (deep(root), len(ex.children()), [dict(r) for r in root._value["runs"]])
    for node in root._value["entries"]:
        assert node.can_reparse()
        node.unload()
    v = Rar(ex)
    assert v.read("dir/b.bin") == BIG and v.file("c2.lz")["offset_in_run"] == 4000
    assert (deep(root), len(ex.children()), [dict(r) for r in root._value["runs"]]) == before
