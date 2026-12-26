"""RAR decoders (TASK-1 phases 6-7): RAR5, RAR 2.9/3.x LZ and PPMd, read through the ``rar-run`` codec.

Packed data comes from the test encoders in ``fixtures_rar_pack.py``. Encoder and decoder were
written from the same notes, so agreement between them alone could hide a shared misreading:
at development time the same archives were also unpacked with ``unar`` (see TASK-1), and the
pinned digests below (``UNAR_SHA1``) are the output ``unar`` gave.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

import fixtures_rar as fx
import fixtures_rar_pack as pk
import pytest
from pparse_fixtures import bytes_extraction, roundtrip, unwrap

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.rar.container import RarContainer
from thirdparty.pparse.codecs.rar import ppmd7, rar3, rar5
from thirdparty.pparse.lib.codecs import codec as get_codec
from thirdparty.pparse.view.rar import Rar

GENERATIONS = [pytest.param(5, id="rar5"), pytest.param(4, id="rar4")]


def _noise(seed: int, n: int) -> bytes:
    rnd = random.Random(seed)
    return bytes(rnd.randrange(256) for _ in range(n))


TEXT = (b"The quick brown fox jumps over the lazy dog. " * 40 + _noise(7, 300)) * 3
BINARY = _noise(8, 2000) + bytes(5000) + bytes(range(256)) * 9
FAR = _noise(9, 300) + _noise(10, 300_000) + _noise(9, 300) * 2  # matches 300,300 bytes back
PARTS = [TEXT[:900], TEXT[300:1500], BINARY[:3000]]


def member(generation: int, name: str, plain: bytes, packed: bytes, **kw: Any) -> bytes:
    """A compressed member: ``packed`` is its data area, ``plain`` what it decodes to."""
    kw.setdefault("crc", zlib.crc32(plain))
    if generation == 5:
        return fx.file5(name, packed, method=3, size=len(plain), dict_exp=3, **kw)
    return fx.file4(name, packed, method=3, size=len(plain), dict_bits=5, **kw)


def pack(generation: int, plain: bytes, state: Any = None, **kw: Any) -> bytes:
    return (pk.pack5 if generation == 5 else pk.pack3)(pk.tokens(plain), state, **kw)


def archive(generation: int, blocks: List[bytes]) -> bytes:
    return (fx.rar5 if generation == 5 else fx.rar4)(blocks)


def view(raw: bytes) -> Rar:
    return Rar(tolerant=False).from_bytesio(io.BytesIO(raw), "a.rar")


def solid(generation: int) -> Tuple[bytes, Dict[str, bytes]]:
    state = pk.Lz()
    blocks = [member(generation, f"s{i}", d, pack(generation, d, state), solid=i > 0) for i, d in enumerate(PARTS)]
    return archive(generation, blocks), {f"s{i}": d for i, d in enumerate(PARTS)}


# ----- decoding -----


@pytest.mark.parametrize("generation", GENERATIONS)
def test_compressed_members_read_back(generation: int) -> None:
    many = {"blocks": 3} if generation == 5 else {"tables": 3}
    raw = archive(
        generation,
        [
            member(generation, "t.txt", TEXT, pack(generation, TEXT)),
            member(generation, "b.bin", BINARY, pack(generation, BINARY, **many)),
            (fx.file5 if generation == 5 else fx.file4)("plain", b"stored"),
            member(generation, "far", FAR, pack(generation, FAR)),
        ],
    )  # fmt: skip
    v = view(raw)
    assert [(f["name"], f["status"], f["method"]) for f in v.files()] == [
        ("t.txt", "ok", 3), ("b.bin", "ok", 3), ("plain", "ok", 0), ("far", "ok", 3),
    ]  # fmt: skip
    assert v.read("t.txt") == TEXT and v.read("b.bin") == BINARY and v.read("far") == FAR and v.read("plain") == b"stored"
    assert v.file("t.txt")["packed_size"] < len(TEXT) // 4
    # Each non-solid file is a run of its own.
    assert [(r["entries"], r["solid"], r["supported"]) for r in v.runs()] == [([0], False, True), ([1], False, True), ([3], False, True)]
    reader = v.open("b.bin")
    reader.seek(2000)
    assert bytes(reader.peek(5000)) == bytes(5000)


@pytest.mark.parametrize("generation", GENERATIONS)
def test_solid_chain(generation: int) -> None:
    raw, want = solid(generation)
    v = view(raw)
    run = v.runs()[0]
    assert len(v.runs()) == 1 and run["entries"] == [0, 1, 2] and run["solid"] and run["supported"] is True
    assert run["offsets"] == [0, 900, 2100] and run["unpacked"] == 5100
    assert [f["offset_in_run"] for f in v.files()] == [0, 900, 2100]
    # The last file alone: the whole run is decoded once, and the other members reuse it.
    assert v.read("s2") == want["s2"]
    names = [c.name() for c in v._extraction.children()]
    assert "a.rar#run0+3.packed" in names
    before = len(v._extraction.children())
    assert v.read("s0") == want["s0"] and v.read("s1") == want["s1"]
    assert len(v._extraction.children()) == before
    packed = next(c for c in v._extraction.children() if c.name() == "a.rar#run0+3.packed")
    assert isinstance(packed.provenance(), pparse.Spliced) and packed.open().length() == sum(s for _o, s in run["packed"])
    (decoded,) = [c for c in packed.children() if c.name() == "a.rar#run0+3"]
    assert isinstance(decoded.provenance(), pparse.Derived) and decoded.provenance().recipe == "rar-run"
    assert bytes(decoded.open().peek(5100)) == b"".join(PARTS)
    assert sorted(c.name() for c in decoded.children()) == ["a.rar/s0", "a.rar/s1", "a.rar/s2"]


def test_rar5_tables_kept_across_blocks_and_delta_filter() -> None:
    wave = bytes((i * 7 + (i % 3) * 50) & 255 for i in range(3000))
    enc = pk.delta_encode(wave, 3)
    assert rar5.delta_filter(enc, 3) == wave
    raw = fx.rar5(
        [
            member(5, "far", FAR, pk.pack5(pk.tokens(FAR), blocks=4, reuse_tables=True)),
            member(5, "wave", wave, pk.pack5([("filter", 0, len(enc), rar5.FILTER_DELTA, 3), *pk.tokens(enc)])),
            member(5, "empty", b"", pk.pack5([])),
        ]
    )
    v = view(raw)
    assert v.read("far") == FAR and v.read("wave") == wave
    assert v.file("empty")["status"] == "empty"


# The x86 filters have no encoder here: the expected bytes are what ``unar`` unpacked from
# these very archives at development time (TASK-1).
E8_PLAIN = b"".join(b"\xe8" + (n * 37 % 2500).to_bytes(4, "little") + b"code!" for n in range(250)) + b"\xe9\x10\x00\x00\x00tail"
UNAR_SHA1 = {
    rar5.FILTER_E8: "d6b37fdeae2fd1099e580adddcb1797f5e235a15",
    rar5.FILTER_E8E9: "9d0b33e2dea68e2c67699e11ad43bd644e5fd11d",
}


@pytest.mark.parametrize("kind", [rar5.FILTER_E8, rar5.FILTER_E8E9])
def test_rar5_x86_filter_matches_the_reference_output(kind: int) -> None:
    packed = pk.pack5([("filter", 0, len(E8_PLAIN), kind, 0), *pk.tokens(E8_PLAIN)])
    raw = fx.rar5([fx.file5("x86", packed, method=3, size=len(E8_PLAIN), dict_exp=3, crc=None)])
    out = view(raw).read("x86")
    assert len(out) == len(E8_PLAIN) and out != E8_PLAIN
    assert hashlib.sha1(out).hexdigest() == UNAR_SHA1[kind]


def test_rar3_keep_lengths_and_short_matches() -> None:
    short = b"ab" * 3 + _noise(3, 50) + b"abab" + _noise(4, 200)
    toks = [*pk.tokens(short[:56]), ("match", 2, 56), ("match", 2, 2), *pk.tokens(short[60:], min_match=300)]
    raw = fx.rar4(
        [
            member(4, "k.bin", BINARY, pk.pack3(pk.tokens(BINARY), tables=3, keep_lengths=True)),
            member(4, "short", short, pk.pack3(toks)),
        ]
    )
    v = view(raw)
    assert v.read("k.bin") == BINARY and v.read("short") == short


def test_rar3_ppmd() -> None:
    text = TEXT[:3000] + b"\x02\x02 escape bytes \x02" + TEXT[:500]
    items = [*(("lit", b) for b in text[:2000]), ("match", 40, 100), ("run", 9), *(("lit", b) for b in text[2000:])]
    plain = bytearray(text[:2000])
    for _ in range(40):
        plain.append(plain[-100])
    plain += plain[-1:] * 9 + text[2000:]
    block, _model = pk.pack3_ppmd([("lit", b) for b in TEXT[:1500]], end="table")
    raw = fx.rar4(
        [
            member(4, "p.txt", bytes(plain), pk.pack3_ppmd(items)[0]),
            member(4, "q.txt", text, pk.pack3_ppmd([("lit", b) for b in text], order=12, escape=0x41)[0]),
            member(4, "mixed", TEXT[:1500] + BINARY[:4000], block + pk.pack3(pk.tokens(BINARY[:4000]))),
        ]
    )
    v = view(raw)
    assert v.read("p.txt") == bytes(plain) and v.read("q.txt") == text
    assert v.read("mixed") == TEXT[:1500] + BINARY[:4000]  # a PPMd block, then an LZ table


def test_ppmd_model_restarts_when_its_memory_is_full(monkeypatch: pytest.MonkeyPatch) -> None:
    rnd = random.Random(11)
    words = [bytes(rnd.randrange(97, 123) for _ in range(rnd.randrange(2, 9))) for _ in range(2000)]
    plain = b" ".join(rnd.choice(words) for _ in range(9000)) + _noise(12, 40_000)
    packed, _model = pk.pack3_ppmd([("lit", b) for b in plain], order=16, memory_mb=1)
    restarts = [0]
    original = ppmd7.Ppmd7._restart_model

    def counted(self: Any) -> None:
        restarts[0] += 1
        original(self)

    monkeypatch.setattr(ppmd7.Ppmd7, "_restart_model", counted)
    assert view(fx.rar4([member(4, "big", plain, packed)])).read("big") == plain
    assert restarts[0] >= 2  # the first is the start of the model


# ----- the codec: streaming, limits, damage -----


def _params(version: int, plain: int, packed: int, **kw: Any) -> Dict[str, Any]:
    return {"version": version, "files": [{"pack": packed, "size": plain}], "dict": 1 << 20, **kw}


@pytest.mark.parametrize("version", [5, 3, "ppmd"])
def test_codec_streams_in_small_pieces(version: Any) -> None:
    plain = TEXT + BINARY
    if version == "ppmd":
        plain = TEXT[:4000]
        packed, version = pk.pack3_ppmd([("lit", b) for b in plain])[0], 3
    else:
        packed = (pk.pack5 if version == 5 else pk.pack3)(pk.tokens(plain))
    codec = get_codec("rar-run")
    assert codec.streamable and codec.parametric
    params = _params(version, len(plain), len(packed))
    assert codec.decompress(packed, params) == plain
    for step, limit in ((1, 7), (13, 100), (4096, 1 << 20)):
        dec = codec.new_decoder(params)
        out = bytearray()
        at = 0
        for _guard in range(10 * len(plain) + 10 * len(packed) + 100):
            if dec.eof:
                break
            if dec.needs_input:
                assert at < len(packed), "the decoder asks for input past the end"
                piece = dec.decompress(packed[at : at + step], limit)
                at += step
            else:
                piece = dec.decompress(b"", limit)
            assert len(piece) <= limit
            out += piece
        assert dec.eof and bytes(out) == plain, (step, limit)
    with pytest.raises(pparse.EndOfDataException):
        codec.decompress(packed[: len(packed) // 2], params)


def test_codec_parameters_are_checked() -> None:
    codec = get_codec("rar-run")
    for params in (None, {}, {"version": 2}, {"version": 5}, {"version": 3, "files": [{"pack": 1}], "dict": 1}):
        with pytest.raises(pparse.UnsupportedFormatException):
            codec.new_decoder(params)
    with pytest.raises(pparse.UnsupportedFormatException, match="dict_max"):
        codec.new_decoder(_params(5, 1 << 20, 10, dict_max=1 << 16))
    with pytest.raises(pparse.UnsupportedFormatException, match="dict_max"):
        codec.new_decoder(_params(3, 1 << 20, 10, dict_max=1 << 16))
    # The window is never larger than the output, so a small run passes a small limit.
    codec.new_decoder(_params(5, 10, 10, dict_max=1 << 16))


@pytest.mark.parametrize("generation", GENERATIONS)
def test_dict_max_option(generation: int) -> None:
    raw = archive(generation, [member(generation, "t", TEXT, pack(generation, TEXT))])
    ex = bytes_extraction(raw, "a.rar")
    factory = pparse.default_registry().parser("thirdparty.pparse.lazy.rar")
    factory(dict_max=1024)(ex, "rar").new_result_root().load()
    container = RarContainer()
    (entry,) = container.entries(ex)
    with pytest.raises(pparse.UnsupportedFormatException, match="dict_max"):
        container.read(ex, entry, 1 << 20)


def test_ppmd_model_memory_is_limited() -> None:
    packed, _model = pk.pack3_ppmd([("lit", b) for b in b"hello"], memory_mb=8)
    with pytest.raises(pparse.UnsupportedFormatException, match="dict_max"):
        get_codec("rar-run").decompress(packed, _params(3, 5, len(packed), dict_max=6 << 20))


@pytest.mark.parametrize("generation", GENERATIONS)
def test_damaged_packed_data_is_reported_not_crashed_on(generation: int) -> None:
    plain = TEXT[:6000] + BINARY[:3000]
    packed = pack(generation, plain)
    rnd = random.Random(generation)
    outcomes = set()
    for _ in range(60):
        bad = bytearray(packed)
        for _n in range(rnd.randrange(1, 4)):
            bad[rnd.randrange(len(bad))] ^= 1 << rnd.randrange(8)
        v = view(archive(generation, [member(generation, "f", plain, bytes(bad))]))
        try:
            outcomes.add("same" if v.read("f") == plain else "WRONG")
        except pparse.UnsupportedFormatException as e:
            outcomes.add("crc" if "crc mismatch" in str(e) else "corrupt")
        except pparse.EndOfDataException:
            outcomes.add("short")
    assert "WRONG" not in outcomes and outcomes & {"crc", "corrupt"}, outcomes


def test_damaged_ppmd_data_is_reported_not_crashed_on() -> None:
    plain = TEXT[:5000]
    packed = pk.pack3_ppmd([("lit", b) for b in plain])[0]
    rnd = random.Random(3)
    outcomes = set()
    for _ in range(40):
        bad = bytearray(packed)
        bad[rnd.randrange(2, len(bad))] ^= 1 << rnd.randrange(8)
        v = view(fx.rar4([member(4, "f", plain, bytes(bad))]))
        try:
            outcomes.add("same" if v.read("f") == plain else "WRONG")
        except pparse.UnsupportedFormatException as e:
            outcomes.add("crc" if "crc mismatch" in str(e) else "corrupt")
        except pparse.EndOfDataException:
            outcomes.add("short")
    assert "WRONG" not in outcomes and outcomes & {"crc", "corrupt"}, outcomes


def test_noise_as_packed_data() -> None:
    codec = get_codec("rar-run")
    for seed in range(40):
        raw = _noise(100 + seed, 600)
        for version in (5, 3):
            try:
                codec.decompress(raw, _params(version, 50_000, len(raw)))
            except (pparse.UnsupportedFormatException, pparse.EndOfDataException):
                pass


def test_rar5_block_header_check_byte() -> None:
    packed = bytearray(pk.pack5(pk.tokens(TEXT)))
    packed[1] ^= 0xFF
    with pytest.raises(pparse.UnsupportedFormatException, match="corrupt rar"):
        get_codec("rar-run").decompress(bytes(packed), _params(5, len(TEXT), len(packed)))


def test_output_beyond_the_declared_size_is_refused() -> None:
    for version, packer in ((5, pk.pack5), (3, pk.pack3)):
        packed = packer(pk.tokens(TEXT))
        with pytest.raises(pparse.UnsupportedFormatException):
            get_codec("rar-run").decompress(packed, _params(version, len(TEXT) - 100, len(packed)))


def test_ratio_limit_stops_a_bomb() -> None:
    from thirdparty.pparse.lib import checkpoints

    size = 8 << 20
    packed = pk.pack5([("lit", 0), *[("match", 4096, 1)] * (size // 4096)])
    assert size / len(packed) > 20_000  # under the default limit: RAR5 cannot pass about 32,800:1
    raw = fx.rar5([fx.file5("zeros", packed, method=3, size=size + 1, dict_exp=3, crc=None)])
    assert view(raw).read("zeros") == bytes(size + 1)
    old = checkpoints.set_default_policy(checkpoints.CheckpointPolicy(max_ratio={"rar-run": 1000}))
    try:
        with pytest.raises(pparse.UnsupportedFormatException, match="compression bomb"):
            view(raw).read("zeros")
    finally:
        checkpoints.set_default_policy(old)


def test_range_decoder_and_model_guards() -> None:
    with pytest.raises(ppmd7.PpmdError):
        ppmd7.RangeDecoder(bytearray(b"\xff" * 8), 0)
    with pytest.raises(ppmd7.PpmdError):
        ppmd7.Ppmd7().restart(4, 2)
    rc = ppmd7.RangeDecoder(bytearray(b"\x00\x01\x02\x03"), 0)
    assert rc.pos == 4 and rc.code == 0x00010203


def test_filter_helpers() -> None:
    assert rar5.delta_filter(pk.delta_encode(bytes(range(100)), 1), 1) == bytes(range(100))
    # ARM: a BL instruction's offset becomes relative again.
    data = bytes([0x10, 0x00, 0x00, 0xEB]) * 2
    out = rar5.arm_filter(data, 0)
    assert out[:4] == data[:4] and out[4:] == bytes([0x0F, 0x00, 0x00, 0xEB])
    # RAR3 e8: an absolute address inside the file becomes relative to the position.
    assert len(rar3.e8_filter(b"\xe8\x00\x01\x00\x00....", 0, False)) == 9


# ----- provenance, XML, scanner -----


@pytest.mark.parametrize("generation", GENERATIONS)
def test_xml_round_trip_keeps_the_run_extractions(generation: int) -> None:
    raw, want = solid(generation)
    v = view(raw)
    assert v.read("s1") == want["s1"]
    first, imported, second = roundtrip(v._extraction)
    assert first == second
    names = lambda ex: sorted(c.name() for c in ex.children())  # noqa: E731
    packed = next(c for c in imported.children() if c.name().endswith(".packed"))
    assert names(packed) == ["a.rar#run0+3"]
    decoded = packed.children()[0]
    assert decoded.provenance().recipe == "rar-run"
    assert bytes(decoded.open().peek(5100)) == b"".join(PARTS)
    (s1,) = [c for c in decoded.children() if c.name() == "a.rar/s1"]
    assert bytes(s1.open().peek(1200)) == want["s1"]


@pytest.mark.parametrize("generation", GENERATIONS)
def test_scanner_recurses_into_compressed_members(generation: int, tmp_path: Path) -> None:
    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    doc = json.dumps({"weights": list(range(300)), "name": "m" * 200}).encode()
    other = json.dumps({"second": [1, 2, 3] * 50}).encode()
    state = pk.Lz()
    raw = archive(
        generation,
        [
            member(generation, "config.json", doc, pack(generation, doc, state)),
            member(generation, "dir/other.json", other, pack(generation, other, state), solid=True),
        ],
    )
    (tmp_path / "models.rar").write_bytes(raw)
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    names = list(result.extractions)
    found = {p.rsplit("/", 1)[-1]: unwrap(result.extractions[p].results()["json"]) for p in names if p.endswith(".json")}
    assert found == {"config.json": json.loads(doc), "other.json": json.loads(other)}, names


@pytest.mark.parametrize("generation", GENERATIONS)
def test_container_reads_compressed_members_and_checks_the_crc(generation: int) -> None:
    good = archive(generation, [member(generation, "t.txt", TEXT, pack(generation, TEXT))])
    ex = bytes_extraction(good, "a.rar")
    container = RarContainer()
    (entry,) = container.entries(ex)
    assert (entry.name, entry.size) == ("t.txt", len(TEXT))
    assert container.read(ex, entry, 1 << 20) == TEXT
    assert container.sample(ex, entry).head[:9] == b"The quick"
    bad = archive(generation, [member(generation, "t.txt", TEXT, pack(generation, TEXT), crc=5)])
    ex = bytes_extraction(bad, "a.rar")
    with pytest.raises(pparse.UnsupportedFormatException, match="crc mismatch"):
        container.read(ex, next(iter(container.entries(ex))), 1 << 20)
    with pytest.raises(pparse.UnsupportedFormatException, match="crc mismatch"):
        view(bad).read("t.txt")


@pytest.mark.parametrize("generation", GENERATIONS)
def test_undecodable_members_stay_unsupported(generation: int) -> None:
    packed = pack(generation, TEXT)
    old: Dict[str, Any] = {"version": 2} if generation == 5 else {"unp_ver": 20}
    raw = archive(
        generation,
        [
            member(generation, "old", TEXT, packed, **old),
            member(generation, "new", TEXT, packed),
        ],
    )
    v = view(raw)
    assert [f["status"] for f in v.files()] == ["unsupported", "ok"]
    assert v.runs()[0]["supported"].startswith("unsupported: no decoder") and v.runs()[1]["supported"] is True
    with pytest.raises(ValueError):
        v.read("old")
    assert v.read("new") == TEXT and v.status()["unsupported"] == ["old"]


def test_a_cut_compressed_member_is_partial(tmp_path: Path) -> None:
    raw = fx.rar5([member(5, "t", TEXT, pk.pack5(pk.tokens(TEXT)))])
    cut = raw[: len(raw) - len(fx.end5()) - 40]
    v = Rar(tolerant=True).from_bytesio(io.BytesIO(cut), "a.rar")
    assert v.file("t")["status"] == "partial"
    with pytest.raises(ValueError):
        v.read("t")


def test_symbols_that_write_nothing_behind_the_end() -> None:
    """The zeros behind the end of the data decode to "the last match again" for ever, and there is no last match."""
    data = bytes.fromhex(
        "09d9e214c88000001815d1e8a291e74d45e91dcffa6c46b26bd3ca207d152c34b3c22a5a8a50b59d9db59b8bcb39a742d06a8205a868"
        "27a2a622c44439ce364db0a220a67679d6bcc3e8306c6c6722e1786ce54ce13fb9bf107bb77f9d5e757cfc77ce9f3a3e7e15f4fbd7e7ca"
    )
    with pytest.raises(pparse.UnsupportedFormatException, match="packed data ends"):
        rar3.Rar3Decoder([(len(data), 260)], 1 << 21).decompress(data)
