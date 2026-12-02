"""Persistent DEFLATE checkpoints (PLAN-checkpoints-2-deflate phase 2b) and gzip phase 4.

Streams are generated here with stdlib ``zlib``/``gzip`` (creation only) and the tar fixture writer.
"""

from __future__ import annotations

import gzip
import io
import logging
import random
import struct
import zlib
from pathlib import Path
from typing import Any, Callable, Dict

import pytest
from fixtures_tar import tar_bytes
from pparse_fixtures import bytes_extraction, parse_with

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib import checkpoints as cpmod
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.checkpoints import Checkpoint, CheckpointIndex, CheckpointPolicy, apply_budget, save_plan
from thirdparty.pparse.lib.data import DerivedData
from thirdparty.pparse.lib.memory import MemoryBudgetExceeded, MemoryHook, use_memory_hook

SPACING = 128 << 10
POLICY = CheckpointPolicy(persist=True, spacing=SPACING, min_stream=0)
INLINE = 512 << 10  # inlines the compressed root, not the 1 MiB output


def _text(n: int, seed: int = 1) -> bytes:
    rng = random.Random(seed)
    words = [bytes(rng.choice(b"abcdefghij") for _ in range(rng.randrange(2, 9))) for _ in range(400)]
    out = bytearray()
    while len(out) < n:
        out += rng.choice(words) + b" "
    return bytes(out[:n])


def _raw(t: bytes) -> bytes:
    c = zlib.compressobj(6, zlib.DEFLATED, -15)
    return c.compress(t) + c.flush()


def _gzip_members(t: bytes) -> bytes:
    third = len(t) // 3
    return gzip.compress(t[:third], mtime=0) + gzip.compress(t[third : 2 * third], mtime=0) + gzip.compress(t[2 * third :], mtime=0)


MAKERS: Dict[str, Callable[[bytes], bytes]] = {
    "deflate-raw": _raw,
    "zlib": lambda t: zlib.compress(t, 6),
    "gzip": _gzip_members,
}
TEXT = _text(1 << 20, 7)


def _derived(codec: str, raw: bytes, policy: CheckpointPolicy = POLICY, index: Any = None) -> DerivedData:
    return DerivedData(pparse.BytesIoData(io.BytesIO(raw)), codec, 0, len(raw), None, index=index, policy=policy)


@pytest.fixture(autouse=True)
def _small_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DerivedData, "WINDOW", 256 << 10)  # so backward reads restore instead of hitting the window


def _walked(codec: str) -> tuple:
    raw = MAKERS[codec](TEXT)
    d = _derived(codec, raw)
    assert d._bytes_at(0, len(TEXT) + 1) == TEXT
    return raw, d.checkpoint_index()


# ----- restore -----


def test_zdict_self_check_passes_here() -> None:
    assert cpmod.zdict_works()


@pytest.mark.parametrize("zdict", [True, False], ids=["zdict", "stored-block-fallback"])
@pytest.mark.parametrize("codec", list(MAKERS))
def test_restore_at_every_windowed_checkpoint(codec: str, zdict: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    raw, idx = _walked(codec)
    assert idx.complete and idx.out_length == len(TEXT) and len(idx.checkpoints) >= 2
    assert not cpmod.check_index(idx)
    monkeypatch.setattr(cpmod, "zdict_works", lambda: zdict)
    for cp in idx.checkpoints:
        assert 0 < len(cp.window) <= 32768 and cp.verify_len
        fresh = _derived(codec, raw, CheckpointPolicy(), idx)
        assert fresh._bytes_at(cp.out, 3000) == TEXT[cp.out : cp.out + 3000], cp.out
        st = fresh.stats()
        assert st["persistent_restores"] == 1 and st["decoded"] < 2 * DerivedData.IN_CHUNK, st


def test_gzip_restores_cross_member_trailers_from_any_boundary() -> None:
    raw, idx = _walked("gzip")
    assert sorted(idx.members) == [0, 1, 2] and sorted(idx.member_ends) == [0, 1, 2]
    for i, end in idx.member_ends.items():
        assert raw[end + 8 : end + 10] == (b"\x1f\x8b" if i < 2 else b"")  # trailer, then the next member
    shifted = [cp for cp in idx.checkpoints if not cpmod.is_exact(raw[cp.in_bit // 8 : cp.in_bit // 8 + 2], cp.in_bit)]
    assert shifted  # most boundaries are not byte-aligned
    for cp in idx.checkpoints:
        assert cp.extra["member_out"] == idx.members[cp.extra["member"]][1]
        fresh = _derived("gzip", raw, CheckpointPolicy(), idx)
        assert fresh._bytes_at(cp.out, len(TEXT)) == TEXT[cp.out :], cp  # through every later trailer
        assert fresh.stats()["restore_failures"] == 0


def test_restore_that_cannot_place_its_member_end_falls_back(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, idx = _walked("gzip")
    cp = idx.checkpoints[len(idx.checkpoints) // 2]
    idx.member_ends.clear()  # e.g. saved by a session that had not walked that far
    monkeypatch.setattr(cpmod.RestoredInflater, "exact", False)  # as if the restore had lost its byte alignment
    fresh = _derived("gzip", raw, CheckpointPolicy(), idx)
    with caplog.at_level(logging.INFO):
        assert fresh._bytes_at(cp.out, len(TEXT)) == TEXT[cp.out :]
    assert fresh.stats()["restore_failures"] >= 1 and idx.windowed_at(cp.in_bit) is None


def _mixed(n: int = 12) -> bytes:
    """Text with random stretches: zlib emits stored blocks between Huffman blocks."""
    rng = random.Random(6)
    parts = [_text(40_000, i) if i % 2 == 0 else bytes(rng.getrandbits(8) for _ in range(25_000)) for i in range(n)]
    return b"".join(parts)


MIXED = _mixed()


@pytest.mark.parametrize("zdict", [True, False], ids=["zdict", "stored-block-fallback"])
@pytest.mark.parametrize("codec", list(MAKERS))
def test_restores_decode_through_later_stored_blocks(codec: str, zdict: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = MAKERS[codec](MIXED)
    d = _derived(codec, raw, CheckpointPolicy(persist=True, spacing=16 << 10, min_stream=0))
    assert d._bytes_at(0, len(MIXED) + 1) == MIXED
    idx = d.checkpoint_index()
    unaligned = [cp for cp in idx.checkpoints if cp.in_bit % 8]
    assert len(unaligned) >= 3  # restores inside a byte, with stored blocks after them
    monkeypatch.setattr(cpmod, "zdict_works", lambda: zdict)
    for cp in idx.checkpoints:
        fresh = _derived(codec, raw, CheckpointPolicy(), idx)
        assert fresh._bytes_at(cp.out, len(MIXED)) == MIXED[cp.out :], (cp.in_bit, cp.out)
        assert fresh.stats()["restore_failures"] == 0


def test_aligned_prefix_ends_inside_its_last_byte() -> None:
    window = bytes(range(256)) * 10
    for k in range(1, 8):
        block, n = cpmod.aligned_prefix(window, k)
        dec = zlib.decompressobj(-15, zdict=window[: len(window) - n])
        assert dec.decompress(block) == window[len(window) - n :] and not dec.eof  # a complete, non-final block


def test_random_reads_from_a_fresh_session_match() -> None:
    raw, idx = _walked("deflate-raw")
    fresh = _derived("deflate-raw", raw, CheckpointPolicy(), idx)
    rng = random.Random(3)
    for _ in range(40):
        a, n = rng.randrange(len(TEXT)), rng.randrange(1, 9000)
        assert fresh._bytes_at(a, n) == TEXT[a : a + n]


def test_verify_mismatch_falls_back_to_an_earlier_checkpoint(caplog: pytest.LogCaptureFixture) -> None:
    raw, idx = _walked("deflate-raw")
    target = idx.checkpoints[-1]
    bad = Checkpoint(target.in_bit, target.out, target.window, b"\0" * 8, target.verify_len, target.extra)
    idx.checkpoints[-1] = bad  # as if the source had changed after the save
    fresh = _derived("deflate-raw", raw, CheckpointPolicy(), idx)
    with caplog.at_level(logging.WARNING):
        assert fresh._bytes_at(target.out, 1000) == TEXT[target.out : target.out + 1000]
    assert fresh.stats()["verify_failures"] == 1 and "does not match" in caplog.text
    assert idx.windowed_at(target.in_bit) is None  # discarded


def test_spill_under_memory_pressure_keeps_boundaries() -> None:
    class Tight(MemoryHook):
        def admit(self, nbytes: int, what: str = "") -> None:
            if what == "checkpoint windows" and nbytes > 3 * 32768:
                raise MemoryBudgetExceeded("tight", nbytes, what)

    raw = _raw(TEXT)
    d = _derived("deflate-raw", raw, CheckpointPolicy(persist=True, spacing=32 << 10, min_stream=0))
    from thirdparty.pparse.lib import memory

    with use_memory_hook(Tight()), pytest.MonkeyPatch.context() as mp:
        mp.setattr(memory, "LARGE_READ", 0)  # admit() only asks the hook above this size
        assert d._bytes_at(0, len(TEXT) + 1) == TEXT
    idx = d.checkpoint_index()
    assert d.stats()["spills"] >= 1 and len(idx.checkpoints) <= 3 and len(idx.boundaries) >= 5
    fresh = _derived("deflate-raw", raw, CheckpointPolicy(), idx)
    assert fresh._bytes_at(len(TEXT) - 5000, 5000) == TEXT[-5000:]


def test_pin_behind_the_frontier_takes_a_window() -> None:
    raw = _raw(TEXT)
    d = _derived("deflate-raw", raw, CheckpointPolicy(persist=True, spacing=1 << 30, min_stream=0))
    assert d._bytes_at(0, len(TEXT) + 1) == TEXT
    idx = d.checkpoint_index()
    assert not idx.checkpoints  # spacing too large: no windows yet
    d.pin(600_000)
    pinned = [c for c in idx.checkpoints if c.pinned]
    assert len(pinned) == 1 and pinned[0].out <= 600_000
    nxt = idx.boundaries[idx.last_boundary_at_or_before(600_000) + 1]
    assert nxt[1] > 600_000  # the last boundary at or before the pin
    fresh = _derived("deflate-raw", raw, CheckpointPolicy(), idx)
    assert fresh._bytes_at(600_000, 100) == TEXT[600_000:600_100] and fresh.stats()["persistent_restores"] == 1


def test_pin_ahead_of_the_walk_is_taken_when_passed() -> None:
    raw = _raw(TEXT)
    d = _derived("deflate-raw", raw, CheckpointPolicy(persist=True, spacing=1 << 30, min_stream=0))
    d.pin(700_000)
    assert d.index.pin_targets == {700_000}
    assert d._bytes_at(0, len(TEXT) + 1) == TEXT
    assert [c.pinned for c in d.index.checkpoints] == [True] and not d.index.pin_targets


# ----- persist off, frontier, resume -----


def test_persist_off_keeps_member_starts_and_a_member_frontier() -> None:
    raw = _gzip_members(TEXT)
    d = _derived("gzip", raw, CheckpointPolicy())
    assert d._bytes_at(0, len(TEXT) + 1) == TEXT
    idx = d.checkpoint_index()
    assert not idx.boundaries and not idx.checkpoints and sorted(idx.members) == [0, 1, 2]
    assert idx.frontier is not None and idx.frontier.member_start and idx.frontier.extra["member"] == 2
    assert d.stats()["walked"] == 0


@pytest.mark.parametrize("codec", ["gzip", "deflate-raw"])
def test_resume_after_append_continues_from_the_frontier(codec: str, tmp_path: Path) -> None:
    raw = MAKERS[codec](TEXT)
    path = tmp_path / "s.bin"
    for cut in (len(raw) // 3, len(raw) // 2 + 77, len(raw) - 500):
        path.write_bytes(raw[:cut])
        data = pparse.FileData(path=str(path))
        root = pparse.BytesExtraction(name="s", reader=pparse.Range(data.open(), data.length))
        derived = DerivedData(data, codec, 0, None, None, policy=POLICY)
        child = pparse.BytesExtraction.child_of(
            root, "out", pparse.Range.open_ended(derived.open()), provenance=pparse.Derived(root, codec, 0, None)
        )
        with pytest.raises(pparse.EndOfDataException):
            derived._bytes_at(0, len(TEXT) + 1)
        state = pparse.save_xml_string(root, fidelity="resume", inline_buffer_max=0)
        assert "<frontier " in state
        path.write_bytes(raw)
        loaded = pparse.load_xml(state.encode(), allow_append=True)
        out = loaded.children()[0].data()
        frontier = out.index.frontier
        assert frontier is not None and frontier.out > 0
        got = out._bytes_at(frontier.out, len(TEXT))
        assert got == TEXT[frontier.out :]
        assert out.stats()["decoded"] <= len(TEXT) - frontier.out + DerivedData.IN_CHUNK, (cut, out.stats())
        assert out.index.complete and out.index.boundaries[-1][1] >= frontier.out  # the walk went on from there
        del child


# ----- XML: round trip, modes, caps -----


def _doc(codec: str, policy: CheckpointPolicy = POLICY) -> tuple:
    raw = MAKERS[codec](TEXT)
    root = bytes_extraction(raw, "s")
    derived = DerivedData(root.data(), codec, 0, len(raw), None, policy=policy)
    pparse.BytesExtraction.child_of(
        root, "out", pparse.Range.open_ended(derived.open()), provenance=pparse.Derived(root, codec, 0, len(raw))
    )
    assert derived._bytes_at(0, len(TEXT) + 1) == TEXT
    return raw, root, derived


@pytest.mark.parametrize("codec", list(MAKERS))
def test_xml_round_trip_keeps_the_index_and_reads_restore(codec: str) -> None:
    _raw_bytes, root, derived = _doc(codec)
    text = pparse.save_xml_string(root, inline_buffer_max=INLINE)
    assert 'version="3"' in text and "<checkpoints " in text
    loaded = pparse.load_xml(text.encode())
    out = loaded.children()[0].data()
    a, b = derived.index, out.index
    assert b.boundaries == a.boundaries and b.members == a.members
    assert [(c.in_bit, c.out, c.window, c.verify) for c in b.checkpoints] == [(c.in_bit, c.out, c.window, c.verify) for c in a.checkpoints]
    last = b.checkpoints[-1]
    assert out._bytes_at(last.out + 10, 500) == TEXT[last.out + 10 : last.out + 510]
    assert out.stats()["persistent_restores"] == 1
    assert audit(loaded).ok
    assert pparse.save_xml_string(loaded, inline_buffer_max=INLINE) == text


def test_checkpoint_document_validates_against_xsd(tmp_path: Path) -> None:
    etree = pytest.importorskip("lxml.etree")
    from importlib import resources

    _raw_bytes, root, _derived_data = _doc("gzip")
    path = tmp_path / "c.xml"
    pparse.save_xml(root, str(path), inline_buffer_max=INLINE)
    schema = etree.XMLSchema(etree.parse(str(resources.files("thirdparty.pparse.data") / "pparse-1.xsd")))
    doc = etree.parse(str(path))
    assert schema.validate(doc), schema.error_log


@pytest.mark.parametrize("mode", ["full", "boundaries", "none"])
def test_save_modes(mode: str, tmp_path: Path) -> None:
    _raw_bytes, root, derived = _doc("deflate-raw")
    path = tmp_path / "doc.xml"
    pparse.save_xml(root, str(path), inline_buffer_max=INLINE, checkpoints=mode)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["doc.xml"]  # never a sidecar file
    text = path.read_text()
    assert ("<checkpoint " in text) == (mode == "full")
    assert ("<boundaries " in text) == (mode != "none")
    assert "<frontier " in text
    loaded = pparse.load_xml(path.read_bytes())
    idx = loaded.children()[0].data().index
    assert idx.frontier is not None and idx.dropped == (0 if mode == "full" else len(derived.index.checkpoints))


def test_max_windows_doubles_the_spacing_and_keeps_pins() -> None:
    idx = CheckpointIndex("deflate-raw", spacing=100)
    for i in range(1, 11):
        idx.add_checkpoint(Checkpoint(8 * i * 1000, i * 100, b"w" * 10, b"v" * 8, 10, pinned=(i == 4)))
    plan = save_plan(idx, CheckpointPolicy(max_windows=4), "full", 1000)
    assert plan is not None and len(plan.windows) <= 4 and any(c.pinned for c in plan.windows)
    assert plan.spacing in (200, 400, 800) and plan.dropped == 10 - len(plan.windows)
    assert len(idx.checkpoints) == 10  # saving never changes the live index


def test_document_budget_drops_windows_from_the_largest_stream_first() -> None:
    def plan(size: int, n: int) -> Any:
        idx = CheckpointIndex("deflate-raw")
        for i in range(1, n + 1):
            idx.add_checkpoint(Checkpoint(8 * i, i, bytes(random.Random(i).getrandbits(8) for _ in range(2000)), b"v" * 8, 1))
        idx.frontier = Checkpoint(8 * (n + 1), n + 1, b"f" * 100, b"v" * 8, 1)
        idx.add_boundary(8, 1)
        return save_plan(idx, CheckpointPolicy(min_stream=0), "full", size)

    big, small = plan(10 << 20, 5), plan(1 << 20, 5)
    apply_budget([small, big], small.window_cost() + 10)
    assert big.windows == [] and big.dropped == 5 and len(small.windows) == 5
    assert big.index.frontier is not None and big.index.boundaries  # always kept
    apply_budget([small, big], 0)
    assert small.windows == []


def test_streams_under_min_stream_keep_no_windows() -> None:
    _raw_bytes, root, derived = _doc("deflate-raw", CheckpointPolicy(persist=True, spacing=SPACING, min_stream=64 << 20))
    text = pparse.save_xml_string(root, inline_buffer_max=INLINE)
    assert "<checkpoint " not in text and "<frontier " in text


def test_v1_zip_documents_do_not_grow_checkpoints() -> None:
    raw = _raw(TEXT)
    root = bytes_extraction(raw, "z")
    derived = DerivedData(root.data(), "zip-inflate", 0, len(raw), len(TEXT))
    pparse.BytesExtraction.child_of(
        root, "e", pparse.Range(derived.open(), len(TEXT)), provenance=pparse.Derived(root, "zip-inflate", 0, len(raw))
    )
    assert derived._bytes_at(0, 10) == TEXT[:10]
    text = pparse.save_xml_string(root, inline_buffer_max=INLINE)
    assert 'version="1"' in text and "<checkpoints" not in text


def test_audit_reports_inconsistent_indexes() -> None:
    _raw_bytes, root, derived = _doc("deflate-raw")
    assert audit(root).ok
    derived.index.checkpoints.append(Checkpoint(1, 2, b"x" * 40000, b"", 0))
    report = audit(root)
    assert not report.ok and any("no verify" in p for _, p in report.checkpoints)
    assert any("40000 bytes" in p for _, p in report.checkpoints)


# ----- gzip phase 4: member starts, BGZF -----


def _bgzf_member(data: bytes) -> bytes:
    body = _raw(data)
    bsize = 12 + 6 + len(body) + 8 - 1
    head = b"\x1f\x8b\x08\x04" + struct.pack("<IBB", 0, 0, 0xFF) + struct.pack("<H", 6) + b"BC" + struct.pack("<HH", 2, bsize)
    return head + body + struct.pack("<II", zlib.crc32(data) & 0xFFFFFFFF, len(data))


def test_bgzf_member_starts_give_random_access_without_walking() -> None:
    parts = [TEXT[i : i + 60000] for i in range(0, len(TEXT), 60000)]
    raw = b"".join(_bgzf_member(p) for p in parts) + _bgzf_member(b"")
    ex = bytes_extraction(raw, "x.gz")
    root = parse_with("thirdparty.pparse.lazy.gzip", ex, "gzip")
    node = root.value["members"][0]
    while node is not None:  # the member chain, from BSIZE/ISIZE only
        node.value["next"].load()
        node = node.value["next"].value["member"]
    payload = ex.children()[0].data()
    assert payload.stats()["decoded"] == 0 and sorted(payload.index.members) == list(range(1, len(parts) + 1))
    at = len(TEXT) - 1000
    assert payload._bytes_at(at, 1000) == TEXT[at:]
    st = payload.stats()
    assert st["persistent_restores"] == 1 and st["decoded"] <= 60000 + 1000 and st["walked"] == 0, st


# ----- fresh-session random access into a .tar.gz -----


def test_tar_gz_member_in_the_middle_from_a_fresh_session(tmp_path: Path) -> None:
    from thirdparty.pparse.lazy.tar.container import TarContainer, tar_root

    files = [{"path": f"f{i:02d}.txt", "data": _text(150_000, i)} for i in range(24)]
    path = tmp_path / "m.tar.gz"
    path.write_bytes(gzip.compress(tar_bytes(files, "ustar"), mtime=0))
    old = cpmod.set_default_policy(POLICY)
    try:
        data = pparse.FileData(path=str(path))
        ex = pparse.BytesExtraction(name=str(path), reader=pparse.Range(data.open(), data.length))
        parse_with("thirdparty.pparse.lazy.gzip", ex, "gzip")
        payload = ex.children()[0]
        tar_root(payload)  # walks every tar header: the whole stream is decoded and walked once
        state = pparse.save_xml_string(ex, fidelity="index")
    finally:
        cpmod.set_default_policy(old)

    loaded = pparse.load_xml(state.encode())
    gz_payload = loaded.children()[0]
    out = gz_payload.data()
    assert len(out.index.checkpoints) >= 10
    c = TarContainer()
    entries = {e.key["path"]: e for e in c.entries(gz_payload)}
    assert out.stats()["decoded"] == 0  # the saved tar parse lists members without decoding
    got = c.read(gz_payload, entries["f13.txt"], 1 << 20)
    assert got == files[13]["data"]
    st = out.stats()
    # one catch-up from the closest window: at most the spacing plus a block, plus what is read
    assert st["persistent_restores"] == 1 and st["decoded"] <= SPACING + 150_000 + 3 * DerivedData.IN_CHUNK // 4, st


# ----- scan configuration (decision D2) -----


@pytest.mark.parametrize("mode", ["off", "persist"])
def test_scan_config_checkpoints(mode: str, tmp_path: Path) -> None:
    import json

    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    raw = tar_bytes([{"path": "d.json", "data": json.dumps({"k": 1}).encode()}, {"path": "big", "data": TEXT}], "ustar")
    (tmp_path / "b.tar.gz").write_bytes(gzip.compress(raw, mtime=0))
    before = cpmod.default_policy()
    result = Scanner(ScanConfig.from_dict({"checkpoints": mode})).scan(str(tmp_path))
    assert cpmod.default_policy() is before  # restored after the scan
    payload = next(e for p, e in result.extractions.items() if p.endswith("b.tar.gz/b.tar"))
    idx = payload.data().index
    assert idx.persist == (mode == "persist") and bool(idx.boundaries) == (mode == "persist")
    with pytest.raises(ValueError):
        ScanConfig.from_dict({"checkpoints": "sometimes"})


@pytest.mark.parametrize("chunk", [1 << 20, 4096, 1000])
def test_source_used_counts_trailing_input_once(chunk: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DerivedData, "IN_CHUNK", chunk)  # zlib then repeats the leftover in unconsumed_tail
    raw = _raw(TEXT)
    d = _derived("deflate-raw", raw + b"PK\x07\x08" + bytes(300), CheckpointPolicy())
    d.resolve()
    assert d.length == len(TEXT) and d.source_used == len(raw)
