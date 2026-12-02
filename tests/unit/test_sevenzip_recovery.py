"""7z phases 3-5 (PLAN-7z): truncation and headerless recovery, partial pack data, scanner and CLI.

Archives come from the fixture writer (``fixtures_7z``); tars from the tar fixture writer.
"""

from __future__ import annotations

import io
import json
import random
import struct
import zlib
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict, Optional

import pytest
from fixtures_7z import number, sevenzip_bytes
from fixtures_tar import tar_bytes
from pparse_fixtures import bytes_extraction, safetensors_bytes

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.sevenzip import meta
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.view.sevenzip import SevenZip

MODULE = "thirdparty.pparse.lazy.sevenzip"


def _text(n: int, seed: int) -> bytes:
    rng = random.Random(seed)
    words = [bytes(rng.choice(b"abcdefgh") for _ in range(rng.randrange(2, 8))) for _ in range(200)]
    out = bytearray()
    while len(out) < n:
        out += rng.choice(words) + b" "
    return bytes(out[:n])


TEXT = _text(200_000, 3)
FILES: Dict[str, Optional[bytes]] = {"a.txt": TEXT[:120_000], "d": None, "b.txt": TEXT[120_000:]}
CONTENT = b"".join(v for v in FILES.values() if v)  # a solid folder's output


def _root(raw: bytes, **opts: Any) -> Any:
    ex = bytes_extraction(raw, "x.7z")
    root = pparse.default_registry().parser(MODULE)(**opts)(ex, "7z").new_result_root()
    try:
        root.load()
    except pparse.EndOfDataException:
        pass
    return ex, root


def _recovered_bytes(ex: Any, root: Any) -> bytes:
    found = root._value["recovered"]
    data = ex.children()[found["child"]].data()
    pos, out = 0, bytearray()
    while True:
        try:
            chunk = bytes(data.open(pos).peek(1 << 16))
        except pparse.EndOfDataException:
            left = data.known_length() - pos
            if left > 0:
                out += bytes(data.open(pos).peek(left))
            return bytes(out)
        if not chunk:
            return bytes(out)
        out += chunk
        pos += len(chunk)


# ----- headerless recovery -----


@pytest.mark.parametrize("coders,method", [("lzma2", "LZMA2"), ("lzma", "LZMA1"), ("copy", "Copy")])
def test_a_cut_archive_recovers_its_packed_data_as_a_prefix(coders: str, method: str) -> None:
    raw = sevenzip_bytes(FILES, coders)
    for frac in (0.3, 0.5, 0.8, 0.97):
        ex, root = _root(raw[: int(len(raw) * frac)])
        v = root._value
        assert v["truncated"] is True and v["recovered"]["method"] == method, (coders, frac)
        got = _recovered_bytes(ex, root)
        assert len(got) >= meta.RECOVER_MIN and CONTENT.startswith(got), (coders, frac, len(got))
        if coders != "copy":
            assert len(got) > int(len(CONTENT) * frac * 0.5)  # a decoder holds back only a little


def test_recovery_can_be_turned_off_and_needs_enough_data() -> None:
    raw = sevenzip_bytes(FILES, "lzma2")
    ex, root = _root(raw[: len(raw) // 2], recover=False)
    assert root._value["truncated"] is True and root._value["recovered"] is None and not ex.children()
    ex, root = _root(raw[: 32 + 1000])
    assert root._value["recovered"] is None and not ex.children()  # under RECOVER_MIN: nothing to decode


def test_appended_data_replaces_the_recovery_with_the_real_listing(tmp_path: Path) -> None:
    raw = sevenzip_bytes(FILES, "lzma2")
    path = tmp_path / "x.7z"
    for cut in (len(raw) // 2, len(raw) - 5):
        path.write_bytes(raw[:cut])
        data = pparse.FileData(path=str(path))
        ex = pparse.BytesExtraction(name="x.7z", reader=pparse.Range(data.open(), data.length))
        root = pparse.default_registry().parser(MODULE)()(ex, "7z").new_result_root()
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        assert root._value["recovered"] is not None
        state = pparse.save_xml_string(ex, fidelity="resume")
        assert "#recovered" in state and "7z-folder" in state
        path.write_bytes(raw)
        resumed_ex = pparse.load_xml(state.encode(), allow_append=True)
        resumed = resumed_ex.results()["7z"]
        resumed.load()
        assert [f["name"] for f in resumed.value["files"]] == list(FILES), cut
        assert resumed.value["truncated"] is False and resumed.value["recovered"] is None
        assert not any(c.name().endswith("#recovered") for c in resumed_ex.children())
        assert audit(resumed_ex).ok


def test_recovered_stream_survives_an_xml_round_trip() -> None:
    raw = sevenzip_bytes(FILES, "lzma2")
    ex, root = _root(raw[: len(raw) // 2])
    state = pparse.save_xml_string(ex, fidelity="resume")
    loaded = pparse.load_xml(state.encode(), allow_append=True)
    child = next(c for c in loaded.children() if c.name().endswith("#recovered"))
    got = bytes(child.data().open(0).peek(10_000))
    assert len(got) == 10_000 and CONTENT.startswith(got)


def test_recover_params_choose_the_first_decoder_that_works() -> None:
    packed = sevenzip_bytes({"a": TEXT}, "lzma2")[32:20000]
    assert meta.recover_params(packed)["recovery"] == "LZMA2"
    assert meta.recover_params(bytes(random.Random(1).getrandbits(8) for _ in range(9000)))["recovery"] == "Copy"
    assert meta.recover_params(b"short") is None


# ----- partial pack data -----


def test_files_whose_pack_data_is_not_there_are_missing() -> None:
    raw = sevenzip_bytes({"a.bin": bytes(range(200)) * 3, "b.bin": b"x" * 50}, "copy", solid=False)
    nh_off, nh_size = struct.unpack_from("<QQ", raw, 12)
    header = bytearray(raw[32 + nh_off :])
    # lay the header out of reach of the packed data: claim a larger pack size for the last stream
    sizes_at = bytes(header).find(b"\x09")
    assert sizes_at > 0
    s1, s2 = number(600), number(50)
    assert bytes(header[sizes_at + 1 : sizes_at + 1 + len(s1) + len(s2)]) == s1 + s2
    header[sizes_at + 1 : sizes_at + 1 + len(s1) + len(s2)] = s1 + number(500)
    new_header = bytes(header)
    body = raw[32 : 32 + nh_off]
    start_fields = struct.pack("<QQI", len(body), len(new_header), zlib.crc32(new_header) & 0xFFFFFFFF)
    out = raw[:12] + start_fields
    out = out[:8] + struct.pack("<I", zlib.crc32(out[12:32]) & 0xFFFFFFFF) + out[12:]
    forged = out + body + new_header
    _ex, root = _root(forged)
    statuses = {f["name"]: f["status"] for f in root._value["files"]}
    assert statuses == {"a.bin": "ok", "b.bin": "missing"}


# ----- container, scanner, locator -----


def test_a_7z_of_a_tar_and_a_model_is_scanned_through_to_the_members(tmp_path: Path) -> None:
    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    st = safetensors_bytes({"w": (4, 8)})
    tar = tar_bytes([{"path": "m/x.json", "data": json.dumps({"a": [1, 2]}).encode()}, {"path": "pad.txt", "data": TEXT[:5000]}])
    (tmp_path / "a.7z").write_bytes(sevenzip_bytes({"inner.tar": tar, "model.safetensors": st, "notes.txt": TEXT[:300]}, "lzma2"))
    (tmp_path / "b.7z").write_bytes(sevenzip_bytes({"inner.tar": tar, "model.safetensors": st}, "lzma2", solid=False, encode_header=True))
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    names = list(result.extractions)
    for archive in ("a.7z", "b.7z"):
        assert any(n.endswith(f"{archive}/inner.tar/m/x.json") for n in names), (archive, names)
        model = next(result.extractions[n] for n in names if n.endswith(f"{archive}/model.safetensors"))
        assert "safetensors" in model.results()


def test_locator_reports_the_folder_decode_as_a_start_class_transform() -> None:
    tar = tar_bytes([{"path": "f.txt", "data": TEXT[:100_000]}, {"path": "g.txt", "data": TEXT[100_000:]}])
    ex = bytes_extraction(sevenzip_bytes({"inner.tar": tar}, "lzma2"), "a.7z")
    from thirdparty.pparse.lazy.sevenzip.container import file_extraction, sevenzip_root

    root = sevenzip_root(ex)
    inner = file_extraction(ex, root._value["files"][0])
    loc = pparse.locate(inner, ex)
    assert [s.codec for s, _ in loc.transforms()] == ["7z-folder"]
    (cost,) = loc.cost()
    assert cost["resume_class"] == "start" and cost["from_out"] == 0
    assert loc.read(512 + 10, 100) == tar[512 + 10 : 512 + 110]


# ----- view and CLI -----


def test_view_status_and_cli_recover(tmp_path: Path, capsysbinary: pytest.CaptureFixture) -> None:
    from thirdparty.pparse.cli.pparse_7z import sevenzip_list, sevenzip_recover

    raw = sevenzip_bytes(FILES, "lzma2")
    cut = raw[: len(raw) * 6 // 10]
    view = SevenZip().from_bytesio(io.BytesIO(cut), "x.7z")
    st = view.status()
    assert st["truncated"] is True and st["recovered"] == "LZMA2"
    assert CONTENT.startswith(b"".join(view.recovered_chunks()))
    path = tmp_path / "x.7z"
    path.write_bytes(cut)
    out = tmp_path / "out.bin"
    args = Namespace(path=str(path), output=str(out), verbose=0, log_level=[], folders=False)
    sevenzip_recover(args)
    got = out.read_bytes()
    assert len(got) > 10_000 and CONTENT.startswith(got)
    full = tmp_path / "full.7z"
    full.write_bytes(raw)
    with pytest.raises(SystemExit):
        sevenzip_recover(Namespace(path=str(full), output=None, verbose=0, log_level=[]))
    sevenzip_list(Namespace(path=str(full), folders=True, verbose=0, log_level=[]))
    assert b"a.txt" in capsysbinary.readouterr().out
