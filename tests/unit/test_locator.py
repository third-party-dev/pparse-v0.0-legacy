"""Locators and the xmlstate locate/fetch/pin commands (PLAN-checkpoints-3-paths §2).

Data: the tar fixture writer, stdlib gzip/lzma (creation only).
"""

from __future__ import annotations

import gzip
import io
import lzma
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Tuple

import pytest
from fixtures_tar import tar_bytes
from pparse_fixtures import parse_with

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tar.container import entry_extraction, tar_root
from thirdparty.pparse.lib import checkpoints as cpmod
from thirdparty.pparse.lib.checkpoints import CheckpointPolicy
from thirdparty.pparse.lib.data import DerivedData

SPACING = 128 << 10


def _text(n: int, seed: int) -> bytes:
    rng = random.Random(seed)
    words = [bytes(rng.choice(b"abcdefghij") for _ in range(rng.randrange(2, 9))) for _ in range(400)]
    out = bytearray()
    while len(out) < n:
        out += rng.choice(words) + b" "
    return bytes(out[:n])


FILES = [{"path": f"dir/f{i}.bin", "data": _text(120_000, i)} for i in range(12)]


def _tar_gz(tmp_path: Path, persist: bool) -> Tuple[Any, Any, Any]:
    """Parse ``m.tar.gz`` (gzip, then tar over its payload); return ``(root, payload, member f7)``."""
    path = tmp_path / "m.tar.gz"
    path.write_bytes(gzip.compress(tar_bytes(FILES, "ustar"), mtime=0))
    old = cpmod.set_default_policy(CheckpointPolicy(persist=persist, spacing=SPACING, min_stream=0))
    try:
        data = pparse.FileData(path=str(path))
        root = pparse.BytesExtraction(name="m.tar.gz", reader=pparse.Range(data.open(), data.length))
        parse_with("thirdparty.pparse.lazy.gzip", root, "gzip")
        payload = root.children()[0]
        tar = tar_root(payload)._value
        member = next(e.value for e in tar["entries"] if e.value["path"] == "dir/f7.bin")
        return root, payload, entry_extraction(payload, member)
    finally:
        cpmod.set_default_policy(old)


def test_steps_text_and_read(tmp_path: Path) -> None:
    root, payload, member = _tar_gz(tmp_path, persist=False)
    loc = pparse.locate(member)
    assert [s.kind for s in loc.steps] == ["root", "locate", "transform", "locate"]
    assert loc.steps[2].codec == "gzip" and loc.steps[3].name == "m.tar/dir/f7.bin"
    text = loc.text()
    assert text.startswith("m.tar.gz@0x0+") and "|gzip!m.tar/dir/f7.bin@0x" in text
    assert loc.read() == FILES[7]["data"]
    assert loc.read(1000, 50) == FILES[7]["data"][1000:1050]
    assert loc.read(len(FILES[7]["data"]) - 10, 100) == FILES[7]["data"][-10:]  # clipped to the range


def test_cost_with_and_without_checkpoints(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _root, _payload, member = _tar_gz(tmp_path / "a", persist=False)
    plain = pparse.locate(member).cost()
    assert plain[0]["resume_class"] == "small" and plain[0]["from_out"] == 0
    _root, _payload, member = _tar_gz(tmp_path / "b", persist=True)
    walked = pparse.locate(member).cost()[0]
    need = pparse.locate(member).steps[-1]
    assert 0 < walked["from_out"] <= need.offset and walked["decode"] <= SPACING + 64 * 1024 + need.length
    assert walked["checkpoints"] > 5


def test_cost_reports_a_start_class_codec() -> None:
    body = _text(300_000, 3)
    raw = lzma.compress(body, format=lzma.FORMAT_ALONE)
    src = pparse.BytesIoData(io.BytesIO(raw))
    derived = DerivedData(src, "lzma-alone", 0, len(raw), None)
    loc = pparse.locate(pparse.Range(derived.open(200_000), 1000))
    (cost,) = loc.cost()
    assert cost["resume_class"] == "start" and cost["from_out"] == 0 and cost["decode"] == 201_000
    assert loc.read() == body[200_000:201_000]


def test_pin_then_resave_keeps_a_pinned_window(tmp_path: Path) -> None:
    root, payload, member = _tar_gz(tmp_path, persist=True)
    loc = pparse.locate(member)
    loc.pin()
    idx = payload.data().index
    pinned = [c for c in idx.checkpoints if c.pinned]
    assert len(pinned) == 1 and pinned[0].out <= loc.steps[-1].offset
    text = pparse.save_xml_string(root, fidelity="index")
    assert 'pinned="true"' in text


def test_xmlstate_locate_fetch_pin_without_running_a_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from thirdparty.pparse.cli import xmlstate

    root, payload, member = _tar_gz(tmp_path, persist=True)
    doc = tmp_path / "state.xml"
    pparse.save_xml(root, str(doc), fidelity="index")
    _r, ids = pparse.load_xml_with_ids(str(doc))
    eid = next(k for k, v in ids.items() if isinstance(v, pparse.Extraction) and v.name() == "m.tar/dir/f7.bin")

    def no_parsing(*_a: Any, **_k: Any) -> None:
        raise AssertionError("a parser ran")

    monkeypatch.setattr(pparse.Node, "load", no_parsing)
    common = {"path": str(doc), "node": eid, "path_map": [], "search_dir": [], "verify": "hash"}

    xmlstate.xmlstate_locate(SimpleNamespace(**common))
    out = capsys.readouterr().out
    assert "|gzip!m.tar/dir/f7.bin@0x" in out and "cost gzip (small)" in out

    target = tmp_path / "f7.bin"
    xmlstate.xmlstate_fetch(SimpleNamespace(**common, output=str(target), offset=0, length=None))
    assert target.read_bytes() == FILES[7]["data"]
    xmlstate.xmlstate_fetch(SimpleNamespace(**common, output=str(target), offset=500, length=20))
    assert target.read_bytes() == FILES[7]["data"][500:520]

    monkeypatch.undo()  # the re-save writes the parse tree, which may load values
    xmlstate.xmlstate_pin(SimpleNamespace(**common, fidelity="index"))
    assert 'pinned="true"' in doc.read_text() and sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == [
        "f7.bin", "m.tar.gz", "state.xml"
    ]


def test_bad_node_id_is_reported(tmp_path: Path) -> None:
    from thirdparty.pparse.cli import xmlstate

    root, _payload, _member = _tar_gz(tmp_path, persist=False)
    doc = tmp_path / "s.xml"
    pparse.save_xml(root, str(doc), fidelity="index")
    with pytest.raises(SystemExit):
        xmlstate.xmlstate_locate(SimpleNamespace(path=str(doc), node="n999999", path_map=[], search_dir=[], verify="hash"))
