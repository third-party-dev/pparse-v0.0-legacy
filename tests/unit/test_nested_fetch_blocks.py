"""Nested fetch through ``.tar.bz2`` and ``.tar.xz`` (PLAN-checkpoints-3-paths §11, session E).

``outer.zip`` (deflated member) holds a ``bundle.tar.<bz2|xz>`` with ``model.safetensors`` and a
second blob. One scan with persistent checkpoints, one save; then, from the saved document only, a
tensor in the middle of the inner file is fetched with no parser running, and each transform decodes
about one block (plus the read itself) from its closest block checkpoint.
Data: the tar and zip fixture writers, ``bz2.compress`` and the xz fixture writer (create only).
"""

from __future__ import annotations

import bz2
import json
import random
import struct
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest
from fixtures_tar import tar_bytes
from fixtures_xz import xz_bytes
from pparse_fixtures import safetensors_bytes, zip_bytes

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.checkpoints import CheckpointPolicy
from thirdparty.pparse.lib.data import DerivedData

SPACING = 256 << 10
CHUNK = 64 << 10
BLOCK = 128 << 10  # xz block size here; a bzip2 level 1 block decodes to about this much too


def _compress(kind: str, tar: bytes) -> bytes:
    if kind == "bz2":
        return bz2.compress(tar, 1)
    return xz_bytes([tar[i : i + BLOCK] for i in range(0, len(tar), BLOCK)], check=1, sizes=True)


def _bundle(tmp_path: Path, kind: str) -> Tuple[Path, bytes, Dict[str, Any]]:
    tensors = {f"t{i:02d}": (64, 1024) for i in range(12)}  # 3 MiB of float32
    st = safetensors_bytes(tensors)
    rng = random.Random(4)
    blob = bytes(rng.getrandbits(8) for _ in range(1_200_000))
    packed = _compress(kind, tar_bytes([{"path": "blob.bin", "data": blob}, {"path": "model.safetensors", "data": st}]))
    scan_dir = tmp_path / "in"
    scan_dir.mkdir()
    (scan_dir / "outer.zip").write_bytes(zip_bytes({f"bundle.tar.{kind}": packed}, zipfile.ZIP_DEFLATED, data_descriptors=False))
    (hlen,) = struct.unpack_from("<Q", st, 0)
    return scan_dir, st, json.loads(st[8 : 8 + hlen])


@pytest.mark.parametrize("kind", ["bz2", "xz"])
def test_nested_fetch_from_saved_state_runs_no_parser(kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    codec = "bzip2" if kind == "bz2" else "xz"
    scan_dir, st, header = _bundle(tmp_path, kind)
    old = pparse.set_default_checkpoint_policy(CheckpointPolicy(spacing=SPACING, min_stream=0))
    try:
        result = Scanner(ScanConfig.from_dict({"checkpoints": "persist"})).scan(str(scan_dir))
        doc = tmp_path / "state.xml"
        pparse.save_xml(result.root, str(doc), fidelity="values", inline_buffer_max=64 << 10)
    finally:
        pparse.set_default_checkpoint_policy(old)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in", "state.xml"]  # one document, no sidecars

    monkeypatch.setattr(DerivedData, "IN_CHUNK", CHUNK)
    root, _ids = pparse.load_xml_with_ids(str(doc))
    stack, model = [root], None
    while stack:
        ex = stack.pop()
        stack.extend(ex.children())
        if ex.name().endswith("model.safetensors") and "safetensors" in ex.results():
            model = ex
    assert model is not None
    begin, end = header["t06"]["data_offsets"]
    nodes = sorted((n for n in model.results()["safetensors"].child_nodes() if not n.is_loaded()), key=lambda n: n.tell())
    tensor = next(n for n in nodes if n.tell() - nodes[0].tell() == begin)
    assert tensor.length() == end - begin
    base = 8 + struct.unpack_from("<Q", st, 0)[0]

    def no_parsing(*_a: Any, **_k: Any) -> None:
        raise AssertionError("a parser ran")

    monkeypatch.setattr(pparse.Node, "load", no_parsing)
    loc = pparse.locate(tensor, root)
    assert [s.codec for s, _ in loc.transforms()] == ["deflate-raw", codec]
    assert f"|{codec}!" in loc.text()

    costs = loc.cost()
    assert loc.read() == st[base + begin : base + end]
    for (transform, _need), cost, stats in zip(loc.transforms(), costs, loc.stats()):
        assert cost["from_out"] > 0 and stats["persistent_restores"] == 1, (transform.codec, cost, stats)
        if transform.codec == codec:
            # a block checkpoint: at most one block (bzip2 level 1: 100 kB of input, a little more of output) plus the read
            assert cost["decode"] - cost["need"] <= 2 * BLOCK + 64 * 1024, (transform.codec, cost)
        else:
            assert cost["decode"] - cost["need"] <= SPACING + 128 * 1024, (transform.codec, cost)
        assert stats["decoded"] <= cost["decode"] + 2 * BLOCK + CHUNK, (transform.codec, cost, stats)
        print(f"NESTED {transform.codec}: restore at {cost['from_out']}, need {cost['need']}, decoded {stats['decoded']} of {transform.data.length} ({cost['checkpoints']} restore points)")
