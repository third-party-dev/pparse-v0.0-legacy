"""Nested fetch, the main acceptance test of PLAN-checkpoints-3-paths §11.

``outer.zip`` (deflated member) holds ``bundle.tar.gz``, which holds ``model.safetensors`` and a
second blob. One scan with persistent checkpoints, one save; then, from the saved document only,
a tensor in the middle of the inner file is fetched: no parser runs, and each transform decodes
at most its checkpoint spacing plus one block (plus the read itself) from its closest checkpoint.
Data: the tar and zip fixture writers, ``gzip.compress`` (create only).
"""

from __future__ import annotations

import gzip
import json
import random
import struct
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest
from fixtures_tar import tar_bytes
from pparse_fixtures import safetensors_bytes, zip_bytes

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.checkpoints import CheckpointPolicy
from thirdparty.pparse.lib.data import DerivedData

SPACING = 256 << 10
CHUNK = 64 << 10  # decode step in the fetching session, so "decoded" measures the catch-up


def _bundle(tmp_path: Path) -> Tuple[Path, bytes, Dict[str, Any]]:
    tensors = {f"t{i:02d}": (64, 1024) for i in range(12)}  # 3 MiB of float32
    st = safetensors_bytes(tensors)
    rng = random.Random(4)
    blob = bytes(rng.getrandbits(8) for _ in range(200_000))  # stands in for a flatbuffers blob
    tgz = gzip.compress(tar_bytes([{"path": "model.safetensors", "data": st}, {"path": "blob.bin", "data": blob}]), mtime=0)
    scan_dir = tmp_path / "in"
    scan_dir.mkdir()
    (scan_dir / "outer.zip").write_bytes(zip_bytes({"bundle.tar.gz": tgz}, zipfile.ZIP_DEFLATED, data_descriptors=False))
    (hlen,) = struct.unpack_from("<Q", st, 0)
    return scan_dir, st, json.loads(st[8 : 8 + hlen])


def test_nested_fetch_from_saved_state_runs_no_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    scan_dir, st, header = _bundle(tmp_path)
    old = pparse.set_default_checkpoint_policy(CheckpointPolicy(spacing=SPACING, min_stream=0))
    try:
        result = Scanner(ScanConfig.from_dict({"checkpoints": "persist"})).scan(str(scan_dir))
        doc = tmp_path / "state.xml"
        pparse.save_xml(result.root, str(doc), fidelity="values", inline_buffer_max=64 << 10)  # keep recipes, not bytes
    finally:
        pparse.set_default_checkpoint_policy(old)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in", "state.xml"]  # one document, no sidecars

    # ----- a fresh state: only the document -----
    monkeypatch.setattr(DerivedData, "IN_CHUNK", CHUNK)
    root, _ids = pparse.load_xml_with_ids(str(doc))
    stack, model = [root], None
    while stack:
        ex = stack.pop()
        stack.extend(ex.children())
        if ex.name().endswith("model.safetensors") and "safetensors" in ex.results():
            model = ex
    assert model is not None
    begin, end = header["t06"]["data_offsets"]  # a tensor in the middle of the inner file
    base = 8 + struct.unpack_from("<Q", st, 0)[0]
    nodes = sorted((n for n in model.results()["safetensors"].child_nodes() if not n.is_loaded()), key=lambda n: n.tell())
    tensor = next(n for n in nodes if n.tell() - nodes[0].tell() == begin)  # t00 starts the data area
    assert tensor.length() == end - begin

    def no_parsing(*_a: Any, **_k: Any) -> None:
        raise AssertionError("a parser ran")

    monkeypatch.setattr(pparse.Node, "load", no_parsing)
    loc = pparse.locate(tensor, root)
    assert [s.codec for s, _ in loc.transforms()] == ["deflate-raw", "gzip"]
    assert "|deflate-raw!" in loc.text() and "|gzip!" in loc.text()

    costs = loc.cost()
    assert loc.read() == st[base + begin : base + end]

    for (transform, _need), cost, stats in zip(loc.transforms(), costs, loc.stats()):
        assert cost["from_out"] > 0 and stats["persistent_restores"] == 1, (transform.codec, cost, stats)
        assert stats["walked"] == 0
        # catch-up from the closest checkpoint: at most the spacing plus one block before what is needed
        assert cost["decode"] - cost["need"] <= SPACING + 128 * 1024, (transform.codec, cost)
        # what was decoded: the catch-up and the range, plus at most one decode step past it
        assert stats["decoded"] <= cost["decode"] + CHUNK, (transform.codec, cost, stats)
        print(f"NESTED {transform.codec}: restore at {cost['from_out']}, need {cost['need']}, decoded {stats['decoded']} of {transform.data.length} ({cost['checkpoints']} restore points)")
