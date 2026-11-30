"""Plan 2 Phase 5: --save-xml on the view commands, and ``pparse xmlstate``."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pytest

from thirdparty.pparse.cli import pparse_json, pparse_safetensors, xmlstate


def run(argv: List[str]) -> None:
    parser = argparse.ArgumentParser(prog="pparse")
    parser.add_argument("--breakpoint", action="store_true")
    parser.add_argument("-v", "--verbose", action="count", default=0)
    parser.add_argument("--log-level", action="append", default=[])
    sub = parser.add_subparsers(dest="pparse_command", required=True)
    for register in (
        pparse_json.register_pparse_json,
        pparse_safetensors.register_pparse_safetensors,
        xmlstate.register_pparse_xmlstate,
    ):
        register(sub)
    args = parser.parse_args(argv)
    args.func(args)


def test_save_info_load(json_path: Path, tmp_path: Path, capfd: pytest.CaptureFixture) -> None:
    # capfd: the dumper writes to the sys.stdout it saw at import time.
    capsys = capfd
    out = tmp_path / "state.xml.gz"
    run(["json", "view", str(json_path), "--save-xml", str(out), "--fidelity", "resume"])
    assert out.exists() and "Saved resume state" in capsys.readouterr().out

    run(["xmlstate", "info", str(out)])
    info = capsys.readouterr().out
    assert "pparse document version 1" in info and "thirdparty.pparse.lazy.json" in info

    run(["xmlstate", "load", str(out), "--resume", "--print"])
    loaded = capsys.readouterr().out
    assert "results ['json']" in loaded and 'key="c"' in loaded


def test_load_with_path_map(json_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    out = tmp_path / "state.xml"
    run(["json", "view", str(json_path), "--save-xml", str(out)])
    moved = tmp_path / "moved"
    moved.mkdir()
    json_path.rename(moved / json_path.name)
    out.rename(tmp_path / "state-copy.xml")  # rel= no longer points at the data
    run(["xmlstate", "load", str(tmp_path / "state-copy.xml"), "--path-map", f"{json_path.parent}={moved}"])
    assert "results ['json']" in capsys.readouterr().out


def test_safetensors_view_saves(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from pparse_fixtures import safetensors_bytes

    model = tmp_path / "m.safetensors"
    model.write_bytes(safetensors_bytes({"t": (2, 2)}))
    out = tmp_path / "m.xml"
    run(["safetensors", "view", str(model), "--save-xml", str(out), "--fidelity", "index"])
    assert out.exists()


def test_bad_path_map_argument(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        xmlstate._path_map(["no-equals-sign"])


def test_view_without_save_xml_writes_nothing(json_path: Path, tmp_path: Path) -> None:
    run(["json", "view", str(json_path)])
    assert list(tmp_path.glob("*.xml*")) == []
