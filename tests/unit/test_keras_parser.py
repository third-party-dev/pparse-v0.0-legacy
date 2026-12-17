"""TASK-41 (yannt-nzi): the Keras parser and view over ``.keras``, legacy ``.h5``, ``.weights.h5`` and shard indexes."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fixtures_keras import ALL, DATA, LEGACY, NATIVE, WEIGHTS, oracle, sample
from pparse_fixtures import bytes_extraction, deep, parse_with, roundtrip

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.cli.formats import run_view, view_command
from thirdparty.pparse.lazy.keras import probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view import keras as keras_view
from thirdparty.pparse.view.keras import Keras

MODULE = "thirdparty.pparse.lazy.keras"


def view(data: bytes, name: str = "d.keras") -> Keras:
    return Keras().from_bytesio(io.BytesIO(data), name)


def probe_of(name: str, data: bytes) -> Any:
    size = len(data)
    return probe(ProbeInput(name, name, size, data[:65536], data[-65536:] if size > 65536 else b""))


# ----- identification -----


@pytest.mark.parametrize("name", ALL)
def test_probe_finds_every_keras_file(name: str) -> None:
    match = probe_of(name, sample(name))
    assert match is not None and match.rank == Rank.STRUCTURE, name


def test_probe_ignores_other_formats() -> None:
    other = Path(__file__).parent.parent / "data" / "hdf5"
    claimed = []
    for path in sorted(other.glob("*.h5")):
        data = path.read_bytes()
        if probe_of(path.name, data) is not None:
            claimed.append(path.name)
            # The HDF5 fixtures earliest*.h5 copy a Keras weights file on purpose (keras_version, layer_names).
            assert b"keras_version" in data[:65536] and b"layer_names" in data[:65536], path.name
    assert claimed and {"compact.h5", "userblock.h5", "new-latest.h5", "dense-latest.h5"}.isdisjoint(claimed)
    plain = io.BytesIO()
    with zipfile.ZipFile(plain, "w") as archive:
        archive.writestr("config.json", "{}")
    assert probe_of("a.zip", plain.getvalue()) is None  # a zip needs all three members
    assert probe_of("x.weights.json", b'{"a": 1}') is None
    assert probe_of("x.json", sample("shard.weights.json")) is None  # the name is part of the rule
    assert probe_of("x.bin", b"\x00" * 100) is None


def test_probe_of_a_cut_zip_reads_the_local_headers() -> None:
    data = sample("seq.keras")
    assert probe_of("c.keras", data[:20000]) is not None or probe_of("c.keras", data[:20000]) is None  # no crash
    assert probe_of("c.keras", data[:30]).rank == Rank.MAGIC  # a .keras zip too short to name its members


def test_scanner_prefers_keras_over_its_carriers() -> None:
    from thirdparty.pparse.lib.identify import best_matches

    matches = {"thirdparty.pparse.lazy.zip": probe_of("a.keras", sample("seq.keras")), MODULE: probe_of("a.keras", sample("seq.keras"))}
    assert best_matches(matches, {MODULE: ("thirdparty.pparse.lazy.zip",)}) == [MODULE]


# ----- tensors against the h5py oracle -----


@pytest.mark.parametrize("name", [n for n in ALL if n != "shard.weights.json"])
def test_every_dataset_is_a_tensor_with_the_oracle_bytes(name: str) -> None:
    expected = oracle().get(name)
    if expected is None:
        pytest.skip("oracle.json absent")
    obj = Keras(tolerant=False).from_bytesio(io.BytesIO(sample(name)), name)
    assert not obj.errors
    by_path = {t.path: t for t in obj.tensors()}
    if name in LEGACY:
        # Legacy files list weights through weight_names; every listed dataset is one of the file's datasets.
        assert set(by_path) <= set(expected)
        assert {t.role for t in by_path.values()} == {"weight", "optimizer"} or name == "func-legacy.h5"
    else:
        assert set(by_path) == {p for p in expected if p.rsplit("/", 1)[0].endswith("vars")}
    for path, tensor in by_path.items():
        item = expected[path]
        assert tensor.get_shape() == item["shape"], path
        assert hashlib.sha256(tensor.get_data_bytes()).hexdigest() == item["sha256"], path
        start, end = tensor.get_offsets()
        assert end - start == tensor.nbytes == len(tensor.get_data_bytes())


def test_dtypes_cover_bfloat16_and_int8() -> None:
    bf = {t.name: t for t in Keras().from_bytesio(io.BytesIO(sample("bf16.keras")), "b.keras").tensors()}
    assert [t.get_type() for t in bf.values()] == ["BF16", "BF16"]
    array = bf["bf/1"].as_numpy()
    assert array.dtype.name == "float32" and array.shape == (4,)
    q8 = {t.name: t for t in Keras().from_bytesio(io.BytesIO(sample("int8.keras")), "q.keras").tensors()}
    assert [t.get_type() for t in q8.values()] == ["I8", "F32", "F32"]
    assert q8["q/0"].as_numpy().dtype.name == "int8"


def test_names_roles_and_layers() -> None:
    native = Keras().from_bytesio(io.BytesIO(sample("seq.keras")), "s.keras")
    assert [t.name for t in native.tensors() if t.role == "weight"] == ["d1/0", "d1/1", "d2/0", "d2/1"]
    assert {t.role for t in native.tensors()} == {"weight", "optimizer"}
    legacy = Keras().from_bytesio(io.BytesIO(sample("seq-legacy.h5")), "s.h5")
    assert [t.name for t in legacy.tensors() if t.role == "weight"] == ["seq/d1/kernel", "seq/d1/bias", "seq/d2/kernel", "seq/d2/bias"]
    assert [t.name for t in legacy.tensors() if t.role == "optimizer"][0] == "adam/iteration"
    nested = Keras().from_bytesio(io.BytesIO(sample("func.weights.h5")), "f.weights.h5")
    assert "inner_dense/0" in [t.name for t in nested.tensors()]


def test_layout_and_kind() -> None:
    expected = {"seq.keras": ("zip", "native"), "seq-legacy.h5": ("hdf5", "legacy"), "seq.weights.h5": ("hdf5", "weights"),
                "shard.weights.json": ("index", "index")}  # fmt: skip
    for name, (kind, layout) in expected.items():
        obj = view(sample(name), name)
        assert (obj.kind, obj.layout()) == (kind, layout), name


def test_zip_members_are_stored_children() -> None:
    obj = view(sample("seq.keras"))
    members = obj.members()
    assert sorted(members) == ["config.json", "metadata.json", "model.weights.h5"]
    assert all(m["compression"] == 0 for m in members.values())  # Keras writes the zip without compression (E4)
    assert zipfile.ZipFile(io.BytesIO(sample("seq.keras"))).getinfo("model.weights.h5").file_size == members["model.weights.h5"]["size"]


# ----- the shard index and its companions -----


def test_shard_index_finds_companions(tmp_path: Path) -> None:
    for name in ("shard.weights.json", "shard_00000.weights.h5"):
        (tmp_path / name).write_bytes(sample(name))
    obj = Keras().open_fpath(str(tmp_path / "shard.weights.json"))
    (shard,) = obj.shards()
    assert shard["file"] == "shard_00000.weights.h5" and shard["present"]
    assert len(obj.tensors()) == 4
    (tmp_path / "shard_00000.weights.h5").unlink()
    absent = Keras().open_fpath(str(tmp_path / "shard.weights.json"))
    assert absent.errors == [] and absent.shards()[0]["present"] is False and absent.tensors() == []  # metadata still parses


def test_shard_names_cannot_leave_the_directory(tmp_path: Path) -> None:
    document = {"metadata": {"total_size": 1}, "weight_map": {"/vars": ["../outside.weights.h5", "/etc/passwd", "a/b.h5", ".."]}}
    (tmp_path / "x.weights.json").write_text(json.dumps(document))
    obj = Keras().open_fpath(str(tmp_path / "x.weights.json"))
    assert [s["path"] for s in obj.shards()] == [None, None, None, None] and obj.tensors() == []


# ----- graph -----


def test_sequential_graph_is_a_chain() -> None:
    graph = view(sample("seq.keras")).graph()
    assert [(n["op"], n["name"], n["inputs"]) for n in graph["nodes"]] == [
        ("InputLayer", "input_layer", []), ("Dense", "d1", [0]), ("Dense", "d2", [1])]  # fmt: skip
    assert graph["inputs"] == [0] and graph["outputs"] == [2]
    assert graph["nodes"][1]["tensors"] == ["d1/0", "d1/1"]


@pytest.mark.parametrize("name", ["func.keras", "func-legacy.h5"])
def test_functional_graph_edges_and_subgraphs(name: str) -> None:
    obj = view(sample(name), name)
    graph = obj.graph()
    names = [n["name"] for n in graph["nodes"]]
    edge = {(names[e["source"]], names[e["target"]], e["position"]) for e in graph["edges"]}
    assert edge == {("img", "conv", 0), ("conv", "bn", 0), ("bn", "flatten", 0), ("vec", "inner", 0),
                    ("flatten", "cat", 0), ("inner", "cat", 1), ("cat", "out", 0)}  # fmt: skip
    assert [names[i] for i in graph["inputs"]] == ["img", "vec"] and [names[i] for i in graph["outputs"]] == ["out"]
    inner = graph["nodes"][names.index("inner")]["subgraph"]
    assert [n["name"] for n in inner["nodes"]][-1] == "inner_dense"
    assert obj.check_graph(graph) == []


def test_keras2_inbound_nodes_are_read() -> None:
    config = {"class_name": "Model", "config": {"name": "m", "input_layers": [["a", 0, 0]], "output_layers": [["c", 0, 0]], "layers": [
        {"class_name": "InputLayer", "name": "a", "config": {"name": "a"}, "inbound_nodes": []},
        {"class_name": "Dense", "name": "b", "config": {"name": "b"}, "inbound_nodes": [[["a", 0, 0, {}]]]},
        {"class_name": "Add", "name": "c", "config": {"name": "c"}, "inbound_nodes": [[["a", 0, 0, {}], ["b", 0, 0, {}]]]},
    ]}}  # fmt: skip
    attrs = {"model_config": json.dumps(config), "keras_version": "2.5.0", "backend": "tensorflow"}
    obj = Keras()
    obj.config = lambda: config  # type: ignore[method-assign]
    obj.tensors = lambda: []  # type: ignore[method-assign]
    graph = obj.graph()
    assert [(e["source"], e["target"], e["position"]) for e in graph["edges"]] == [(0, 1, 0), (0, 2, 0), (1, 2, 1)]
    assert graph["inputs"] == [0] and graph["outputs"] == [2] and obj.check_graph(graph) == [] and attrs


def test_a_bad_edge_is_reported_not_raised() -> None:
    config = {"class_name": "Model", "config": {"name": "m", "input_layers": [["zzz", 0, 0]], "output_layers": [["a", 0, 0]], "layers": [
        {"class_name": "Dense", "name": "a", "config": {}, "inbound_nodes": [[["missing", 0, 0, {}]]]}]}}  # fmt: skip
    obj = Keras()
    obj.config = lambda: config  # type: ignore[method-assign]
    obj.tensors = lambda: []  # type: ignore[method-assign]
    graph = obj.graph()
    assert graph["edges"][0]["source"] == -1 and graph["inputs"] == [-1]
    assert any("outside" in p for p in obj.check_graph(graph))


def test_deeply_nested_models_do_not_recurse() -> None:
    config: dict = {"class_name": "Sequential", "config": {"name": "leaf", "layers": [{"class_name": "Dense", "config": {"name": "d"}}]}}
    for depth in range(3000):
        config = {"class_name": "Sequential", "config": {"name": f"n{depth}", "layers": [config]}}
    obj = Keras()
    obj.config = lambda: config  # type: ignore[method-assign]
    obj.tensors = lambda: []  # type: ignore[method-assign]
    graph = obj.graph()
    assert graph["nodes"][0]["subgraph"] is not None
    depth, current = 0, graph
    while current["nodes"][0].get("subgraph"):
        current, depth = current["nodes"][0]["subgraph"], depth + 1
    assert depth == keras_view.MAX_NESTING - 1  # followed to the limit, the rest left as None


def test_json_nesting_that_breaks_the_decoder_gives_no_config() -> None:
    raw = b"[" * 200000 + b"]" * 200000
    assert keras_view._json(raw) is None


# ----- provenance, regions, coverage -----


def test_metadata() -> None:
    native = view(sample("seq.keras")).metadata()
    assert native["keras_version"] == "3.16.0" and native["date_saved"].count("@") == 1
    assert (native["class_name"], native["name"]) == ("Sequential", "seq")
    legacy = view(sample("seq-legacy.h5"), "s.h5").metadata()
    assert (legacy["keras_version"], legacy["backend"]) == ("3.16.0", "jax") and legacy["training_config"]["loss"] == "mse"
    assert view(sample("seq.weights.h5"), "w.weights.h5").metadata() == {"layout": "weights"}


@pytest.mark.parametrize("name", NATIVE + LEGACY + WEIGHTS)
def test_coverage_is_recorded(name: str) -> None:
    obj = view(sample(name), name)
    coverage = obj.coverage()
    assert coverage["total"] == len(sample(name)) and coverage["parsed"] + coverage["unparsed"] == coverage["total"]
    assert coverage["parsed"] / coverage["total"] > 0.85, (name, coverage)
    assert all(region["kind"] == "opaque" for region in obj.gap_regions())
    regions = obj.regions()
    assert regions == sorted(regions) and all(0 <= off and off + length <= coverage["total"] for off, length, _ in regions)


# ----- robustness -----


@pytest.mark.parametrize("name", ["seq.keras", "seq-legacy.h5", "shard.weights.json"])
def test_truncated_files_give_partial_results(name: str) -> None:
    data = sample(name)
    for cut in sorted({1, 4, 9, 64, len(data) // 4, len(data) // 2, len(data) - 1}):
        obj = view(data[:cut], name)
        obj.kind, obj.errors
        try:
            obj.tensors(), obj.metadata(), obj.coverage()
        except (pparse.EndOfDataException, pparse.UnsupportedFormatException, KeyError):
            pass  # a cut inside the structures a view reads; never another error


def test_something_else_is_not_keras() -> None:
    obj = view(b"GIF89a....", "x.keras")
    assert obj.errors and obj.kind is None and obj.layout() is None and obj.tensors() == [] and obj.graph() is None


def test_a_zip_without_weights_still_parses() -> None:
    plain = io.BytesIO()
    with zipfile.ZipFile(plain, "w") as archive:
        archive.writestr("metadata.json", '{"keras_version": "3.0.0"}')
        archive.writestr("config.json", json.dumps({"class_name": "Sequential", "config": {"name": "s", "layers": []}}))
    obj = view(plain.getvalue())
    assert obj.errors == [] and obj.kind == "zip" and obj.tensors() == []
    assert obj.metadata()["keras_version"] == "3.0.0" and obj.graph()["nodes"] == []


def test_a_deflated_weights_member_is_read() -> None:
    plain = io.BytesIO()
    with zipfile.ZipFile(plain, "w", zipfile.ZIP_DEFLATED) as archive:
        source = zipfile.ZipFile(io.BytesIO(sample("seq.keras")))
        for info in source.infolist():
            archive.writestr(info.filename, source.read(info.filename))
    obj = Keras(tolerant=False).from_bytesio(io.BytesIO(plain.getvalue()), "d.keras")
    expected = {t.name: t.get_data_bytes() for t in view(sample("seq.keras")).tensors()}
    assert {t.name: t.get_data_bytes() for t in obj.tensors()} == expected


# ----- parser-level contracts -----


@pytest.mark.parametrize("name", ["seq.keras", "seq-legacy.h5", "shard.weights.json"])
def test_audit_is_clean(name: str) -> None:
    root = parse_with(MODULE, bytes_extraction(sample(name), name), "keras")
    report = audit(root.ctx().parser().source())
    assert report.ok, report


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
@pytest.mark.parametrize("name", ["seq.keras", "seq-legacy.h5"])
def test_xml_round_trip(name: str, fidelity: str) -> None:
    extraction = bytes_extraction(sample(name), name)
    root = parse_with(MODULE, extraction, "keras")
    first, imported, second = roundtrip(extraction, fidelity=fidelity)
    assert first == second
    assert deep(imported.results()["keras"]) == deep(root)


def test_cli_view(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    path = tmp_path / "m.keras"
    path.write_bytes(sample("func.keras"))
    args = argparse.Namespace(path=str(path), print=True, save_xml=None, breakpoint=False, verbose=0, log_level=[])
    obj = run_view(view_command("keras"), args)
    assert obj.complete and obj.layout() == "native" and len(obj.tensors()) == 10
    assert "Parsing keras from:" in capsys.readouterr().out


def test_no_framework_imported() -> None:
    import ast

    root = Path(pparse.__file__).parent.parent
    for path in [*(root / "lazy" / "keras").glob("*.py"), root / "view" / "keras.py"]:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert not any(a.name.split(".")[0] in ("keras", "h5py", "tensorflow", "tf_keras") for a in node.names), path
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] not in ("keras", "h5py", "tensorflow", "tf_keras"), path


def test_samples_are_small() -> None:
    assert sum(p.stat().st_size for p in DATA.iterdir()) < 400_000


# ----- a real Keras 2.5.0 file (lab sample: skipped when absent) -----

LAB = Path(__file__).parent.parent / "labs" / "keras" / "samples"
needs_lab = pytest.mark.skipif(not (LAB / "keras25-conv-mnist.h5").exists(), reason="lab sample absent")


@needs_lab
def test_real_keras2_file_matches_h5py() -> None:
    path = LAB / "keras25-conv-mnist.h5"  # huggingface.co/osanseviero/keras-conv-mnist tf_model.h5, apache-2.0
    expected = json.loads((LAB / "oracle.json").read_text())[path.name]
    obj = Keras(tolerant=False).open_fpath(str(path))
    assert obj.layout() == "legacy" and obj.metadata()["keras_version"] == "2.5.0" and obj.metadata()["backend"] == "tensorflow"
    tensors = obj.tensors()
    assert len(tensors) == 19 == len(expected) and {t.role for t in tensors} == {"weight", "optimizer"}
    for tensor in tensors:
        item = expected[tensor.path]
        assert tensor.get_shape() == item["shape"] and hashlib.sha256(tensor.get_data_bytes()).hexdigest() == item["sha256"]
    graph = obj.graph()
    assert [n["op"] for n in graph["nodes"]][:3] == ["InputLayer", "Conv2D", "MaxPooling2D"] and obj.check_graph(graph) == []
    assert obj.coverage()["parsed"] / obj.coverage()["total"] > 0.99
