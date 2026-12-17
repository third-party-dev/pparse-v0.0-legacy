"""Paddle program (ProgramDesc) parsing and view, against the lab oracle (Beads yannt-l10, plan phase 1)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, List

import pytest

import thirdparty.pparse.lib as pparse
from pparse_fixtures import quiet
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.view.paddle import PaddleProgram

SAMPLES = Path(__file__).resolve().parent.parent / "labs" / "paddle" / "samples"
LEGACY = SAMPLES / "legacy" / "tiny.pdmodel"
PROTOBUF = "thirdparty.pparse.lazy.protobuf"


def oracle(path: Path) -> Any:
    return json.loads(Path(str(path) + ".oracle.json").read_text())


def _program(path: Path = LEGACY) -> PaddleProgram:
    with quiet():
        view = PaddleProgram().open_fpath(str(path))
    assert view.errors == []
    return view


def _big_values(value: Any) -> List[int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return [value] if value >= 1 << 63 else []
    if isinstance(value, dict):
        return [x for v in value.values() for x in _big_values(v)]
    if isinstance(value, list):
        return [x for v in value for x in _big_values(v)]
    return []


def test_the_legacy_program_matches_the_oracle() -> None:
    expected = oracle(LEGACY)
    view = _program()
    block = view.blocks()[0]
    assert (block["idx"], block["parent_idx"]) == (0, -1)
    assert block["var_count"] == expected["blocks"][0]["vars"]
    assert block["op_count"] == expected["blocks"][0]["ops"]
    assert sorted({op["type"] for op in view.ops()}) == expected["blocks"][0]["op_types"]
    assert view.version() == {"raw": expected["version"], "text": "3.2.0"}
    assert len(view.op_versions()) == expected["op_version_map_pairs"]
    assert [p["name"] for p in view.persistable()] == expected["persistable_sorted"]
    assert expected["root_unknown_fields"] == [] and "_unknown_fields" not in view.root_node().value


def test_no_value_is_an_unsigned_negative() -> None:
    program = _program().program()
    assert _big_values(program) == []
    dims = [v["dims"] for v in _program().vars() if v["name"] == "fc_0.tmp_0"]
    assert dims == [[-1, 3]]


def test_the_program_graph_has_name_edges_feeds_and_fetches() -> None:
    graph = _program().graph()["blocks"][0]
    assert [i["name"] for i in graph["inputs"]] == ["x"]
    assert [o["name"] for o in graph["outputs"]] == ["fc_1.tmp_1"]
    assert graph["unresolved"] == []
    edge = {e["tensor"]: e for e in graph["edges"]}
    assert edge["fc_0.tmp_0"] == {"tensor": "fc_0.tmp_0", "producers": [1], "consumers": [2]}
    assert edge["fc_0.w_0"]["producers"] == [] and edge["fc_0.w_0"]["consumers"] == [1]  # a persistable: no producer


def test_op_attributes_are_typed() -> None:
    ops = {op["index"]: op for op in _program().ops()}
    assert ops[2]["attrs"]["axis"] == 1
    assert ops[0]["attrs"]["col"] == 0


def test_a_truncated_program_only_asks_for_more_data() -> None:
    data = LEGACY.read_bytes()
    for cut in (1, 5, 100, len(data) // 2, len(data) - 1):
        with quiet():
            view = PaddleProgram().from_bytesio(io.BytesIO(data[:cut]), "t.pdmodel")
        assert all(isinstance(e, pparse.EndOfDataException) for e in view.errors), cut


def test_the_scanner_matches_a_program_by_structure(tmp_path: Path) -> None:
    (tmp_path / "net.pdmodel").write_bytes(LEGACY.read_bytes())
    (tmp_path / "other.pdmodel").write_bytes(b"\x08\x07\x12\x03abc")  # ONNX-shaped
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    rows = {r["path"]: r for r in result.report if "path" in r}
    good = rows[f"{tmp_path.name}/net.pdmodel"]
    assert good["status"] == "matched" and good["matches"][PROTOBUF]["rank"] == "STRUCTURE"
    assert "Paddle 3.2.0" in good["matches"][PROTOBUF]["reason"]
    assert rows[f"{tmp_path.name}/other.pdmodel"]["matches"][PROTOBUF]["rank"] == "EXTENSION"


@pytest.mark.parametrize("name", ["legacy/tiny.pdiparams", "pir/tiny.pdiparams", "pir/tiny.json", "sd/tiny_p4.pdparams"])
def test_other_paddle_files_are_not_programs(name: str) -> None:
    from thirdparty.pparse.lazy.protobuf import probe

    data = (SAMPLES / name).read_bytes()
    match = probe(ProbeInput(Path(name).name, name, len(data), data[:65536]))
    assert match is None or match.rank < Rank.STRUCTURE


# ----- program + parameters groups (plan phases 4-6) -----

import shutil

from fixtures_paddle import tiny_params, tiny_program, var_desc, program_bytes, record, FP32, f32, FEED_MINIBATCH
from thirdparty.pparse.view.paddle import PaddleModel, PaddlePirProgram

PADDLE = "thirdparty.pparse.lazy.paddle"
TENSORS = "thirdparty.pparse.lazy.paddle.tensors"
SORTED = ["fc_0.b_0", "fc_0.w_0", "fc_1.b_0", "fc_1.w_0"]


def _groups(directory: Path) -> Any:
    with quiet():
        return Scanner(ScanConfig()).scan(str(directory))


def _group_row(result: Any) -> Any:
    rows = [r for r in result.report if r.get("kind") == "group"]
    assert len(rows) == 1, [r["path"] for r in result.report]
    return rows[0]


def _model(path: Path) -> PaddleModel:
    with quiet():
        return PaddleModel().open_fpath(str(path))


def test_a_program_and_its_params_form_one_group_and_map_by_sorted_name(tmp_path: Path) -> None:
    for name in ("tiny.pdmodel", "tiny.pdiparams"):
        shutil.copy(SAMPLES / "legacy" / name, tmp_path / name)
    result = _groups(tmp_path)
    row = _group_row(result)
    assert row["anchor"].endswith("tiny.pdmodel") and list(row["members"]) == ["params"] and PADDLE in row["results"]
    rows = {r["path"].rsplit("/", 1)[-1]: r["status"] for r in result.report if r.get("kind") == "file"}
    assert rows == {"tiny.pdmodel": "claimed", "tiny.pdiparams": "claimed"}
    expected = oracle(SAMPLES / "legacy" / "tiny.pdiparams")
    model = _model(tmp_path / "tiny.pdmodel")
    assert model.errors == [] and model.program_format() == "protobuf"
    mapping = model.mapping()
    assert mapping["mapping"] == "verified" and mapping["mapping_errors"] == []
    assert [(n, i["record"]) for n, i in mapping["tensors"].items()] == [(n, k) for k, n in enumerate(SORTED)]
    assert oracle(SAMPLES / "legacy" / "tiny.pdmodel")["mapping"]["sorted_rule_mismatches"] == []
    tensor = model.tensor("fc_0.w_0")
    assert (tensor.name, tensor.get_shape(), tensor.get_type()) == ("fc_0.w_0", [4, 3], "F32")
    assert tensor.get_offsets()[0] == expected["records"][1]["data_offset"]
    assert "feed" not in mapping["tensors"] and "fetch" not in mapping["tensors"]


def test_the_pir_pair_maps_eight_of_eight(tmp_path: Path) -> None:
    for name in ("tiny.json", "tiny.pdiparams"):
        shutil.copy(SAMPLES / "pir" / name, tmp_path / name)
    row = _group_row(_groups(tmp_path))
    assert row["anchor"].endswith("tiny.json") and list(row["members"]) == ["params"]
    model = _model(tmp_path / "tiny.json")
    assert model.program_format() == "pir"
    assert model.status() == {"mapping": "verified", "tensors": {"present": 8}, "errors": []}
    assert model.tensor_names() == oracle(SAMPLES / "pir" / "tiny.json")["parameters_sorted"]
    pir = PaddlePirProgram.from_root(model.root_node()._value["program"])
    assert len(pir.ops()) == oracle(SAMPLES / "pir" / "tiny.json")["ops"] == 16
    graph = pir.graph()
    assert graph["unresolved"] == [] and sum(1 for n in graph["nodes"] if n["op_type"] == "parameter") == 8


def test_a_json_that_is_not_pir_beside_a_pdiparams_is_not_claimed(tmp_path: Path) -> None:
    (tmp_path / "net.json").write_text('{"base_code": {"magic": "other"}, "program": {}}')
    shutil.copy(SAMPLES / "pir" / "tiny.pdiparams", tmp_path / "net.pdiparams")
    result = _groups(tmp_path)
    assert [r for r in result.report if r.get("kind") == "group"] == []


def test_a_program_without_params_is_left_to_protobuf(tmp_path: Path) -> None:
    shutil.copy(SAMPLES / "legacy" / "tiny.pdmodel", tmp_path / "tiny.pdmodel")
    result = _groups(tmp_path)
    assert [r for r in result.report if r.get("kind") == "group"] == []
    row = next(r for r in result.report if r["path"].endswith("tiny.pdmodel"))
    assert row["status"] == "matched" and PROTOBUF in row["results"]


def test_the_info_pickle_joins_the_group(tmp_path: Path) -> None:
    import pickle

    (tmp_path / "m.pdmodel").write_bytes(tiny_program())
    (tmp_path / "m.pdiparams").write_bytes(tiny_params())
    info = {"fc_0.w_0": {"structured_name": "fc0.weight", "stop_gradient": False, "trainable": True}}
    (tmp_path / "m.pdiparams.info").write_bytes(pickle.dumps(info, protocol=2))
    row = _group_row(_groups(tmp_path))
    assert sorted(row["members"]) == ["info", "params"]
    assert _model(tmp_path / "m.pdmodel").info() == info


@pytest.mark.parametrize("program_name,params_name", [("__model__", "__params__"), ("model", "params"), ("__model__", "params")])
def test_legacy_names_pair_up(tmp_path: Path, program_name: str, params_name: str) -> None:
    (tmp_path / program_name).write_bytes(tiny_program())
    (tmp_path / params_name).write_bytes(tiny_params())
    row = _group_row(_groups(tmp_path))
    assert row["anchor"].endswith(program_name) and row["members"]["params"].endswith(params_name)
    assert _model(tmp_path / program_name).status()["mapping"] == "verified"


def test_a_bare_model_file_that_is_not_a_program_is_not_claimed(tmp_path: Path) -> None:
    (tmp_path / "model").write_bytes(b"\x08\x07\x12\x03abc" * 8)  # ONNX-shaped bytes
    (tmp_path / "params").write_bytes(tiny_params())
    assert [r for r in _groups(tmp_path).report if r.get("kind") == "group"] == []


def _variable_directory(directory: Path, missing: str = "") -> None:
    (directory / "__model__").write_bytes(tiny_program())
    shapes = {"fc_0.b_0": [3], "fc_0.w_0": [4, 3], "fc_1.b_0": [2], "fc_1.w_0": [3, 2]}
    for name, dims in shapes.items():
        if name != missing:
            count = 1
            for d in dims:
                count *= d
            (directory / name).write_bytes(record(FP32, dims, f32(*range(count))))


def test_per_variable_files_map_by_name(tmp_path: Path) -> None:
    _variable_directory(tmp_path)
    row = _group_row(_groups(tmp_path))
    assert row["anchor"].endswith("__model__") and sorted(row["members"]) == [f"var:{n}" for n in SORTED]
    model = _model(tmp_path / "__model__")
    assert model.status() == {"mapping": "verified", "tensors": {"present": 4}, "errors": []}
    assert model.tensor("fc_1.w_0").get_shape() == [3, 2]


def test_a_missing_variable_file_is_reported_missing(tmp_path: Path) -> None:
    _variable_directory(tmp_path, missing="fc_0.w_0")
    model = _model(tmp_path / "__model__")
    status = model.status()
    assert status["mapping"] == "partial" and status["tensors"] == {"present": 3, "missing": 1}
    assert model.mapping()["tensors"]["fc_0.w_0"]["status"] == "missing"


def test_shuffled_params_are_unverified_and_name_the_first_mismatch(tmp_path: Path) -> None:
    (tmp_path / "m.pdmodel").write_bytes(tiny_program())
    (tmp_path / "m.pdiparams").write_bytes(tiny_params(swap=True))
    model = _model(tmp_path / "m.pdmodel")
    mapping = model.mapping()
    assert mapping["mapping"] == "unverified" and model.tensor_names() == []
    assert mapping["mapping_errors"] == [{"index": 0, "name": "fc_0.b_0", "error": "dims [4, 3] but the program says [3]"}]


def test_a_dtype_disagreement_is_unverified(tmp_path: Path) -> None:
    (tmp_path / "m.pdmodel").write_bytes(tiny_program())
    params = tiny_params()
    (tmp_path / "m.pdiparams").write_bytes(record(3, [3], bytes(24)) + params[36:])  # INT64 where the program says FP32
    mapping = _model(tmp_path / "m.pdmodel").mapping()
    assert mapping["mapping"] == "unverified" and "I64" in mapping["mapping_errors"][0]["error"]


def test_a_count_mismatch_is_unverified(tmp_path: Path) -> None:
    (tmp_path / "m.pdmodel").write_bytes(tiny_program())
    (tmp_path / "m.pdiparams").write_bytes(tiny_params() + record(FP32, [1], f32(1.0)))
    mapping = _model(tmp_path / "m.pdmodel").mapping()
    assert mapping["mapping"] == "unverified" and "5 records" in mapping["mapping_errors"][0]["error"]
    (tmp_path / "m.pdiparams").write_bytes(tiny_params()[:142])  # complete records, but fewer than names
    mapping = _model(tmp_path / "m.pdmodel").mapping()
    assert mapping["mapping"] == "unverified" and mapping["tensors"]["fc_1.w_0"]["status"] == "missing"


def test_a_truncated_params_file_names_every_finished_record_and_a_complete_one_verifies(tmp_path: Path) -> None:
    (tmp_path / "m.pdmodel").write_bytes(tiny_program())
    params = tiny_params()
    path = tmp_path / "m.pdiparams"
    path.write_bytes(params[:120])  # records 0 and 1 are whole, record 2 is cut
    status = _model(tmp_path / "m.pdmodel").status()
    assert status["mapping"] == "partial" and status["tensors"] == {"present": 2, "partial": 1, "missing": 1}
    path.write_bytes(params)
    assert _model(tmp_path / "m.pdmodel").status()["mapping"] == "verified"


def test_resume_of_a_group_parse_gives_a_verified_mapping(tmp_path: Path) -> None:
    (tmp_path / "m.pdmodel").write_bytes(tiny_program())
    params = tiny_params()
    path = tmp_path / "m.pdiparams"
    path.write_bytes(params[:120])
    data = pparse.FileData(path=str(tmp_path / "m.pdmodel"))
    extraction = pparse.BytesExtraction(name="m.pdmodel", reader=pparse.Range(data.open(), data.length))
    root = pparse.default_registry().parser(PADDLE)()(extraction, "paddle").new_result_root()
    with quiet():
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        state = pparse.save_xml_string(extraction, fidelity="resume")
        path.write_bytes(params)
        resumed = pparse.load_xml(state.encode(), allow_append=True).results()["paddle"]
        resumed.load()
    view = PaddleModel.from_root(resumed)
    assert view.status() == {"mapping": "verified", "tensors": {"present": 4}, "errors": []}


def test_persistables_exclude_feed_fetch_and_raw_and_non_persistables() -> None:
    from thirdparty.pparse.lazy.paddle.program import raw_persistable_names

    variables = [var_desc("feed", FEED_MINIBATCH, True), var_desc("fetch", 10, True), var_desc("rd", 17, True),
                 var_desc("b", persistable=True, dims=[1]), var_desc("a", persistable=True, dims=[1]), var_desc("t", dims=[1])]  # fmt: skip
    assert raw_persistable_names(program_bytes(variables)) == ["a", "b"]
    assert raw_persistable_names(b"\xff" * 40) == [] and raw_persistable_names(b"") == []


def test_the_group_audit_is_clean_and_xml_round_trips(tmp_path: Path) -> None:
    from thirdparty.pparse.lib.audit import audit

    for name in ("tiny.pdmodel", "tiny.pdiparams"):
        shutil.copy(SAMPLES / "legacy" / name, tmp_path / name)
    result = _groups(tmp_path)
    group = next(iter(result.groups.values()))
    assert group.extraction.results()["paddle"].value["program_format"] == "protobuf"
    report = audit(result.root)
    assert report.ok, str(report)
    for fidelity in ("index", "values", "resume"):
        text = pparse.save_xml_string(result.root, fidelity=fidelity)
        assert "paddle" in text
        assert pparse.load_xml(text.encode()) is not None
