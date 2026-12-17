"""Synthetic RKNN and optional digest-pinned Rockchip exports."""

import base64
import hashlib
import io
import json
import os
import struct
from pathlib import Path

import pytest
from fixtures_tflite import FB, i32, string, table, tables, u8, u32, vec
from pparse_fixtures import DATA_DIR, bytes_extraction, roundtrip

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.rknn import configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.rknn import Rknn

BODY = (DATA_DIR / "rknn/tiny.rknn").read_bytes()
END = 64 + struct.unpack_from("<Q", BODY, 16)[0]


def parse(buf):
    return Rknn(tolerant=False).from_bytesio(io.BytesIO(buf))


def block(data):
    return struct.pack("<Q", len(data)) + data


def legacy(n=2):
    return (
        b"RKNN"
        + bytes(4)
        + struct.pack("<Q", 1)
        + block(b"ab")
        + block(
            json.dumps(
                {
                    "const_tensor": [
                        {"tensor_id": 0, "offset": 0, "len": n, "size": [2], "dtype": {"vx_type": "VSI_NN_TYPE_UINT8"}}
                    ]
                }
            ).encode()
        )
    )


def custom(offset=4):
    items = [
        {
            "vx_kernel_bin_offset": 0,
            "vx_kernel_bin_len": 4,
            "op_lib_x86_offset": offset,
            "op_lib_x86_len": 5,
            "op_lib_aarch64_offset": 9,
            "op_lib_aarch64_len": 6,
        }
    ]
    return (
        struct.pack("<8sQQ", b"RKNN", 2, 0)
        + block(b'{"nodes":[]}')
        + block(json.dumps(items).encode())
        + block(b"SHDR\x7fELFx\x7fELFyz")
    )


def test_rknn_probe():
    for data in (BODY, BODY[64:END], legacy(), custom()):
        assert probe(ProbeInput("x", "x", len(data), data)).rank == Rank.STRUCTURE
    for p in DATA_DIR.rglob("*"):
        if p.is_file() and p.suffix != ".rknn":
            with p.open("rb") as stream:
                head = stream.read(4096)
            assert probe(ProbeInput(p.name, str(p), p.stat().st_size, head)) is None
    assert probe(ProbeInput("x.rknn", "x.rknn", 0, b"")).rank == Rank.EXTENSION


def test_rknn_tensors_graph():
    for data in (BODY, BODY[64:END]):
        obj = parse(data)
        assert obj.complete
        assert obj.metadata()["inner"]["compiler"] == "synthetic"
        w = obj.tensors()[2]
        assert not w.record["data"].is_loaded()
        assert w.record["quantization"]["scale"] == 1 / 128
        (graph,) = obj.graph()["subgraphs"]
        assert not graph["errors"]
        assert graph["nodes"][0]["outputs"] == [3, -1]
        assert graph["nodes"][0]["inputs"] == [1, 2]
        assert graph["outputs"] == [3]
        assert not w.record["data"].is_loaded()
        assert w.as_array() == [4, -1]
        assert data[w.record["offset"] :][:2] == w.get_data_bytes()
        assert obj.coverage()["known"] <= len(data)


@pytest.mark.parametrize("raw", [BODY, custom(), legacy()])
@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_rknn_xml_offset(raw, fidelity):
    source = bytes_extraction(b"prefix" + raw + b"tail").data()
    part = pparse.BytesExtraction(name="model.rknn", reader=pparse.Range(source.open(6), len(raw)))
    root = configure_pparser()(part).new_result_root()
    root.load()
    report = audit(part)
    assert report.ok, str(report)
    first, restored, second = roundtrip(part, fidelity=fidelity)
    assert first == second
    if raw == BODY:
        assert Rknn(extraction=part).tensors()[2].get_data_bytes() == b"\x04\xff"
        if fidelity == "resume":
            assert Rknn(extraction=restored).metadata()["json"]["version"] == "example"
    elif raw == legacy():
        assert Rknn(extraction=part).tensors()[0].get_data_bytes() == b"ab"
    else:
        libs = [c for c in part.children() if c.name().endswith(".so")]
        assert [c.open().read(10) for c in libs] == [b"\x7fELFx", b"\x7fELFyz"]


@pytest.mark.parametrize(
    "raw,cuts",
    [
        (BODY, [1, 10, 31, 65, END - 1, END + 4, len(BODY) - 1]),
        (custom(), [25, 35, 75, len(custom()) - 1]),
        (legacy(), [8, 25, 33]),
    ],
)
def test_rknn_resume(raw, cuts):
    data = pparse.SplicedData(bytes_extraction(raw).data())
    source = pparse.BytesExtraction(name="model.rknn", reader=pparse.Range.open_ended(data.open()))
    root = configure_pparser()(source).new_result_root()
    start = 0
    for end in cuts:
        data.add(start, end - start)
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        start = end
    data.add(start, len(raw) - start)
    data.finalize()
    root.load()
    obj = Rknn(extraction=source)
    other = parse(raw)
    assert obj.graph() == other.graph()
    assert obj.coverage() == other.coverage()
    assert len(source.children()) == len(other._extraction.children())


def test_rknn_hostile():
    for raw in (custom(3), legacy(3), b"no match", BODY[:16] + b"\xff" * 8, BODY[:END] + b"\xff" * 8):
        with pytest.raises(pparse.UnsupportedFormatException):
            parse(raw)
    t = 64 + struct.unpack_from("<I", BODY, 64)[0]
    v = t - struct.unpack_from("<i", BODY, t)[0]
    slot = t + struct.unpack_from("<H", BODY, v + 8)[0]
    vec = slot + struct.unpack_from("<I", BODY, slot)[0]
    for pos, num in [(64, 0xFFFFFFFF), (t, 0), (t, t + 1), (slot, 0), (vec, 0xFFFFFFFF), (vec + 4, 0)]:
        bad = bytearray(BODY)
        struct.pack_into("<I", bad, pos, num)
        with pytest.raises(pparse.UnsupportedFormatException):
            parse(bad)
    assert not parse(BODY[:-1]).complete


def test_rknn_unknown():
    encrypted = parse(b"CYPTRKNNabc")
    assert encrypted.coverage()["regions"][0]["kind"] == "encrypted"
    unknown = parse(struct.pack("<8sQQ", b"RKNN", 77, 2) + b"xx")
    assert unknown.coverage()["regions"][-1]["offset"] == 24
    assert unknown.metadata() == {"version": 77}


LAB = json.loads((DATA_DIR.parent / "labs/rknn/samples.json").read_text())
EXPECTED = {
    "dual_residual_custom": [(11, 7, 0)],
    "v6": [(11, 7, 2)],
    "multiple_input_demo": [(13, 5, 4)],
    "v2": [(144, 33, 59)],
    "vad": [(359, 145, 185)],
    "mobilenet_v2": [(178, 60, 108), (175, 59, 54), (175, 59, 54)],
    "mobilenet_v2_for_rk3562": [(180, 60, 108), (177, 59, 54), (177, 59, 54)],
}


@pytest.mark.parametrize("digest", list(LAB), ids=[r["id"] for r in LAB.values()])
def test_rknn_lab(digest):
    name = LAB[digest]["id"]
    if not os.getenv("RKNN_LAB"):
        pytest.skip("set RKNN_LAB to the local sample directory")
    path = Path(os.environ["RKNN_LAB"]) / (name + ".rknn")
    if not path.exists():
        pytest.skip("optional export absent")
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    obj = parse(raw)
    assert obj.complete
    version = obj.metadata()["version"]
    match = probe(ProbeInput(path.name, str(path), len(raw), raw[:4096], raw[-4096:]))
    assert f"v{version}" in match.reason
    assert match.rank == (Rank.MAGIC if version == 1 else Rank.STRUCTURE)
    graph = obj.graph()
    assert not graph["errors"]
    assert len(graph["subgraphs"]) == (1 if name in ("v4099", "v4100") else len(EXPECTED.get(name, [])))
    for index, (count, ops, matches) in enumerate(EXPECTED.get(name, [])):
        tensors = obj.tensors(index)
        inner = graph["subgraphs"][index]
        assert (len(tensors), len(inner["nodes"])) == (count, ops)
        constants = [t for t in tensors if t.record["kind"] in (4, 5)]
        assert sum(t.record["size_matches"] for t in constants if "storage_alias" not in t.record) == matches
        if name.startswith("mobilenet_v2") and index:
            aliases = [t for t in constants if "storage_alias" in t.record]
            assert len(aliases) == 54
            assert all(t.record["stored_nbytes"] == 0 for t in aliases)
        for t in constants:
            r = t.record
            if r["nbytes"]:
                if "storage_alias" not in r:
                    assert not r["data"].is_loaded()
                assert t.get_data_bytes() == raw[r["offset"] : r["offset"] + r["nbytes"]]
            else:
                assert r["data"] is None
    if name in ("v4099", "v4100"):
        expect = (284, 500, 86, 122) if name == "v4099" else (53, 99, 33, 60)
        tensors = obj.tensors()
        stored = [t for t in tensors if t.record["data"] is not None]
        assert (len(obj.tasks()), len(tensors), len(graph["subgraphs"][0]["nodes"]), len(stored)) == expect
        assert audit(obj._extraction).ok
        for tensor in stored:
            r = tensor.record
            assert not r["data"].is_loaded()
            assert tensor.get_data_bytes() == raw[r["offset"] : r["offset"] + r["nbytes"]]
        command_base = obj.root_node().value["rv"]["command_offset"]
        if name == "v4099":
            rv = obj.root_node().value["rv"]
            registers = [{c["register"]: c["value"] for c in obj.commands(i)} for i in range(len(obj.tasks()))]
            base = command_base + rv["command_length"]
            bindings = 0
            for row in rv["metadata"]["subgraph_tensors"]:
                if row["category"] != "WEIGHT":
                    continue
                for info in row["taskinfos"]:
                    first = info["task_start"]
                    for task in registers[first : first + info["task_number"]]:
                        if info["addr_regofs"] in task:
                            assert task[info["addr_regofs"]] == base - rv["task_offset"] + row["offset"]
                            bindings += 1
            assert bindings == 428
        if name == "v4100":
            pairs = set()
            for i in range(len(obj.tasks())):
                registers = {(c["register"], c["tag"]): c["value"] for c in obj.commands(i)}
                if (0x1110, 0x0201) in registers and (0x5020, 0x2001) in registers:
                    pairs.add((registers[0x1110, 0x0201], registers[0x5020, 0x2001]))
            conv = [
                n for n in graph["subgraphs"][0]["nodes"] if n["op_type"].startswith("Conv") and len(n["inputs"]) == 3
            ]
            assert len(conv) == 29
            inner = graph["subgraphs"][0]
            assert [w["tensor"] for w in inner["auxiliary_writes"]] == [91]
            assert inner["unresolved"] == [91, 93]
            bindings = {binding["tensor"]: binding["references"] for binding in inner["command_bindings"]}
            assert len(bindings[91]) == 25
            assert 93 not in bindings
            assert inner["auxiliary_bypasses"] == [{
                "operator": 31, "tensor": 93, "task": 52, "source_tensor": 92, "output_tensor": 94,
                "source_read_offset": 0xE070, "output_write_offset": 0xDEB8,
            }]
            (transfer,) = inner["auxiliary_transfers"]
            assert (transfer["source_tensor"], transfer["tensor"]) == (90, 91)
            assert (transfer["source_read_task"], transfer["producer_task"], transfer["consumer_task"]) == (38, 41, 42)
            weight = tensors[96].record
            assert weight["storage_binding"]["task"] == 47 and weight["nbytes"] == 32256
            assert any(
                c["offset"] == weight["storage_binding"]["command_offset"]
                and c["register"] == 0x1110
                and c["value"] == weight["offset"] - command_base
                for c in obj.commands(47)
            )
            assert inner["nodes"][1]["task_indices"] == [0]
            for op in conv:
                assert op["task_indices"]
                task_pairs = []
                for task_index in op["task_indices"]:
                    values = {(r["register"], r["tag"]): r["value"] for r in obj.commands(task_index)}
                    task_pairs.append((values.get((0x1110, 0x0201)), values.get((0x5020, 0x2001))))
                assert tuple(tensors[i].record["offset"] - command_base for i in op["inputs"][1:]) in task_pairs
            for op in conv:
                assert tuple(tensors[i].record["offset"] - command_base for i in op["inputs"][1:]) in pairs
    if name == "vad":
        inner = graph["subgraphs"][0]
        assert inner["unresolved"] == [307, 313, 315]
        assert any(n["outputs"] == [-1, 283, 284, -1] for n in inner["nodes"])
        assert len(obj.tasks()) == 424
        bindings = {row["tensor"]: row["references"] for row in inner["command_bindings"]}
        assert sum(map(len, bindings.values())) == 1051
        for tensor, expected in {
            307: [(322, "write", 0), (323, "write", 8), (324, "write", 24), (325, "read", 0)],
            313: [(328, "write", 0), (329, "read", 0)],
            315: [(330, "write", 0), (331, "write", 2112), (332, "read", 0)],
        }.items():
            assert [(r["task_indices"][0], r["access"], r["tensor_offset"]) for r in bindings[tensor]] == expected
    if name == "v2":
        assert graph["subgraphs"][0]["unresolved"] == [92]
        assert "task_indices" not in graph["subgraphs"][0]["nodes"][32]
        tasks = obj.tasks()
        assert (len(tasks), tasks[0]["tensor"], tasks[0]["section"]) == (51, 93, 94)
        assert next(obj.commands(0)) == {
            "offset": tasks[0]["offset"], "register": 0x1004, "value": 14, "tag": 0, "name": None,
        }
    if name == "legacy":
        assert len(graph["nodes"]) == 49 and len(graph["edges"]) == 56
        constants = [t for t in obj.tensors() if t.record["kind"] == "const_tensor"]
        assert len(constants) == 42
        assert (
            b"".join(t.get_data_bytes() for t in sorted(constants, key=lambda t: t.record["offset"]))
            == raw[24:11702136]
        )
    if name == "v6":
        assert obj.tensors()[3].record["offset"] == 9152
    if name == "resize":
        from thirdparty.pparse.scan import ScanConfig, Scanner

        rows = Scanner(ScanConfig()).scan(str(path)).report
        assert sum("thirdparty.pparse.lazy.elf" in r.get("results", {}) for r in rows) == 2


def test_rknn_unknown_inner_and_json_depth():
    data = bytearray(BODY)
    t = 64 + struct.unpack_from("<I", data, 64)[0]
    v = t - struct.unpack_from("<i", data, t)[0]
    struct.pack_into("<I", data, t + struct.unpack_from("<H", data, v + 4)[0], 99)
    obj = parse(data)
    assert obj.metadata()["inner"]["version"] == 99
    assert obj.metadata()["json"]["version"] == "example"
    assert not obj.graph()["subgraphs"]
    assert any(r["name"] == "unknown model" for r in obj.coverage()["regions"])
    with pytest.raises(pparse.UnsupportedFormatException):
        parse(BODY[:END] + block(b'{"x":' + b"[" * 1000 + b"]" * 1000 + b"}"))


def test_rknn_nested_boundary():
    raw = bytes_extraction(BODY).data()
    source = pparse.BytesExtraction(name="cut.rknn", reader=pparse.Range(raw.open(), len(BODY) - 1))
    root = configure_pparser()(source).new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    assert len(source.children()) == 1
    assert "graph" not in root.value


def test_rknn_rv_and_remainder():
    obj = parse(
        struct.pack("<8sQQ40x", b"RKNN", 0x1003, 4) + b"1234" + block(b'{"target_platform":["rv1106"]}') + b"end"
    )
    assert obj.metadata()["json"]["target_platform"] == ["rv1106"]
    assert [(r["offset"], r["length"]) for r in obj.coverage()["regions"]] == [(4, 4), (24, 40), (64, 4), (106, 3)]


def rv_fixture(command_offset=0):
    metadata = base64.b64encode(
        json.dumps(
            {
                "model_version": 0x1003,
                "target_platform": "rv1106",
                "subgraph_tensor_num": 1,
                "subgraph_tensors": [
                    {
                        "name": "weight",
                        "category": "WEIGHT",
                        "offset": 0,
                        "dtype": "INT8",
                        "shape": [2],
                        "orig_shape": [2],
                    }
                ],
                "operators": [{"type": "Conv", "inputs": [0], "outputs": []}],
            }
        ).encode()
    )
    header = struct.pack("<4I48x", len(metadata), 64, 1, 8)
    task = struct.pack("<10I24x", 1, 0, command_offset, 0, 0, 3, 29, 768, 131071, 0)
    command = struct.pack("<HIH", 0x1110, 72, 0x201)
    payload = header + metadata + bytes(-len(metadata) % 64) + task + command + b"ab"
    return struct.pack("<8sQQ40x", b"RKNN", 0x1003, len(payload)) + payload + block(b'{"nodes":[]}')


def test_rknn_rv_xml_and_bounded_commands():
    raw = rv_fixture()
    data = bytes_extraction(b"prefix" + raw + b"after").data()
    part = pparse.BytesExtraction(name="rv.rknn", reader=pparse.Range(data.open(6), len(raw)))
    root = configure_pparser()(part).new_result_root()
    root.load()
    obj = Rknn(extraction=part)
    (task,) = obj.tasks()
    (command,) = obj.commands(0)
    assert (task["operator_index"], task["enable_mask"], task["interrupt_mask"], task["register_count"]) == (
        3,
        29,
        768,
        1,
    )
    assert command == {
        "offset": task["offset"],
        "register": 0x1110,
        "value": 72,
        "tag": 0x201,
        "name": "weight_base_address",
    }
    first, restored, second = roundtrip(part, fidelity="resume")
    assert first == second
    assert audit(part).ok
    (restored_tensor,) = Rknn(extraction=restored).tensors()
    assert restored_tensor.get_data_bytes() == b"ab"
    assert obj.graph()["subgraphs"][0]["errors"] == []
    with pytest.raises(pparse.UnsupportedFormatException, match="outside command block"):
        parse(rv_fixture(command_offset=8))
    high_word = bytearray(raw)
    struct.pack_into("<I", high_word, task["offset"] - 64 + 12, 1)
    with pytest.raises(pparse.UnsupportedFormatException, match="outside command block"):
        parse(high_word)
    for cut in (5, 52, task["offset"] + 4, len(raw) - 2):
        growing = pparse.SplicedData(bytes_extraction(raw).data())
        growing.add(0, cut)
        ext = pparse.BytesExtraction(name="resume.rknn", reader=pparse.Range.open_ended(growing.open()))
        resumed = configure_pparser()(ext).new_result_root()
        with pytest.raises(pparse.EndOfDataException):
            resumed.load()
        growing.add(cut, len(raw) - cut)
        growing.finalize()
        resumed.load()
        assert list(Rknn(extraction=ext).commands(0)) == [command]


def test_rknn_rv_controlled_compiler_exports():
    directory = os.getenv("RKNN_CONV_LAB")
    if not directory:
        pytest.skip("set RKNN_CONV_LAB to a directory of Toolkit2 controlled outputs")
    exported = {
        v: Rknn(tolerant=False).open_fpath(str(Path(directory) / f"rv1106-{v}" / "probe.rknn"))
        for v in ("base", "repeat", "weight", "stride")
    }
    base = exported["base"]
    baseline = base.graph()["subgraphs"][0]
    stride = exported["stride"].graph()["subgraphs"][0]
    assert baseline["nodes"][1]["command_attributes"]["strides"] == [1, 1]
    assert stride["nodes"][1]["command_attributes"]["strides"] == [2, 2]
    for graph in (baseline, stride):
        assert graph["nodes"][1]["command_attributes"]["dilations"] == [1, 1]
        assert graph["nodes"][1]["command_attributes"]["kernel_shape"] == [3, 3]
        assert [(t["producer_task"], t["consumer_task"]) for t in graph["auxiliary_transfers"]] == [(1, 2)]
    assert baseline["auxiliary_writes"] == [{"operator": 2, "tensor": 5, "task": 1, "command_offset": 1464}]
    assert stride["auxiliary_writes"] == []
    assert baseline["unresolved"] == stride["unresolved"] == [5]
    (first_write,) = [r for r in base.commands(0) if r["register"] == 0x1070 and r["tag"] == 0x201]
    bad = bytearray((Path(directory) / "rv1106-base/probe.rknn").read_bytes())
    struct.pack_into("<I", bad, first_write["offset"] + 2, first_write["value"] + 16)
    broken_anchor = parse(bad).graph()["subgraphs"][0]
    assert "auxiliary_writes" not in broken_anchor
    assert broken_anchor["unresolved"] == [5]
    for name in ("repeat", "weight"):
        assert [list(base.commands(i)) for i in range(4)] == [list(exported[name].commands(i)) for i in range(4)]
    base_weights = base.tensors()[1].get_data_bytes()
    changed = exported["weight"].tensors()[1].get_data_bytes()
    assert base_weights == exported["repeat"].tensors()[1].get_data_bytes()
    assert [i for i, (x, y) in enumerate(zip(base_weights, changed)) if x != y] == [141]
    for model, vals in [(base, [9, 16, 256]), (exported["stride"], [18, 8, 64])]:
        assert [
            command["value"]
            for command in model.commands(0)
            if command["name"] in {"stride_dilation", "output_width", "output_pixel_count"}
        ] == vals
    for target, sizes in [("rk3562", [576, 0, 0]), ("rk3588", [1152, 0, 0])]:
        dynamic = Rknn(tolerant=False).open_fpath(str(Path(directory) / f"{target}-dynamic" / "probe.rknn"))
        weights = [next(t for t in dynamic.tensors(i) if t.name == "w").record for i in range(3)]
        assert [weight.get("stored_nbytes", weight["nbytes"]) for weight in weights] == sizes
        assert all(
            weight["storage_alias"]["graph"] == 0 and weight["data"] is weights[0]["data"] for weight in weights[1:]
        )


def test_rknn_shared_weights_and_xml():
    raw = (DATA_DIR / "rknn/shared.rknn").read_bytes()
    model = parse(raw)
    a, b, c, d = model.tensors(1)
    assert a.record["section"] == 2
    assert a.record["storage_alias"] == {"graph": 0, "tensor": 0, "section": 1}
    assert a.record["stored_nbytes"] == 0
    assert not a.record["data"].is_loaded()
    assert a.record["data"] is model.tensors(0)[0].record["data"]
    assert [t.record["nbytes"] for t in (b, c, d)] == [0, 0, 2]
    assert all("storage_alias" not in t.record for t in (b, c, d, model.tensors(2)[3]))
    assert audit(model._extraction).ok
    first, restored, second = roundtrip(model._extraction, fidelity="resume")
    assert first == second
    assert Rknn(extraction=restored).tensors(1)[0].get_data_bytes() == b"\x07\x0b"

    slot = model._model()["share_weights"].tell()
    bad = bytearray(raw)
    struct.pack_into("<I", bad, slot + 4, 0)
    with pytest.raises(pparse.UnsupportedFormatException, match="forward reference"):
        parse(bad)
    struct.pack_into("<I", bad, slot + 4, 0xFFFFFFFF)
    with pytest.raises(pparse.UnsupportedFormatException, match="outside FlatBuffer"):
        parse(bad)


@pytest.mark.parametrize("target", ["rk3562", "rk3588"])
def test_rknn_dual_conv_dynamic_weights(target):
    directory = os.getenv("RKNN_DUAL_LAB")
    if not directory:
        pytest.skip("set RKNN_DUAL_LAB to the controlled dual Conv outputs")

    def open_model(key):
        return Rknn(tolerant=False).open_fpath(str(Path(directory) / f"{target}-{key}" / "probe.rknn"))

    def weights(model, graph):
        return {t.name: t for t in model.tensors(graph) if t.name in {"a", "b"}}

    baseline = {name: t.get_data_bytes() for name, t in weights(open_model("base"), 0).items()}
    assert baseline["a"] != baseline["b"]
    for variant in ("base", "reverse", "a", "b"):
        dynamic = open_model(variant)
        assert dynamic.metadata()["inner"]["dynamic_shapes"] == [[[1, 8, size, size] for size in (32, 24, 16)]]
        for graph_index, size in enumerate((32, 24, 16)):
            key = f"{variant}-{size}" if variant in {"a", "b"} else str(size)
            independently_stored = weights(open_model(key), 0)
            for name, tensor in weights(dynamic, graph_index).items():
                data = tensor.get_data_bytes()
                assert data == independently_stored[name].get_data_bytes()
                assert (data != baseline[name]) == (variant == name)
                if graph_index:
                    assert tensor.record["storage_alias"]["graph"] == 0
                    assert tensor.record["stored_nbytes"] == 0


def test_rknn_operator_table_controls():
    directory = os.getenv("RKNN_OP_LAB")
    if not directory:
        pytest.skip("set RKNN_OP_LAB to the RKNN controlled operator outputs")

    def load(target, variant):
        return Rknn(tolerant=False).open_fpath(str(Path(directory) / f"{target}-{variant}" / "probe.rknn"))

    def operation(model, op):
        return next(n for n in model.graph()["subgraphs"][0]["nodes"] if n["op_type"] == op)

    for variant, attrs in {
        "base": {"pads": [1, 1, 1, 1], "auto_pad": "NOTSET"},
        "repeat": {"pads": [1, 1, 1, 1], "auto_pad": "NOTSET"},
        "dilation_h": {"dilations": [2, 1], "pads": [2, 1, 2, 1]},
        "dilation_w": {"dilations": [1, 2], "pads": [1, 2, 1, 2]},
        "stride_h": {"strides": [2, 1], "pads": [1, 1, 0, 1]},
        "stride_w": {"strides": [1, 2], "pads": [1, 1, 1, 0]},
        "shift_h": {"pads": [0, 1, 2, 1]},
        "shift_w": {"pads": [1, 0, 1, 2]},
        "pointwise": {"kernel_shape": [1, 1]},
        "kernel_w": {"kernel_shape": [1, 3]},
        "kernel_h": {"kernel_shape": [3, 1]},
    }.items():
        actual = operation(load("rk3562", variant), "Conv")["attributes"]
        assert {k: actual[k] for k in attrs} == attrs

    for name, perm in [("transpose", [0, 2, 3, 1]), ("transpose_swap", [0, 3, 2, 1])]:
        assert operation(load("rk3562", name), "Transpose")["attributes"]["perm"] == perm

    for variant, axis, size in [("softmax_c", 1, 512), ("softmax_w", 3, 1024)]:
        assert operation(load("rk3562", variant), "exSoftmax13")["attributes"]["axis"] == axis
        model = load("rv1106", variant)
        (weight,) = [t for t in model.tensors() if t.record.get("storage_binding")]
        assert weight.get_type() == "F16"
        assert weight.record["nbytes"] == size
        assert not weight.record["data"].is_loaded()
        assert len(weight.get_data_bytes()) == size
        assert weight.record["index"] not in model.graph()["subgraphs"][0]["unresolved"]

    for variant, attrs in {
        "dilation_h": {"dilations": [2, 1], "pad_top": 2, "pad_left": 1},
        "dilation_w": {"dilations": [1, 2], "pad_top": 1, "pad_left": 2},
        "stride_h": {"strides": [2, 1]},
        "stride_w": {"strides": [1, 2]},
        "shift_h": {"pad_top": 0, "pad_left": 1},
        "shift_w": {"pad_top": 1, "pad_left": 0},
        "pointwise": {"kernel_shape": [1, 1]},
        "kernel_w": {"kernel_shape": [1, 3]},
        "kernel_h": {"kernel_shape": [3, 1]},
    }.items():
        actual = operation(load("rv1106", variant), "Conv")["command_attributes"]
        assert {k: actual[k] for k in attrs} == attrs

    for variant, expected in [
        ("transpose", [(5, 1, 2), (7, 3, 4)]),
        ("tap", [(5, 1, 2), (7, 3, 4), (8, 6, 7)]),
        ("reshape", [(6, 1, 2)]),
        ("reshape_flat", [(6, 1, 2)]),
    ]:
        model = load("rv1106", variant)
        inner = model.graph()["subgraphs"][0]
        transfers = inner["auxiliary_transfers"]
        assert [(t["tensor"], t["producer_task"], t["consumer_task"]) for t in transfers] == expected
        bindings = {row["tensor"]: row["references"] for row in inner["command_bindings"]}
        for tensor, write, read in expected:
            assert [(r["task_indices"], r["access"]) for r in bindings[tensor]] == [([write], "write"), ([read], "read")]
        assert "auxiliary_bypasses" not in inner

    # This lowering reads and writes the main tensors directly. Its extra
    # input has no verified transfer despite use of the same Reshape op name.
    direct = load("rv1106", "softmax_reshape").graph()["subgraphs"][0]
    assert 10 in direct["unresolved"]
    assert all(row["tensor"] != 10 for row in direct.get("auxiliary_transfers", []))
    assert 10 not in {row["tensor"] for row in direct["command_bindings"]}
    (bypass,) = direct["auxiliary_bypasses"]
    assert (bypass["operator"], bypass["tensor"], bypass["task"]) == (4, 10, 333)
    assert (bypass["source_tensor"], bypass["output_tensor"]) == (9, 11)

    reference = load("rk3562", "base")
    conv = operation(reference, "Conv")
    bad = bytearray((Path(directory) / "rk3562-base/probe.rknn").read_bytes())
    struct.pack_into("<I", bad, conv["attributes"]["slot_8"]["offset"], 0xFFFFFFFF)
    fallback = operation(parse(bad), "Conv")
    assert "strides" not in fallback["attributes"]
    assert fallback["attributes"]["slot_8"] == conv["attributes"]["slot_8"]


def compiled_command_fixture(command_index=8, overlap=False):
    footer = b"".join(
        struct.pack("<HIH", register, 0, tag)
        for register, tag in ((0x10, 0x101), (0x14, 0x101), (0, 0x41), (8, 0x81))
    )
    writes = struct.pack("<HIH", 0x4020, 0, 0x1001) + struct.pack("<HIH", 0x1070, 4, 0x201)
    commands = writes + footer + b"opaque-padding!!" + writes + footer
    descriptors = b"".join(
        struct.pack("<10I", 0, 0, 24, 768, 131071, 0, count, 0, offset, 0)
        for offset, count in ((64, 2), (0, 2), (72, 1) if overlap else (64, 2))
    )
    tensors = [
        table({2: u8(kind), 5: string(name), 18: u32(section)})
        for kind, name, section in ((1, "input", 0), (3, "scratch", 0), (2, "output", 0), (9, "regcmd", 1), (10, "task", 2))
    ]
    graph = table({
        0: tables(tensors),
        1: tables([table({1: string("Reshape"), 4: vec("i", [0, 1]), 5: vec("i", [2])})]),
        2: vec("i", [0]),
        3: vec("i", [2]),
        7: tables([table({0: string("scratch"), 1: vec("Q", [0, 4 | (command_index << 32)]), 2: u32(4)})]),
    })
    sections = tables([table({}), table({0: vec("bytes", commands)}), table({0: vec("bytes", descriptors)})])
    payload = FB().build({0: u32(6), 2: tables([graph]), 20: sections}, b"RKNN")
    return struct.pack("<8sQQ40x", b"RKNN", 6, len(payload)) + payload + block(b'{"nodes":[]}')


def test_rknn_compiled_command_ranges_and_xml():
    raw = compiled_command_fixture()
    data = bytes_extraction(b"prefix" + raw + b"after").data()
    part = pparse.BytesExtraction(name="task.rknn", reader=pparse.Range(data.open(6), len(raw)))
    configure_pparser()(part).new_result_root().load()
    obj = Rknn(extraction=part)
    first, second, third = obj.tasks()
    assert first["offset"] == third["offset"] == second["offset"] + 64
    assert first["descriptor_offset"] + 40 == second["descriptor_offset"]
    assert list(obj.commands(0)) == list(obj.commands(2))
    assert next(obj.commands(1))["offset"] == second["offset"]
    inner = obj.graph()["subgraphs"][0]
    assert inner["unresolved"] == [1]
    assert inner["nodes"][0]["task_indices"] == [0, 1, 2]
    (binding,) = inner["command_bindings"]
    assert binding["tensor"] == 1
    assert [(r["task_indices"], r["tensor_offset"]) for r in binding["references"]] == [([1], 0), ([0, 2], 4)]
    assert any(r["offset"] <= second["offset"] + 48 < r["offset"] + r["length"] for r in obj.coverage()["regions"])
    first_xml, restored, second_xml = roundtrip(part, fidelity="resume")
    assert audit(part).ok
    assert first_xml == second_xml
    assert Rknn(extraction=restored).graph() == obj.graph()
    assert Rknn(extraction=restored).tasks() == obj.tasks()


@pytest.mark.parametrize("index", [2, 0xFFFFFFFF])
def test_rknn_invalid_command_binding(index):
    obj = parse(compiled_command_fixture(command_index=index))
    assert len(obj.tasks()) == 3
    inner = obj.graph()["subgraphs"][0]
    assert inner["unresolved"] == [1]
    assert "command_bindings" not in inner


def test_rknn_overlapping_command_ranges():
    obj = parse(compiled_command_fixture(overlap=True))
    assert obj.tasks() == []
    assert obj.graph()["subgraphs"][0]["unresolved"] == [1]


def test_rknn_invalid_relocation_vector_extent():
    raw = bytearray(compiled_command_fixture())
    graph = parse(raw)._model()["graphs"].value[0]
    slot = graph.tell() + graph.ctx()._field_offsets[7]
    vector = slot + struct.unpack_from("<I", raw, slot)[0]
    struct.pack_into("<I", raw, vector, 0xFFFFFFFF)
    obj = parse(raw)
    assert len(obj.tasks()) == 3
    assert "command_bindings" not in obj.graph()["subgraphs"][0]
    assert any(r["offset"] <= slot < r["offset"] + r["length"] for r in obj.coverage()["regions"])


def rknn_reshape_commands(extra_row=False, write_register=0x4020, read_index=1):
    write = struct.pack("<HIH", write_register, 128, 0x1001)
    read = struct.pack("<HIH", 0x5018, 64, 0x2001)
    tensors = [
        table({2: u8(kind), 5: string(name), 8: u32(size)})
        for kind, name, size in ((1, "source", 32), (5, "shape", 16), (3, "source_exSecondary", 1), (2, "result", 32))
    ]
    rows = [
        table({0: string("source"), 1: vec("Q", [read_index << 32])}),
        table({0: string("result"), 1: vec("Q", [0])}),
    ]
    if extra_row:
        rows.append(table({0: string("source_exSecondary"), 1: vec("Q", [])}))
    graph = table({
        0: tables(tensors),
        1: tables([table({1: string("Reshape"), 4: vec("i", [0, 1, 2]), 5: vec("i", [3])})]),
        2: vec("i", [0]),
        3: vec("i", [3]),
        5: tables(rows),
    })
    metadata = FB().build({0: u32(6), 2: tables([graph])}, b"RKNN")
    rv_header = struct.pack("<4I48x", len(metadata), 64, 1, 16)
    descriptor = struct.pack("<10I24x", 0, 0, 24, 768, 131071, 0, 2, 0, 0, 0)
    payload = rv_header + descriptor + write + read + metadata
    return struct.pack("<8sQQ40x", b"RKNN", 0x1004, len(payload)) + payload + block(b'{"nodes":[]}')


@pytest.mark.parametrize(
    "options,bypasses",
    [
        ({}, [{
            "operator": 0, "tensor": 2, "task": 0, "source_tensor": 0, "output_tensor": 3,
            "source_read_offset": 200, "output_write_offset": 192,
        }]),
        ({"extra_row": True}, []),
        ({"write_register": 0x4018}, []),
        ({"read_index": 0xFFFFFFFF}, []),
    ],
)
def test_rknn_reshape_bypass_requires_task_references(options, bypasses):
    inner = parse(rknn_reshape_commands(**options)).graph()["subgraphs"][0]
    assert inner["nodes"][0]["inputs"] == [0, 1, 2]
    assert inner["unresolved"] == [2]
    assert inner.get("auxiliary_bypasses", []) == bypasses


@pytest.mark.parametrize(
    "op,fields,attributes",
    [
        ("Concat", {}, {"axis": 0}),
        ("Concat", {0: i32(-2)}, {"axis": -2}),
        ("Split", {0: i32(1), 1: vec("i", [3, 5])}, {"axis": 1, "split": [3, 5]}),
        ("AveragePool", {1: i32(1), 3: vec("i", [2, 3]), 5: vec("i", [2, 1])},
         {"ceil_mode": 1, "count_include_pad": 0, "kernel_shape": [2, 3], "strides": [2, 1]}),
        ("MaxPool", {2: vec("i", [2, 1]), 6: vec("i", [2, 1])}, {"dilations": [2, 1], "strides": [2, 1]}),
        ("MaxPool", {2: vec("i", [1, 2, 3]), 6: vec("i", [2, 1])}, {}),
    ],
)
def test_rknn_additional_operator_attributes(op, fields, attributes):
    graph = table({1: tables([table({1: string(op), 8: table(fields)})])})
    payload = FB().build({0: u32(6), 2: tables([graph])}, b"RKNN")
    model = parse(payload)
    actual = model.graph()["subgraphs"][0]["nodes"][0]["attributes"]
    assert "slot_8" in actual
    assert {k: v for k, v in actual.items() if not k.startswith("slot_")} == attributes


@pytest.mark.parametrize(
    "variant,op,attributes",
    [
        ("concat_0", "Concat", {"axis": 0}),
        ("concat_1", "Concat", {"axis": 1}),
        ("concat_2", "Concat", {"axis": 2}),
        ("concat_3", "Concat", {"axis": 3}),
        ("split_1", "Split", {"axis": 1, "split": [4, 4]}),
        ("split_1_unequal", "Split", {"axis": 1, "split": [3, 5]}),
        ("split_2", "Split", {"axis": 2, "split": [8, 8]}),
        ("split_3", "Split", {"axis": 3, "split": [10, 10]}),
        ("avg_base", "AveragePool", {"auto_pad": "NOTSET", "ceil_mode": 0, "count_include_pad": 0}),
        ("avg_ceil", "AveragePool", {"ceil_mode": 1}),
        ("avg_include", "AveragePool", {"count_include_pad": 1}),
        ("avg_kernel", "AveragePool", {"kernel_shape": [3, 2]}),
        ("avg_pad", "AveragePool", {"pads": [1, 0, 1, 0]}),
        ("avg_stride", "AveragePool", {"strides": [1, 2], "pads": [0, 1, 0, 1]}),
        ("max_base", "MaxPool", {"auto_pad": "NOTSET", "ceil_mode": 0, "dilations": [1, 1]}),
        ("max_ceil", "MaxPool", {"ceil_mode": 1}),
        ("max_dilate", "MaxPool", {"dilations": [2, 1]}),
        ("max_kernel", "MaxPool", {"kernel_shape": [3, 2]}),
        ("max_pad", "MaxPool", {"pads": [1, 0, 1, 0]}),
        ("max_stride", "MaxPool", {"strides": [1, 2], "pads": [0, 1, 0, 1]}),
    ],
)
def test_rknn_additional_operator_controls(variant, op, attributes):
    directory = os.getenv("RKNN_OP_LAB")
    path = Path(directory) / f"rk3562-{variant}" / "probe.rknn" if directory else None
    if path is None or not path.exists():
        pytest.skip("set RKNN_OP_LAB to the additional RK3562 operator outputs")
    graph = Rknn(tolerant=False).open_fpath(str(path)).graph()["subgraphs"][0]
    actual = next(n["attributes"] for n in graph["nodes"] if n["op_type"] == op)
    assert {k: actual[k] for k in attributes} == attributes
