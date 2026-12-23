import hashlib
import io
import json
import pickle
import struct
import zipfile
from collections import OrderedDict

import pytest
from fixtures_batch import DATA
from format_checks import check_probe, check_truncation, sample
from pparse_fixtures import pytorch_zip_bytes, zip_bytes

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import probe as flatbuffers_probe
from thirdparty.pparse.lazy.pytorch import configure_pparser, probe
from thirdparty.pparse.lazy.pytorch.walk import find_tensors
from thirdparty.pparse.lib.identify import Rank
from thirdparty.pparse.view.pytorch import PyTorch

FILES = DATA / "pytorch"
KINDS = {
    "views.pt": "checkpoint", "dtypes.pt": "checkpoint", "layouts.pt": "checkpoint", "checkpoint.pt": "checkpoint",
    "checkpoint_p4.pt": "checkpoint", "module.pt": "checkpoint", "views_legacy.pt": "legacy", "module_legacy.pt": "legacy",
    "script.pt": "torchscript", "branch.pt": "torchscript", "traced.pt": "torchscript", "lite.ptl": "mobile",
    "lite_fb.ptl": "mobile-flatbuffer", "export.pt2": "export", "export27.pt2": "export",
}  # fmt: skip
LEGACY = (FILES / "views_legacy.pt").read_bytes()


def load(name, **options):
    raw = name if isinstance(name, bytes) else (FILES / name).read_bytes()
    return PyTorch(**{"tolerant": False, **options}).from_bytesio(io.BytesIO(raw), "m.pt")


def oracle(name):
    return json.loads((FILES / f"{name}.oracle.json").read_text())


@pytest.mark.parametrize("name", [n for n in KINDS if (FILES / f"{n}.oracle.json").exists()])
def test_tensors_match_pytorch(name):
    """Names, dtypes, shapes and the elements in row-major order, as PyTorch itself reports them."""
    view, expected = load(name), oracle(name)["tensors"]
    assert set(expected) <= set(view.tensor_names())
    for tensor_name, facts in expected.items():
        tensor = view.tensor(tensor_name)
        data = tensor.as_numpy().tobytes() if tensor.as_dict().get("conj") else tensor.get_data_bytes()
        assert (tensor.get_shape(), tensor.as_dict()["torch_dtype"]) == (facts["shape"], facts["dtype"]), tensor_name
        assert hashlib.sha256(data).hexdigest() == facts["sha256"], tensor_name
    assert set(view.tensor_names()) - set(expected) <= {"per_channel.scales", "per_channel.zero_points"}


@pytest.mark.parametrize("name", KINDS)
def test_kind_probe_and_coverage(name):
    raw = (FILES / name).read_bytes()
    view = load(name)
    assert view.kind() == KINDS[name] and view.problems() == [] and view.errors == []
    found = (flatbuffers_probe if name == "lite_fb.ptl" else probe)(sample(raw, "x"))
    assert found.rank == Rank.STRUCTURE
    regions = view.regions()
    assert [r["offset"] for r in regions[1:]] == [r["offset"] + r["length"] for r in regions[:-1]]
    assert view.coverage()["fraction"] == 1.0 and view.coverage()["total"] == len(raw)


def test_probe_leaves_other_formats_alone():
    check_probe(probe, {"pytorch", "pytorch-views_legacy", "pytorch-script", "pytorch-export"}, [LEGACY, pytorch_zip_bytes()])
    assert probe(sample(pickle.dumps({"a": 1}, 2), "x.pt")) is None


def test_views_of_one_storage():
    for name in ("views.pt", "views_legacy.pt"):
        view = load(name)
        transposed = view.tensor("transposed").as_dict()
        assert (transposed["shape"], transposed["stride"], transposed["elem_count"]) == ([6, 4], [1, 6], 24)
        assert view.tensor("offset").as_dict()["storage_offset"] == 2
        users = [record["users"] for record in view.storages().values()]
        assert ["plain", "offset", "transposed", "strided", "tied"] in users
        assert view.tensor("offset").as_numpy().tolist() == [[2, 3, 4], [5, 6, 7]]
        assert view.tensor("conj").as_numpy().tolist() == [1 - 2j, 3 + 4j]


def test_reading_a_tensor_leaves_its_storage_unloaded():
    view = load("views.pt")
    tensor = view.tensor("offset")
    tensor.get_data_bytes()
    assert not tensor._tensor.value["data"].is_loaded()


def test_layouts():
    view = load("layouts.pt")
    quantized = view.tensor("per_tensor").as_dict()
    assert quantized["quantization"] == {"scheme": "per_tensor_affine", "scale": 0.5, "zero_point": 3}
    assert view.tensor("per_channel").as_dict()["quantization"] == {"scheme": "per_channel_affine", "axis": 0}
    assert view.tensor("per_channel.scales").as_numpy().tolist() == [0.5, 0.25]
    assert view.tensor("sparse.indices").as_numpy().tolist() == [[0, 1], [1, 0]]


def test_checkpoint_metadata_and_module_tree():
    assert load("checkpoint.pt").metadata()["values"] == {"epoch": 3, "arch": "tiny", "loss": 0.25, "best": None}
    for name in ("module.pt", "module_legacy.pt", "script.pt"):
        modules = {m["path"]: m["type"].rsplit(".", 1)[-1] for m in load(name).modules()}
        assert modules == oracle("module.pt")["modules"]
    sources = load("module_legacy.pt").sources()
    assert "class Net(nn.Module)" in sources["__main__.Net"]
    assert load("module.pt").graph()["nodes"] == []
    assert load("script.pt").metadata()["extra_files"] == {"note.txt": "extra text"}


def test_torchscript_graph():
    view = load("script.pt")
    graph = view.graph()
    assert (graph["inputs"], graph["errors"]) == (["x"], [])
    ours = sorted(n["op_type"] for n in graph["nodes"] if n["op_type"].startswith("aten::"))
    # PyTorch folds the branch on the constant ``inplace``; the source still shows relu_ in it.
    expected = [n for n in oracle("script.pt")["nodes"] if n.startswith("aten::")] + ["aten::len", "aten::relu_"]
    assert ours == sorted(expected)
    known = {*graph["inputs"], *view.tensor_names(), *(name for n in graph["nodes"] for name in n["outputs"])}
    assert all(name in known for n in graph["nodes"] for name in n["inputs"])
    conv = graph["nodes"][0]
    assert (conv["op_type"], conv["inputs"], conv["scope"]) == ("aten::conv2d", ["x", "first.conv.weight", "first.conv.bias"], "first.conv")


def test_torchscript_control_flow_is_nested():
    nodes = load("branch.pt").graph()["nodes"]
    branch = next(n for n in nodes if n["op_type"] == "prim::If")
    inner = [(n["op_type"], n["block"]) for n in nodes if n["parent"] == branch["index"]]
    assert inner == [("aten::linear", "then"), ("aten::ones", "else"), ("aten::add", "else")]
    assert branch["inputs"] == ["flag"] and len(branch["outputs"]) == 1
    loop = next(n for n in nodes if n["op_type"] == "prim::Loop")
    assert [n["op_type"] for n in nodes if n["parent"] == loop["index"]] == ["aten::relu"]


def test_export_graph():
    graph = load("export.pt2").graph()
    expected = oracle("export.pt2")["nodes"]
    assert [n["op_type"].replace("torch.ops.", "") for n in graph["nodes"]] == [target for op, target, _ in expected if op == "call_function"]
    assert [n["name"] for n in graph["nodes"]] == [name for op, _, name in expected if op == "call_function"]
    assert graph["inputs"] == ["x"] and graph["errors"] == []
    assert graph["nodes"][0]["inputs"] == ["x", "first.conv.weight", "first.conv.bias"]
    nested = load("export27.pt2")
    assert sorted(nested.tensor_names()) == ["l.bias", "l.weight"] and nested.graph()["errors"] == []


def test_mobile_flatbuffer_functions():
    view = load("lite_fb.ptl")
    function = view.functions()[0]
    assert function["name"].endswith("Net.forward") and function["instructions"][-1][0] == "RET"
    assert "aten::conv2d" in function["operators"] and view.metadata()["bytecode_version"] == 9


@pytest.mark.parametrize("name", ["views_legacy.pt", "views.pt", "script.pt", "export.pt2", "lite_fb.ptl"])
def test_truncation(name):
    check_truncation(PyTorch, (FILES / name).read_bytes(), "m.pt", cuts=25)


def test_a_cut_legacy_file_keeps_its_first_storages_and_resumes():
    whole = load("views_legacy.pt")
    first, second = list(whole.storages().values())[:2]
    cut = max(first["offset"], second["offset"]) + 4
    view = load(LEGACY[:cut], tolerant=True)
    assert isinstance(view.errors[0], pparse.EndOfDataException)
    assert view.tensor_names() == whole.tensor_names()
    readable = [t.name for t in view.tensors() if t.as_dict()["elem_count"] and t._tensor.value["data"] is not None]
    assert readable and all(view.tensor(n).get_data_bytes() == whole.tensor(n).get_data_bytes() for n in readable)


# ----- hostile input -----
class _Global:
    def __init__(self, module, name):
        self.module, self.name = module, name


def rebuild(numel=4, offset=0, size=(2, 2), stride=(2, 1), key=b"0", storage=b"FloatStorage"):
    """Protocol 2 opcodes of a one-tensor state dict with any numbers in it."""

    def number(value):
        return b"\x8a\x09" + value.to_bytes(9, "little", signed=True)

    def numbers(values):
        return b"(" + b"".join(number(v) for v in values) + b"t"

    persistent = b"(U\x07storagectorch\n" + storage + b"\nU" + bytes([len(key)]) + key + b"U\x03cpu" + number(numel) + b"tQ"
    tensor = b"ctorch._utils\n_rebuild_tensor_v2\n(" + persistent + number(offset) + numbers(size) + numbers(stride) + b"\x89}tR"
    return b"\x80\x02}U\x01w" + tensor + b"s."


def archive(pkl, **members):
    return zip_bytes({"a/data.pkl": pkl, "a/data/0": bytes(16), **members}, compression=zipfile.ZIP_STORED)


def test_generated_pickle_is_good():
    assert load(archive(rebuild())).tensor("w").get_shape() == [2, 2]


@pytest.mark.parametrize(
    "options",
    [
        dict(offset=1), dict(offset=1 << 60), dict(size=(1 << 40, 1 << 40), stride=(1, 1)), dict(size=(1 << 40,), stride=(0,)),
        dict(numel=1 << 62, size=(1 << 60,), stride=(1,)),
    ],
)  # fmt: skip
def test_windows_outside_the_storage_are_refused(options):
    with pytest.raises((pparse.UnsupportedFormatException, pparse.memory.MemoryBudgetExceeded)):
        load(archive(rebuild(**options)), tolerant=True).tensor("w").get_data_bytes()


@pytest.mark.parametrize("options", [dict(offset=-1), dict(size=(-2, 2)), dict(stride=(1,)), dict(storage=b"EvilStorage"), dict(numel=-1)])
def test_impossible_descriptions_are_problems(options):
    view = load(archive(rebuild(**options)))
    assert view.tensor_names() == [] and len(view.problems()) == 1


def test_missing_storage_keeps_the_metadata():
    view = load(archive(rebuild(key=b"7")))
    assert view.tensor("w").get_shape() == [2, 2] and "missing" in view.problems()[0]
    with pytest.raises(ValueError):
        view.tensor("w").get_data_bytes()


@pytest.mark.parametrize("pkl", [b".", b"\x80\x02}(s.", b"\x80\x02R.", b"\x80\x02h\x05.", b"\x80\x02]}s.", b"\x80\x02}]K\x01s.", b"t.", b"Ix\n.", b"\x80\x02b."])
def test_malformed_pickles(pkl):
    view = load(archive(pkl), tolerant=True)
    assert view.errors and all(isinstance(e, (pparse.UnsupportedFormatException, pparse.EndOfDataException)) for e in view.errors)


def test_the_walk_survives_cycles_and_doubling():
    loop = []
    loop.append(loop)
    node = {}
    for _ in range(200):
        node = {"a": node, "b": node}
    deep = []
    for _ in range(100_000):
        deep = [deep]
    found = find_tensors({"loop": loop, "wide": node, "deep": deep})
    assert found.tensors == {} and any("nested deeper" in p for p in found.problems)


def test_hostile_legacy_storage_sizes():
    keys = load("views_legacy.pt").storages()
    at = min(record["offset"] for record in keys.values()) - 8
    for size in (-1, 1 << 62):
        view = load(LEGACY[:at] + struct.pack("<q", size) + LEGACY[at + 8 :], tolerant=True)
        assert isinstance(view.errors[0], (pparse.UnsupportedFormatException, pparse.EndOfDataException))


def test_hostile_torchscript_source():
    original = zipfile.ZipFile(FILES / "branch.pt")
    for source in (b"x" * 10 + b"(" * 5000, b"def f(:\n", b"class Branch(Module):\n  def forward(self, x):\n    return self.forward(x)\n"):
        members = {n: source if n.endswith("__torch__.py") else original.read(n) for n in original.namelist()}
        graph = load(zip_bytes(members, compression=zipfile.ZIP_STORED)).graph()
        assert graph["errors"] and len(graph["nodes"]) == 0


# ----- pickle opcodes of protocols 0, 1 and 4 -----
class Item:
    def __init__(self):
        self.value = 1.5


@pytest.mark.parametrize("protocol", range(5))
def test_every_protocol_gives_the_same_values(protocol):
    from thirdparty.pparse.view.pickle import Pickle

    value = {"int": 7, "big": 1 << 80, "neg": -3, "float": 0.5, "text": "a\u20ac\n", "list": [1, 2, [3]], "flags": [True, False, None],
             "tuple": (1, (2,), ()), "order": OrderedDict([("k", 1)]), "bytes": b"ab"}  # fmt: skip
    view = Pickle(tolerant=False).from_bytesio(io.BytesIO(pickle.dumps(value, protocol)), "x.pkl")
    found = view.root_node().value[0].value[0]
    for key in ("int", "big", "neg", "float", "text", "list", "flags", "tuple"):
        assert found[key] == value[key], key
    assert dict(found["order"].entries or [tuple(pair) for pair in found["order"].arg[0]]) == {"k": 1}
    objects = Pickle(tolerant=False).from_bytesio(io.BytesIO(pickle.dumps(Item(), protocol)), "x.pkl").root_node().value[0].value[0]
    assert objects.state == {"value": 1.5}


def test_match_magic_agrees_with_the_probe():
    parser = configure_pparser()
    assert parser.match_magic(pparse.BytesIoData(bytes_io=io.BytesIO(LEGACY)).open())
    assert not parser.match_magic(pparse.BytesIoData(bytes_io=io.BytesIO(b"PK\3\4" + bytes(40))).open())


def test_safetensors_export(tmp_path):
    from thirdparty.pparse.view.safetensors import SafeTensors

    source = load("module.pt")
    source.as_safetensors(str(tmp_path / "m.safetensors"))
    copy = SafeTensors(tolerant=False).open_fpath(str(tmp_path / "m.safetensors"))
    assert sorted(copy.tensor_names()) == sorted(source.tensor_names())
    for name in source.tensor_names():
        assert bytes(copy.tensor(name).get_data_bytes()) == source.tensor(name).get_data_bytes()
