import io
import struct
import sys
import zipfile
from pathlib import Path

import pytest
from fixtures_batch import DATA
from format_checks import check_probe, check_truncation, sample

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.ncnn import meta, probe
from thirdparty.pparse.lazy.ncnn.weights import MODULE as WEIGHTS, probe as weights_probe
from thirdparty.pparse.lib.identify import Rank
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.view.ncnn import Ncnn, NcnnWeights

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "labs" / "ncnn"))
import make_samples  # noqa: E402

TEXT, BINARY, BIN = ((DATA / "ncnn" / name).read_bytes() for name in ("tiny.param", "tiny.param.bin", "tiny.bin"))


def graph(raw, name="m.param", weights=None, tolerant=False):
    return Ncnn(weights=weights, tolerant=tolerant).from_bytesio(io.BytesIO(raw), name)


def test_samples_match_their_generator():
    assert (make_samples.text(), make_samples.binary(), make_samples.weights()) == (TEXT, BINARY, BIN)


def test_probes():
    check_probe(probe, {"ncnn", "ncnn-binary"}, [TEXT, BINARY])
    assert probe(sample(TEXT, "x")).rank == probe(sample(BINARY, "x")).rank == Rank.STRUCTURE
    legacy = b"2 2\nInput data 0 1 data 3 4 4\nReLU r 1 1 data out\n"
    assert probe(sample(legacy, "x.param")).rank == Rank.STRUCTURE and probe(sample(legacy, "x.txt")) is None
    assert probe(sample(b"7767517 is a number\n")) is None
    assert probe(sample(struct.pack("<iii", meta.MAGIC, -1, 5))) is None

    check_probe(weights_probe, {"ncnn", "ncnn-binary"}, [struct.pack("<I", 0x01306B47) + bytes(8)])
    assert weights_probe(sample(BIN, "m.bin")) is None  # its first flag is zero: only the graph can tell
    assert weights_probe(sample(BIN, "m.ncnn.bin")).rank == Rank.EXTENSION
    assert weights_probe(sample(BINARY, "m.param.bin")) is None


@pytest.mark.parametrize("raw", [TEXT, BINARY], ids=["text", "binary"])
def test_graph(raw):
    view = graph(raw)
    binary = raw is BINARY
    assert view.complete and view.regions() == []
    made = view.graph()
    names = make_samples.blobs()
    label = (lambda blob: str(names.index(blob))) if binary else (lambda blob: blob)
    assert made["errors"] == []
    assert [n["inputs"] for n in made["nodes"]] == [[label(b) for b in layer[2]] for layer in make_samples.LAYERS]
    assert [n["outputs"] for n in made["nodes"]] == [[label(b) for b in layer[3]] for layer in make_samples.LAYERS]
    assert made["inputs"] == [label("data")] and made["outputs"] == [label("k"), label("out")]
    assert dict(producer=5, tensor=label("s1"), consumer=7) in made["edges"]
    assert made["nodes"][2]["attributes"] == {"slope": 0.25}  # binary: raw words, typed by the layer table
    assert made["nodes"][9]["op_type"] == ("custom0" if binary else "Custom")
    assert made["nodes"][9]["attributes"] == {"3": "hello"}
    assert made["shapes"][label("data")] == [3, 8, 8] and made["shapes"][label("s1")] == [3, 6, 6]
    assert view.layers()[3]["params"]["10"] == ([struct.unpack("<i", struct.pack("<f", 0.5))[0]] if binary else [0.5])


@pytest.mark.parametrize("raw", [TEXT, BINARY], ids=["text", "binary"])
def test_tensors_cover_the_weights_file(raw):
    numpy = pytest.importorskip("numpy")
    view = graph(raw, weights=BIN)
    weights = view.weights()
    assert weights.complete and weights.status()["unaccounted_bytes"] == 0 and weights.status()["custom_layers"] == [9]
    tensors = {t["name"]: t for t in view.tensors()}
    assert len(tensors) == 23 and not any(t["data"].is_loaded() for t in tensors.values())

    # tensors, flags, tables and padding tile the file
    spans = []
    for t in tensors.values():
        before = 4 + (meta.PALETTE_BYTES if "table_offset" in t else 0) if "flag" in t else 0
        spans.append((t["offset"] - before, t["offset"] + t["nbytes"]))
    spans += [(r["offset"], r["offset"] + r["length"]) for r in weights.regions()]
    spans = sorted(span for span in spans if span[0] != span[1])
    assert spans[0][0] == 0 and spans[-1][1] == len(BIN)
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))

    def layer(name):
        return name if raw is TEXT else str([x[1] for x in make_samples.LAYERS].index(name))

    def ramp(count, start=0.0):
        return [start + i * 0.5 for i in range(count)]

    expected = {
        ("conv1", "weight"): ("F32", [4, 3, 3, 3], ramp(108)),
        ("conv1", "bias"): ("F32", [4], ramp(4, 1)),
        ("conv2", "weight"): ("F16", [5, 4, 1, 1], ramp(20)),
        ("conv3", "weight"): ("BF16", [3, 5, 1, 1], ramp(15)),
        ("dw", "weight"): ("I8", [3, 1, 1, 1], [0, 1, 2]),
        ("dw", "weight_int8_scales"): ("F32", [3], ramp(3, 3)),
        ("dw", "bottom_int8_scale"): ("F32", [1], [4.0]),
        ("dw", "top_int8_scale"): ("F32", [1], [5.0]),
        ("conv4", "weight"): ("U8", [2, 3, 1, 1], ramp(6)),
        ("prelu", "slope"): ("F32", [2], ramp(2, 6)),
        ("fc", "weight"): ("I8", [3, 2], list(range(6))),
        ("fc", "bias"): ("F32", [3], ramp(3, 7)),
        ("lstm", "weight_xc"): ("F32", [1, 8, 3], ramp(24)),
        ("lstm", "bias_c"): ("F32", [1, 4, 2], ramp(8)),
        ("lstm", "weight_hc"): ("F32", [1, 8, 2], ramp(16)),
        ("mem", "data"): ("F32", [2, 3], ramp(6, 10)),
        ("gemm", "C"): ("F32", [1, 2], ramp(2)),
        ("gemm", "B_scales"): ("F32", [2, 1], ramp(2, 11)),
        ("gemm", "B_input_scales"): ("F32", [5], ramp(5, 12)),
    }
    for (owner, buffer), (dtype, shape, values) in expected.items():
        record = tensors[f"{layer(owner)}.{buffer}"]
        assert (record["type"], record["shape"]) == (dtype, shape), (owner, buffer)
        found = weights.values(record)
        assert list(found.shape) == shape and numpy.allclose(found.ravel(), values), (owner, buffer)
    packed = tensors[f"{layer('gemm')}.B"]
    assert (packed["type"], packed["shape"], packed["nbytes"]) == ("I4", [2, 5], 6)  # rows of 5 nibbles, whole bytes
    assert packed["data"].value == bytes(range(6))


def test_companions_are_found_by_name(tmp_path):
    for name, raw in (("a.param", TEXT), ("a.bin", BIN), ("b.param.bin", BINARY), ("b.bin", BIN)):
        (tmp_path / name).write_bytes(raw)
    (tmp_path / "c.cfg.ncnn").write_bytes(TEXT)
    (tmp_path / "c.weights.ncnn").write_bytes(BIN)
    for name in ("a.param", "b.param.bin", "c.cfg.ncnn"):
        assert len(Ncnn(tolerant=False).open_fpath(str(tmp_path / name)).tensors()) == 23
    for name in ("a.bin", "b.bin", "c.weights.ncnn"):
        view = NcnnWeights(tolerant=False).open_fpath(str(tmp_path / name))
        assert view.status()["graph_source"] == "sibling" and len(view.tensors()) == 23
    (tmp_path / "lone.bin").write_bytes(BIN)
    view = NcnnWeights(tolerant=False).open_fpath(str(tmp_path / "lone.bin"))
    assert view.tensors() == [] and [r["kind"] for r in view.regions()] == ["missing", "opaque"]
    assert view.status()["unaccounted_bytes"] == len(BIN)
    view = NcnnWeights(param=str(tmp_path / "a.param"), tolerant=False).open_fpath(str(tmp_path / "lone.bin"))
    assert view.status()["graph_source"] == "option" and view.status()["unaccounted_bytes"] == 0
    (tmp_path / "d.param").write_bytes(TEXT)
    assert Ncnn(tolerant=False).open_fpath(str(tmp_path / "d.param")).tensors() == []


def test_scan_pairs_graph_and_weights(tmp_path):
    (tmp_path / "net.param").write_bytes(TEXT)
    (tmp_path / "net.bin").write_bytes(BIN)
    (tmp_path / "other.bin").write_bytes(BIN)
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    (group,) = [g for g in result.groups.values() if g.claim.parser == WEIGHTS]
    root = group.extraction.results()["ncnn_weights"]
    assert root._value["graph_source"] == "member" and len(root._value["tensors"]) == 23
    assert not any(t["data"].is_loaded() for t in root._value["tensors"])


def test_weights_that_do_not_fit_the_graph():
    longer = graph(TEXT, weights=BIN + b"\1" * 10).weights()
    assert longer.status()["unaccounted_bytes"] == 10
    shorter = graph(TEXT, weights=BIN[:1000], tolerant=True).weights()
    assert isinstance(shorter.errors[0], pparse.EndOfDataException) and 0 < len(shorter.tensors()) < 23
    # an unknown layer that did have weights: stop at the first impossible flag instead of inventing tensors
    raw = b"7767517\n3 3\nInput d 0 1 d\nMine m 1 1 d m\nInnerProduct f 1 1 m f 0=1 1=0 2=4\n"
    view = graph(raw, weights=struct.pack("<8f", *range(1, 9))).weights()
    assert view.tensors() == [] and view.status()["unsupported"]["layer"] == 2
    assert view.status()["unaccounted_bytes"] == 32


def test_text_details():
    raw = (
        b'7767517\r\n5 4\r\nInput in 0 1 a 0=4\r\n\r\nPooling p 1 1 a b 0=1 -23303=2,1,2 4=1,2 5=7,\r\n'
        b'Weird w 1 1 b c 0="two words" 1=1e-3 2=.5 3=abc\r\nNoop n 1 1 nowhere d\r\nNoop z 1 1 c d\r\n'
    )
    view = graph(raw)
    layers = view.layers()
    assert view.complete and len(layers) == 5
    assert layers[1]["params"] == {"0": 1, "3": [1, 2], "4": [1, 2], "5": [7]}
    assert layers[2]["params"] == {"0": "two words", "1": 0.001, "2": 0.5, "3": "abc"}
    assert raw[layers[2]["offset"] :].startswith(b"Weird")
    assert len(view.graph()["errors"]) == 2  # an unknown blob, and one produced twice
    cut = graph(raw[:-2], tolerant=True)
    assert isinstance(cut.errors[0], pparse.EndOfDataException) and len(cut.layers()) == 4
    legacy = graph(b"2 2\nInput data 0 1 data 3 4 4\nReLU r 1 1 data out 0.1\n")
    assert legacy.root_node().value["legacy"] and legacy.layers()[1]["params"] == {"0": 0.1}
    trailing = graph(b"7767517\n1 1\nInput d 0 1 d\nReLU r 1 1 d e\n")
    assert [r["kind"] for r in trailing.regions()] == ["opaque"] and trailing.regions()[0]["length"] == 15


def test_pnnx(tmp_path):
    raw = (
        b"7767517\n3 2\npnnx.Input in 0 1 0 #0=(1,?)f32\n"
        b"nn.Linear fc 1 1 0 1 bias=False @weight=(2,3)f32 kernel=(1,1) $input=0 #0=(1,?)f32 #1=(1,2)f32\n"
        b"pnnx.Output out 1 0 1 #1=(1,2)f32\n"
    )
    payload = struct.pack("<6f", *range(6))
    (tmp_path / "m.pnnx.param").write_bytes(raw)
    with zipfile.ZipFile(tmp_path / "m.pnnx.bin", "w") as archive:
        archive.writestr("fc.weight", payload)
    view = Ncnn(tolerant=False).open_fpath(str(tmp_path / "m.pnnx.param"))
    assert view.metadata()["dialect"] == "pnnx" and probe(sample(raw)).label == "PNNX graph"
    (tensor,) = view.tensors()
    assert (tensor["name"], tensor["type"], tensor["shape"]) == ("fc.weight", "F32", [2, 3])
    assert view.pnnx_data("fc.weight") == payload and view.pnnx_data("nope") is None
    made = view.graph()
    assert made["errors"] == [] and made["inputs"] == ["0"] and made["outputs"] == ["1"]
    assert made["shapes"]["0"] == [1, None] and made["nodes"][1]["attributes"]["kernel"] == "(1,1)"


def _layer(*words):
    return struct.pack(f"<iii{len(words)}i", meta.MAGIC, 1, 1, *words)


@pytest.mark.parametrize(
    "raw",
    [
        b"7767517\n9999999 1\n",
        b"7767517\n0 0\n",
        b"7767517\nx y\n",
        b"7767517\n1 1\nInput d 0 9 d\n",
        b"7767517\n1 1\nInput d 0 99999999999999999999 d\n",
        b"7767517\n1 1\nInput d zero 1 d\n",
        b"7767517\n1 1\nInput d 0 1 d -23300=4,1\n",
        b"7767517\n1 1\nInput d 0 1 d junk\n",
        b"7767517\n1 1\n" + b"a" * (meta.MAX_LINE + 2000),
        struct.pack("<iii", meta.MAGIC, meta.MAX_COUNT + 1, 1),
        _layer(16, -1, 1, 0),
        _layer(16, 0, 1, 7),
        _layer(16, 0, 1, 0, 40, 1),
        _layer(16, 0, 1, 0, -23300, -5),
        _layer(16, 0, 1, 0, -23400, 256),
    ],
)
def test_hostile_graphs(raw):
    with pytest.raises(pparse.UnsupportedFormatException):
        graph(raw)


def test_hostile_sizes_stop_quickly():
    view = graph(_layer(16, 0, 1, 0, -23300, 0x7FFFFFFF), tolerant=True)
    assert isinstance(view.errors[0], pparse.EndOfDataException) and view.layers() == []
    for params in ("0=1 6=2147483647", "0=-4 6=4", "0=0 6=0 1=0", "0=2147483647 1=2147483647 5=1 6=1"):
        raw = f"7767517\n2 2\nInput d 0 1 d\nConvolution c 1 1 d c {params}\n".encode()
        view = graph(raw, weights=bytes(64), tolerant=True)
        weights = view.weights()
        assert len(weights.tensors()) <= 2 and view.graph()["nodes"]
    for kind, params in (("LSTM", "0=0 1=8"), ("Gemm", "5=1 3=1 18=555"), ("MultiHeadAttention", "0=0"), ("Embed", "0=0"),
                         ("MemoryData", "0=1 21=7")):  # fmt: skip
        with pytest.raises(ValueError):
            meta.weight_plan(kind, dict(meta.text_param(word) for word in params.split()))


def test_truncation():
    check_truncation(Ncnn, TEXT, "m.param", cuts=10000)
    check_truncation(Ncnn, BINARY, "m.param.bin", cuts=10000)
    for cut in range(0, len(BIN), 7):
        for error in graph(TEXT, weights=BIN[:cut], tolerant=True).weights().errors:
            assert isinstance(error, pparse.EndOfDataException)
