"""ML.NET parser specialization, shape validation and extracted payloads."""

import hashlib
import io
import json
import os
import struct
import zipfile
from pathlib import Path

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.mlnet import probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import scan
from thirdparty.pparse.view.mlnet import Mlnet

from fixtures_mlnet import archive, idv_bytes, linear_bytes, model_key
from pparse_fixtures import bytes_extraction, pytorch_zip_bytes


def view(raw, name="model.mlnet"):
    return Mlnet(tolerant=False).from_bytesio(io.BytesIO(raw), fname=name)


def match(raw, name):
    return probe(
        ProbeInput(
            name,
            name,
            len(raw),
            raw[:4096],
            raw[-4096:] if len(raw) > 4096 else b"",
            read_at=lambda offset, size: raw[offset : offset + size],
        )
    )


@pytest.mark.parametrize("windows", [False, True])
@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_mlnet_archive(windows, compression):
    raw = archive(windows=windows, compression=compression)
    assert match(raw, "thing.zip").rank == Rank.STRUCTURE
    parsed = view(raw)
    assert parsed.metadata() == {"product_version": "1.0.0.0"}
    graph = parsed.graph()
    assert graph["inputs"] == ["x"]
    assert graph["outputs"] == ["ŷ"]
    (op,) = graph["nodes"]
    assert op["op_type"] == "CopyTransform" and op["scope"] == 7
    assert graph["pipeline"][0]["children"][0]["name"] == op["name"]
    assert parsed.schemas()["Schema"][0]["type"] == "F32"
    assert audit(parsed._extraction).ok


@pytest.mark.parametrize("sparse", [False, True])
def test_mlnet_linear_lazy_dense_and_sparse(sparse):
    raw = linear_bytes(sparse=sparse)
    assert match(raw, "Model.key").reason.endswith("v1.2")
    parsed = view(raw, "Model.key")
    tensor = parsed.tensor("Model.key:weights")
    assert not tensor.record["data"].is_complete()
    assert tensor.get_data_bytes() == struct.pack("<ff", 2.5, -1.0)
    assert tensor.as_array() == ([0.0, 2.5, 0.0, -1.0] if sparse else [2.5, -1.0])
    assert parsed.tensor("Model.key:bias").as_array() == 0.25


def test_mlnet_legacy_header_and_opaque_body():
    assert not view(model_key(legacy=True), "Model.key").metadata()
    unknown = view(model_key("Unseen", b"\x12\x34\x56"), "Model.key")
    body = unknown.root_node().value["body"]
    assert body.value["regions"][0]["length"] == 3
    assert body.value["regions"][0]["offset"] == 256


def test_mlnet_idv_and_probe_negatives():
    assert match(idv_bytes(), "Schema").reason.endswith("v1.1.1.6")
    assert view(idv_bytes(), "Schema").schemas()["Schema"][0]["name"] == "x"
    assert match(pytorch_zip_bytes(), "unrelated.mlnet") is None
    from test_load_order import CASES

    for key, case in CASES.items():
        if not key.startswith("mlnet"):
            assert match(case.doc, case.name) is None, key


def test_mlnet_nested_member_offsets():
    raw = archive()
    base = 13
    outer = bytes_extraction(b"x" * base + raw + b"suffix", "outer.bin")
    inner = pparse.BytesExtraction.child_of(
        outer,
        "nested.mlnet",
        pparse.Range(outer.data().open(base), len(raw)),
    )
    factory = pparse.default_registry().parser(Mlnet.PARSER_MODULE)
    factory()(inner).new_result_root().load()
    parsed = Mlnet(extraction=inner)
    flat = view(raw)
    assert parsed.graph() == flat.graph()
    assert parsed.root_node().value["regions"] == flat.root_node().value["regions"]


@pytest.mark.parametrize("name", ["OnnxModel", "TFModel"])
def test_mlnet_embedded_model_scans(name, tmp_path):
    from test_load_order import CASES

    # Empty GraphDef node envelope, or the shared small ONNX graph fixture.
    payload = CASES["onnx"].doc if name == "OnnxModel" else b"\x0a\x03\x0a\x01x"
    prefixed = struct.pack("<i", len(payload)) + payload
    model = archive(extra={f"TransformerChain/Transform_000/Model/{name}": prefixed})
    path = tmp_path / "pipeline.mlnet"
    path.write_bytes(model)
    result = scan(str(tmp_path))
    leaf = "model.onnx" if name == "OnnxModel" else "model.GraphDef.pb"
    child = next(ex for entry, ex in result.extractions.items() if entry.endswith("/" + leaf))
    assert bytes(child.open().peek(len(payload))) == payload
    assert child.results()


@pytest.mark.parametrize(
    "offset,fmt,value",
    [
        (24, "<q", -1),
        (32, "<q", 256),
        (136, "<q", 2**63 - 1),
        (268, "<i", 2**31 - 1),
    ],
)
def test_mlnet_hostile_model_offsets_and_counts(offset, fmt, value):
    raw = bytearray(linear_bytes())
    struct.pack_into(fmt, raw, offset, value)
    with pytest.raises(pparse.UnsupportedFormatException):
        view(raw, "Model.key")


def test_mlnet_hostile_string_table_and_idv_counts():
    raw = bytearray(model_key("CopyTransform", struct.pack("<iii", 1, 0, 1), ("z", "x")))
    (table,) = struct.unpack_from("<q", raw, 32)
    struct.pack_into("<q", raw, table, 3)
    with pytest.raises(pparse.UnsupportedFormatException, match="string limit"):
        view(raw, "Model.key")
    data = bytearray(idv_bytes())
    struct.pack_into("<i", data, 48, 2**31 - 1)
    with pytest.raises(pparse.UnsupportedFormatException, match="IDV header"):
        view(data, "Schema")


def test_mlnet_truncated_component_resumes():
    from load_harness import growing_extraction

    raw = linear_bytes()
    for cut in (2, 240, 257, 310, len(raw) - 1):
        buf, extraction = growing_extraction(raw, cut, "Model.key")
        root = pparse.default_registry().parser(Mlnet.PARSER_MODULE)()(extraction).new_result_root()
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        buf.seek(0, io.SEEK_END)
        buf.write(raw[cut:])
        root.load()
        assert Mlnet(extraction=extraction).tensor("Model.key:weights").as_array() == [2.5, -1.0]


@pytest.mark.skipif("PPARSE_MLNET_ORACLE" not in os.environ, reason="public ML.NET oracle samples unavailable")
def test_mlnet_real_oracles():
    directory = Path(os.environ["PPARSE_MLNET_ORACLE"])
    oracle = json.loads((directory / "mlnet.oracle.json").read_text())
    for sample, expected in oracle.items():
        model = Mlnet(tolerant=False).open_fpath(str(directory / sample))
        assert audit(model._extraction).ok
        actual = {
            path: stream.value["header"]["loader"]
            for path, stream in model.streams().items()
            if stream.value["format"] == "model"
        }
        assert actual == expected["models"]
        tensors = model.tensors()
        for name, info in expected["tensors"].items():
            tensor = tensors[name]
            assert tensor.get_shape() == info["shape"]
            assert hashlib.sha256(tensor.get_data_bytes()).hexdigest() == info["sha256"]
        assert model.graph()["issues"] == []


def test_mlnet_multiclass_csr_weights():
    body = (
        struct.pack("<iii2f", 4, 3, 2, 0.25, 0.5)
        + struct.pack("<4i", 3, 0, 2, 3)
        + struct.pack("<4i", 3, 0, 2, 1)
        + struct.pack("<i3f", 3, 1.0, 2.0, 3.0)
    )
    parsed = view(model_key("MulticlassLinear", body), "Model.key")
    tensor = parsed.tensor("Model.key:weights")
    assert tensor.record["layout"] == "csr"
    assert tensor.as_array() == [[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]]


def test_mlnet_fasttree_single_record():
    def array(fmt, *values):
        return struct.pack("<i" + fmt * len(values), len(values), *values)

    tree = (
        struct.pack("<Bidd", 0, 2, 2.5, 1.0)
        + array("i", -1)
        + array("i", -2)
        + array("i", 0)
        + array("i")
        + array("I", 1)
        + array("f", 0.25)
        + array("f", 0.0)
        + array("d", 1.0, 2.0)
        + array("d", 1.0)
        + array("d")
        + array("d")
    )
    body = struct.pack("<ii", 4, 1) + tree + struct.pack("<diii", 0.5, -1, -1, 1)
    parsed = view(model_key("FastTreeRegressionExec", body, version=0x10005), "Model.key")
    assert parsed.tensor("Model.key:tree_0/leaf_values").as_array() == [1.0, 2.0]
    assert parsed.root_node().value["body"].value["attributes"]["feature_count"] == 1


# ----- IDV lookup tables, metadata and blocks (yannt-b2m) -----


def test_idv_blocks_decode_by_codec():
    from fixtures_mlnet import rich_idv

    model = view(rich_idv(), "data.idv")
    (path,) = model.schemas()
    value = model.streams()[path].value
    assert value["coverage"]["mapped"] == value["coverage"]["total"]
    assert [r for r in value["regions"] if r["kind"] == "opaque"] == []
    rows = {name: model.idv_values(path, name) for name in ("score", "label", "flag", "old", "features", "ragged", "key", "when")}
    assert rows["score"] == [1.5, -2.0, 0.25, 4.0, 8.0]  # two blocks of 3 and 2 rows
    assert rows["label"] == ["caf\u00e9", None, "", "\U0001f600x", "z"]  # boundaries count UTF-16 units
    assert rows["flag"] == [True, False, True, True, False]
    assert rows["old"] == [True, None, False, True, None]
    assert rows["features"][:2] == [[1.0, 2.0, 3.0], {"length": 3, "indices": [1], "values": [9.0]}]
    assert rows["features"][3] == {"length": 3, "indices": [], "values": []}
    assert rows["ragged"] == [[1], [2, 3], [], {"length": 4, "indices": [3], "values": [7]}, [5, 6, 7]]
    assert rows["key"] == [0, 1, 9, 3, 10]
    assert rows["when"][1] == {"ticks": 2, "offset_minutes": 60}
    columns = {column["name"]: column for column in model.schemas()[path]}
    assert columns["score"]["metadata"] == {"IsNormalized": True}
    assert columns["features"]["metadata"] == {"SlotNames": ["a", "b", "c"], "CategoricalSlotRanges": [0, 2]}
    assert len(columns["score"]["blocks"]) == 2 and columns["score"]["blocks"][1][2] == 8
    assert audit(model._extraction).ok


def test_idv_bad_metadata_is_reported_and_bad_blocks_raise_on_request():
    from fixtures_mlnet import codec, idv_file

    raw = idv_file([dict(name="x", codec=codec("Single"), rows_per_block=2, compression=0, blocks=[struct.pack("<2f", 1, 2)],
                         metadata=[("SlotNames", codec("TextSpan"), b"\x05\0\0\0", 0)])], rows=2)  # fmt: skip
    model = view(raw, "data.idv")
    (path,) = model.schemas()
    (column,) = model.schemas()[path]
    assert column["metadata"] == {"SlotNames": None} and "TextSpan" in column["issues"][0]
    assert model.idv_values(path, "x") == [1.0, 2.0]
    short = idv_file([dict(name="x", codec=codec("Single"), rows_per_block=3, compression=0, blocks=[struct.pack("<2f", 1, 2)])], rows=3)
    model = view(short, "data.idv")
    with pytest.raises(pparse.UnsupportedFormatException, match="runs past its block"):
        model.idv_values(next(iter(model.schemas())), "x")


def test_idv_block_outside_the_data_area_is_refused():
    from fixtures_mlnet import codec, idv_file

    raw = bytearray(idv_file([dict(name="x", codec=codec("Single"), rows_per_block=1, compression=0, blocks=[b"\0" * 4])], rows=1))
    struct.pack_into("<q", raw, 260, 1 << 40)  # the lookup entry's block offset
    with pytest.raises(pparse.UnsupportedFormatException, match="outside the data area"):
        view(bytes(raw), "data.idv")


def test_idv_members_of_an_archive_by_extension():
    from fixtures_mlnet import rich_idv

    model = view(archive(extra={"DataLoaderModel/Transform_000/DefaultMap.idv": rich_idv()}), "model.zip")
    assert "DataLoaderModel/Transform_000/DefaultMap.idv" in model.schemas()


@pytest.mark.skipif("PPARSE_MLNET_ORACLE" not in os.environ, reason="public ML.NET oracle samples unavailable")
def test_idv_microsoft_samples():
    """``datatypes.idv`` (ML.NET test data, v1.1.1.5, rows written by BinarySaver) and termlookup.zip's term map."""
    directory = Path(os.environ["PPARSE_MLNET_ORACLE"])
    sample = directory / "datatypes.idv"
    if sample.exists():
        model = Mlnet(tolerant=False).open_fpath(str(sample))
        (path,) = model.schemas()
        assert model.streams()[path].value["coverage"] == {"total": 809, "mapped": 809}
        assert model.idv_values(path, "bl") == [False, True, None, False, None]
        assert model.idv_values(path, "i8")[0] == 2**63 - 1
        assert model.idv_values(path, "tx") == ["foo", "xyz", None, "", None]
    sample = directory / "termlookup.zip"
    if sample.exists():
        model = Mlnet(tolerant=False).open_fpath(str(sample))
        path = "DataLoaderModel/Transform_000/DefaultMap.idv"
        assert model.idv_values(path, "Term") == ["Bad", "Fair", "Good", "Excellent", "Perfect"]
        assert model.idv_values(path, "Value") == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_idv_bounded_resume():
    from fixtures_mlnet import rich_idv
    from load_harness import growing_extraction

    raw = rich_idv()
    expected = view(raw, "data.idv").schemas()
    for cut in range(1, len(raw), 5):
        buf, extraction = growing_extraction(raw, cut, "cut.idv")
        factory = pparse.default_registry().parser(Mlnet.PARSER_MODULE)
        root = factory()(extraction).new_result_root()
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        buf.seek(0, io.SEEK_END)
        buf.write(raw[cut:])
        root.load()
        assert Mlnet(extraction=extraction).schemas() == {"cut.idv": next(iter(expected.values()))}


# ----- additional component bodies (yannt-fwm) -----


def _array(fmt, *values):
    return struct.pack("<i" + fmt * len(values), len(values), *values)


def _tree(kind=0, categorical=True, quantile=()):
    out = struct.pack("<Bidd", kind, 2, 2.5, 1.0) + _array("i", -1) + _array("i", -2) + _array("i", 0)
    if categorical:
        out += _array("i")
    out += _array("I", 1) + _array("f", 0.25) + _array("f", 0.0) + _array("d", -1.0, 1.0) + _array("d") * 3
    if kind == 2:
        out += _array("d", *quantile) + _array("d", *([1.0] * len(quantile)))
    return out


@pytest.mark.parametrize(
    "loader,version,kind,categorical,trailer",
    [
        ("FastTreeTweedieExec", 0x10003, 0, True, b""),
        ("FastTreeTweedieExec", 0x10002, 0, False, b""),  # before categorical splits
        ("FastTreeRankerExec", 0x10005, 0, True, b""),
        ("FastTreeBinaryExec", 0x10004, 0, False, b""),
        ("FastForestBinaryExec", 0x10006, 2, True, b""),
        ("FastForestRegressionExec", 0x10006, 2, True, struct.pack("<Bi", 1, 100)),
    ],
)
def test_mlnet_tree_ensemble_families(loader, version, kind, categorical, trailer):
    body = struct.pack("<ii", 4, 1) + _tree(kind, categorical, (0.5, 1.5)) + struct.pack("<diii", 0.75, -1, -1, 3) + trailer
    parsed = view(model_key(loader, body, version=version), "Model.key")
    (stream,) = parsed.streams().values()
    value = stream.value["body"].value
    assert [r for r in stream.value["regions"] if r["kind"] == "opaque"] == []
    assert value["trees"][0]["kind"] == ("quantile" if kind == 2 else "regression")
    assert value["attributes"]["feature_count"] == 3 and value["attributes"]["ensemble_bias"] == 0.75
    assert parsed.tensor("Model.key:tree_0/leaf_values").as_array() == [-1.0, 1.0]
    if kind == 2:
        assert parsed.tensor("Model.key:tree_0/label_distribution").as_array() == [0.5, 1.5]
    if trailer:
        assert value["attributes"]["quantile_sample_count"] == 100


def test_mlnet_tree_ensemble_outside_its_versions_stays_opaque():
    body = struct.pack("<ii", 4, 1) + _tree() + struct.pack("<diii", 0.0, -1, -1, 3)
    parsed = view(model_key("FastTreeTweedieExec", body, version=0x10001), "Model.key")
    (stream,) = parsed.streams().values()
    assert [r["length"] for r in stream.value["regions"] if r["kind"] == "opaque"] == [len(body)]


@pytest.mark.parametrize("sparse", [False, True])
def test_mlnet_affine_normalizer(sparse):
    if sparse:
        body = struct.pack("<iii", 4, 5, 2) + struct.pack("<2i", 1, 3) + _array("f", 0.5, 2.0) + _array("f")
    else:
        body = struct.pack("<iii", 4, 3, -1) + _array("f", 0.5, 2.0, 4.0) + _array("f", 1.0, 0.0, -1.0)
    parsed = view(model_key("AffineNormExec", body, version=0x10003), "Model.key")
    (stream,) = parsed.streams().values()
    attributes = stream.value["body"].value["attributes"]
    assert attributes["scales_multiply"] is True and attributes["feature_count"] == (5 if sparse else 3)
    scale = parsed.tensor("Model.key:scale")
    if sparse:
        assert scale.as_array() == [0.5, 2.0] and parsed.tensor("Model.key:indices").as_array() == [1, 3]
        assert attributes["sparse"] is True and attributes["offsets_zero"] is True
        assert "Model.key:offset" not in parsed.tensors()
    else:
        assert scale.as_array() == [0.5, 2.0, 4.0]
        assert parsed.tensor("Model.key:offset").as_array() == [1.0, 0.0, -1.0]


def test_mlnet_affine_normalizer_rejects_mismatched_counts():
    body = struct.pack("<iii", 4, 3, -1) + _array("f", 0.5, 2.0)
    with pytest.raises(pparse.UnsupportedFormatException, match="scale count"):
        view(model_key("AffineNormExec", body, version=0x10003), "Model.key")


@pytest.mark.parametrize("version", [0x10001, 0x10002])
def test_mlnet_normalizer_columns_and_types(version):
    pairs = struct.pack("<iiiii", 2, 0, 1, 2, 3)
    if version == 0x10001:
        types = struct.pack("<BiB", 1, 4, 9) + struct.pack("<BiB", 0, 0, 10)
    else:
        types = struct.pack("<BB", 1, 9) + _array("i", 2, 2) + struct.pack("<BB", 0, 10)
    parsed = view(model_key("Normalizer", pairs + types, ("Features", "RawFeatures", "Fare", "RawFare"), version=version), "Model.key")
    (stream,) = parsed.streams().values()
    body = stream.value["body"].value
    assert body["outputs"] == ["Features", "Fare"] and body["inputs"] == ["RawFeatures", "RawFare"]
    expected = [{"type": "F32", "shape": [4] if version == 0x10001 else [2, 2]}, {"type": "F64", "shape": []}]
    assert body["attributes"]["input_types"] == expected


def test_mlnet_image_transforms():
    strings = ("image", "ImagePath", "C:\\images", "pixels")
    loader = view(model_key("ImageLoaderTransform", struct.pack("<iiiiB", 1, 0, 1, 2, 1), strings, version=0x10003), "Model.key")
    attributes = next(iter(loader.streams().values())).value["body"].value["attributes"]
    assert attributes == {"image_folder": "C:\\images", "image_type_output": True}
    resize = view(model_key("ImageScalerTransform", struct.pack("<iiiiiBB", 1, 0, 0, 224, 160, 2, 4), strings, version=0x10003), "Model.key")
    (column,) = next(iter(resize.streams().values())).value["body"].value["attributes"]["columns"]
    assert column == {"width": 224, "height": 160, "resizing": "Fill", "anchor": "Center"}
    pixels = struct.pack("<iii", 1, 3, 0) + struct.pack("<BBBffB", 0x0E, 4, 1, -1.0, 2.0, 1)
    extract = view(model_key("ImagePixelExtractor", pixels, strings, version=0x10003), "Model.key")
    body = next(iter(extract.streams().values())).value["body"].value
    assert body["outputs"] == ["pixels"] and body["inputs"] == ["image"]
    assert body["attributes"]["columns"] == [
        {"colors": ["R", "G", "B"], "order": "ABGR", "output_float": True, "offset": -1.0, "scale": 2.0, "interleave": True}
    ]


@pytest.mark.parametrize("version,custom", [(0x10002, False), (0x10003, True)])
def test_mlnet_onnx_transform(version, custom):
    body = struct.pack("<iiii", 1, 0, 1, 1)
    if custom:
        body += struct.pack("<ii", 1, 0) + _array("i", 1, 3, 416, 416) + struct.pack("<i", 200)
    parsed = view(model_key("OnnxTransform", body, ("image", "grid"), version=version), "Model.key")
    value = next(iter(parsed.streams().values())).value["body"].value
    assert value["inputs"] == ["image"] and value["outputs"] == ["grid"]
    if custom:
        assert value["attributes"] == {"custom_shapes": {"image": [1, 3, 416, 416]}, "recursion_limit": 200}
    else:
        assert value["attributes"] == {"custom_shapes_written": False}  # the 2019 v1.2 writer (TinyYolo sample)


def test_mlnet_term_manager_text_and_codec_maps():
    from fixtures_mlnet import codec

    body = struct.pack("<iBi2i", 2, 0, 2, 0, 1) + struct.pack("<B", 1) + codec("Single") + struct.pack("<i3f", 3, 1.0, 2.0, 4.0)
    parsed = view(model_key("TermManager", body, ("cash", "card"), version=0x10002), "Model.key")
    (stream,) = parsed.streams().values()
    maps = stream.value["body"].value["attributes"]["term_maps"]
    assert maps[0] == {"type": "STRING", "terms": ["cash", "card"]}
    assert maps[1] == {"type": "F32", "count": 3, "tensor": "terms_1"}
    assert parsed.tensor("Model.key:terms_1").as_array() == [1.0, 2.0, 4.0]
    assert [r for r in stream.value["regions"] if r["kind"] == "opaque"] == []


def test_mlnet_term_manager_v1_is_text_only():
    parsed = view(model_key("TermManager", struct.pack("<ii1i", 1, 1, 0), ("x",), version=0x10001), "Model.key")
    (stream,) = parsed.streams().values()
    assert stream.value["body"].value["attributes"]["term_maps"] == [{"type": "STRING", "terms": ["x"]}]


def test_mlnet_term_manager_unknown_codec_stays_opaque():
    from fixtures_mlnet import codec

    body = struct.pack("<iB", 1, 1) + codec("TextSpan") + struct.pack("<i", 1) + b"\x05\x00\x00\x00hello"
    parsed = view(model_key("TermManager", body, version=0x10002), "Model.key")
    (stream,) = parsed.streams().values()
    assert [r["kind"] for r in stream.value["regions"] if r["kind"] == "opaque"] == ["opaque"]
