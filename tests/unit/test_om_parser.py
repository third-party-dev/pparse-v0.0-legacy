"""OM (Huawei Ascend ``IMOD``, DaVinci SVP ``PICO``): probe, partitions, tensors, graph, metadata, file map, hostile input."""

import io
import os
import struct
from pathlib import Path

import pytest
from format_checks import check_probe, check_truncation, sample
from pparse_fixtures import bytes_extraction, om_bytes, quiet, roundtrip

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.om import configure_pparser, probe
from thirdparty.pparse.lazy.om.state import choose_table, decode_header
from thirdparty.pparse.lib.identify import Rank
from thirdparty.pparse.view.om import Om, _enum_index


# ----- a tiny protobuf writer -----
def varint(n):
    out = bytearray()
    n &= (1 << 64) - 1
    while True:
        byte, n = n & 0x7F, n >> 7
        out.append(byte | (0x80 if n else 0))
        if not n:
            return bytes(out)


def vi(field, n):
    return varint(field << 3) + varint(n)


def ld(field, raw):
    raw = raw.encode() if isinstance(raw, str) else raw
    return varint(field << 3 | 2) + varint(len(raw)) + raw


def packed(field, values):
    return ld(field, b"".join(varint(v) for v in values))


def desc(dtype, dims, layout="ND", **fields):
    raw = vi(2, dtype) + ld(3, packed(1, dims)) + ld(4, layout)
    for name, number in (("size", 10), ("weight_size", 11), ("data_offset", 18)):
        if name in fields:
            raw += vi(number, fields[name])
    return raw


def attr(key, value):
    return ld(1, key) + ld(2, value)  # map entry: key = 1, value = 2 (AttrDef)


def a_s(text):
    return ld(2, text)


def a_i(n):
    return vi(3, n)


def a_func(*entries):
    return ld(10, b"".join(ld(2, entry) for entry in entries))  # NamedAttrs.attr = 2


def a_list(field, values):
    if field == 2:
        return ld(1, b"".join(ld(2, v) for v in values))
    return ld(1, packed(field, values))


def op(name, kind, inputs=(), in_descs=(), out_descs=(), attrs=()):
    raw = ld(1, name) + ld(2, kind)
    raw += b"".join(ld(5, item) for item in inputs)
    raw += b"".join(ld(10, item) for item in attrs)
    raw += b"".join(ld(33, item) for item in in_descs) + b"".join(ld(34, item) for item in out_descs)
    return raw


WEIGHTS = struct.pack("<4f", 1, 2, 3, 4) + bytes(16) + struct.pack("<2f", 5, 6) + b"\x11\x22"


def model_def(quant=True, b_offset=32, w_dims=(2, 2), out_input="mm:0"):
    f32 = lambda dims, **kw: desc(1, dims, **kw)  # noqa: E731
    ops = [
        op("data", "Data", out_descs=[f32([1, 2], layout="NCHW")]),
        op("w", "Const", out_descs=[f32([2, 2])], attrs=[attr("value", ld(12, ld(1, f32(list(w_dims), weight_size=16, data_offset=0))))]),
        op("b", "Const", out_descs=[f32([2])]),
        op(
            "mm", "MatMul", inputs=["data:0", "w:0", "b:0", "data:-1"],
            in_descs=[f32([1, 2]), f32([2, 2]), f32([2], size=8 + 32, data_offset=b_offset)], out_descs=[f32([1, 2])],
            attrs=[attr("\x00\x02", a_i(0)), attr("transpose", vi(5, 1))]
            + ([attr("quantize_factor", a_func(attr("quantize_param", a_func(attr("scale_value", ld(7, b"\x11\x22")), attr("scale_offset", a_i(40))))))] if quant else []),
        ),
        op("out", "NetOutput", inputs=[out_input], in_descs=[f32([1, 2])]),
    ]  # fmt: skip
    graph = ld(1, "main") + ld(4, "data:0") + ld(5, "out:0") + b"".join(ld(6, item) for item in ops)
    attrs = [
        attr("atc_version", a_s("7.0.test")), attr("soc_version", a_s("Ascend310")),
        attr("attr_name_enum", a_list(2, [b"OUTPUT_IS_VAR", b"_kernel"])), attr("attr_value_enum", a_list(2, [b"AIC"])),
        attr("attrs_use_string_value", a_list(5, [0, 1])),
    ]  # fmt: skip
    return ld(1, "tiny") + vi(2, 2) + ld(7, graph) + b"".join(ld(11, item) for item in attrs)


def kernels():
    blob = b"\x7fELF" + bytes(12)
    return struct.pack("<III", 0x5D776EFD, 2, len(blob)) + b"k0" + blob


def devices():
    return struct.pack("<I", 0) + struct.pack("<I", 4) + b"Conv" + struct.pack("<I", 1)


def inout():
    tensor = struct.pack("<QIIIIII", 8, 0, 0, 4, 16, 16, 0) + b"data" + struct.pack("<2q", 1, 2) * 2
    body = struct.pack("<I", 1) + tensor
    return struct.pack("<II", 0, len(body)) + body


def tasks():
    return ld(1, "1") + ld(10, vi(1, 1) + vi(2, 2)) + vi(11, 4096)


def subgraph():
    return ld(1, "sub") + ld(6, op("sub_data", "Data", out_descs=[desc(1, [1])]))


def om_file(width=8, version=0x20000000, parts=None, header_extra=b"", encrypt=False, quant=True):
    task = tasks() if version >= 0x20000000 else subgraph()  # TASK_INFO is a GraphDef in 1.0 HiAI files
    parts = parts if parts is not None else [(8, inout()), (0, model_def(quant)), (1, WEIGHTS), (3, kernels()), (5, devices()), (2, task)]
    header = bytearray(256)
    header[0:12] = b"IMOD" + struct.pack("<II", 256 + len(header_extra), version)
    header[0x50] = int(encrypt)
    header[0x54:0x58] = b"tiny"
    struct.pack_into("<II", header, 0x98, 2, 1)
    header[0xA0:0xA8] = b"1.11.z.0"
    entries, offset = b"", 0
    for kind, data in parts:
        fmt = "<QQQ" if width == 8 else "<III"
        entries += struct.pack(fmt, kind, offset, len(data))
        offset += len(data)
    table = struct.pack("<I", len(parts)) + bytes(width - 4) + entries
    return bytes(header) + header_extra + table + b"".join(data for _, data in parts)


def load(raw, tolerant=False):
    with quiet():
        return Om(tolerant=tolerant).from_bytesio(io.BytesIO(raw), fname="m.om")


def svp_file(ops=(("conv", "Convolution", "data:0"), ("relu", "ReLU", "conv:0"))):
    def tlv(tag, value):
        width = tag >> 13
        if width == 4:
            return struct.pack("<HB", tag, len(value)) + value
        if width == 6:
            return struct.pack("<HI", tag, len(value)) + value
        return struct.pack("<HI", tag, value)

    inputs = tlv(0x6051, 1) + tlv(0x8058, b"data")
    graph = tlv(0x6041, 0) + tlv(0xC050, inputs) + tlv(0xC060, tlv(0x6061, 2) + tlv(0x8066, b"relu"))
    body = tlv(0x800D, b"svpnet") + tlv(0x600A, 1) + tlv(0xC040, graph)
    for index, (name, kind, source) in enumerate(ops):
        body += tlv(0xC111, tlv(0x8114, name.encode()) + tlv(0x6112, index) + tlv(0x8152, kind.encode()) + tlv(0x813C, source.encode()) + tlv(0x614B, 0))
    params = bytes(range(64))
    size = 32 + len(params) + len(body)
    header = struct.pack("<4s7I", b"PICO", 0, size, len(params), 32, 0, size, 0)
    return header + params + body


# ----- identification -----
def test_probe_ranks_and_reports_the_version():
    match = probe(sample(om_file(), "m.om"))
    assert match.rank == Rank.STRUCTURE and "0x20000000" in match.reason and "1.11.z.0" in match.label
    assert probe(sample(om_file(width=4, version=0x10000000), "x.bin")).rank == Rank.STRUCTURE
    assert probe(sample(b"IMOD" + bytes(300), "x.bin")).rank == Rank.MAGIC
    assert probe(sample(svp_file(), "x.bin")).rank == Rank.STRUCTURE
    assert probe(sample(b"nothing", "x.om")).rank == Rank.EXTENSION
    check_probe(probe, {"om"}, [om_file(), om_file(width=4), svp_file(), om_bytes()])


def test_match_magic_agrees_with_the_probe():
    parser = configure_pparser()
    for raw, expected in ((om_file(), True), (svp_file(), True), (b"ONNX" + bytes(8), False)):
        cursor = bytes_extraction(raw, "m").open()
        assert parser.match_magic(cursor) is expected


# ----- structure -----
@pytest.mark.parametrize("width,version", [(8, 0x20000000), (4, 0x20000000), (4, 0x10000000), (8, 0x10000000)])
def test_header_and_partition_table(width, version):
    view = load(om_file(width=width, version=version))
    assert view.errors == [] and view.kind() == "IMOD"
    header = view.header()
    assert header["name"] == "tiny" and header["version"] == version and header["om_ir_version"] == 2
    if version >= 0x20000000:
        assert header["model_num"] == 1 and header["platform_version"] == "1.11.z.0"
    root = view.root_node().value
    assert root["table_width"] == width and root["table_evidence"].startswith("E4")
    names = [entry["name"] for entry in view.partitions()]
    assert names == ["MODEL_INOUT_INFO", "MODEL_DEF", "WEIGHTS_DATA", "TBE_KERNELS", "DEVICE_CONFIG", "TASK_INFO"]


def test_headsize_past_256_is_skipped():
    view = load(om_file(header_extra=b"\x5a" * 16))
    assert view.errors == [] and view.tensor_names() == ["w", "b"]
    assert {"kind": "opaque", "offset": 256, "length": 16} == {k: r[k] for r in view.regions() if r["offset"] == 256 for k in ("kind", "offset", "length")}


def test_a_cut_file_is_reported_by_the_view():
    raw = om_file()
    view = load(raw[:-3], tolerant=True)
    assert any("cut short" in p for p in view.problems())
    assert not any("cut short" in p for p in load(raw).problems())


def test_choose_table_prefers_the_width_that_tiles():
    raw = om_file(width=4)
    start = 256
    width, entries, evidence = choose_table(raw[start:], 6, len(raw) - start)
    assert width == 4 and evidence.startswith("E4") and entries[1][0] == 0


# ----- tensors -----
def test_tensors_from_value_attributes_and_from_consumers():
    view = load(om_file())
    w, b = view.tensor("w"), view.tensor("b")
    assert (w.get_type(), w.get_shape(), w.record["source"]) == ("F32", [2, 2], "value attribute")
    assert w.as_numpy().tolist() == [[1, 2], [3, 4]]
    assert (b.get_shape(), b.record["source"], b.record["declared_size"]) == ([2], "consumer input_desc", 40)
    assert b.as_array() == [5, 6]
    base = view.partitions()[2]["offset"]
    assert w.record["offset"] == base and b.record["offset"] == base + 32


def test_a_const_outside_the_weights_is_a_problem_not_a_crash():
    view = load(om_file(parts=[(0, model_def(b_offset=1 << 30)), (1, WEIGHTS)]))
    assert view.tensor("b").record["offset"] is None
    assert any("outside the weights" in problem for problem in view.problems())
    with pytest.raises(pparse.UnsupportedFormatException):
        view.tensor("b").get_data_bytes()


def test_packed_hiai_weights_keep_the_stored_length():
    view = load(om_file(parts=[(0, model_def(w_dims=(2,))), (1, WEIGHTS)]))
    tensor = view.tensor("w")
    assert tensor.record["packed"] and tensor.record["nbytes"] == 16 and len(tensor.get_data_bytes()) == 16
    with pytest.raises(pparse.UnsupportedFormatException):
        tensor.as_numpy()


# ----- graph -----
def test_graph_nodes_edges_and_control_inputs():
    graph = load(om_file()).graph()
    assert [node["op_type"] for node in graph["nodes"]] == ["Data", "MatMul", "NetOutput"]
    mm = graph["nodes"][1]
    assert mm["inputs"] == ["data:0", "w:0", "b:0"] and mm["control"] == ["data"]
    assert mm["attributes"]["_kernel"] == "AIC" and mm["attributes"]["transpose"] == 1
    assert {(e["producer"], e["tensor"], e["consumer"], e.get("control", False)) for e in graph["edges"]} == {
        (0, "data:0", 1, False), (1, "mm:0", 2, False), (0, None, 1, True),
    }  # fmt: skip
    assert graph["inputs"] == ["data:0"] and graph["outputs"] == ["out:0"] and graph["errors"] == []
    assert graph["initializers"] == ["b", "w"]


def test_a_dangling_input_is_reported():
    assert load(om_file(parts=[(0, model_def(out_input="ghost:0"))])).graph()["errors"] == ["tensor ghost:0 of node 2 has no source"]


def test_enum_index_is_base_127_without_nul_bytes():
    assert _enum_index("\x00\x01") == 0 and _enum_index("\x00\x7f") == 126 and _enum_index("\x00\x01\x02") == 127
    assert _enum_index("plain") is None and _enum_index("\x00\x00") is None


# ----- metadata, kernels, file map -----
def test_metadata():
    info = load(om_file()).metadata()
    assert info["name"] == "tiny" and info["atc_version"] == "7.0.test" and info["soc_version"] == "Ascend310"
    assert info["devices"] == [{"name": "Conv", "device": 1}] and info["kernels"] == ["k0"]
    assert info["io"]["inputs"][0] == {"name": "data", "size": 8, "format": "NCHW", "dtype": "F32", "shape": [1, 2], "shape_v2": [1, 2], "shape_range_bytes": 0}
    assert info["tasks"] == 1 and info["task_info"]["memory_size"] == 4096
    assert "attr_name_enum" not in info["attributes"]


def test_kernels_are_child_extractions():
    view = load(om_file())
    (child,) = [c for c in view._extraction.children() if c.name() == "k0"]
    assert isinstance(child.provenance(), pparse.Slice) and child.open().read(4) == b"\x7fELF"


def test_regions_cover_every_byte():
    view = load(om_file())
    regions = view.regions()
    assert sum(region["length"] for region in regions) == len(om_file())
    assert all(a["offset"] + a["length"] == b["offset"] for a, b in zip(regions, regions[1:]))
    kinds = {region["name"]: region["kind"] for region in regions}
    assert kinds["w"] == kinds["b"] == "data" and kinds["kernel k0"] == "embedded" and kinds["padding"] == "padding"
    assert kinds["mm.quantize_factor.quantize_param.scale_value"] == "data"
    assert view.coverage()["fraction"] == 1.0


def test_quant_bytes_that_differ_are_not_claimed():
    raw = om_file(parts=[(0, model_def()), (1, WEIGHTS[:-2] + b"\0\0")])
    view = load(raw)
    assert [item["matches"] for item in view.quant_params()] == [False]
    assert view.coverage()["fraction"] == 1.0  # two zero bytes: padding


def test_encrypted_partitions_stay_opaque():
    view = load(om_file(encrypt=True))
    assert any("encrypted" in problem for problem in view.problems())
    assert view.coverage()["by_kind"]["encrypted"] > 0 and view.tensor_names() == []


def test_xml_round_trip():
    first, _, second = roundtrip(load(om_file())._extraction)
    assert first == second


# ----- PICO -----
def test_svp_graph_and_regions():
    view = load(svp_file())
    assert view.kind() == "PICO" and view.errors == []
    graph = view.graph()
    assert [n["name"] for n in graph["nodes"]] == ["conv", "relu"] and graph["edges"] == [dict(producer=0, tensor="conv:0", consumer=1)]
    assert graph["inputs"] == ["data"] and graph["outputs"] == ["relu"]
    assert view.metadata()["name"] == "svpnet" and view.metadata()["version"] == "debug"
    assert view.coverage()["by_kind"] == {"structure": len(svp_file()) - 64, "opaque": 64}


def test_svp_header_that_does_not_fit_is_refused():
    raw = bytearray(svp_file())
    struct.pack_into("<I", raw, 12, 1 << 30)  # param_size
    assert isinstance(load(bytes(raw), tolerant=True).errors[0], pparse.UnsupportedFormatException)


# ----- hostile and truncated input -----
@pytest.mark.parametrize(
    "patch,message",
    [
        (lambda raw: raw[:256] + struct.pack("<I", 1 << 30) + raw[260:], "partition count"),
        (lambda raw: raw[:4] + struct.pack("<I", 16) + raw[8:], "header size"),
        (lambda raw: raw[:256 + 8 + 8] + struct.pack("<Q", 1 << 40) + raw[256 + 24 :], "does not fit"),
    ],
)
def test_hostile_tables(patch, message):
    view = load(patch(om_file()), tolerant=True)
    assert isinstance(view.errors[0], pparse.UnsupportedFormatException) and message in str(view.errors[0])


def test_a_broken_kernel_record_stops_the_kernel_list():
    blob = kernels()[:4] + struct.pack("<I", 1 << 20) + kernels()[8:]
    view = load(om_file(parts=[(0, model_def()), (3, blob)]))
    assert view.errors == [] and any("not a kernel record" in problem for problem in view.problems())


def test_a_broken_device_record_is_a_problem():
    blob = struct.pack("<I", 0) + struct.pack("<I", 1 << 20) + b"Conv"
    view = load(om_file(parts=[(0, model_def()), (5, blob)]))
    assert any("runs past the partition" in problem for problem in view.problems())


def test_a_broken_inout_record_is_a_problem():
    blob = struct.pack("<II", 0, 4) + struct.pack("<I", 1 << 20)
    view = load(om_file(parts=[(8, blob), (0, model_def())]))
    assert view.inout_info()["problems"] and "io" not in view.metadata()


def test_header_decoding_of_both_versions():
    old = decode_header(om_file(version=0x10000000)[:256])
    assert "model_num" not in old and old["om_ir_version"] == 2 and old["name"] == "tiny"
    assert decode_header(om_file()[:256])["model_num"] == 1


@pytest.mark.parametrize("make", [om_file, lambda: om_file(width=4, version=0x10000000), svp_file])
def test_truncation(make):
    check_truncation(Om, make(), "m.om", cuts=60)


def test_a_cut_file_keeps_the_partition_table():
    raw = om_file()
    view = load(raw[: len(raw) - 10], tolerant=True)
    assert [entry["name"] for entry in view.partitions()][:2] == ["MODEL_INOUT_INFO", "MODEL_DEF"]


# ----- public samples (not committed; see tests/labs/om/README.md) -----
@pytest.mark.skipif(not os.environ.get("OM_SAMPLE_DIR"), reason="set OM_SAMPLE_DIR to public .om files")
def test_public_samples():
    paths = sorted(Path(os.environ["OM_SAMPLE_DIR"]).glob("*.om"))
    assert paths
    for path in paths:
        view = Om().open_fpath(str(path))
        assert view.errors == [], path
        graph = view.graph()
        assert graph["errors"] == [], path
        if view.kind() == "IMOD":
            assert view.coverage()["fraction"] > 0.99, path
            for tensor in view.tensors():
                if tensor.record["offset"] is not None:
                    assert len(tensor.get_data_bytes()) == tensor.record["nbytes"]
