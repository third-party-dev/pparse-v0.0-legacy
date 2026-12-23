"""Darknet parser tests: cfg grammar, layout engine, weights parsing, truncation/resume, XML, views, scan, labs.

Totals are pinned to the values measured on the real cfgs (docs/formats/FORMAT-darknet.md "Test vectors"); the
generated YOLOv3 / YOLOv3-tiny cfgs (plan D4) must reproduce them. Real ``.weights`` are skipped when absent
(``PPARSE_DARKNET_SAMPLES``).
"""

from __future__ import annotations

import io
import os
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy
import pytest
from fixtures_darknet import (
    YOLOV3_FLOATS,
    YOLOV3_LAYERS,
    YOLOV3_TENSORS,
    YOLOV3_TINY_FLOATS,
    YOLOV3_TINY_LAYERS,
    YOLOV3_TINY_TENSORS,
    conv,
    net,
    section,
    weights_bytes,
    yolov3_cfg,
    yolov3_tiny_cfg,
)
from pparse_fixtures import bytes_extraction, file_extraction, parse_with, unwrap, zip_bytes
from test_xml_parsers import roundtrip

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.darknet import CFG_MODULE, MODULE, configure_pparser, meta, probe
from thirdparty.pparse.lazy.darknet.cfg import configure_pparser as cfg_factory
from thirdparty.pparse.lazy.darknet.cfg import probe as cfg_probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.view.darknet import Darknet, DarknetCfg

LABS = Path(__file__).resolve().parent.parent / "labs" / "darknet"
REAL = os.environ.get("PPARSE_DARKNET_SAMPLES")

# (floats, tensors, layers) of the five real cfgs in tests/labs/darknet/samples
LAB_CFGS = {
    "tiny.cfg": (1_046_488, 77, 22),
    "yolov2-tiny-voc.cfg": (15_867_885, 42, 16),
    "yolov3-tiny.cfg": (8_858_734, 59, 24),
    "yolov3.cfg": (62_001_757, 366, 107),
    "yolov4-tiny.cfg": (6_062_814, 99, 38),
}


def parse_cfg(text: str, name: str = "m.cfg") -> pparse.Node:
    return parse_with(CFG_MODULE, bytes_extraction(text.encode(), name), "darknet_cfg")


def sections(text: str) -> List[Dict[str, Any]]:
    return [s.value for s in parse_cfg(text)._value["sections"]]


def layout(text: str, transpose: bool = False) -> List[meta.LayerSpec]:
    return meta.plan_layout(meta.sections_from_text(text), transpose)


def parse_weights(data: bytes, cfg: Optional[str] = None, tmp: Optional[Path] = None, **options: Any) -> Tuple[Any, pparse.Node]:
    extraction = bytes_extraction(data, "m.weights")
    if cfg is not None:
        assert tmp is not None
        (tmp / "m.cfg").write_text(cfg)
        options["cfg"] = str(tmp / "m.cfg")
    options.setdefault("find_cfg", False)
    return extraction, parse_with(MODULE, extraction, "darknet", **options)


# ----- cfg grammar -----


def test_cfg_strips_every_space_and_reads_comments_and_aliases() -> None:
    text = "# comment\n; also\n[ net ]\nheight = 8\n\n[conv]\nfilters = 4\tsize=3\n# x\n[max]\nsize=2\nstride=2\n"
    secs = sections(text)
    assert [s["type"] for s in secs] == ["net", "convolutional", "maxpool"]
    assert secs[0]["options"] == {"height": "8"} and secs[1]["options"] == {"filters": "4size=3"}
    assert [s["index"] for s in secs] == [-1, 0, 1] and secs[1]["line"] == 6 and secs[0]["line"] == 3


def test_cfg_crlf_duplicates_and_odd_lines() -> None:
    root = parse_cfg("[net]\r\nwidth=8\r\n[convolutional]\r\nfilters=3\r\nfilters=9\r\nflag\r\nkey=\r\n")
    net_s, conv_s = [s.value for s in root._value["sections"]]
    assert root._value["crlf"] is True and net_s["options"] == {"width": "8"}
    assert conv_s["options"] == {"filters": "3", "flag": None}
    assert conv_s["duplicate_keys"] == [["filters", "9"]]
    assert conv_s["warnings"][0]["text"] == "flag" and conv_s["errors"][0]["text"] == "key="


def test_cfg_unterminated_last_line_is_kept_and_flagged() -> None:
    root = parse_cfg("[net]\nwidth=8\n[convolutional]\nfilters=25")
    assert root._value["tail_unterminated"] is True
    assert root._value["sections"][1].value["options"] == {"filters": "25"}
    assert parse_cfg("[net]\nwidth=8\n")._value["tail_unterminated"] is False


@pytest.mark.parametrize(
    "text",
    ["width=8\n[net]\n", "[convolutional]\nfilters=1\n", "# only a comment\n", "[net]\n" + "a=" + "b" * (meta.MAX_LINE + 10) + "\n"],
    ids=["option-first", "no-net", "only-comment", "long-line"],
)
def test_cfg_errors(text: str) -> None:
    with pytest.raises(pparse.UnsupportedFormatException):
        parse_cfg(text)


def test_cfg_sections_have_their_own_ranges() -> None:
    text = "[net]\nwidth=8\n\n[convolutional]\nfilters=3\n"
    root = parse_cfg(text)
    first, second = root._value["sections"]
    assert (first.length(), second.length()) == (len("[net]\nwidth=8\n\n"), len("[convolutional]\nfilters=3\n"))


SMALL_CFG = net(8, 8, 3) + conv(4, 3) + section("maxpool", size=2, stride=2) + conv(2, 1, bn=False)


def _cfg_spliced(data: bytes, cut: int) -> Tuple[pparse.SplicedData, pparse.Node]:
    spliced = pparse.SplicedData(bytes_extraction(data, "m.cfg").data())
    spliced.add(0, cut)
    parser = cfg_factory().from_reader(pparse.Range.open_ended(spliced.open()))
    return spliced, parser.new_result_root()


def test_cfg_truncation_at_every_byte_resumes_to_the_full_parse() -> None:
    raw = SMALL_CFG.encode()
    full = unwrap(dict(parse_cfg(SMALL_CFG)._value))
    for cut in range(1, len(raw)):
        spliced, root = _cfg_spliced(raw, cut)
        with pytest.raises(pparse.EndOfDataException):
            root.load()  # an open-ended stream never completes before it is final
        done = [s for s in root._value["sections"] if s.is_complete()]
        assert [s.value for s in done] == full["sections"][: len(done)]
        spliced.add(cut, len(raw) - cut)
        spliced.finalize()
        root.load()
        assert unwrap(dict(root._value)) == full, cut


# ----- layout engine -----


def test_hand_computed_layout() -> None:
    text = (
        net(16, 16, 4)
        + conv(6, 3, groups=2)  # 0: biases 6, bn 18, weights 6x2x3x3 = 108
        + conv(4, 1, bn=False)  # 1: biases 4, weights 4x6x1x1 = 24
        + section("maxpool", size=2, stride=2)  # 2
        + section("route", layers="-1,-3")  # 3: c = 4 + 6
        + section("shortcut", **{"from": 1})  # 4
        + section("upsample", stride=2)  # 5
        + conv(3, 1, dontload=1)  # 6: no tensors
        + conv(5, 1, dontloadscales=1)  # 7: biases 5, weights 5x3x1x1 (no scales)
        + section("avgpool")  # 8
        + section("connected", output=7, batch_normalize=1)  # 9: in = 5; biases 7, weights 7x5, bn 21
        + section("batchnorm")  # 10: 3 x 7
        + section("yolo")
    )
    specs = layout(text)
    assert [s.type for s in specs] == ["convolutional"] * 2 + ["maxpool", "route", "shortcut", "upsample", "convolutional", "convolutional", "avgpool", "connected", "batchnorm", "yolo"]
    assert [s.floats for s in specs] == [6 + 18 + 108, 4 + 24, 0, 0, 0, 0, 0, 5 + 15, 0, 7 + 35 + 21, 21, 0]
    assert specs[0].tensors[-1].shape == (6, 2, 3, 3) and specs[1].out_shape == (4, 16, 16)
    assert specs[3].out_shape == (10, 8, 8) and specs[3].inputs == (2, 0) and specs[4].inputs == (3, 1)
    assert specs[5].out_shape == (10, 16, 16) and specs[8].out_shape == (5, 1, 1)
    assert specs[9].tensors[1].shape == (7, 5) and [t.name for t in specs[9].tensors][2:] == ["scales", "rolling_mean", "rolling_variance"]
    assert [t.name for t in specs[0].tensors] == ["biases", "scales", "rolling_mean", "rolling_variance", "weights"]


def test_numload_route_groups_reorg_and_transpose() -> None:
    specs = layout(
        net(8, 8, 4)
        + conv(8, 1, numload=3)
        + section("route", layers=0, groups=2, group_id=1)
        + section("reorg", stride=2)
        + section("connected", output=3)
    )
    assert specs[0].tensors[0].count == 3 and specs[0].tensors[-1].shape == (3, 4, 1, 1) and "numload" in specs[0].notes[0]
    assert specs[1].out_shape == (4, 8, 8) and specs[2].out_shape == (16, 4, 4)
    assert specs[3].tensors[1].shape == (3, 256)
    assert layout(net(8, 8, 4) + conv(8, 1) + section("connected", output=3), transpose=True)[1].tensors[1].shape == (512, 3)


@pytest.mark.parametrize(
    "layer",
    [
        section("lstm", output=4),
        section("local", filters=4, size=3),
        section("shortcut", **{"from": -2}, weights_type="per_mood"),
        section("route", layers=5),
        section("mystery"),
        section("convolutional", filters=2, share_index=7),
        section("sam", **{"from": 5}),
    ],
)
def test_unsupported_layers_stop_after_a_partial_layout(layer: str) -> None:
    sections_ = meta.sections_from_text(net(8, 8, 3) + conv(2, 1) + conv(2, 1) + layer)
    seen = []
    with pytest.raises(pparse.UnsupportedFormatException):
        for spec in meta.layers(sections_):
            seen.append(spec)
    assert len(seen) == 2  # everything before the first unsupported layer is laid out


def test_alexeyab_layers() -> None:
    """Rules of AlexeyAB parser.c; the sizes of the published yolov4-csp, p5 and yolov7 weights confirm the common ones."""
    text = net(8, 8, 3) + conv(4, 3, bn=False) + conv(4, 1, bn=False)
    found = layout(
        text
        + section("shortcut", **{"from": "-2"}, weights_type="per_feature")
        + section("shortcut", **{"from": "-2,0"}, weights_type="per_channel")
        + section("avgpool")
        + section("scale_channels", **{"from": -2})
        + section("sam", **{"from": 0})
        + section("convolutional", filters=4, size=3, share_index=0)
        + section("convolutional", filters=2, size=3, pad=1, flipped=1, cbn=1)
        + section("implicit", filters=6, atoms=2)
        + section("Gaussian_yolo")
    )
    shapes = [{t.name: t.shape for t in spec.tensors} for spec in found]
    assert shapes[2:8] == [{"weights": (2,)}, {"weights": (3, 4)}, {}, {}, {}, {}]
    assert found[5].out_shape == found[3].out_shape and found[5].inputs == (4, 3)
    assert shapes[8]["weights"] == (4 * 9, 2) and len(shapes[8]) == 5 and "flipped" in found[8].notes[0]
    assert shapes[9] == {"weights": (2, 6)} and found[9].inputs == () and found[10].out_shape == (6, 2, 1)


def test_regions_and_partial_graph(tmp_path: Path) -> None:
    (tmp_path / "m.cfg").write_text(net(8, 8, 3) + conv(2, 3, bn=False) + section("lstm", output=4))
    (tmp_path / "m.weights").write_bytes(weights_bytes(100))
    view = Darknet().open_fpath(str(tmp_path / "m.weights"))
    kinds = [(r["kind"], r["offset"], r["length"]) for r in view.regions()]
    assert kinds == [("structure", 0, 20), ("data", 20, 8), ("data", 28, 216), ("opaque", 244, 176)]
    graph = view.graph()
    assert len(graph["nodes"]) == 1 and "lstm" in graph["errors"][0]
    (tmp_path / "m.cfg").write_text(net(8, 8, 3) + conv(2, 3, bn=False))
    (tmp_path / "m.weights").write_bytes(weights_bytes(56))
    assert Darknet().open_fpath(str(tmp_path / "m.weights")).coverage()["fraction"] == 1.0
    (tmp_path / "m.weights").write_bytes(weights_bytes(56)[:100])
    assert Darknet().open_fpath(str(tmp_path / "m.weights")).regions()[-1]["kind"] == "missing"


def test_hostile_option_values_do_not_break_the_layout() -> None:
    assert meta.atoi("9" * 10000) == meta.CLAMP and meta.atoi("-" + "9" * 10000) == -meta.CLAMP
    huge = layout(net(8, 8, 3) + conv(2**40, 3, bn=False))  # a huge layer is data, not a crash
    assert huge[0].floats == 2**40 + 2**40 * 27
    for text in (
        net(8, 8, 3) + section("convolutional", filters=2, size=9, stride=1, padding=0),  # kernel larger than the input
        net(8, 8, 3) + section("maxpool", size=20, stride=1, padding=0),
        net(8, 8, 3) + conv(2, 3) + section("upsample", stride=-100),
    ):
        with pytest.raises(pparse.UnsupportedFormatException, match="empty output"):
            layout(text)


def test_bad_references_raise() -> None:
    for text in (net(8, 8, 3) + section("route", layers=3), net(8, 8, 3) + conv(2, 1) + section("shortcut", **{"from": 4})):
        with pytest.raises(pparse.UnsupportedFormatException):
            layout(text)


def test_generated_yolov3_and_tiny_reproduce_the_real_totals() -> None:
    for text, floats, tensors, layers in (
        (yolov3_cfg(), YOLOV3_FLOATS, YOLOV3_TENSORS, YOLOV3_LAYERS),
        (yolov3_tiny_cfg(), YOLOV3_TINY_FLOATS, YOLOV3_TINY_TENSORS, YOLOV3_TINY_LAYERS),
    ):
        specs = layout(text)
        assert (meta.total_floats(specs), sum(len(s.tensors) for s in specs), len(specs)) == (floats, tensors, layers)
        assert yolov3_cfg() == yolov3_cfg()  # deterministic text
    tiny = layout(yolov3_tiny_cfg())
    offsets = [t.count for t in tiny[0].tensors]
    assert offsets == [16, 16, 16, 16, 432]  # layer 0: biases, scales, mean, variance, weights [16,3,3,3]
    assert [s.index for s in tiny if s.type == "yolo"] == [16, 23]


def test_header_rules() -> None:
    assert meta.header_layout(0, 1) == (4, False, False) and meta.header_layout(0, 2) == (8, False, False)
    assert meta.header_layout(1, 0) == (8, False, False) and meta.header_layout(1001, 0) == (4, True, True)
    assert meta.header_layout(0, 1001) == (4, True, True)


def test_atoi_prefix_rules() -> None:
    assert [meta.atoi(x) for x in ("255#x", "-3", "+4a", "", "x", None)] == [255, -3, 4, 0, 0, 0]
    assert meta.atof("1.5e1x") == 15.0 and meta.opt_list({"layers": "-1, 36"}, "layers") == [-1, 36]


# ----- weights parsing -----


def test_weights_tensors_equal_the_arange_slices(tmp_path: Path) -> None:
    cfg = yolov3_tiny_cfg()
    data = weights_bytes(YOLOV3_TINY_FLOATS)
    extraction, root = parse_weights(data, cfg, tmp_path)
    v = root._value
    assert v["header"]["seen"] == 32013312 and v["data_start"] == 20 and v["expected_bytes"] == len(data) == 35_434_956
    assert v["trailing_bytes"] == 0 and len(v["layers"]) == YOLOV3_TINY_LAYERS and v["cfg_source"] == "option"
    first = v["layers"][0]
    assert (first["offset"], first["nbytes"], first["in"], first["out"]) == (20, 2004 - 20, [3, 416, 416], [16, 416, 416])
    assert v["layers"][1]["offset"] == 2004 - 0 or v["layers"][0]["nbytes"] == 1984  # layer 1 starts at 2,004 (FORMAT)
    view = Darknet(cfg=str(tmp_path / "m.cfg")).from_data(pparse.BytesIoData(bytes_io=io.BytesIO(data)))
    assert len(view.tensor_names()) == YOLOV3_TINY_TENSORS and view.errors == []
    for name in ("0.biases", "0.rolling_variance", "0.weights", "13.weights", "22.biases"):
        tensor = view.tensor(name)
        start, end = tensor.get_offsets()
        assert tensor.as_numpy().tolist() == numpy.arange((start - 20) // 4, (end - 20) // 4, dtype="<f4").reshape(tensor.get_shape()).tolist()
    assert view.tensor("0.weights").get_shape() == [16, 3, 3, 3] and view.tensor("0.biases").get_offsets()[0] == 20
    assert all(not t.is_loaded() for layer in v["layers"] for t in layer["tensors"].values())
    assert audit(extraction).ok, str(audit(extraction))


@pytest.mark.parametrize("header,seen_size", [((0, 1, 0), 4), ((0, 2, 0), 8), ((0, 2, 5), 8), ((1, 0, 0), 8), ((1001, 0, 0), 4)])
def test_header_variants(header: Tuple[int, int, int], seen_size: int, tmp_path: Path) -> None:
    cfg = net(8, 8, 3) + conv(2, 3)
    floats = 2 + 6 + 2 * 3 * 3 * 3
    _extraction, root = parse_weights(weights_bytes(floats, header), cfg, tmp_path)
    v = root._value
    assert v["header"]["seen_size"] == seen_size and v["data_start"] == 12 + seen_size and v["trailing_bytes"] == 0
    assert v["header"]["transpose"] == (header[0] > 1000)


def test_trailing_bytes_header_only_and_misaligned(tmp_path: Path) -> None:
    cfg = net(8, 8, 3) + conv(2, 3, bn=False)
    floats = 2 + 54
    _e, root = parse_weights(weights_bytes(floats, extra=b"\0" * 12), cfg, tmp_path)
    assert root._value["trailing_bytes"] == 12 and root.is_complete()
    _e, raw = parse_weights(weights_bytes(10, extra=b"\1\2\3"))
    v = raw._value
    assert (v["float_count"], v["misaligned_bytes"], v["cfg"], v["layers"]) == (10, 3, None, [])
    assert v["payload"].value == numpy.arange(10, dtype="<f4").tobytes() + b"\1\2\3"


def test_unsupported_layer_keeps_the_partial_layout(tmp_path: Path) -> None:
    cfg = net(8, 8, 3) + conv(2, 3, bn=False) + section("lstm", output=4)
    extraction = bytes_extraction(weights_bytes(100), "m.weights")
    (tmp_path / "m.cfg").write_text(cfg)
    root = configure_pparser(cfg=str(tmp_path / "m.cfg"))(extraction, "darknet").new_result_root()
    with pytest.raises(pparse.UnsupportedFormatException, match="lstm"):
        root.load()
    v = root._value
    assert len(v["layers"]) == 1 and v["unsupported"]["layer"] == 1 and v["unsupported"]["offset"] == 20 + 4 * 56


def test_sibling_cfg_member_and_no_discovery(tmp_path: Path) -> None:
    cfg = net(8, 8, 3) + conv(2, 3, bn=False)
    weights = tmp_path / "m.weights"
    weights.write_bytes(weights_bytes(56))
    (tmp_path / "m.cfg").write_text(cfg)
    view = Darknet().open_fpath(str(weights))
    assert view._value()["cfg_source"] == "sibling" and len(view.layers()) == 1
    off = configure_pparser(find_cfg=False)(file_extraction(weights), "darknet").new_result_root()
    off.load()
    assert off._value["cfg"] is None and off._value["float_count"] == 56


# ----- truncation and resume -----


def _spliced(data: bytes, cut: int, **options: Any) -> Tuple[pparse.SplicedData, pparse.Node]:
    spliced = pparse.SplicedData(bytes_extraction(data, "m.weights").data())
    spliced.add(0, cut)
    parser = configure_pparser(**options)(pparse.BytesExtraction(name="m.weights", reader=pparse.Range.open_ended(spliced.open())), "darknet")
    return spliced, parser.new_result_root()


def _tree(root: pparse.Node) -> Any:
    value = dict(root._value)
    value["cfg"] = None if value.get("cfg") is None else unwrap(dict(value["cfg"]._value))
    value["layers"] = [{k: v for k, v in layer.items() if k != "tensors"} | dict(tensors=list(layer["tensors"])) for layer in value.get("layers", [])]
    value.pop("payload", None)
    return unwrap(value)


def test_truncation_keeps_the_layout_and_present_tensors(tmp_path: Path) -> None:
    cfg = net(8, 8, 3) + conv(2, 3) + conv(4, 1, bn=False)
    floats = 2 * 4 + 54 + 4 + 8
    (tmp_path / "m.cfg").write_text(cfg)
    data = weights_bytes(floats)
    for cut in (0, 5, 12, 16, 20, 24, 60, 20 + 4 * 30, 20 + 4 * (floats - 1), len(data) - 1):
        extraction = bytes_extraction(data[:cut], "m.weights")
        root = configure_pparser(cfg=str(tmp_path / "m.cfg"))(extraction, "darknet").new_result_root()
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        assert not root.is_complete()
        layers = root._value.get("layers", [])
        if cut >= 20:  # the whole layout exists even though the data does not
            assert len(layers) == 2 and root._value["expected_bytes"] == len(data)
        for layer in layers:
            at = layer["offset"]
            for name, node in layer["tensors"].items():
                size = 4 * int(numpy.prod(layer["shapes"][name]))
                at += size
                if at <= cut:
                    assert len(node.value) == size
                else:
                    with pytest.raises(pparse.EndOfDataException):
                        node.load()


def test_weights_resume_equals_the_full_parse(tmp_path: Path) -> None:
    cfg = net(8, 8, 3) + conv(2, 3) + conv(4, 1, bn=False)
    (tmp_path / "m.cfg").write_text(cfg)
    data = weights_bytes(2 * 4 + 54 + 4 + 8)
    _e, full_root = parse_weights(data, cfg, tmp_path)
    full = _tree(full_root)
    for cut in range(0, len(data), 7):
        spliced, root = _spliced(data, cut, cfg=str(tmp_path / "m.cfg"))
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        spliced.add(cut, len(data) - cut)
        spliced.finalize()
        root.load()
        assert _tree(root) == full, cut


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_round_trip_of_both_parsers(fidelity: str, tmp_path: Path) -> None:
    cfg = net(8, 8, 3) + conv(2, 3) + section("maxpool", size=2, stride=2)
    floats = 8 + 54
    cfg_path, weights_path = tmp_path / "m.cfg", tmp_path / "m.weights"
    cfg_path.write_text(cfg)
    weights_path.write_bytes(weights_bytes(floats))
    for extraction in (file_extraction(cfg_path), file_extraction(weights_path)):
        if extraction.name().endswith(".cfg"):
            parse_with(CFG_MODULE, extraction, "darknet_cfg")
        else:
            parse_with(MODULE, extraction, "darknet", cfg=str(cfg_path))
        first, imported, second = roundtrip(extraction, fidelity=fidelity)
        assert first == second and audit(extraction).ok, str(audit(extraction))
    imported_root = pparse.load_xml(first.encode()).results()["darknet"]
    layer = imported_root.value["layers"][0]
    assert len(layer["tensors"]["weights"].value) == 4 * 54


def test_partial_weights_xml_resume(tmp_path: Path) -> None:
    cfg = net(8, 8, 3) + conv(2, 3, bn=False)
    (tmp_path / "m.cfg").write_text(cfg)
    data = weights_bytes(56)
    path = tmp_path / "m.weights"
    path.write_bytes(data[:60])
    partial = pparse.FileData(path=str(path))
    parser = configure_pparser(cfg=str(tmp_path / "m.cfg"))(
        pparse.BytesExtraction(name=str(path), reader=pparse.Range(partial.open(), partial.length)), "darknet"
    )
    root = parser.new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    xml = pparse.save_xml_string(parser.source(), fidelity="resume")
    path.write_bytes(data)
    resumed = pparse.load_xml(xml.encode(), allow_append=True).results()["darknet"]
    resumed.load()
    assert resumed.is_complete() and resumed._value["expected_bytes"] == len(data)


# ----- views and CLI -----


def test_view_layers_status_and_cfg_view(tmp_path: Path) -> None:
    cfg = net(8, 8, 3) + conv(2, 3) + conv(4, 1, bn=False)
    floats = 8 + 54 + 12
    (tmp_path / "m.cfg").write_text(cfg)
    data = weights_bytes(floats)
    path = tmp_path / "m.weights"
    path.write_bytes(data[: 20 + 4 * (8 + 54 + 2)])  # inside layer 1's weights
    view = Darknet(cfg=str(tmp_path / "m.cfg")).open_fpath(str(path))
    assert [layer["status"] for layer in view.layers()] == ["present", "partial"] and not view.complete
    assert view.status()["first_incomplete_layer"] == 1 and view.status()["expected_bytes"] == len(data)
    cfg_view = DarknetCfg().open_fpath(str(tmp_path / "m.cfg"))
    assert cfg_view.expected_bytes() == len(data) and len(cfg_view.layout()) == 2
    assert [s["type"] for s in cfg_view.sections()] == ["net", "convolutional", "convolutional"]


def test_cli_view_cfg_and_layers(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    import argparse

    from thirdparty.pparse.cli.pparse_darknet import register_pparse_darknet

    cfg_path, weights_path = tmp_path / "m.cfg", tmp_path / "m.weights"
    cfg_path.write_text(net(8, 8, 3) + conv(2, 3, bn=False))
    weights_path.write_bytes(weights_bytes(56))
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--log-level", action="append", default=[])
    register_pparse_darknet(parser.add_subparsers(dest="pparse_command", required=True))
    for argv in (["darknet", "layers", str(weights_path)], ["darknet", "view", str(weights_path), "--cfg", str(cfg_path)], ["darknet", "cfg", str(cfg_path)]):
        args = parser.parse_args(argv)
        args.func(args)
    out = capsys.readouterr().out
    assert "convolutional" in out and "present" in out and "expected_bytes" in out


# ----- graph -----


def test_graph_edges_and_outputs() -> None:
    text = net(8, 8, 3) + conv(2, 3) + conv(2, 3) + section("shortcut", **{"from": -2}) + section("route", layers="-1,-3") + section("yolo")
    graph = meta.graph(meta.sections_from_text(text), layout(text))
    assert graph["inputs"][0]["shape"] == [3, 8, 8] and graph["outputs"] == [4]
    assert [(e["source"], e["target"]) for e in graph["edges"]] == [(-1, 0), (0, 1), (1, 2), (0, 2), (2, 3), (0, 3), (3, 4)]
    assert all(-1 <= e["source"] < e["target"] for e in graph["edges"])
    tiny = DarknetCfg.__new__(DarknetCfg)
    specs = layout(yolov3_tiny_cfg())
    secs = meta.sections_from_text(yolov3_tiny_cfg())
    g = meta.graph(secs, specs)
    assert g["outputs"] == [16, 23] and all(-1 <= e["source"] < e["target"] for e in g["edges"]) and tiny is not None
    assert sorted(e["source"] for e in g["edges"] if e["target"] == 20) == [8, 19]


# ----- identification and scanning -----


def sample(data: bytes, name: str, size: Optional[int] = None) -> ProbeInput:
    return ProbeInput(name, name, len(data) if size is None else size, data[:65536])


def test_probes() -> None:
    cfg = (net(8, 8, 3) + conv(2, 3)).encode()
    assert cfg_probe(sample(cfg, "x.cfg")).rank == Rank.STRUCTURE and cfg_probe(sample(cfg, "x.txt")).rank == Rank.STRUCTURE
    for other in (b"[section]\nkey=1\n", b"[net]\nwidth=1\n", b"", b"# c\n[net]\n[bogus]\n", b"\x89HDF\r\n\x1a\n"):
        assert cfg_probe(sample(other, "x.cfg")) is None
    data = weights_bytes(10)
    assert probe(sample(data, "x.weights")).rank == Rank.STRUCTURE
    assert probe(sample(data, "x.bin")) is None  # no signature: the suffix is required
    assert probe(sample(data + b"\0", "x.weights")) is None  # not a whole number of floats
    assert probe(sample(b"\x89HDF\r\n\x1a\n" + bytes(40), "x.weights")) is None
    assert probe(sample(struct.pack("<iii", -1, 0, 0) + bytes(20), "x.weights")) is None
    assert probe(sample(data[:8], "x.weights")) is None
    for other in (zip_bytes({"a": b"hello"}), b"GGUF" + bytes(40)):
        assert cfg_probe(sample(other, "x.cfg")) is None


def test_scan_pairs_a_same_stem_cfg_and_reads_no_tensor_bytes(tmp_path: Path) -> None:
    (tmp_path / "net.cfg").write_text(net(8, 8, 3) + conv(2, 3, bn=False))
    (tmp_path / "net.weights").write_bytes(weights_bytes(56))
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    statuses = {r["path"]: r["status"] for r in result.report if "path" in r}
    assert statuses[f"{tmp_path.name}/net.cfg"] == "claimed" and len(result.groups) >= 1
    group = next(g for g in result.groups.values() if g.claim.parser == MODULE)
    root = group.extraction.results()["darknet"]
    assert root._value["cfg_source"] == "member" and len(root._value["layers"]) == 1
    assert all(not t.is_loaded() for layer in root._value["layers"] for t in layer["tensors"].values())


def test_scan_lone_files_and_truncated_pair(tmp_path: Path) -> None:
    lone = tmp_path / "lone"
    lone.mkdir()
    (lone / "a.weights").write_bytes(weights_bytes(10))
    result = Scanner(ScanConfig()).scan(str(lone))
    ex = next(e for e in result.extractions.values() if "darknet" in e.results())
    assert ex.results()["darknet"]._value["float_count"] == 10
    pair = tmp_path / "pair"
    pair.mkdir()
    (pair / "one.cfg").write_text(net(8, 8, 3) + conv(2, 3, bn=False))
    (pair / "two.weights").write_bytes(weights_bytes(56)[:100])  # different stems, shorter than expected
    result = Scanner(ScanConfig()).scan(str(pair))
    assert any(g.claim.parser == MODULE and g.claim.rank == Rank.MAGIC for g in result.groups.values())
    mismatch = tmp_path / "mismatch"
    mismatch.mkdir()
    (mismatch / "one.cfg").write_text(net(8, 8, 3) + conv(2, 3, bn=False))
    (mismatch / "two.weights").write_bytes(weights_bytes(500))  # longer than the cfg explains: no claim
    assert not Scanner(ScanConfig()).scan(str(mismatch)).groups


# ----- labs (skip when absent) -----


@pytest.mark.parametrize("name", sorted(LAB_CFGS))
def test_lab_cfgs_give_the_format_doc_totals(name: str) -> None:
    path = LABS / "samples" / name
    if not path.exists():
        pytest.skip("lab cfg absent")
    floats, tensors, layers = LAB_CFGS[name]
    view = DarknetCfg(tolerant=False).open_fpath(str(path))
    specs = view.layout()
    assert (meta.total_floats(specs), sum(len(s.tensors) for s in specs), len(specs)) == (floats, tensors, layers)
    assert cfg_probe(sample(path.read_bytes(), name)).rank == Rank.STRUCTURE
    graph = view.graph()
    assert all(-1 <= e["source"] < e["target"] for e in graph["edges"])


def test_lab_yolov3_tiny_layer_offsets() -> None:
    path = LABS / "samples" / "yolov3-tiny.cfg"
    if not path.exists():
        pytest.skip("lab cfg absent")
    specs = DarknetCfg(tolerant=False).open_fpath(str(path)).layout()
    offsets, at = [], 20
    for tensor in specs[0].tensors:
        offsets.append(at)
        at += 4 * tensor.count
    assert offsets == [20, 84, 148, 212, 276] and at == 2004
    assert [s.index for s in specs if s.type == "yolo"] == [16, 23]


@pytest.mark.parametrize("name", ["conv", "conn"])
def test_lab_oracle_pair_reproduces_the_reference_output(name: str) -> None:
    folder = LABS / "oracle"
    if not (folder / f"{name}_out.bin").exists():
        pytest.skip("oracle files absent")
    view = Darknet(cfg=str(folder / f"{name}.cfg"), tolerant=False).open_fpath(str(folder / f"{name}.weights"))
    x = numpy.fromfile(folder / f"{name}_in.bin", dtype="<f4")
    expected = numpy.fromfile(folder / f"{name}_out.bin", dtype="<f4")
    t = {k: view.tensor(f"0.{k}").as_numpy() for k in view._value()["layers"][0]["tensors"]}
    mean, var, scale, bias, w = t["rolling_mean"], t["rolling_variance"], t["scales"], t["biases"], t["weights"]
    if name == "conn":
        assert w.shape == (5, 6)  # [outputs, inputs], the reference build agrees (lab README)
        y = (w @ x - mean) / numpy.sqrt(var + 1e-6) * scale + bias
    else:
        assert w.shape == (6, 2, 3, 3)  # [n, c/groups, k, k]
        padded = numpy.pad(x.reshape(4, 5, 5), ((0, 0), (1, 1), (1, 1)))
        out = numpy.zeros((6, 5, 5))
        for o in range(6):
            g = o // 3  # groups=2: three filters per group, two input channels each
            for i in range(5):
                for j in range(5):
                    out[o, i, j] = (w[o] * padded[g * 2 : g * 2 + 2, i : i + 3, j : j + 3]).sum()
        y = ((out.reshape(6, 25) - mean[:, None]) / numpy.sqrt(var[:, None] + 1e-6)) * scale[:, None] + bias[:, None]
    assert numpy.abs(y.reshape(-1) - expected).max() < 1e-4


def test_real_weights_sizes_and_positive_variances() -> None:
    if not REAL or not (Path(REAL) / "yolov3-tiny.weights").exists():
        pytest.skip("real weights not in PPARSE_DARKNET_SAMPLES")
    path = Path(REAL) / "yolov3-tiny.weights"
    view = Darknet(cfg=str(LABS / "samples" / "yolov3-tiny.cfg"), tolerant=False).open_fpath(str(path))
    assert view.status()["expected_bytes"] == path.stat().st_size == 35_434_956 and view.complete
    variances = [n for n in view.tensor_names() if n.endswith("rolling_variance")]
    assert len(variances) == 11 and all((view.tensor(n).as_numpy() > 0).all() for n in variances)
