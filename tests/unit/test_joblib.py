"""joblib arrays in the pickle parser (TASK-101).

Fixtures in tests/data/joblib were written by joblib 1.6.0 / numpy 2.5.5 / scikit-learn 1.10.0
outside pparse (tests/labs/joblib); manifest.json holds the expected arrays. joblib is never
imported here.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any, List, Tuple

import pytest
from pparse_fixtures import bytes_extraction, parse_with, roundtrip, unwrap

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.pickle.node import CallNode, JoblibArrayNode, OpNode
from thirdparty.pparse.lib.audit import audit

MODULE = "thirdparty.pparse.lazy.pickle"
DATA = Path(__file__).parent.parent / "data" / "joblib"
MANIFEST = json.loads((DATA / "manifest.json").read_text())


def _raw(name: str) -> bytes:
    return (DATA / name).read_bytes()


def _parse(raw: bytes, **options: Any) -> Any:
    return parse_with(MODULE, bytes_extraction(raw, "m.joblib"), "pkl", **options)


def _top(root: Any) -> Any:
    return root.value[0].value[0]


# ----- real joblib files -----


@pytest.mark.parametrize("proto", [2, 3, 4, 5])
def test_arrays_match_the_oracle(proto: int) -> None:
    arrays = _top(_parse(_raw(f"arrays-p{proto}.joblib")))
    assert sorted(arrays) == sorted(MANIFEST["arrays"])
    for key, expect in MANIFEST["arrays"].items():
        arr = arrays[key]
        assert isinstance(arr, JoblibArrayNode), key
        v = arr.value
        assert v["shape"] == expect["shape"] and (v["order"] == "F") == expect["fortran"], key
        assert v["wrapper"].module == "joblib.numpy_pickle" and v["wrapper"].function == "NumpyArrayWrapper"
        if expect["hex"] is None:  # object array: a nested pickle
            assert v["hasobject"] and v["nbytes"] is None and v["pad"] is None
            assert v["object_data"].function == "_reconstruct" and v["object_data"].state[4] == ["a", None, 3]
            continue
        assert v["nbytes"] == expect["nbytes"] and arr.length() == expect["nbytes"], key
        assert arr.data().hex() == expect["hex"], key
        assert v["pad"]["kind"] == "padding" and v["pad"]["offset"] + v["pad"]["length"] == v["offset"]
        assert v["offset"] % 16 == 0 and v["alignment"] == 16
    assert arrays["f4"].value["type"] == "F32" and arrays["be"].value["byteorder"] == ">"
    assert arrays["str"].value["dtype"] == "U3" and arrays["str"].value["itemsize"] == 12
    assert arrays["c8"].value["type"] is None  # no registry name for complex64


def test_bare_array_and_sklearn_model() -> None:
    arr = _top(_parse(_raw("bare-array.joblib")))
    assert isinstance(arr, JoblibArrayNode) and struct.unpack("<5f", arr.data()) == (0.0, 1.0, 2.0, 3.0, 4.0)
    model = _top(_parse(_raw("linreg.joblib")))
    assert (model.module, model.function) == ("sklearn.linear_model._base", "LinearRegression")
    coef = model.state["coef_"]
    assert isinstance(coef, JoblibArrayNode) and coef.value["shape"] == [2]
    assert list(struct.unpack("<2d", coef.data())) == pytest.approx(MANIFEST["samples"]["linreg.joblib"]["coef"])
    assert model.state["_sklearn_version"] == "1.10.0"


def test_every_byte_is_accounted_for() -> None:
    for name in ("arrays-p2.joblib", "arrays-p4.joblib", "arrays-p5.joblib", "linreg.joblib", "bare-array.joblib"):
        raw = _raw(name)
        root = _parse(raw)
        covered = bytearray(len(raw))
        for item in root.value[0].ctx().history:
            if isinstance(item, (OpNode, CallNode)):  # REDUCE/NEWOBJ are recorded as their call nodes
                covered[item.tell() : item.tell() + item.length()] = b"\x01" * item.length()
            elif isinstance(item, JoblibArrayNode):
                v = item.value
                covered[v["offset"] : v["offset"] + item.length()] = b"\x01" * item.length()
                if v["pad"]:
                    covered[v["pad"]["offset"] : v["pad"]["offset"] + v["pad"]["length"]] = b"\x01" * v["pad"]["length"]
        assert all(covered), (name, covered.index(0))


def test_option_off_behaves_as_before() -> None:
    with pytest.raises(pparse.UnsupportedFormatException, match="Invalid pickle opcode"):
        _parse(_raw("bare-array.joblib"), joblib=False)
    root = _parse(_raw("bare-array.joblib"), joblib=True)
    assert isinstance(_top(root), JoblibArrayNode)
    plain = b"\x80\x02]q\x00(K\x01K\x02e."  # an ordinary pickle is the same either way
    assert unwrap(_top(_parse(plain, joblib=False))) == unwrap(_top(_parse(plain))) == [1, 2]


@pytest.mark.parametrize(
    "name,container",
    [
        ("arrays-zlib.joblib", "zlib"),
        ("small-default-compress3.joblib", "zlib"),
        ("arrays-gzip.joblib", "gzip"),
        ("arrays-bz2.joblib", "bzip2"),
        ("arrays-xz.joblib", "xz"),
        ("arrays-lzma.joblib", "xz"),  # lzma-alone (TASK-18.14)
        ("arrays-lz4.joblib", "lz4"),
    ],
)
def test_compressed_files_are_reached_through_container_parsers(name: str, container: str, tmp_path: Path) -> None:
    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    (tmp_path / name).write_bytes(_raw(name))
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    outer = next(x for n, x in result.extractions.items() if n.endswith(name))
    assert container in outer.results(), outer.results()
    (child,) = outer.children()
    root = child.results()["pkl"]
    root.load()
    top = _top(root)
    arrays = top if isinstance(top, dict) else dict(top.entries)
    assert all(isinstance(a, JoblibArrayNode) for a in arrays.values())
    if name.startswith("arrays-"):
        assert arrays["i8"].data().hex() == MANIFEST["arrays"]["i8"]["hex"]


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
@pytest.mark.parametrize("name", ["arrays-p4.joblib", "arrays-p2.joblib"])
def test_xml_round_trip_and_audit(fidelity: str, name: str) -> None:
    ex = bytes_extraction(_raw(name), "m.joblib")
    parse_with(MODULE, ex, "pkl")
    first, imported, second = roundtrip(ex, fidelity=fidelity)
    assert first == second
    report = audit(ex)
    assert report.ok, str(report)


# ----- hostile and truncated input -----


def _u(s: str) -> bytes:
    b = s.encode()
    return b"X" + struct.pack("<I", len(b)) + b


def _wrapper(shape: bytes, order: bytes = _u("C"), code: str = "f4", align: bytes = b"K\x10", after: bytes = b"") -> bytes:
    """A protocol 2 joblib wrapper (GLOBAL, NEWOBJ, state dict, BUILD) followed by ``after`` and STOP."""
    dtype = (
        b"cnumpy\ndtype\n" + _u(code) + b"\x89\x88\x87R"
        + b"(K\x03" + _u("<") + b"NNNJ\xff\xff\xff\xffJ\xff\xff\xff\xffK\x00tb"
    )
    state = (
        b"}(" + _u("subclass") + b"cnumpy\nndarray\n" + _u("shape") + shape + _u("order") + order
        + _u("dtype") + dtype + _u("allow_mmap") + b"\x88"
        + (_u("numpy_array_alignment_bytes") + align if align is not None else b"") + b"u"
    )
    return b"\x80\x02cjoblib.numpy_pickle\nNumpyArrayWrapper\n)\x81" + state + b"b" + after + b"."


def _stream_pad(head_len: int, n: int) -> bytes:
    pad = 16 - (head_len + 1) % 16
    return bytes([pad]) + b"\xff" * pad + bytes(n)


def test_synthetic_wrapper_round_numbers() -> None:
    head = _wrapper(b"K\x02\x85")[:-1]
    raw = head + _stream_pad(len(head), 8) + b"."
    arr = _top(_parse(raw))
    assert isinstance(arr, JoblibArrayNode) and arr.value["nbytes"] == 8 and arr.value["pad"]["kind"] == "padding"


def test_wrong_fill_is_opaque_not_padding() -> None:
    head = _wrapper(b"K\x02\x85")[:-1]
    good = _stream_pad(len(head), 8)
    bad = good[:1] + b"\x00" * good[0] + good[1 + good[0] :]
    arr = _top(_parse(head + bad + b"."))
    assert arr.value["pad"]["kind"] == "opaque" and "do not match" in arr.value["pad"]["evidence"]


@pytest.mark.parametrize(
    "shape,order,code,match",
    [
        (b"J\xff\xff\xff\xff\x85", _u("C"), "f4", "shape"),  # negative dimension
        (_u("x") + b"\x85", _u("C"), "f4", "shape"),  # not an int
        (b"K\x02\x85", _u("Z"), "f4", "order"),
        (b"K\x02\x85", _u("C"), "f?", "dtype code"),
    ],
)
def test_impossible_wrapper_fields_are_refused(shape: bytes, order: bytes, code: str, match: str) -> None:
    head = _wrapper(shape, order, code)[:-1]
    with pytest.raises(pparse.UnsupportedFormatException, match=match):
        _parse(head + _stream_pad(len(head), 8) + b".")


def test_huge_shape_is_bounded_by_the_data() -> None:
    dims = b"(" + b"J\xff\xff\xff\x7f" * 8 + b"t"  # (2**31-1,) * 8 float32: ~2**250 bytes
    head = _wrapper(dims)[:-1]
    with pytest.raises(pparse.EndOfDataException, match="joblib array data"):
        _parse(head + _stream_pad(len(head), 64) + b".")


def test_bad_alignment_value_is_refused() -> None:
    with pytest.raises(pparse.UnsupportedFormatException, match="alignment"):
        _parse(_wrapper(b"K\x02\x85", align=b"M\x00\x10"))  # 4096 does not fit the pad-count byte


def test_nothing_is_imported_or_called() -> None:
    canary = "pparse_canary_module_101"
    hostile = (
        b"\x80\x02cos\nsystem\n" + _u("echo pwned") + b"\x85R"  # os.system("echo pwned")
        + b"c" + canary.encode() + b"\nNumpyArrayWrapper\n)\x81."  # a fake wrapper class
    )
    before = set(sys.modules)
    root = _parse(hostile)
    stack = root.value[0].value
    assert stack[0].function == "system" and stack[1].module == canary  # recorded as data only
    head = _wrapper(b"K\x02\x85")[:-1]
    _parse(head + _stream_pad(len(head), 8) + b".")
    _parse(_raw("linreg.joblib"))
    added = set(sys.modules) - before
    assert not {m for m in added if m.split(".")[0] in ("joblib", "sklearn", "os", canary)}, added
    assert canary not in sys.modules and "joblib" not in sys.modules and "sklearn" not in sys.modules


def test_truncation_raises_only_end_of_data() -> None:
    raw = _raw("arrays-p4.joblib")
    outcomes: List[Tuple[int, str]] = []
    for cut in range(1, len(raw)):
        try:
            _parse(raw[:cut])
            outcomes.append((cut, "ok"))
        except pparse.EndOfDataException:
            pass
    assert outcomes == [], outcomes[:5]  # no truncated prefix parses as complete


@pytest.mark.parametrize("proto", [2, 4])
def test_truncated_parse_resumes_when_the_rest_arrives(proto: int) -> None:
    from load_harness import growing_extraction, new_root

    raw = _raw(f"arrays-p{proto}.joblib")
    for cut in list(range(150, len(raw), 37)) + [len(raw) - 1]:
        buf, ex = growing_extraction(raw, cut, "m.joblib")
        root = new_root(ex, MODULE, "pkl", {})
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        buf.seek(0, 2)
        buf.write(raw[cut:])
        root.load()
        arrays = _top(root)
        assert arrays["i8"].data().hex() == MANIFEST["arrays"]["i8"]["hex"], cut
        assert arrays["obj"].value["object_data"].state[4] == ["a", None, 3], cut
