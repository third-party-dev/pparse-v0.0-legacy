"""Paddle pickles (P3: ``.pdparams``, ``.pdopt``, ``.pdiparams.info``): defer_bytes, ndarray reading, view (yannt-l10 phase 3).

Tests only *write* pickles (``pickle.dumps``); nothing here loads one.
"""

from __future__ import annotations

import io
import pickle
import struct
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy
import pytest

import thirdparty.pparse.lib as pparse
from pparse_fixtures import deep, quiet
from thirdparty.pparse.lazy.pickle import probe
from thirdparty.pparse.lazy.pickle.ndarray import dtype_itemsize, ndarray_spec, spec_bytes
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.paddle import PaddleParamInfo, PaddleStateDict

SD = Path(__file__).resolve().parent.parent / "labs" / "paddle" / "samples" / "sd"
PICKLE = "thirdparty.pparse.lazy.pickle"
LAB_NAMES = ["fc1.weight", "fc1.bias", "bn.weight", "bn.bias", "bn._mean", "bn._variance", "fc2.weight", "fc2.bias"]
LAB_SHAPES = [[4, 3], [3], [3], [3], [3], [3], [3, 2], [2]]


def _view(data: bytes, name: str = "m.pdparams", cls: Any = PaddleStateDict) -> Any:
    with quiet():
        return cls().from_bytesio(io.BytesIO(data), name)


def _arrays() -> Dict[str, Any]:
    rng = numpy.random.default_rng(7)
    return {
        "w": rng.random((4, 3), dtype="float32"),
        "h": numpy.arange(5, dtype="float16"),
        "i": numpy.array([-1, 2, 3], dtype="int64"),
        "b": numpy.array([True, False, True]),
        "u": numpy.arange(7, dtype="uint8"),
        "c": numpy.array([1 + 2j], dtype="complex64"),
        "big": rng.random((200, 100), dtype="float32"),  # 80000 bytes: above defer_bytes
        "f": numpy.asfortranarray(rng.random((3, 4), dtype="float32")),
    }


# ----- lab samples -----


@pytest.mark.parametrize("name", ["tiny_p2.pdparams", "tiny_p4.pdparams", "tiny_default.pdparams"])
def test_lab_state_dicts(name: str) -> None:
    with quiet():
        view = PaddleStateDict().open_fpath(str(SD / name))
    assert view.errors == [] and view.tensor_names() == LAB_NAMES
    assert view.structured_names()["fc1.weight"].startswith("linear_")
    for tensor_name, shape in zip(LAB_NAMES, LAB_SHAPES):
        tensor = view.tensor(tensor_name)
        assert (tensor.get_type(), tensor.get_shape()) == ("F32", shape)
        assert len(tensor.get_data_bytes()) == tensor.nbytes() == 4 * numpy.prod(shape)
        assert tensor.as_numpy().shape == tuple(shape)


def test_lab_optimizer_state_is_empty_before_a_step() -> None:
    with quiet():
        view = PaddleStateDict().open_fpath(str(SD / "tiny.pdopt"))
    assert view.errors == [] and view.tensor_names() == [] and view.structured_names() == {}


# ----- arrays written by numpy at both protocols -----


@pytest.mark.parametrize("protocol", [2, 4])
def test_arrays_round_trip_exactly(protocol: int) -> None:
    arrays = _arrays()
    raw = pickle.dumps({**arrays, "StructuredToParameterName@@": {k: "p_" + k for k in arrays}}, protocol=protocol)
    view = _view(raw)
    assert view.errors == [] and view.tensor_names() == list(arrays)
    for name, array in arrays.items():
        got = view.tensor(name).as_numpy()
        assert got.dtype == array.dtype and numpy.array_equal(got, array), name
    assert view.tensor("f").fortran_order is True
    assert view.structured_names() == {k: "p_" + k for k in arrays}


def test_large_byte_strings_are_not_read_during_the_parse() -> None:
    raw = pickle.dumps(_arrays(), protocol=4)
    view = _view(raw)
    spec = ndarray_spec(view._top()["big"])
    assert isinstance(spec.data, pparse.Node) and not spec.data.is_complete()
    assert len(spec_bytes(spec)) == 80000
    small = ndarray_spec(view._top()["w"])
    assert isinstance(small.data, bytes)


def test_defer_bytes_zero_reads_everything() -> None:
    raw = pickle.dumps(_arrays(), protocol=4)
    with quiet():
        view = PaddleStateDict()
        view.PARSER_OPTIONS = {"defer_bytes": 0}
        view.from_bytesio(io.BytesIO(raw), "m.pdparams")
    assert isinstance(ndarray_spec(view._top()["big"]).data, bytes)


def test_a_tuple_of_name_and_array_is_unwrapped_and_other_values_stay_values() -> None:
    raw = pickle.dumps({"a": ("a", numpy.arange(3, dtype="float32")), "lr": 0.5, "sched": {"last_epoch": 2}}, protocol=4)
    view = _view(raw)
    assert view.tensor_names() == ["a"] and view.tensor("a").get_shape() == [3]
    assert view.values() == {"lr": 0.5, "sched": {"last_epoch": 2}}


def test_big_parameters_join_from_their_slices() -> None:
    whole = numpy.arange(6, dtype="float32")
    info = {"w": {"OriginShape": (2, 3), "slices": ["w@@.0", "w@@.1"]}}
    raw = pickle.dumps({"w@@.0": whole[:4], "w@@.1": whole[4:], "UnpackBigParamInfor@@": info}, protocol=2)
    view = _view(raw)
    assert view.tensor_names() == ["w"]
    assert numpy.array_equal(view.tensor("w").as_numpy(), whole.reshape(2, 3))
    bad = {"w": {"OriginShape": (2, 4), "slices": ["w@@.0", "w@@.1"]}}
    raw = pickle.dumps({"w@@.0": whole[:4], "w@@.1": whole[4:], "UnpackBigParamInfor@@": bad}, protocol=2)
    with pytest.raises(pparse.UnsupportedFormatException):
        _view(raw).tensor("w")


def test_the_param_info_view_lists_entries() -> None:
    info = {"conv_w": {"structured_name": "backbone.conv.weight", "stop_gradient": False, "trainable": True}}
    view = _view(pickle.dumps(info, protocol=2), "inference.pdiparams.info", PaddleParamInfo)
    assert view.entries() == info


# ----- ndarray helper -----


def _call(module: str, function: str, arg: Any = None, state: Any = None) -> Any:
    return SimpleNamespace(module=module, function=function, arg=arg, state=state)


def _array_call(module: str = "numpy._core.multiarray", **changes: Any) -> Any:
    dtype = _call("numpy", "dtype", ("f4", False, True), (3, "<", None, None, None, -1, -1, 0))
    state = {"version": 1, "shape": (2, 2), "dtype": dtype, "fortran": False, "data": bytes(16)}
    state.update(changes)
    return _call(module, "_reconstruct", state=tuple(state.values()))


@pytest.mark.parametrize("module", ["numpy.core.multiarray", "numpy._core.multiarray"])
def test_both_numpy_module_names_are_matched(module: str) -> None:
    spec = ndarray_spec(_array_call(module))
    assert spec is not None and spec.dtype_str == "<f4" and spec.shape == [2, 2] and spec.nbytes() == 16


@pytest.mark.parametrize(
    "changes",
    [
        {"version": 2},
        {"shape": (-1,)},
        {"shape": "ab"},
        {"dtype": _call("numpy", "dtype", ("O8", False, True), (3, "|"))},
        {"dtype": _call("numpy", "dtype", ("V16", False, True), (3, "|"))},
        {"fortran": "yes"},
        {"data": [1, 2]},
        {"data": _call("_codecs", "encode", ("€", "latin1"))},
    ],
)
def test_arrays_that_are_not_plain_numeric_give_none(changes: Dict[str, Any]) -> None:
    assert ndarray_spec(_array_call(**changes)) is None
    assert ndarray_spec(_call("other", "_reconstruct", state=())) is None


def test_dtype_itemsize() -> None:
    assert [dtype_itemsize(d) for d in ("<f4", "|u1", ">i8", "<c16", "O8", "V4", "f")] == [4, 1, 8, 16, None, None, None]


# ----- truncation, hostile input, resume -----


def test_a_truncated_pickle_lists_only_completed_arrays() -> None:
    arrays = {k: v for k, v in _arrays().items() if k in ("w", "i", "u")}
    raw = pickle.dumps(arrays, protocol=4)
    seen = []
    for cut in range(1, len(raw)):
        view = _view(raw[:cut])
        assert all(isinstance(e, pparse.EndOfDataException) for e in view.errors), cut
        names = view.tensor_names()
        assert names == list(arrays)[: len(names)], (cut, names)
        for name in names:  # an array that is listed has all of its bytes
            assert len(view.tensor(name).get_data_bytes()) == arrays[name].nbytes
        seen.append(len(names))
    assert seen == sorted(seen) and seen[-1] == 3


def test_a_declared_payload_past_the_end_asks_for_more_data_without_allocating() -> None:
    raw = b"\x80\x04\x95\x10\x00\x00\x00\x00\x00\x00\x00" + b"\x8e" + struct.pack("<Q", 1 << 60) + b"abc"
    start = time.time()
    view = _view(raw, "x.pdparams")
    assert all(isinstance(e, pparse.EndOfDataException) for e in view.errors) and view.errors
    assert time.time() - start < 2


def test_resume_from_saved_state_with_a_deferred_array(tmp_path: Path) -> None:
    arrays = {"w": numpy.arange(30000, dtype="float32"), "b": numpy.arange(3, dtype="float32")}
    raw = pickle.dumps(arrays, protocol=4)
    path = tmp_path / "t.pdparams"

    def parse() -> Any:
        data = pparse.FileData(path=str(path))
        extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(data.open(), data.length))
        return extraction, pparse.default_registry().parser(PICKLE)()(extraction, "pkl").new_result_root()

    path.write_bytes(raw)
    with quiet():
        _x, full = parse()
        full.load()
        expected = deep(full)
    wrong: List[Any] = []
    for cut in sorted({10, 60, 200, 900, len(raw) // 3, len(raw) // 2, 100000, 119000, len(raw) - 40, len(raw) - 2}):
        path.write_bytes(raw[:cut])
        with quiet():
            extraction, root = parse()
            try:
                root.load()
                wrong.append((cut, "first load finished"))
                continue
            except pparse.EndOfDataException:
                pass
            state = pparse.save_xml_string(extraction, fidelity="resume")
            path.write_bytes(raw)
            resumed = pparse.load_xml(state.encode(), allow_append=True).results()["pkl"]
            try:
                resumed.load()
            except Exception as e:
                wrong.append((cut, type(e).__name__))
                continue
            if deep(resumed) != expected:
                wrong.append((cut, "differs"))
    assert not wrong, wrong


# ----- identification -----


@pytest.mark.parametrize(
    "name,label",
    [
        ("a.pdparams", "PaddlePaddle state dict (pickle)"),
        ("a.pdopt", "PaddlePaddle state dict (pickle)"),
        ("inference.pdiparams.info", "PaddlePaddle param info (pickle)"),
        ("a.pkl", "Python pickle"),
    ],
)
def test_probe_labels(name: str, label: str) -> None:
    data = pickle.dumps({"a": 1}, protocol=4)
    match = probe(ProbeInput(name, name, len(data), data))
    assert match.rank == Rank.MAGIC and match.label == label
