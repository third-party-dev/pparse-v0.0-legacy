"""Functions that walk data of any depth run from loops or stop at a named limit (yannt-gjd).

Each test uses the default recursion limit. GGUF nested arrays and HDF5 nested datatypes are covered in their own
test files (``test_deeply_nested_arrays_use_no_recursion``, ``test_nested_datatypes_stop_at_a_depth``).
"""

from __future__ import annotations

import sys
from typing import Any, List

import pytest
from google.protobuf import descriptor_pb2

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.cli.pparse_pytorch import traverse
from thirdparty.pparse.lazy.mlir.meta import element_bytes
from thirdparty.pparse.lazy.mlir.model import MAX_VISITS as MLIR_VISITS
from thirdparty.pparse.lazy.mlir.model import Tables
from thirdparty.pparse.lazy.protobuf.meta import PbImport
from thirdparty.pparse.lazy.pytorch import iter_new_calls, walk
from thirdparty.pparse.lib.plain import resolved
from thirdparty.pparse.utils import pparse_repr
from thirdparty.pparse.view import flax
from thirdparty.pparse.view.coreml import CoreMl
from thirdparty.pparse.view.onnx import Onnx
from thirdparty.pparse.view.paddle import PaddlePirProgram, _pir_attr
from thirdparty.pparse.view.pytorch import _argument_names
from thirdparty.pparse.view.tf import type_name

from test_pickle_nodes import parse_pickle, top

DEPTH = 10_000
PROTO = b"\x80\x02"
LEAF = b"csample\nLeaf\n"


@pytest.fixture(autouse=True)
def default_recursion_limit():
    assert sys.getrecursionlimit() <= 10_000  # the walks below must not depend on a raised limit


def _nested_list(depth: int) -> list:
    value: list = []
    for _ in range(depth):
        value = [value]
    return value


# ----- (a) pparse_repr and the pickle nodes' pparse_repr -----
def test_repr_of_deep_values_and_deep_pickle_calls():
    text = pparse_repr(_nested_list(DEPTH), step="")
    assert text.count("[") == DEPTH + 1
    # Leaf(Leaf(...(1))) as REDUCE calls DEPTH deep.
    node = top(parse_pickle(PROTO + LEAF * DEPTH + b"K\x01" + b"\x85R" * DEPTH + b"."))
    text = pparse_repr(node, step="")
    assert text.count("sample.Leaf(") == DEPTH and node.pparse_repr(step="").startswith("sample.Leaf(")


# ----- (b) the pytorch CLI traverse, (c) iter_new_calls -----
class _Module:
    def __init__(self, state: dict) -> None:
        self.state = state


def test_traverse_counts_deep_module_trees(capsys):
    state: dict = {"_parameters": {"w": 1}, "_modules": {}}
    for _ in range(DEPTH):
        state = {"_parameters": {"w": 1}, "_modules": {"m": _Module(state)}}
    assert traverse(state, ["top"]) == {"param_cnt": DEPTH + 1}
    assert capsys.readouterr().out.count("Parameters found") == DEPTH + 1


def test_traverse_skips_states_without_modules(capsys):
    assert traverse({"_parameters": {"a": 1, "b": 2}}, ["top"]) == {"param_cnt": 2}


def test_iter_new_calls_on_deep_newobj_chains():
    data = PROTO + LEAF * DEPTH + b"K\x01" + b"\x85\x81" * DEPTH + b"."
    found = list(iter_new_calls(top(parse_pickle(data))))
    assert len(found) == DEPTH and found[0].function == "Leaf"


# ----- (d) ONNX subgraphs -----
class _Box:
    def __init__(self, value: Any) -> None:
        self.value = value


def test_onnx_collects_nodes_of_deep_subgraphs():
    graph: List[_Box] = [_Box({"name": "leaf"})]
    for index in range(DEPTH):
        graph = [_Box({"name": f"n{index}", "attribute": [_Box({"g": _Box({"node": graph})})]})]
    nodes = list(Onnx._collect_all_nodes(None, graph))
    assert len(nodes) == DEPTH + 1 and nodes[-1]["name"] == "leaf"


# ----- (g) protobuf descriptor sets -----
def test_deeply_nested_message_types(tmp_path):
    fds = descriptor_pb2.FileDescriptorSet()
    file = fds.file.add(name="deep.proto", package="deep")
    message = file.message_type.add(name="M0")
    # protobuf refuses to parse messages nested more than 100 levels, which bounds descriptor sets; the walk is a loop
    for index in range(1, 90):
        message = message.nested_type.add(name=f"M{index}")
    path = tmp_path / "deep.pb"
    path.write_bytes(fds.SerializeToString())
    names = list(PbImport(str(path)).db)
    assert len(names) == 90 and names[0] == ".deep.M0" and names[-1].endswith(".M88.M89")


# ----- found by the scan (see the ticket) -----
def test_tf_reference_type_codes_of_any_size():
    assert type_name(101) == type_name(1) + "_REF"
    assert type_name(10**18) == f"DT {10**18 - 100}_REF"


def test_mlir_nested_complex_element_types():
    assert element_bytes("complex<f32>") == 8
    assert element_bytes("complex<" * DEPTH + "f32" + ">" * DEPTH) == 4 * 2**DEPTH
    assert element_bytes("complex<" * 3 + "f80" + ">" * 3) is None


def test_mlir_dictionary_key_that_refers_to_itself_stops():
    tables = Tables({
        "strings": {"strings": ["builtin"]},
        "dialects": {"dialects": [{"name": 0}]},
        "entries": {"attrs": [{"kind": "dictionary", "dialect": 0, "items": [[0, 0]]}]},
    })  # fmt: skip
    text = tables.attr_text(0)
    assert text.count("{") <= MLIR_VISITS and "<builtin attr 0>" in text  # the budget ends it


def test_pytorch_nested_tensor_rebuilds_are_refused_by_name():
    wrapper = b"ctorch._utils\n_rebuild_from_type_v2\n"

    def args(level: int) -> bytes:
        return b"(K\x01t" if level == 0 else b"(" + wrapper + b"ctorch\nTensor\n" + args(level - 1) + b"}t"

    node = top(parse_pickle(PROTO + wrapper + args(walk.MAX_WRAPPERS + 5) + b"R."))
    with pytest.raises(ValueError, match=f"nested deeper than {walk.MAX_WRAPPERS}"):
        walk.read_tensor(node)
    assert walk.read_tensor(top(parse_pickle(PROTO + wrapper + args(3) + b"R."))) is None


def test_resolved_and_pir_walkers_on_deep_json_shapes():
    value: Any = 1
    for _ in range(DEPTH):
        value = {"k": (value,)}
    out = resolved(value)
    for _ in range(DEPTH):
        out = out["k"][0]
    assert out == 1
    attribute: Any = {"D": 7}
    for _ in range(DEPTH):
        attribute = {"D": [attribute]}
    flat = _pir_attr(attribute)
    for _ in range(DEPTH):
        [flat] = flat
    assert flat == 7
    ops: list = [{"#": "pd_op.leaf"}]
    for _ in range(DEPTH):
        ops = [{"#": "pd_op.while", "regions": [{"blocks": [{"ops": ops}]}]}]
    out_ops: list = []
    PaddlePirProgram._ops(object.__new__(PaddlePirProgram), ops, out_ops, "p")
    assert len(out_ops) == 1 and out_ops[0]["op_type"] == "while"


def test_export_argument_names_of_deep_lists():
    argument: Any = {"as_tensor": {"name": "x"}}
    for _ in range(DEPTH):
        argument = [argument, {"as_name": "s"}]
    names = _argument_names(argument, {"x": "input"})
    assert names[0] == "input" and len(names) == DEPTH + 1


def test_coreml_layers_nested_in_loops():
    layer: dict = {"name": "w", "innerProduct": {"weights": {"floatValue": [1.0, 2.0]}}}
    for index in range(DEPTH):
        layer = {"name": f"loop{index}", "loop": {"bodyNetwork": {"layers": [layer]}}}
    records: list = []
    view = object.__new__(CoreMl)
    view._weight = lambda path, key, value: {"path": path, "key": key}
    view._layer_tensors("", {"layers": [layer]}, records)
    assert len(records) == 1 and records[0]["path"].endswith("/w.innerProduct.weights")


def test_flax_header_nesting_is_refused_by_name():
    data = b"\x91" * (flax.MAX_NESTING + 10) + b"\x01"
    with pytest.raises(pparse.UnsupportedFormatException, match=f"nested deeper than {flax.MAX_NESTING}"):
        flax._element(data, 0)
    assert flax._element(b"\x92\x01\x02", 0) == ([1, 2], 3)
