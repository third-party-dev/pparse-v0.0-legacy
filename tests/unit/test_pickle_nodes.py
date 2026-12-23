"""Plan 1 §4.1: pickle VM objects are nodes (PickleNode family)."""

from __future__ import annotations

import collections
import contextlib
import io
import pickle
import pickletools
from typing import Any, List

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.pickle import configure_pparser
from thirdparty.pparse.lazy.pickle.node import (
    CallNode,
    MarkNode,
    NewNode,
    OpNode,
    PersistentNode,
    ReduceNode,
)

from pparse_fixtures import bytes_extraction, parse_with, torch_state_dict_pickle, unwrap


class Obj:
    def __init__(self) -> None:
        self.a = 1
        self.b = [1, 2]


def parse_pickle(data: bytes, **options: Any) -> pparse.Node:
    """Parse ``data`` and return the first pickle stream node."""
    root = parse_with("thirdparty.pparse.lazy.pickle", bytes_extraction(data, "data.pkl"), "pkl", **options)
    return root._value[0]


def top(stream: pparse.Node) -> Any:
    """The object a stream unpickles to (the last thing on the VM stack)."""
    return stream._value[-1]


# Avoids opcodes with known (pre-existing) VM bugs; see the xfail tests below.
PLAIN = {
    "list": [1, 2, (3,), (4, 5, 6, 7)],
    "nested": {"n": None, "t": True, "f": False, "big": 2**70, "neg": -5, "u16": 40000},
    "unicode": "héllo",
}


@pytest.mark.parametrize("protocol", [2, 3, 4, 5])
def test_plain_values_match_stdlib(protocol: int) -> None:
    data = pickle.dumps(PLAIN, protocol=protocol)
    assert unwrap(top(parse_pickle(data))) == pickle.loads(data)


# ----- Formerly known pickle VM bugs, fixed in TASK-101 (joblib and protocol 4 pickles need them). -----


def test_tuple2_and_tuple3_order() -> None:
    assert unwrap(top(parse_pickle(pickle.dumps((1, 2), protocol=2)))) == (1, 2)
    assert unwrap(top(parse_pickle(pickle.dumps((1, 2, 3), protocol=2)))) == (1, 2, 3)


def test_binfloat_is_big_endian() -> None:
    assert unwrap(top(parse_pickle(pickle.dumps(1.5, protocol=2)))) == 1.5


def test_setitems_order() -> None:
    value = unwrap(top(parse_pickle(pickle.dumps({"a": 1, "b": 2}, protocol=2))))
    assert list(value) == ["a", "b"]


def test_bytes_opcodes() -> None:
    for proto in (3, 4, 5):
        assert unwrap(top(parse_pickle(pickle.dumps(b"\x00", protocol=proto)))) == b"\x00"
    assert unwrap(top(parse_pickle(pickle.dumps(b"x" * 300, protocol=3)))) == b"x" * 300  # BINBYTES


def test_stack_global_names_module_then_class() -> None:
    node = top(parse_pickle(pickle.dumps(collections.OrderedDict(a=1), protocol=4)))
    assert (node.module, node.function) == ("collections", "OrderedDict")


def test_list_dict_pop_and_dup_opcodes() -> None:
    assert unwrap(top(parse_pickle(b"(K\x01K\x02l."))) == [1, 2]  # protocol 0 style LIST
    assert unwrap(top(parse_pickle(b"(X\x01\x00\x00\x00aK\x01d."))) == {"a": 1}  # DICT
    assert unwrap(top(parse_pickle(b"K\x01K\x020."))) == 1  # POP
    assert unwrap(top(parse_pickle(b"K\x072\x86."))) == (7, 7)  # DUP + TUPLE2
    assert unwrap(top(parse_pickle(b"K\x01(K\x02K\x031."))) == 1  # POP_MARK


def test_memo_sharing_is_identity() -> None:
    shared = [1, 2]
    stream = parse_pickle(pickle.dumps({"x": shared, "y": shared}, protocol=2))
    value = top(stream)
    assert value["x"] is value["y"]


def test_reduce_node_is_dict_like_and_points_at_opcode() -> None:
    data = pickle.dumps(collections.OrderedDict(a=1, b=2), protocol=2)
    node = top(parse_pickle(data))

    assert isinstance(node, ReduceNode) and isinstance(node, CallNode)
    assert (node.module, node.function) == ("collections", "OrderedDict")
    assert node.entries == {"a": 1, "b": 2}
    assert node["a"] == 1 and "b" in node and sorted(node.keys()) == ["a", "b"] and len(node) == 2
    assert dict(node) == {"a": 1, "b": 2}
    assert data[node.tell() : node.tell() + 1] == pickle.REDUCE
    assert node.length() == 1
    # Synthetic: complete, no context, load() is a no-op.
    assert node.is_synthetic()
    assert node.load() is node


def test_new_node_state_and_repr() -> None:
    node = top(parse_pickle(pickle.dumps(Obj(), protocol=2)))
    assert isinstance(node, NewNode)
    assert node.function == "Obj"
    assert unwrap(node.state) == {"a": 1, "b": [1, 2]}
    assert node.pparse_repr().startswith(f"{node.module}.Obj(")


def test_persistent_node_from_torch_style_pickle() -> None:
    node = top(parse_pickle(torch_state_dict_pickle({"w": ("0", (2, 2))})))
    tensor = node["w"]
    assert isinstance(tensor, ReduceNode)
    assert (tensor.module, tensor.function) == ("torch._utils", "_rebuild_tensor_v2")
    persid = tensor.arg[0]
    assert isinstance(persid, PersistentNode)
    assert persid.arg[0] == "storage" and persid.arg[2] == "0" and persid.arg[4] == 4


def test_history_op_nodes_cover_every_opcode() -> None:
    data = pickle.dumps({"a": [1, (2, "x", 3, 4)], "b": collections.OrderedDict(k=None), "c": 2**70}, protocol=2)
    stream = parse_pickle(data)
    history: List[pparse.Node] = stream.ctx().history
    ops = list(pickletools.genops(data))

    assert len(history) == len(ops)
    for i, ((opinfo, _arg, pos), node) in enumerate(zip(ops, history)):
        assert node.tell() == pos, (i, opinfo.name)
        end = ops[i + 1][2] if i + 1 < len(ops) else len(data)
        assert node.length() == end - pos, (i, opinfo.name)
        if isinstance(node, OpNode):
            assert node.alias == opinfo.name

    assert isinstance(stream.ctx().current_op, OpNode)
    assert all(not isinstance(v, MarkNode) for v in stream._value)


def test_keep_history_false() -> None:
    stream = parse_pickle(pickle.dumps([1, 2, 3], protocol=2), keep_history=False)
    assert stream.ctx().history == []
    assert unwrap(top(stream)) == [1, 2, 3]
    assert stream.ctx().parser().options() == {"keep_history": False}


def test_dump_output_format_is_unchanged() -> None:
    from thirdparty.pparse.lazy.pickle.node import PickleDumper

    node = top(parse_pickle(pickle.dumps(collections.OrderedDict(a=1), protocol=2)))
    out = io.StringIO()
    PickleDumper(dst=out).dump("Node", [node], "", depth=0, step=2)
    text = out.getvalue()
    assert '<ReduceCall mod="collections" func="OrderedDict">' in text
    assert '<dict key_count="1">' in text


def test_calls_module_aliases() -> None:
    from thirdparty.pparse.lazy.pickle import calls

    assert calls.ReduceCall is ReduceNode
    assert calls.NewCall is NewNode
    assert calls.PersistentCall is PersistentNode
    assert calls.StackMark is MarkNode


def test_from_bytesio_root_extraction() -> None:
    parser = configure_pparser().from_bytesio(io.BytesIO(pickle.dumps(1, protocol=2)))
    extraction = parser.source()
    assert isinstance(extraction.provenance(), pparse.Root)
    assert isinstance(extraction.data(), pparse.BytesIoData)


def test_pytorch_tensors_and_nn_calls(pt_path: Any) -> None:
    from thirdparty.pparse.lazy.pytorch import iter_new_calls
    from thirdparty.pparse.view.pytorch import PyTorch

    with contextlib.redirect_stdout(io.StringIO()):
        pt = PyTorch().open_fpath(str(pt_path))
    tensors = pt.root_node()._value["tensors"]
    assert sorted(tensors) == ["layer.bias", "layer.weight"]
    weight = tensors["layer.weight"]._value
    assert (weight["type"], weight["shape"], weight["elem_count"], weight["data_key"]) == ("F32", [2, 2], 4, "0")
    assert isinstance(weight["reduce_call"], ReduceNode)

    pkl_streams = pt.root_node()._value["pkl"]._value
    assert list(iter_new_calls(pkl_streams[0]._value)) == []

    obj_streams = parse_pickle(pickle.dumps([Obj()], protocol=2))
    calls = list(iter_new_calls(obj_streams._value))
    assert [c.function for c in calls] == ["Obj"]


def _shared_objects(levels: int) -> bytes:
    """A pickle of ``levels`` objects, each used twice by the next (also as a dict key); last a tuple state."""
    out = b"\x80\x02cm\nC\n)\x81"
    for _ in range(levels):
        # memo 2 = previous; GLOBAL m.C, (), NEWOBJ; state {previous: previous}
        out += b"q\x020" + b"cm\nC\n)\x81" + b"}h\x02h\x02s" + b"b"
    return out + b"q\x020" + b"cm\nC\n)\x81" + b"h\x02h\x02\x86" + b"b."


def test_shared_objects_as_keys_stay_bounded() -> None:
    """Their full text doubles at every level: 200 levels must not be expanded by repr, audit or messages."""
    from thirdparty.pparse.lib.audit import audit

    extraction = bytes_extraction(_shared_objects(200), "shared.pkl")
    root = parse_with("thirdparty.pparse.lazy.pickle", extraction, "pkl")
    assert len(repr(root.value[0])) < 2000
    report = audit(extraction)
    assert report.ok, str(report)[:2000]
    assert report.nodes > 200


def test_object_keys_survive_xml() -> None:
    from thirdparty.pparse.lib import load_xml, save_xml_string

    extraction = bytes_extraction(_shared_objects(3), "keys.pkl")
    parse_with("thirdparty.pparse.lazy.pickle", extraction, "pkl")
    for _ in range(2):  # as parsed, then as reloaded
        top_obj = extraction.results()["pkl"].value[0].value[0]
        key, again = top_obj.state
        assert key is again and isinstance(key, NewNode)
        ((inner, value),) = key.state.items()
        assert inner is value and isinstance(inner, NewNode)
        extraction = load_xml(save_xml_string(extraction).encode())


def test_dump_of_object_keys_and_tuple_state(capsys: Any) -> None:
    parse_pickle(_shared_objects(2)).dump()
    assert "<state>" in capsys.readouterr().out
    parse_pickle(_shared_objects(200)).dump()  # its 202 objects in full once, not 2**200 times
    out = capsys.readouterr().out
    assert out.count("<args") == 202 and 'printed_above="y"' in out
    parse_pickle(b"\x80\x02(K\x01K\x02\x91.".replace(b"\x80\x02", b"\x80\x04")).dump()  # frozenset({1, 2})
    assert 'idx="1"' in capsys.readouterr().out
    parse_pickle(b"\x80\x02cm\nC\n)\x81q\x020}h\x02K\x01s.").dump()  # {object: 1}
    assert 'key="<NewNode>"' in capsys.readouterr().out
