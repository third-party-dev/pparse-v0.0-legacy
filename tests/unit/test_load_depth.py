"""``Node.load`` does not recurse: nesting in the data costs no Python call depth (TASK-82)."""

from __future__ import annotations

import io
import sys
from typing import Any, Callable, Iterator

import pytest
from load_harness import fixed_extraction, growing_extraction, new_root, nodes_of, snapshot_digest
from pparse_fixtures import quiet
from reference_load import reference_driver
from toy_script_parser import ScriptRun
from toy_script_parser import configure_pparser as script_parser

import thirdparty.pparse.lib as pparse

JSON = "thirdparty.pparse.lazy.json"


@pytest.fixture(autouse=True)
def default_recursion_limit() -> Iterator[None]:
    """Run every test here with Python's default limit, whatever the test runner set."""
    saved = sys.getrecursionlimit()
    sys.setrecursionlimit(1000)
    try:
        yield
    finally:
        sys.setrecursionlimit(saved)


def _json_root(doc: bytes) -> pparse.Node:
    return new_root(fixed_extraction(doc, "d.json"), JSON, "json", {})


def _script_root(text: str) -> pparse.Node:
    return new_root(fixed_extraction(text.encode(), "d.script"), script_parser, "script", {})


def _deepest_call_stack(load: Callable[[], Any]) -> int:
    """Run ``load`` and return the largest number of Python frames open when a state step began."""
    deepest = 0

    def hook(frame: Any, event: str, arg: Any) -> None:
        nonlocal deepest
        if event == "call" and frame.f_code.co_name == "parse_data":
            count = 0
            while frame is not None:
                count += 1
                frame = frame.f_back
            deepest = max(deepest, count)

    saved = sys.getprofile()
    sys.setprofile(hook)
    try:
        load()
    finally:
        sys.setprofile(saved)
    return deepest


# ----- acceptance criterion 1 -----


def test_json_nested_100000_levels_loads_with_the_default_recursion_limit() -> None:
    depth = 100_000
    with quiet():
        root = _json_root(b"[" * depth + b"7" + b"]" * depth)
        root.load()
    nodes = nodes_of(root)
    assert len(nodes) == depth + 1  # the document node and one node per array
    assert all(node._ctx._done for node in nodes)
    assert nodes[-1]._value == [7]


def test_json_objects_nested_20000_levels() -> None:
    depth = 20_000
    with quiet():
        root = _json_root(b'{"a":[' * depth + b"null" + b"]}" * depth)
        root.load()
    assert len(nodes_of(root)) == 2 * depth + 1


# ----- acceptance criterion 2 -----


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda n: _json_root(b"[" * n + b"1" + b"]" * n), id="json"),
        pytest.param(lambda n: _script_root("a" + "(b" * n + ")" * n + "."), id="script"),
    ],
)
def test_nesting_adds_no_call_depth(make: Callable[[int], pparse.Node]) -> None:
    with quiet():
        shallow = _deepest_call_stack(make(3).load)
        deep = _deepest_call_stack(make(3_000).load)
    assert deep == shallow


def test_the_reference_driver_does_add_call_depth() -> None:
    """The measurement above can tell the difference: the old driver grows with the nesting."""
    with quiet(), reference_driver():
        shallow = _deepest_call_stack(_json_root(b"[" * 3 + b"1" + b"]" * 3).load)
        deep = _deepest_call_stack(_json_root(b"[" * 100 + b"1" + b"]" * 100).load)
    assert deep >= shallow + 2 * 97  # two frames a level


# ----- acceptance criterion 4 (in memory; XML resume is in test_xml_parsers.py) -----


@pytest.mark.parametrize("where", [0.1, 0.5, 0.9])
def test_parse_interrupted_10000_levels_deep_resumes_to_the_same_tree(where: float) -> None:
    depth = 10_000
    doc = b'{"a":[' * depth + b"1" + b"]}" * depth
    cut = int(len(doc) * where) + 3
    with quiet():
        full = _json_root(doc)
        full.load()
        buf, extraction = growing_extraction(doc, cut, "d.json")
        root = new_root(extraction, JSON, "json", {})
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        assert not root._ctx._done
        buf.seek(0, io.SEEK_END)
        buf.write(doc[cut:])
        root.load()
    assert snapshot_digest(root, 0) == snapshot_digest(full, 0)


# ----- acceptance criterion 3: the depth counter -----


def test_depth_counter_counts_open_nodes_and_is_restored_after_an_error() -> None:
    depth = 50
    doc = b"[" * depth + b"1" + b"]" * depth
    seen = []

    def callback(node: pparse.Node) -> bool:
        seen.append(control.current_depth())
        return False

    control = pparse.RecursionControl(callback=callback)
    with quiet():
        root = _json_root(doc[: depth + 1])  # every array opened, none closed
        with pytest.raises(pparse.EndOfDataException):
            root.load(recursion=control)
    assert seen == list(range(depth + 1)), "a node at nesting level n is asked about at depth n"
    assert control.deepest_depth() == depth + 1
    assert control.current_depth() == 0


def test_depth_counter_is_restored_when_the_callback_raises() -> None:
    def callback(node: pparse.Node) -> bool:
        if control.current_depth() == 7:
            raise KeyError("stop here")
        return False

    control = pparse.RecursionControl(callback=callback)
    with quiet():
        root = _json_root(b"[" * 20 + b"1" + b"]" * 20)
        with pytest.raises(KeyError):
            root.load(recursion=control)
    assert control.current_depth() == 0
    assert control.deepest_depth() == 7


def test_a_depth_counter_that_does_not_start_at_zero_keeps_its_offset() -> None:
    control = pparse.RecursionControl(max_depth=6)
    control.increase_depth(5)
    with quiet():
        root = _script_root("a(b(c(d(e)))).")
        root.load(recursion=control)
    assert control.current_depth() == 5
    assert control.deepest_depth() == 7  # depths 5 and 6 were loaded, the node asked about at 7 was not
    assert [node._ctx._done for node in nodes_of(root)] == [True, True, False]


def test_required_children_count_as_depth_beyond_the_limit() -> None:
    """JSON marks every array as required (TASK-85), so the limit skips none; the depth is still counted."""
    control = pparse.RecursionControl(max_depth=6)
    control.increase_depth(5)
    with quiet():
        root = _json_root(b"[[[[1]]]]")
        root.load(recursion=control)
    assert control.current_depth() == 5
    assert control.deepest_depth() == 10  # the document node and four arrays, entered at depths 5 to 9
    assert [node._ctx._done for node in nodes_of(root)] == [True] * 5


# ----- the rule the loop relies on to find its way back up -----


def test_a_queued_child_must_have_the_queuing_node_as_its_context_parent() -> None:
    with quiet():
        root = _script_root("a.")
        other = _script_root("b.")
        stray = other.ctx().parser().new_node(other, state=ScriptRun)
        root.ctx()._descendants.append(stray)
        control = pparse.RecursionControl()
        with pytest.raises(RuntimeError, match="not its context parent"):
            root.load(recursion=control)
    assert control.current_depth() == 0


# ----- acceptance criterion 4, through saved XML state -----


@pytest.mark.parametrize("where", [0.2, 0.5, 0.8])
def test_parse_interrupted_40_levels_deep_resumes_from_saved_state(where: float, tmp_path: Any) -> None:
    """Stop in the middle of nested data, save the parse as XML, finish the file, load the XML and go on.

    Only 40 levels: writing and reading the XML still recurses (TASK-83).
    """
    import json

    from pparse_fixtures import unwrap

    depth = 40
    doc = b'{"a":[7,' * depth + b'"x"' + b',{"z":null}]}' * depth
    cut = int(len(doc) * where)
    path = tmp_path / "doc.json"
    path.write_bytes(doc[:cut])
    data = pparse.FileData(path=str(path))
    extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(data.open(), data.length))
    root = pparse.default_registry().parser(JSON)()(extraction, "json").new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    state = pparse.save_xml_string(extraction, fidelity="resume")
    path.write_bytes(doc)
    resumed = pparse.load_xml(state.encode(), allow_append=True).results()["json"]
    resumed.load()
    assert unwrap(resumed) == json.loads(doc)
