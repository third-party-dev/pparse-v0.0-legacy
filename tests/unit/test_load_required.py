"""Required children: nodes ``Node.load`` loads whatever a ``RecursionControl`` says (TASK-85).

The scripts are for the toy parser in ``toy_script_parser.py``: ``(...)`` is a queued
child a limit may skip, ``{...}`` a queued child marked required, ``*...>`` a required
child with no known length (it can run out of data part way).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, List, Tuple

import pytest
from load_harness import fixed_extraction, growing_extraction, new_root, nodes_of
from pparse_fixtures import deep, quiet
from toy_script_parser import MODULE, ScriptRun, ScriptState
from toy_script_parser import configure_pparser as script_parser

import thirdparty.pparse.lib as pparse


def _root(text: str) -> pparse.Node:
    return new_root(fixed_extraction(text.encode(), "d.script"), script_parser, "script", {})


def _kids(node: pparse.Node) -> List[pparse.Node]:
    return node._value["kids"]


def _local(node: pparse.Node) -> str:
    return "".join(str(item) for item in node._value["local"])


def _shape(root: pparse.Node) -> List[Tuple[int, bool, Any]]:
    """Each node's offset, whether it is complete, and its own fields, without loading anything."""
    return [(node.tell(), node.is_complete(), _local(node) if node.is_loaded() else None) for node in nodes_of(root)]


# ----- the loop -----


def test_a_required_child_is_loaded_at_max_depth_0_and_a_plain_one_is_not() -> None:
    with quiet():
        root = _root("a{b}c(d)e.")
        root.load(recursion=pparse.RecursionControl(max_depth=0))
    required, plain = _kids(root)
    assert _local(root) == "ace"
    assert required.is_complete() and _local(required) == "b"
    assert not plain.is_complete() and not plain.is_loaded()


def test_without_a_control_the_mark_changes_nothing() -> None:
    with quiet():
        marked, plain = _root("a{b{c}d}e."), _root("a(b(c)d)e.")
        marked.load()
        plain.load()
    assert deep(marked) == deep(plain)


def test_the_mark_reaches_the_marked_child_only() -> None:
    """What a required child queues follows its own marks."""
    with quiet():
        root = _root("a{b(c){d}e}f.")
        root.load(recursion=pparse.RecursionControl(max_depth=0))
    (required,) = _kids(root)
    plain_below, required_below = _kids(required)
    assert required.is_complete() and _local(required) == "be"
    assert not plain_below.is_complete()
    assert required_below.is_complete() and _local(required_below) == "d"


def test_the_callback_is_called_for_a_required_child_and_its_answer_is_ignored() -> None:
    calls: List[Tuple[int, int, bool]] = []

    def callback(node: pparse.Node) -> bool:
        calls.append((node.tell(), control.current_depth(), control.must_load()))
        return node is not root  # skip everything below the root

    control = pparse.RecursionControl(callback=callback)
    with quiet():
        root = _root("a{b}c(d)e.")
        root.load(recursion=control)
    required, plain = _kids(root)
    assert required.is_complete() and not plain.is_complete()
    # One call per node, at the depth the node is entered; must_load() only for the required one.
    assert calls == [(0, 0, False), (required.tell(), 1, True), (plain.tell(), 1, False)]
    assert not control.must_load()
    assert control.current_depth() == 0


def test_depths_are_the_same_with_and_without_the_mark() -> None:
    def depths(text: str) -> List[int]:
        seen: List[int] = []

        def callback(node: pparse.Node) -> bool:
            seen.append(control.current_depth())
            return False

        control = pparse.RecursionControl(callback=callback)
        with quiet():
            _root(text).load(recursion=control)
        assert control.current_depth() == 0
        return seen + [control.deepest_depth()]

    assert depths("a{b{c{d}}e}{f}.") == depths("a(b(c(d))e)(f).") == [0, 1, 2, 3, 1, 4]


def test_a_required_child_beyond_max_depth_still_counts_as_depth() -> None:
    control = pparse.RecursionControl(max_depth=0)
    with quiet():
        root = _root("a{b{c{d}}}.")
        root.load(recursion=control)
    assert control.deepest_depth() == 4
    assert control.current_depth() == 0
    assert all(node.is_complete() for node in nodes_of(root)) and len(nodes_of(root)) == 4


def _loaded(text: str) -> pparse.Node:
    with quiet():
        root = _root(text)
        root.load()
    return root


def test_min_depth_keeps_the_callback_away_from_a_required_child() -> None:
    calls: List[int] = []
    control = pparse.RecursionControl(min_depth=2, callback=lambda node: calls.append(node.tell()) or True)
    with quiet():
        root = _root("a{b{c}}.")
        root.load(recursion=control)
    (child,) = _kids(root)
    (grandchild,) = _kids(child)
    assert calls == [grandchild.tell()]  # depths 0 and 1 are below min_depth
    assert grandchild.is_complete()


def test_a_callback_that_raises_on_a_required_child_stops_the_load() -> None:
    def callback(node: pparse.Node) -> bool:
        if control.must_load():
            raise KeyError("no budget left")
        return False

    control = pparse.RecursionControl(callback=callback)
    with quiet():
        root = _root("a(b{c}d)e.")
        with pytest.raises(KeyError):
            root.load(recursion=control)
    assert control.current_depth() == 0
    assert not control.must_load()
    assert not root.is_complete()


def test_a_required_node_loaded_directly_is_not_stopped_by_the_callback() -> None:
    with quiet():
        root = _root("a{b}.")
        root.load()
        (child,) = _kids(root)
        child.unload()
        assert child.load(recursion=pparse.RecursionControl(callback=lambda node: True)) is child
    assert _local(child) == "b"


# ----- marking -----


def test_required_needs_queue() -> None:
    with quiet():
        root = _root("a.")
        with pytest.raises(ValueError, match="queue=True"):
            root.ctx().parser().new_node(root, state=ScriptRun, required=True)


def test_ctx_queue_marks_and_queues_a_child_made_elsewhere() -> None:
    with quiet():
        root = _root("a.")
        parser = root.ctx().parser()
        plain = root.ctx().queue(parser.new_node(root, state=ScriptRun, length=0))
        marked = root.ctx().queue(parser.new_node(root, state=ScriptRun, length=0), required=True)
    assert root.ctx()._descendants == [plain, marked]
    assert not plain.ctx()._required and marked.ctx()._required


def test_restart_keeps_the_mark() -> None:
    with quiet():
        root = _root("a{b}.")
        root.load()
        (child,) = _kids(root)
        child.ctx()._restart(child)
    assert child.ctx()._required


# ----- resume -----


@pytest.mark.parametrize("cut", range(3, 12))
def test_a_parse_stopped_inside_a_required_child_resumes_under_a_limit(cut: int) -> None:
    text = b"a*b(c)d{e}f>g."
    full = _loaded(text.decode())
    with quiet():
        full_limited = _root(text.decode())
        full_limited.load(recursion=pparse.RecursionControl(max_depth=0))
        buf, extraction = growing_extraction(text, cut, "d.script")
        root = new_root(extraction, script_parser, "script", {})
        with pytest.raises(pparse.EndOfDataException):
            root.load(recursion=pparse.RecursionControl(max_depth=0))
        buf.seek(0, io.SEEK_END)
        buf.write(text[cut:])
        control = pparse.RecursionControl(max_depth=0)
        root.load(recursion=control)
    assert control.current_depth() == 0
    assert _shape(root) == _shape(full_limited)
    (child,) = _kids(root)
    assert _local(child) == "bdf"
    plain_below, required_below = _kids(child)
    assert not plain_below.is_complete() and required_below.is_complete()
    assert deep(root) == deep(full)  # and what was skipped loads later to the same tree


def _registry() -> Any:
    registry = pparse.default_registry().copy()
    registry.register_parser(MODULE, script_parser)
    registry.register_type(ScriptState)
    return registry


def _parse_file(path: Path) -> Tuple[Any, pparse.Node]:
    data = pparse.FileData(path=str(path))
    extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(data.open(), data.length))
    return extraction, script_parser()(extraction, "script").new_result_root()


def test_the_mark_survives_saved_state_at_every_cut(tmp_path: Path) -> None:
    """Stop inside a required child, save as XML, finish the file, load the XML, go on under a limit."""
    text = b"a*b(c)d{e}f>g."
    registry = _registry()
    with quiet():
        expected_root = _root(text.decode())
        expected_root.load(recursion=pparse.RecursionControl(max_depth=0))
        expected = _shape(expected_root)
        assert [complete for _offset, complete, _fields in expected] == [True, True, False, True]
    saved_with_mark = 0
    for cut in range(1, len(text)):
        path = tmp_path / f"cut{cut}.script"
        path.write_bytes(text[:cut])
        with quiet():
            extraction, root = _parse_file(path)
            with pytest.raises(pparse.EndOfDataException):
                root.load(recursion=pparse.RecursionControl(max_depth=0))
            state = pparse.save_xml_string(extraction, fidelity="resume", registry=registry)
            saved_with_mark += 'required="1"' in state
            path.write_bytes(text)
            resumed = pparse.load_xml(state.encode(), allow_append=True, registry=registry).results()["script"]
            resumed.load(recursion=pparse.RecursionControl(max_depth=0))
        assert _shape(resumed) == expected, f"cut at {cut}"
    assert saved_with_mark >= 8  # every cut inside the required child


def test_the_mark_is_not_written_for_a_finished_node(tmp_path: Path) -> None:
    path = tmp_path / "whole.script"
    path.write_bytes(b"a{b}c.")
    with quiet():
        extraction, root = _parse_file(path)
        root.load()
        state = pparse.save_xml_string(extraction, fidelity="resume", registry=_registry())
    assert "required=" not in state


def test_saved_state_with_the_mark_validates_against_the_xsd(tmp_path: Path) -> None:
    etree = pytest.importorskip("lxml.etree")
    from importlib import resources

    path = tmp_path / "cut.script"
    path.write_bytes(b"a*b(")
    with quiet():
        extraction, root = _parse_file(path)
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        state = pparse.save_xml_string(extraction, fidelity="resume", registry=_registry())
    assert 'required="1"' in state
    schema = etree.XMLSchema(etree.parse(str(resources.files("thirdparty.pparse.data") / "pparse-1.xsd")))
    schema.assertValid(etree.fromstring(state.encode()))
