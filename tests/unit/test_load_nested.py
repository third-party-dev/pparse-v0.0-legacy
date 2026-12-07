"""States do not load nodes; ``Node.load`` reports one that does (TASK-82).

A state that needs another node queues it and reads it in a later state. Reading
``.value`` of a node that is not loaded yet (or calling ``load()``) from inside a state
step starts a second load loop inside the first. ``Node.load`` notices: it raises
``NestedLoadError`` in strict mode (the unit tests run in strict mode, see ``conftest.py``)
and logs one warning per state class otherwise.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List

import pytest
from load_harness import Trace, fixed_extraction, new_root, nodes_of, snapshot
from pparse_fixtures import file_extraction, pytorch_zip_bytes, safetensors_bytes
from toy_script_parser import configure_pparser as script_parser

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib import node as node_module
from thirdparty.pparse.lib.node import UNLOADED_VALUE

LAZY = "thirdparty.pparse.lazy."


def _script_root(text: str) -> pparse.Node:
    return new_root(fixed_extraction(text.encode(), "d.script"), script_parser, "script", {})


def _visits(trace: Trace) -> List[int]:
    return [event[2] for event in trace.events if event[0] == "step"]


# ----- the rule -----


def test_a_state_that_loads_a_node_is_an_error_under_tests() -> None:
    """``a[b]R.``: the step makes an unqueued child and reads its value at once."""
    root = _script_root("a[b]R.")
    control = pparse.RecursionControl()
    with pytest.raises(pparse.NestedLoadError, match=r"ScriptRun \(node at offset 0\) loaded the node at offset 2"):
        root.load(recursion=control)
    assert control.current_depth() == 0
    assert root._value["kids"][0]._value is UNLOADED_VALUE


def test_queue_then_read_in_a_later_step_is_the_way_to_do_it() -> None:
    """``a(b);R.``: the child is queued, the step ends, and the next step reads the loaded child."""
    root = _script_root("a(b);R.")
    with Trace() as trace:
        root.load()
    assert root._value["local"] == ["a", 1]
    assert _visits(trace) == [0, 2, 0]


def test_outside_tests_a_nested_load_is_logged_once_and_the_parse_completes(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(node_module, "_NESTED_REPORTED", set())
    pparse.set_strict_loads(False)
    with caplog.at_level(logging.WARNING, logger=node_module.__name__):
        first = _script_root("a[b]R[cd]R.")
        first.load()
        second = _script_root("a[b]R.")
        second.load()
    assert first._value["local"] == ["a", 1, 2]
    assert second._value["local"] == ["a", 1]
    warnings = [r for r in caplog.records if "from inside a state step" in r.getMessage()]
    assert len(warnings) == 1, "one warning per state class, not one per load"


def test_the_environment_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    pparse.set_strict_loads(None)
    monkeypatch.delenv("PPARSE_STRICT_LOADS", raising=False)
    assert not pparse.strict_loads_enabled()
    monkeypatch.setenv("PPARSE_STRICT_LOADS", "1")
    assert pparse.strict_loads_enabled()
    assert pparse.set_strict_loads(False) is None
    assert not pparse.strict_loads_enabled()


def test_a_step_is_still_watched_after_a_nested_load_it_was_allowed_to_make(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first nested load must not make ``Node.load`` forget that a step is running."""
    monkeypatch.setattr(node_module, "_NESTED_REPORTED", set())
    calls: List[Any] = []
    real = pparse.Node._nested_load

    def spy(self: pparse.Node, outer: pparse.Node) -> None:
        calls.append((outer.tell(), self.tell()))
        real(self, outer)

    monkeypatch.setattr(pparse.Node, "_nested_load", spy)
    pparse.set_strict_loads(False)
    root = _script_root("a[b]R[c]R;[d].")
    root.load()
    assert calls == [(0, 2), (0, 6)]
    assert node_module._STEPPING.node is None
    root._value["kids"][2].load()  # between steps: an ordinary load, not a nested one
    assert calls == [(0, 2), (0, 6)]


def test_the_marker_is_cleared_when_a_step_raises() -> None:
    for text in ("a(b#c)d.", "a(b?c)d.", "a(b", "a(b;c)!d."):
        root = _script_root(text)
        try:
            root.load()
        except (pparse.UnsupportedFormatException, pparse.EndOfDataException):
            pass
        assert node_module._STEPPING.node is None, text


# ----- acceptance criterion 5: .value loads one child, with its own loop -----


def test_value_on_an_unloaded_child_loads_that_child_and_nothing_else() -> None:
    """``a[b(c)][d]e.``: two children left unloaded; asking for the first loads it and what it queued."""
    root = _script_root("a[b(c)][d]e.")
    root.load()
    first, second = root._value["kids"]
    assert first._value is UNLOADED_VALUE and second._value is UNLOADED_VALUE
    with Trace() as trace:
        value = first.value
    assert value["local"] == ["b"]
    assert _visits(trace) == [2, 4], "the child, then the child it queued; the root and the sibling are not touched"
    assert first._ctx._done and value["kids"][0]._ctx._done
    assert second._value is UNLOADED_VALUE


def test_value_on_a_deferred_leaf_of_a_real_parser() -> None:
    """The stored entries of a pytorch zip stay unloaded; asking for one runs one state on that node only."""
    root = new_root(fixed_extraction(pytorch_zip_bytes(), "m.pt"), LAZY + "pytorch", "pt", {})
    root.load()
    unloaded = [node for node in nodes_of(root) if node._value is UNLOADED_VALUE]
    assert len(unloaded) > 2
    target = unloaded[1]
    with Trace() as trace:
        target.value
    assert [event[1:3] for event in trace.events if event[0] == "step"] == [("ZipParsingEntryBytes", target.tell())]
    assert [node for node in nodes_of(root) if node._value is UNLOADED_VALUE] == [unloaded[0]] + unloaded[2:]


# ----- a child the next state reads is queued as required, so a depth limit cannot skip it -----


@pytest.mark.parametrize("max_depth", [0, 1, 2, 3])
def test_safetensors_header_is_loaded_whatever_the_depth_limit(max_depth: int) -> None:
    """``SafetensorsParsingTensorsMeta`` reads the JSON header the state before it queued.

    Before TASK-85 a limit skipped the header: the recursive driver then loaded it from
    inside the state, and the loop driver raised ``NestedLoadError``.
    """
    extraction = fixed_extraction(safetensors_bytes({"x": (3, 4)}), "m.safetensors")
    root = new_root(extraction, LAZY + "safetensors", "safetensors", {})
    assert root.load(recursion=pparse.RecursionControl(max_depth=max_depth)) is root
    assert root.is_complete()
    assert list(root._value["tensors"]) == ["x"]
    assert all(node.is_complete() for node in nodes_of(root._value["header"]))
    assert not root._value["tensors"]["x"].is_loaded(), "tensor payloads are not queued and stay unloaded"


@pytest.mark.parametrize("max_depth", [0, 1, 2, 3])
def test_safetensors_index_and_shards_are_loaded_whatever_the_depth_limit(
    max_depth: int, safetensors_index_dir: Path
) -> None:
    """The index root reads its JSON index, then each shard it queued."""
    index = sorted(safetensors_index_dir.glob("*.json"))[0]
    factory = pparse.default_registry().parser(LAZY + "safetensors.index")

    def parse(recursion: Any) -> pparse.Node:
        root = factory()(file_extraction(index), "safetensors_index").new_result_root()
        assert root.load(recursion=recursion) is root
        return root

    limited, full = parse(pparse.RecursionControl(max_depth=max_depth)), parse(None)
    assert limited.is_complete()
    assert snapshot(limited) == snapshot(full)
