#!/usr/bin/env python3

# paddle/state.py

"""
Paddle program + parameters group states (docs/formats/FORMAT-paddle.md, plan phases 4-6).

    PaddleSetup        find the program format, queue the program parse and the members' parses (all required)
    PaddlePersistable  the program's sorted persistable names (dtype and dims), read from the loaded program
    PaddleComplete

The anchor (the group's own bytes) is the program. Members are the parameters (``params``, a DenseTensor stream),
the optional ``info`` pickle and, for a legacy directory, one stream per variable (``var:<name>``). The
name <-> record mapping is derived in the view from finished records, never here (decision D6).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.paddle import program
from thirdparty.pparse.lib.derive import source_window

TENSORS_KEY = "paddle_tensors"


class PaddleParsingState(pparse.State):
    """Base class of Paddle group parser states."""


class PaddleParsingComplete(PaddleParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


def _member_root(node: pparse.Node, extraction: Any, key: str, factory: Any) -> pparse.Node:
    """The result root of a member extraction: the one the scanner already made, else a new one."""
    existing = extraction.results().get(key)
    if existing is not None:
        return existing
    return factory()(extraction, key).new_result_root(parent=node)


class PaddleSetup(PaddleParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()
        head = ctx.peek_exact(1, "paddle program")
        head = ctx.peek(64) or head
        is_json = head.lstrip(b" \t\r\n\xef\xbb\xbf")[:1] == b"{"

        _data, _base, size = source_window(parser.source())
        cursor = ctx.reader().cursor()
        span = pparse.Range(cursor, size) if size is not None else pparse.Range.open_ended(cursor)
        if is_json:
            from thirdparty.pparse.lazy.json import configure_pparser as json_factory

            program_parser = json_factory().from_reader(span, parent=node, name="program.json")
        else:
            from thirdparty.pparse.lazy.protobuf import PADDLE_PROGRAM_OPTIONS, configure_pparser as pb_factory

            program_parser = pb_factory(**PADDLE_PROGRAM_OPTIONS).from_reader(span, parent=node, name="program.pb")
        root = program_parser.new_result_root(parent=node)
        value = node._value
        value.update(program_format="pir" if is_json else "protobuf", program=root, params=None, info=None, vars={})
        ctx.queue(root, required=True)  # the next state reads it

        from thirdparty.pparse.lazy.paddle.tensors import configure_pparser as tensors_factory
        from thirdparty.pparse.lazy.pickle import configure_pparser as pickle_factory

        members = parser.members()
        found = self._members(ctx, members)
        for role, source in found.items():
            if role == "info":
                root_node = self._root(node, source, "pkl", pickle_factory)
                value["info"] = root_node
            elif role == "params":
                root_node = self._root(node, source, TENSORS_KEY, tensors_factory)
                value["params"] = root_node
            else:
                root_node = self._root(node, source, TENSORS_KEY, tensors_factory)
                value["vars"][role[len("var:") :]] = root_node
            if not root_node.is_complete():
                ctx.queue(root_node, required=True)
        ctx._next_state(PaddlePersistable)
        return pparse.AGAIN

    @staticmethod
    def _root(node: pparse.Node, source: Any, key: str, factory: Any) -> pparse.Node:
        if isinstance(source, str):  # a sibling file on disk
            data = pparse.FileData(path=source)
            span = pparse.Range(data.open(), data.length)
            parent_extraction = node.ctx().parser().source()
            extraction = pparse.BytesExtraction.for_reader(
                source, span, parent=node, provenance=pparse.File(source, relative_to=parent_extraction)
            )
            return factory()(extraction, key).new_result_root(parent=node)
        return _member_root(node, source, key, factory)

    @staticmethod
    def _program_path(ctx: pparse.NodeContext) -> Optional[Path]:
        """The path of the program when it is a whole file on disk, else ``None``."""
        data, start, size = source_window(ctx.parser().source())
        path = data.path() if hasattr(data, "path") and callable(data.path) else None
        if not path or start != 0 or size != getattr(data, "length", None):
            return None
        return Path(path)

    @staticmethod
    def _members(ctx: pparse.NodeContext, members: Dict[str, Any]) -> Dict[str, Any]:
        """``{role: extraction | path}``: the group's members, else the siblings of a program that is a whole file."""
        if members:
            return members
        program_path = PaddleSetup._program_path(ctx)
        if program_path is None:
            return {}
        found: Dict[str, Any] = {}
        for role, names in program.sibling_names(program_path.name).items():
            for name in names:
                candidate = program_path.with_name(name)
                if candidate.is_file():
                    found[role] = str(candidate)
                    break
        return found


class PaddlePersistable(PaddleParsingState):
    """Sorted names of the program's persistable variables (``None`` if the program is not loaded far enough)."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        value = node._value
        root = value["program"]
        names: Optional[Any]
        if value["program_format"] == "pir":
            names = program.pir_persistables(root)
        else:
            names = program.program_persistables(root.value)
        value["persistable"] = names
        if names and value["params"] is None and not value["vars"]:
            self._discover_variables(node, names)
        ctx._next_state(PaddleParsingComplete)
        return pparse.AGAIN if value["vars"] else pparse.ASCEND

    MAX_VARIABLE_FILES = 100_000

    def _discover_variables(self, node: pparse.Node, names: Any) -> None:
        """Per-variable layout: a file named after each persistable variable beside the program (names are untrusted)."""
        from thirdparty.pparse.lazy.paddle.tensors import configure_pparser as tensors_factory

        ctx = node.ctx()
        program_path = PaddleSetup._program_path(ctx)
        if program_path is None:
            return
        for entry in names[: self.MAX_VARIABLE_FILES]:
            name = entry["name"]
            if not name or name in (".", "..") or "/" in name or "\\" in name or "\0" in name:
                continue
            candidate = program_path.with_name(name)
            if candidate == program_path or not candidate.is_file():
                continue
            root_node = PaddleSetup._root(node, str(candidate), TENSORS_KEY, tensors_factory)
            node._value["vars"][name] = root_node
            ctx.queue(root_node, required=True)
