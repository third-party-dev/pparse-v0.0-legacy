"""Delegate to the JSON parser, and each file of a claimed model directory to its own parser."""

from __future__ import annotations

import importlib
from typing import Any, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.json import configure_pparser as json_parser

from .meta import member_format


class TransformersState(pparse.State):
    """Base class of Transformers parser states."""


class Complete(TransformersState, pparse.CompleteState):
    """Terminal state."""


class Start(TransformersState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        head = bytes(ctx.peek_at_least(1, 64, "Transformers JSON")).lstrip()
        if head and head[:1] != b"{":
            raise pparse.UnsupportedFormatException("a Transformers description is a JSON object")
        document = json_parser()(ctx.parser().source()).new_result_root(parent=node)
        node._value.update(json=document, regions=[])
        ctx.queue(document, required=True)
        members = ctx.parser().members()
        if members:
            node._value["files"] = {name: self._file(node, name, member) for name, member in members.items()}
        ctx._next_state(Complete)
        return pparse.ASCEND

    @staticmethod
    def _file(node: pparse.Node, name: str, member: Any) -> Optional[pparse.Node]:
        """The root of one member: the parse it already has (a shard group's, say), else a new one, queued."""
        parsed = next((root for root in member.results().values() if root is not None), None)
        known = member_format(name)
        if parsed is not None or known is None:
            return parsed
        parser = importlib.import_module(known.module).configure_pparser()(member)
        return node.ctx().queue(parser.new_result_root(parent=node))
