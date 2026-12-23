"""Delegate to the XML parser, then check the root element."""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.xml import configure_pparser as xml_parser


class OpenVinoState(pparse.State):
    """Base class of OpenVINO parser states."""


class Complete(OpenVinoState, pparse.CompleteState):
    """Terminal state."""


def plain(value: object) -> object:
    while isinstance(value, pparse.Node):
        value = value.value
    return value


class Document(OpenVinoState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        document = xml_parser()(ctx.parser().source()).new_result_root(parent=node)
        node._value["xml"] = document
        ctx.queue(document, required=True)
        ctx._next_state(Check)
        return pparse.AGAIN


class Check(OpenVinoState):
    def parse_data(self, node: pparse.Node) -> object:
        root = plain(plain(node._value["xml"]).get("document"))
        if not isinstance(root, dict) or root.get("tag") != "net":
            raise pparse.UnsupportedFormatException("not an OpenVINO IR: the root element is not <net>")
        attributes = plain(root.get("attrib")) or {}
        node._value.update(version=plain(attributes.get("version")), name=plain(attributes.get("name")), regions=[])
        node.ctx()._next_state(Complete)
        return pparse.ASCEND
