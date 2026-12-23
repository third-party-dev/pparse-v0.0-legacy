"""oneDNN Graph dump: delegate to the JSON parser, then check the top-level shape."""

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.json import configure_pparser as json_parser

from .meta import ENGINE_KINDS


def resolve(item):
    """Follow lazy JSON nodes down to the plain value."""
    while isinstance(item, pparse.Node):
        item = item.value
    return item


class OneDnnState(pparse.State):
    """Base for oneDNN states."""


class Complete(OneDnnState, pparse.CompleteState):
    """Terminal state."""


class Document(OneDnnState):
    def parse_data(self, node):
        ctx = node.ctx()
        document = json_parser()(ctx.parser().source()).new_result_root(parent=node)
        node._value["json"] = document
        ctx.queue(document, required=True)  # CheckDocument reads it
        ctx._next_state(CheckDocument)
        return pparse.AGAIN


class CheckDocument(OneDnnState):
    def parse_data(self, node):
        doc = resolve(node._value["json"])
        if not isinstance(doc, dict):
            raise pparse.UnsupportedFormatException("oneDNN dump is not a JSON object")
        version = resolve(doc.get("version"))
        engine = resolve(doc.get("engine_kind"))
        graph = resolve(doc.get("graph"))
        if not isinstance(version, str) or engine not in ENGINE_KINDS or not isinstance(graph, list):
            raise pparse.UnsupportedFormatException("missing oneDNN version, engine_kind or graph")
        node._value["metadata"] = {
            key: resolve(doc[key])
            for key in ("version", "engine_kind", "fpmath_mode", "fpmath_mode_apply_to_int", "deterministic")
            if key in doc
        }
        node.ctx()._next_state(Complete)
        return pparse.ASCEND
