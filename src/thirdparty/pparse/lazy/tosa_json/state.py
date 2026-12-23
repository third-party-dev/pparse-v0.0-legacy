"""Progressive JSON delegation for TOSA graphs in their flatc JSON rendering."""

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.json import configure_pparser as json_parser


def resolve(value):
    while isinstance(value, pparse.Node):
        value = value.value
    return value


class TosaJsonState(pparse.State):
    pass


class Complete(TosaJsonState, pparse.CompleteState):
    pass


class Document(TosaJsonState):
    def parse_data(self, node):
        ctx = node.ctx()
        doc = json_parser()(ctx.parser().source()).new_result_root(parent=node)
        node._value["json"] = doc
        ctx.queue(doc, required=True)
        ctx._next_state(CheckDocument)
        return pparse.AGAIN


class CheckDocument(TosaJsonState):
    def parse_data(self, node):
        doc = resolve(node._value["json"])
        if not isinstance(doc, dict) or not isinstance(resolve(doc.get("version")), dict) or not isinstance(resolve(doc.get("regions")), list):
            raise pparse.UnsupportedFormatException("missing TOSA version or regions")
        node.ctx()._next_state(Complete)
        return pparse.ASCEND
