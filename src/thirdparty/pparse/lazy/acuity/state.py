"""Progressive JSON delegation for Acuity graph documents."""

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.json import configure_pparser as json_parser


def resolve(value):
    while isinstance(value, pparse.Node):
        value = value.value
    return value


class AcuityState(pparse.State):
    pass


class Complete(AcuityState, pparse.CompleteState):
    pass


class Document(AcuityState):
    def parse_data(self, node):
        ctx = node.ctx()
        doc = json_parser()(ctx.parser().source()).new_result_root(parent=node)
        node._value['json'] = doc
        ctx.queue(doc, required=True)
        ctx._next_state(CheckDocument)
        return pparse.AGAIN


class CheckDocument(AcuityState):
    def parse_data(self, node):
        doc = resolve(node._value['json'])
        if (not isinstance(doc, dict) or not isinstance(resolve(doc.get('MetaData')), dict)
                or not isinstance(resolve(doc.get('Layers')), dict)):
            raise pparse.UnsupportedFormatException('missing Acuity MetaData or Layers')
        node.ctx()._next_state(Complete)
        return pparse.ASCEND
