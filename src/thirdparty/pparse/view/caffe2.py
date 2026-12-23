"""Caffe2 NetDef graphs and initialization-net tensor values."""

from pathlib import Path
from types import SimpleNamespace

import numpy

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.protobuf.state import UNKNOWN_FIELDS
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View
from thirdparty.pparse.lazy.protobuf import CAFFE2_OPTIONS

_FILL = {
    'GivenTensorFill': ('F32', numpy.float32, 'floats'),
    'GivenTensorDoubleFill': ('F64', numpy.float64, 'floats'),
    'GivenTensorIntFill': ('I32', numpy.int32, 'ints'),
    'GivenTensorInt64Fill': ('I64', numpy.int64, 'ints'),
    'GivenTensorInt16Fill': ('I16', numpy.int16, 'ints'),
    'GivenTensorSInt16Fill': ('I16', numpy.int16, 'ints'),
    'GivenTensorBoolFill': ('BOOL', numpy.bool_, 'ints'),
    'Int8GivenIntTensorFill': ('I32', numpy.int32, 'ints'),
    'GivenTensorByteStringToUInt8Fill': ('U8', numpy.uint8, 's'),
    'Int8GivenTensorFill': ('I8', numpy.int8, 's'),
}


def _text_message(records):
    repeated = {'op', 'input', 'output', 'arg', 'control_input', 'external_input', 'external_output',
                'floats', 'ints', 'strings', 'nets', 'dims', 'tensors'}
    result = {}
    pending = [(records, result)]
    while pending:
        fields, target = pending.pop()
        for record in fields:
            name, value, kind = record['name'], record['value'], record['kind']
            if kind == 'message':
                child = {}
                pending.append((value.value, child))
                value = SimpleNamespace(value=child)
            elif kind == 'string' and name not in ('s', 'strings'):
                value = value.decode('utf-8')
            elif kind == 'integer':
                value = int(value, 0)
            elif kind == 'float':
                value = float(value)
            if name in repeated:
                target.setdefault(name, []).append(value)
            else:
                target[name] = value
    return result


class Caffe2(View):
    PARSER_MODULE = 'thirdparty.pparse.lazy.protobuf'
    RESULT_KEY = 'protobuf'
    DEFAULT_NAME = 'predict_net.pb'
    PARSER_OPTIONS = CAFFE2_OPTIONS

    def __init__(self, extraction=None, tolerant=True):
        super().__init__(extraction, tolerant)
        self.init_net = None
        self.net = {}

    def from_data(self, data, fname=None, recursion=None):
        text = bool(fname and fname.lower().endswith(('.pbtxt', '.prototxt')))
        self.PARSER_MODULE = ('thirdparty.pparse.lazy.protobuf_text' if text
                              else 'thirdparty.pparse.lazy.protobuf')
        self.RESULT_KEY = 'protobuf_text' if text else 'protobuf'
        return super().from_data(data, fname, recursion)

    def _after_load(self):
        root = self.root_node().value
        self.net = _text_message(root) if self.RESULT_KEY == 'protobuf_text' else root

    def open_fpath(self, fpath, recursion=None):
        result = super().open_fpath(fpath, recursion)
        path = Path(fpath)
        self.init_net = None
        if path.name in ('predict_net.pb', 'predict_net.pbtxt', 'predict_net.prototxt'):
            companion = path.with_name('init_net.pb')
            if companion.is_file():
                self.init_net = Caffe2(tolerant=self.tolerant).open_fpath(str(companion), recursion)
        return result

    def tensors(self):
        source = self.init_net or self
        for entry in source.net.get('op', []):
            op = entry.value
            dtype = _FILL.get(op.get('type'))
            if dtype is None:
                continue
            args = {arg.value.get('name'): arg.value for arg in op.get('arg', [])}
            shape = list(args.get('shape', {}).get('ints', []))
            values = args.get('values', {}).get(dtype[2])
            if dtype[2] == 's' and isinstance(values, pparse.Node):
                values = numpy.frombuffer(values.value, dtype=dtype[1])
            elif dtype[2] == 's' and isinstance(values, bytes):
                values = numpy.frombuffer(values, dtype=dtype[1])
            for name in op.get('output', []):
                yield dict(name=name, shape=shape, type=dtype[0], values=values,
                           data=None if values is None else numpy.asarray(values, dtype=dtype[1]).reshape(shape))

    def graph(self):
        net = self.net
        initializers = ({name for op in self.init_net.net.get('op', []) for name in op.value.get('output', [])}
                        if self.init_net else set())
        inputs = net.get('external_input', [])
        latest = {name: None for name in inputs}
        latest.update({name: None for name in initializers})
        nodes, edges, errors = [], [], []
        for index, entry in enumerate(net.get('op', [])):
            op = entry.value
            node = dict(index=index, name=op.get('name', ''), op_type=op.get('type', ''),
                        inputs=op.get('input', []), outputs=op.get('output', []),
                        attributes=[arg.value for arg in op.get('arg', [])])
            for name in node['inputs']:
                if name not in latest:
                    errors.append(f'{name!r} has no producer or graph input')
                elif latest[name] is not None:
                    edges.append(dict(producer=latest[name], tensor=name, consumer=index))
            for name in node['outputs']:
                latest[name] = index
            nodes.append(node)
        return dict(name=net.get('name', ''), nodes=nodes, edges=edges, errors=errors,
                    inputs=[name for name in inputs if name not in initializers],
                    outputs=net.get('external_output', []), initializers=sorted(initializers))

    def regions(self):
        """Report fields outside the supported binary schema as opaque ranges."""
        if self.RESULT_KEY == 'protobuf_text':
            return
        base = source_window(self._extraction)[1]
        pending = [('net', self.net)]
        while pending:
            path, message = pending.pop()
            for item in message.get(UNKNOWN_FIELDS, []):
                yield dict(kind='opaque', name=f"{path}.field_{item['number']}",
                           offset=item['offset'] - base, length=item['length'],
                           evidence='field absent from bounded Caffe2 schema')
            for name, items in message.items():
                if name == UNKNOWN_FIELDS:
                    continue
                for item in items if isinstance(items, list) else [items]:
                    if isinstance(item, pparse.Node) and isinstance(item.value, dict):
                        pending.append((f'{path}.{name}', item.value))
