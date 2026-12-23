"""BVLC Caffe binary and text NetParameter graphs."""

from types import SimpleNamespace
from functools import lru_cache
from importlib.resources import files

import numpy
from google.protobuf.descriptor_pb2 import FileDescriptorSet
import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.protobuf import CAFFE_OPTIONS
from thirdparty.pparse.view.base import View


@lru_cache(maxsize=1)
def _legacy_types():
    descriptor = FileDescriptorSet()
    descriptor.ParseFromString((files('thirdparty.pparse.data') / 'proto/caffe.pb').read_bytes())
    for file in descriptor.file:
        for message in file.message_type:
            if message.name == 'V1LayerParameter':
                for enum in message.enum_type:
                    if enum.name == 'LayerType':
                        return {item.number: item.name for item in enum.value}
    return {}


def _value(item):
    while isinstance(item, pparse.Node):
        item = item.value
    return item


def _list(items):
    result = []
    for item in items:
        value = _value(item)
        result.extend(value if isinstance(value, (list, tuple)) else [value])
    return result


def _plain(value):
    value = _value(value)
    if isinstance(value, SimpleNamespace):
        value = value.value
    if not isinstance(value, (dict, list, tuple)):
        return value
    root = {} if isinstance(value, dict) else []
    pending = [(value, root)]
    while pending:
        source, target = pending.pop()
        for key, item in (source.items() if isinstance(source, dict) else enumerate(source)):
            item = _value(item)
            if isinstance(item, SimpleNamespace):
                item = item.value
            if isinstance(item, (dict, list, tuple)):
                child = {} if isinstance(item, dict) else []
                pending.append((item, child))
                item = child
            if isinstance(target, dict):
                target[key] = item
            else:
                target.append(item)
    return root


def _text(records):
    repeated = {'layer', 'layers', 'bottom', 'top', 'blobs', 'dim', 'data', 'double_data',
                'input', 'input_dim', 'input_shape', 'shape', 'include', 'exclude'}
    root = {}
    pending = [(records, root)]
    while pending:
        fields, target = pending.pop()
        for record in fields:
            name, value, kind = record['name'], record['value'], record['kind']
            if kind == 'message':
                child = {}
                pending.append((value.value, child))
                value = SimpleNamespace(value=child)
            elif kind == 'string':
                value = value.decode('utf-8')
            elif kind == 'integer':
                value = int(value, 0)
            elif kind == 'float':
                value = float(value)
            if name in repeated:
                target.setdefault(name, []).append(value)
            else:
                target[name] = value
    return root


class Caffe(View):
    PARSER_MODULE = 'thirdparty.pparse.lazy.protobuf'
    RESULT_KEY = 'protobuf'
    DEFAULT_NAME = 'model.caffemodel'
    PARSER_OPTIONS = CAFFE_OPTIONS

    def from_data(self, data, fname=None, recursion=None):
        text = bool(fname and fname.lower().endswith(('.prototxt', '.pbtxt', '.txt')))
        self.PARSER_MODULE = 'thirdparty.pparse.lazy.protobuf_text' if text else 'thirdparty.pparse.lazy.protobuf'
        self.RESULT_KEY = 'protobuf_text' if text else 'protobuf'
        return super().from_data(data, fname, recursion)

    def _after_load(self):
        root = self.root_node().value
        self.net = _text(root) if self.RESULT_KEY == 'protobuf_text' else root

    def _layers(self):
        entries = self.net.get('layer', []) or self.net.get('layers', [])
        for entry in entries:
            layer = entry.value
            inner = layer.get('layer')
            if inner is not None:
                old = inner.value
                yield {**layer, **old, 'bottom': layer.get('bottom', []), 'top': layer.get('top', [])}
            else:
                yield layer

    def tensors(self):
        for layer_index, layer in enumerate(self._layers()):
            for blob_index, entry in enumerate(layer.get('blobs', [])):
                blob = entry.value
                shape_value = blob.get('shape')
                if shape_value is not None:
                    shape = _list(shape_value.value.get('dim', []))
                else:
                    shape = [blob.get(key, 0) for key in ('num', 'channels', 'height', 'width')]
                key = 'double_data' if 'double_data' in blob else 'data'
                dtype = numpy.float64 if key == 'double_data' else numpy.float32
                values = _list(blob.get(key, []))
                yield dict(name=f"{layer.get('name', layer_index)}:{blob_index}", shape=shape,
                           type='F64' if key == 'double_data' else 'F32', values=values,
                           data=numpy.asarray(values, dtype=dtype))

    def graph(self):
        nodes, edges, errors = [], [], []
        inputs = list(self.net.get('input', []))
        latest = {name: None for name in inputs}
        for index, layer in enumerate(self._layers()):
            bottoms, tops = list(layer.get('bottom', [])), list(layer.get('top', []))
            for name in bottoms:
                if name not in latest:
                    errors.append(f'{name!r} has no preceding producer or input')
                elif latest[name] is not None:
                    edges.append(dict(producer=latest[name], tensor=name, consumer=index))
            for name in tops:
                latest[name] = index
            attributes = {key: _plain(value) for key, value in layer.items() if key.endswith('_param')}
            op_type = layer.get('type')
            if isinstance(op_type, int):
                op_type = _legacy_types().get(op_type, f'UNKNOWN_{op_type}')
            nodes.append(dict(index=index, name=layer.get('name', ''), op_type=op_type,
                              inputs=bottoms, outputs=tops, attributes=attributes))
        return dict(name=self.net.get('name', ''), nodes=nodes, edges=edges, errors=errors, inputs=inputs)
