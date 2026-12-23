"""Arm NN serialized graphs over the schema-driven FlatBuffers reader."""

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import ARMNN_OPTIONS
from thirdparty.pparse.view.base import View

_DTYPES = {0: 'F16', 1: 'F32', 2: 'U8', 3: 'I32', 4: 'BOOL', 5: 'I16',
           6: 'U8', 7: 'I16', 8: 'I8', 9: 'I8', 10: 'I64'}
_STORAGE = {'ByteData': 'b', 'ShortData': 'h', 'IntData': 'i', 'LongData': 'q'}


def _value(value):
    while isinstance(value, pparse.Node):
        value = value.value
    return value


def _get(table, key, default=None):
    return _value(_value(table).get(key, default))


def _kind(node):
    while isinstance(node, pparse.Node):
        desc = node.ctx().type_desc()
        if 'fields' in desc:
            return desc.get('name', '').split('.')[-1]
        node = node.value
    return ''


def _info(node):
    if node is None:
        return None
    return dict(shape=list(_get(node, 'dimensions', []) or []),
                type=_DTYPES.get(_get(node, 'dataType', 0)),
                dtype_id=_get(node, 'dataType', 0),
                quantization_scale=_get(node, 'quantizationScale', 1.0),
                quantization_offset=_get(node, 'quantizationOffset', 0),
                quantization_scales=list(_get(node, 'quantizationScales', []) or []),
                quantization_dim=_get(node, 'quantizationDim', 0),
                constant=_get(node, 'isConstant', False))


class Armnn(View):
    PARSER_MODULE = 'thirdparty.pparse.lazy.flatbuffers'
    RESULT_KEY = 'flatbuffers'
    DEFAULT_NAME = 'model.armnn'
    PARSER_OPTIONS = ARMNN_OPTIONS

    def _layers(self):
        graph = self.root_node().value['root_table'].value
        for item in _get(graph, 'layers', []) or []:
            layer = _value(item).get('layer_type')
            if not isinstance(layer, pparse.Node):
                continue
            kind = _kind(layer)
            base = _value(layer).get('base')
            while isinstance(base, pparse.Node) and _kind(base) == 'BindableLayerBase':
                base = _value(base).get('base')
            if base is not None:
                yield kind, _value(layer), _value(base)

    def tensors(self):
        for kind, layer, base in self._layers():
            layer_index = _get(base, 'index', 0)
            for slot in _get(base, 'outputSlots', []) or []:
                slot_index = _get(slot, 'index', 0)
                yield dict(name=f'{layer_index}:{slot_index}', data=None,
                           **(_info(_get(slot, 'tensorInfo')) or {}))
            for key, value in layer.items():
                if _kind(value) != 'ConstTensor':
                    continue
                const = _value(value)
                data = const.get('data_type')
                yield dict(name=f'{layer_index}:{key}', storage=_kind(data), data=data,
                           **(_info(_get(const, 'info')) or {}))

    def tensor_data(self, tensor):
        data = tensor.get('data')
        if not isinstance(data, pparse.Node):
            return None
        fmt = _STORAGE.get(_kind(data))
        if fmt is None:
            return None
        values = _get(data, 'data', []) or []
        return struct.pack('<' + str(len(values)) + fmt, *values)

    def graph(self):
        graph = self.root_node().value['root_table'].value
        layers = list(self._layers())
        indices = [_get(base, 'index', 0) for _, _, base in layers]
        slots = {(index, _get(slot, 'index', 0)) for (_, _, base), index in zip(layers, indices)
                 for slot in (_get(base, 'outputSlots', []) or [])}
        nodes, edges, errors = [], [], []
        if len(set(indices)) != len(indices):
            errors.append('duplicate layer index')
        for kind, layer, base in layers:
            index = _get(base, 'index', 0)
            inputs = []
            for slot in _get(base, 'inputSlots', []) or []:
                connection = _get(slot, 'connection')
                if connection is None:
                    continue
                source, output = _get(connection, 'sourceLayerIndex', 0), _get(connection, 'outputSlotIndex', 0)
                inputs.append(f'{source}:{output}')
                if source not in indices:
                    errors.append(f'layer {index} references missing layer {source}')
                elif (source, output) not in slots:
                    errors.append(f'layer {index} references missing output {source}:{output}')
                else:
                    edges.append(dict(producer=source, tensor=f'{source}:{output}', consumer=index))
            nodes.append(dict(index=index, name=_get(base, 'layerName'), op_type=kind,
                              inputs=inputs, outputs=[f"{index}:{_get(s, 'index', 0)}"
                                                      for s in (_get(base, 'outputSlots', []) or [])]))
        return dict(nodes=nodes, edges=edges, errors=errors,
                    inputs=list(_get(graph, 'inputIds', []) or []), outputs=list(_get(graph, 'outputIds', []) or []),
                    feature_versions=_get(graph, 'featureVersions'))
