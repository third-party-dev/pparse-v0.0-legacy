#!/usr/bin/env python3

from __future__ import annotations

from typing import Any, Iterator, Optional

import logging
import os
from pathlib import Path, PurePosixPath
import numpy

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.base import View
from thirdparty.pparse.lazy.onnx.meta import OnnxDataType

"""
  Bulk tensor data is stored in GraphProto.initializer = []
  Graph structure is stoed in GraphProto.node = []
"""


class Tensor(pparse.Tensor):


    def __init__(self, onnx_view: Onnx, init_node: pparse.Node, name: str) -> None:
        self._name = name
        self._view = onnx_view
        self._init_node = init_node


    def get_onnx_type(self) -> int:
        return self._init_node.value['data_type']


    # Return (safetensors equivalent) type
    def get_type(self) -> str:
        return OnnxDataType.sttype(self.get_onnx_type())


    # Return (safetensors equivalent) shape
    def get_shape(self) -> list[Any]:
        if 'dims' in self._init_node.value:
            shape = self._init_node.value['dims']
        else:
            shape = []  # An empty shape denotes a scalar in ONNX.
        return shape


    # Return raw data as extracted from source
    def get_data_bytes(self) -> Any:
        values = self._init_node.value
        if values.get('data_location', 0) == 1:
            return self._external_data()
        return values['raw_data'].value


    def external_data(self) -> dict[str, str]:
        """Return the external-data references without opening the companion."""
        result = {}
        for entry in self._init_node.value.get('external_data', []):
            item = entry.value
            key, value = item.get('key', ''), item.get('value', '')
            if key in result:
                raise ValueError(f'duplicate ONNX external data key {key!r}')
            result[key] = value
        return result


    def _external_data(self) -> bytes:
        fields = self.external_data()
        location = fields.get('location', '')
        path = PurePosixPath(location)
        if (not location or '\\' in location or '\x00' in location or path.is_absolute()
                or any(part in ('.', '..') for part in location.split('/'))):
            raise ValueError('invalid ONNX external data location')
        source = self._view._extraction.data()
        if not isinstance(source, pparse.FileData):
            raise FileNotFoundError(f'ONNX external companion {location!r} has no local model directory')
        directory = Path(source.path()).resolve().parent
        target = (directory / location).resolve()
        if not target.is_relative_to(directory):
            raise ValueError('ONNX external data location escapes model directory')

        def decimal(key: str, default: Optional[int]) -> Optional[int]:
            value = fields.get(key)
            if value is None:
                return default
            if not value or not value.isascii() or not value.isdecimal():
                raise ValueError(f'invalid ONNX external data {key}')
            return int(value)

        offset = decimal('offset', 0)
        length = decimal('length', None)
        assert offset is not None
        with target.open('rb') as stream:
            size = os.fstat(stream.fileno()).st_size
            if offset > size or (length is not None and length > size - offset):
                raise ValueError('ONNX external tensor range exceeds companion file')
            stream.seek(offset)
            data = stream.read() if length is None else stream.read(length)
            if length is not None and len(data) != length:
                raise ValueError('ONNX external tensor data was truncated')
            return data


    # Return raw data as python array of dtype
    def as_array(self) -> None:
        raise NotImplementedError()


    # Return raw data as numpy array of dtype
    def as_numpy(self) -> Any:
        onnx_type = self.get_onnx_type()
        if onnx_type in (OnnxDataType.UINT4, OnnxDataType.INT4, OnnxDataType.UINT2, OnnxDataType.INT2):
            return self._packed_integer_numpy(onnx_type)
        if onnx_type == OnnxDataType.STRING:
            values = self._init_node.value
            if values.get('data_location', 0) == 1 or 'raw_data' in values:
                raise ValueError('ONNX string tensors must use string_data')
            entries = [entry.value if isinstance(entry, pparse.Node) else entry
                       for entry in values.get('string_data', [])]
            return numpy.asarray(entries, dtype=object).reshape(self.get_shape())
        dtype = OnnxDataType.nptype(onnx_type)
        if dtype is None:
            raise NotImplementedError(f"NumPy does not support ONNX dtype {onnx_type}")
        values = self._init_node.value
        if values.get('data_location', 0) == 1 or 'raw_data' in values:
            arr = numpy.frombuffer(self.get_data_bytes(), dtype=numpy.dtype(dtype).newbyteorder('<'))
        else:
            fields = {
                OnnxDataType.FLOAT: 'float_data', OnnxDataType.DOUBLE: 'double_data',
                OnnxDataType.INT64: 'int64_data', OnnxDataType.UINT64: 'uint64_data',
                OnnxDataType.UINT32: 'uint64_data',
                OnnxDataType.INT32: 'int32_data', OnnxDataType.INT16: 'int32_data',
                OnnxDataType.INT8: 'int32_data', OnnxDataType.UINT16: 'int32_data',
                OnnxDataType.UINT8: 'int32_data', OnnxDataType.BOOL: 'int32_data',
                OnnxDataType.FLOAT16: 'int32_data',
                OnnxDataType.COMPLEX64: 'float_data', OnnxDataType.COMPLEX128: 'double_data',
            }
            field = fields.get(onnx_type)
            if field is None:
                raise NotImplementedError('ONNX tensor has no supported inline data')
            if field not in values and 0 not in self.get_shape():
                raise ValueError('ONNX tensor has no inline data')
            items = []
            for entry in values.get(field, []):
                value = entry.value if isinstance(entry, pparse.Node) else entry
                items.extend(value if isinstance(value, list) else [value])
            if onnx_type == OnnxDataType.FLOAT16:
                arr = numpy.asarray(items, dtype=numpy.uint16).view(numpy.float16)
            elif onnx_type in (OnnxDataType.COMPLEX64, OnnxDataType.COMPLEX128):
                component = numpy.float32 if onnx_type == OnnxDataType.COMPLEX64 else numpy.float64
                arr = numpy.asarray(items, dtype=component).view(dtype)
            else:
                arr = numpy.asarray(items, dtype=dtype)

        if 'dims' in self._init_node.value:
            return arr.reshape(self.get_shape())
        return arr.reshape(())


    def _packed_integer_numpy(self, onnx_type: int) -> Any:
        values = self._init_node.value
        if values.get('data_location', 0) == 1 or 'raw_data' in values:
            packed = numpy.frombuffer(self.get_data_bytes(), dtype=numpy.uint8)
        else:
            items = []
            for entry in values.get('int32_data', []):
                value = entry.value if isinstance(entry, pparse.Node) else entry
                items.extend(value if isinstance(value, list) else [value])
            if any(value < 0 or value > 255 for value in items):
                raise ValueError('invalid packed ONNX integer data')
            packed = numpy.asarray(items, dtype=numpy.uint8)
        bits = 4 if onnx_type in (OnnxDataType.UINT4, OnnxDataType.INT4) else 2
        shape = self.get_shape()
        if any(dim < 0 for dim in shape):
            raise ValueError('negative ONNX tensor dimension')
        count = 1
        for dim in shape:
            count *= dim
        per_byte = 8 // bits
        if len(packed) != (count + per_byte - 1) // per_byte:
            raise ValueError('packed ONNX tensor length does not match shape')
        shifts = numpy.arange(per_byte, dtype=numpy.uint8) * bits
        unpacked = ((packed[:, None] >> shifts) & ((1 << bits) - 1)).reshape(-1)[:count]
        if onnx_type in (OnnxDataType.INT4, OnnxDataType.INT2):
            unpacked = unpacked.astype(numpy.int8)
            unpacked[unpacked >= (1 << (bits - 1))] -= 1 << bits
        return unpacked.reshape(shape)


class Onnx(View):
    """ONNX models (protobuf with the onnx.pb schema)."""

    PARSER_MODULE = "thirdparty.pparse.lazy.protobuf"
    RESULT_KEY = "protobuf"
    DEFAULT_NAME = "unnamed.onnx"
    PARSER_OPTIONS = {
        "ext_list": [".onnx"],
        "init_msgtype": ".onnx.ModelProto",
        "pkg_namespace": "thirdparty.pparse.data",
        "relative_path": "proto/onnx.pb",
    }


    def __init__(self, extraction: Optional[pparse.BytesExtraction] = None, tolerant: bool = True) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self._tensor_meta: dict[str, Tensor] = {}


    def _after_load(self) -> None:
        # Some light post processing.
        self.root = self.root_node()
        self.model = self.root.value
        self.graph = self.model["graph"].value
        self.nodes = self.graph.get("node", [])
        self.initializers = self.graph.get("initializer", [])
        self._tensor_meta.clear()

        for tnode in self.initializers:
            self._tensor_meta[tnode.value['name']] = Tensor(self, tnode, tnode.value['name'])

        # ** New Development Of Graph Interface
        self.idx_nodes, self.idx_to_name = self.graph_nodes()


    def tensor_names(self) -> list[str]:
        return list(self._tensor_meta.keys())


    def tensor(self, name: str) -> Tensor:
        return self._tensor_meta[name]


    def sparse_tensors(self) -> list[dict[str, Any]]:
        """Expose sparse initializer values and indices as separate tensors."""
        result = []
        for item in self.graph.get('sparse_initializer', []):
            sparse = item.value
            values = sparse.get('values')
            indices = sparse.get('indices')
            if values is None or indices is None:
                raise ValueError('ONNX sparse initializer lacks values or indices')
            name = values.value.get('name', '')
            result.append(dict(name=name, shape=sparse.get('dims', []),
                               values=Tensor(self, values, name),
                               indices=Tensor(self, indices, name + '.indices')))
        return result


    def find_node(self, name: str) -> Optional[pparse.Node]:
        for node in self.nodes:
            if node.value["name"] == name:
                return node
        return None


    def graph_view(self) -> dict[str, Any]:
        """Project graphs and local functions without merging their value scopes."""
        root: dict[str, Any] = {}
        functions: list[dict[str, Any]] = []
        pending = [(self.graph, root, {}, False)]
        for function in self.model.get('functions', []):
            result: dict[str, Any] = {}
            functions.append(result)
            pending.append((function.value, result, {}, True))

        while pending:
            graph, result, outer, is_function = pending.pop()
            def names(field: str) -> list[str]:
                entries = graph.get(field, [])
                if is_function:
                    return list(entries)
                return [item.value.get('name', '') for item in entries]

            inputs, outputs = names('input'), names('output')
            initializers = [item.value.get('name', '') for item in graph.get('initializer', [])]
            for sparse in graph.get('sparse_initializer', []):
                value = sparse.value.get('values')
                if value is not None:
                    initializers.append(value.value.get('name', ''))
            producers: dict[str, int] = {}
            errors: list[str] = []
            nodes = []
            children = []
            for index, item in enumerate(graph.get('node', [])):
                value = item.value
                node = dict(index=index, name=value.get('name', ''), op_type=value.get('op_type', ''),
                            domain=value.get('domain', ''), inputs=list(value.get('input', [])),
                            outputs=list(value.get('output', [])), attributes=[], subgraphs=[])
                for name in node['outputs']:
                    if name:
                        if name in producers:
                            errors.append(f'value {name!r} has multiple producers')
                        producers[name] = index
                for attr_node in value.get('attribute', []):
                    attr = attr_node.value
                    name = attr.get('name', '')
                    record = dict(name=name, type=attr.get('type'))
                    for key in ('f', 'i', 's', 'floats', 'ints', 'strings', 'ref_attr_name', 'doc_string'):
                        if key in attr:
                            def plain(item: Any) -> Any:
                                item = item.value if isinstance(item, pparse.Node) else item
                                if isinstance(item, list):
                                    return [plain(part) for part in item]
                                return item.hex() if isinstance(item, bytes) else item
                            record[key + '_hex' if key in ('s', 'strings') else key] = plain(attr[key])
                    node['attributes'].append(record)
                    subgraphs = ([attr['g']] if 'g' in attr else []) + list(attr.get('graphs', []))
                    for subgraph in subgraphs:
                        child: dict[str, Any] = {}
                        node['subgraphs'].append(dict(attribute=name, graph=child))
                        children.append((subgraph.value, child))
                nodes.append(node)
            visible = dict(outer)
            visible.update({name: None for name in inputs + initializers if name})
            visible.update(producers)
            edges = []
            captures = set()
            local = set(inputs) | set(initializers) | set(producers)
            for node in nodes:
                for name in node['inputs']:
                    if not name:
                        continue
                    if name in producers:
                        edges.append(dict(producer=producers[name], tensor=name, consumer=node['index']))
                    elif name in outer and name not in local:
                        captures.add(name)
                    elif name not in local:
                        errors.append(f'value {name!r} has no producer or graph input')
            result.update(name=graph.get('name', ''), nodes=nodes, edges=edges, inputs=inputs,
                          outputs=outputs, initializers=initializers, captures=sorted(captures), errors=errors)
            if is_function:
                result['domain'] = graph.get('domain', '')
            pending.extend((child_graph, child, visible, False) for child_graph, child in children)
        return dict(graph=root, functions=functions)


    # ** ---- New Development Of Graph Interface ----
    def _collect_all_nodes(self, graph: Any) -> Iterator[Any]:
        pending = [iter(graph)]
        while pending:
            node = next(pending[-1], None)
            if node is None:
                pending.pop()
                continue
            value = node.value
            yield value
            children = []
            for attr_node in value.get('attribute', []):
                attr = attr_node.value
                if 'g' in attr:
                    children.append(attr['g'].value.get('node', []))
                for subgraph in attr.get('graphs', []):
                    children.append(subgraph.value.get('node', []))
            pending.extend(iter(nodes) for nodes in reversed(children))


    def collect_all_nodes(self) -> list[Any]:
        return list(self._collect_all_nodes(self.nodes))


    def graph_nodes(self) -> tuple[list[dict[str, Any]], dict[int, str]]:
        """graph_nodes"""

        '''
            A list of nodes that describe inputs and outputs in a way that we can use to
            reconstruct the graph. Aside from inputs/outputs, it may also have names,
            operation, and other attributes.

            TODO: Normalize this notion.
            - Without operation names, we can generate based on existing attributes.
            - Without node name, we can generate based on path and existing attributes.

            Maybe all graphs need to be generalized into a list of nodes where:
            - inputs are a list of indicies
            - outputs are a list of indicies
            - index is the self-referential index
            - attributes are key values about the node (name)

            A graph described with indicies along does not require semantics. We can
            shove all model specific semantics into the attributes. Common attributes
            can be declared and made more canonical: name, op_type.

            [ { inputs:[], outputs:[], index: _idx_, attributes: {} } ]
        '''

        nodes = self.collect_all_nodes()
        name_to_idx = {}
        idx_counter = 0


        def get_idx(name):
            nonlocal idx_counter
            if name not in name_to_idx:
                name_to_idx[name] = idx_counter
                idx_counter += 1
            return name_to_idx[name]

        indexed_nodes = []
        for i, node in enumerate(nodes):
            indexed_nodes.append(
                {
                    'idx': i,
                    'input': [get_idx(t) for t in node.get('input', []) if t],
                    'output': [get_idx(t) for t in node.get('output', []) if t],
                    'attrs': {
                        'op_type': node.get('op_type', ''),
                        'name': node.get('name', ''),
                    },
                }
            )

        idx_to_name = {v: k for k, v in name_to_idx.items()}
        return indexed_nodes, idx_to_name

    '''
    (Pdb) nodes = obj.collect_all_nodes()
    '''
