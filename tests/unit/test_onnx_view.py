"""ONNX view regressions using small, independently encoded protobuf messages."""

from io import BytesIO
import struct

import numpy as np
import pytest

from thirdparty.pparse.view.onnx import Onnx
from thirdparty.pparse.scan import ScanConfig, Scanner


def field(number, data):
    assert len(data) < 128 and number < 2048
    tag = (number << 3) | 2
    prefix = bytes([tag]) if tag < 128 else bytes([(tag & 127) | 128, tag >> 7])
    return prefix + bytes([len(data)]) + data


def model(graph):
    return b'\x08\x07' + field(7, graph)


def view(data):
    return Onnx(tolerant=False).from_bytesio(BytesIO(data))


def test_empty_graph_and_optional_node_fields():
    node = field(1, b'') + field(1, b'x') + field(2, b'y') + field(4, b'Relu')
    obj = view(model(field(1, node)))
    assert obj.tensor_names() == []
    assert obj.idx_nodes[0]['attrs'] == {'op_type': 'Relu', 'name': ''}
    assert set(obj.idx_to_name.values()) == {'x', 'y'}
    assert view(model(b'')).idx_nodes == []


def test_nested_and_repeated_graph_attributes():
    inner = field(4, b'Inner')
    subgraph = field(1, inner)
    attr = field(1, b'body') + field(6, subgraph) + field(11, subgraph)
    outer = field(4, b'Outer') + field(5, attr)
    obj = view(model(field(1, outer)))
    assert [n['attrs']['op_type'] for n in obj.idx_nodes] == ['Outer', 'Inner', 'Inner']


def test_scoped_graph_and_function_view():
    inner = field(1, b'x') + field(2, b'z') + field(4, b'Inner')
    attr = field(1, b'body') + field(6, field(1, inner))
    outer = field(1, b'x') + field(2, b'y') + field(4, b'Outer') + field(5, attr)
    graph = field(1, outer) + field(11, field(1, b'x')) + field(12, field(1, b'y'))
    function_node = field(1, b'a') + field(2, b'b') + field(4, b'Identity')
    function = field(1, b'Fn') + field(4, b'a') + field(5, b'b') + field(7, function_node)
    obj = view(model(graph) + field(25, function))
    projected = obj.graph_view()
    assert projected['graph']['errors'] == []
    nested = projected['graph']['nodes'][0]['subgraphs'][0]['graph']
    assert nested['captures'] == ['x'] and nested['errors'] == []
    assert projected['functions'][0]['inputs'] == ['a']
    assert projected['functions'][0]['nodes'][0]['op_type'] == 'Identity'


def test_scalar_and_unsupported_dtype():
    scalar = b'\x10\x01' + field(8, b'scalar') + field(9, struct.pack('<f', 1.5))
    unknown = b'\x10\x11' + field(8, b'packed') + field(9, b'\x12')
    obj = view(model(field(5, scalar) + field(5, unknown)))
    tensor = obj.tensor('scalar')
    assert tensor.get_shape() == []
    np.testing.assert_equal(tensor.as_numpy(), np.array(1.5, dtype=np.float32))
    with pytest.raises(NotImplementedError):
        obj.tensor('packed').as_numpy()


def test_packed_typed_data_and_complex_components():
    floats = b'\x08\x02\x10\x01' + field(4, struct.pack('<ff', 1.0, 2.0)) + field(8, b'f')
    complex_value = b'\x10\x0e' + field(4, struct.pack('<ff', 3.0, -4.0)) + field(8, b'c')
    halves = b'\x08\x02\x10\x0a' + field(5, b'\x80\x78\x80\x80\x01') + field(8, b'h')
    obj = view(model(field(5, floats) + field(5, complex_value) + field(5, halves)))
    np.testing.assert_array_equal(obj.tensor('f').as_numpy(), [1, 2])
    assert obj.tensor('c').get_type() == 'C64'
    assert obj.tensor('c').as_numpy() == 3 - 4j
    np.testing.assert_array_equal(obj.tensor('h').as_numpy(), [1, 2])


@pytest.mark.parametrize('dtype,raw,expected', [
    (21, b'\xf1\x07', [1, 15, 7]),
    (22, b'\xf1\x07', [1, -1, 7]),
    (25, b'\x39', [1, 2, 3]),
    (26, b'\x39', [1, -2, -1]),
])
def test_packed_integer_tensors(dtype, raw, expected):
    tensor = b'\x08\x03\x10' + bytes([dtype]) + field(8, b'p') + field(9, raw)
    np.testing.assert_array_equal(view(model(field(5, tensor))).tensor('p').as_numpy(), expected)


def test_string_tensor_preserves_bytes():
    tensor = b'\x08\x02\x10\x08' + field(6, b'hello') + field(6, b'\xff') + field(8, b's')
    result = view(model(field(5, tensor))).tensor('s').as_numpy()
    assert result.tolist() == [b'hello', b'\xff']


def test_sparse_initializer_values_and_indices():
    values = b'\x08\x01\x10\x01' + field(8, b'sparse') + field(9, struct.pack('<f', 2.5))
    indices = b'\x08\x01\x10\x07' + field(9, struct.pack('<q', 2))
    sparse = field(1, values) + field(2, indices) + b'\x18\x04'
    node = field(1, b'sparse') + field(2, b'y') + field(4, b'Identity')
    obj = view(model(field(1, node) + field(15, sparse)))
    record = obj.sparse_tensors()[0]
    assert record['name'] == 'sparse' and record['shape'] == [4]
    np.testing.assert_array_equal(record['values'].as_numpy(), [2.5])
    np.testing.assert_array_equal(record['indices'].as_numpy(), [2])
    assert obj.graph_view()['graph']['errors'] == []


def external_model(location, offset='0', length='8'):
    def pair(key, value):
        return field(13, field(1, key.encode()) + field(2, value.encode()))
    tensor = (b'\x08\x02\x10\x01' + field(8, b'w') + pair('location', location)
              + pair('offset', offset) + pair('length', length) + b'\x70\x01')
    return model(field(5, tensor))


def test_external_tensor_range_and_missing(tmp_path):
    path = tmp_path / 'model.onnx'
    path.write_bytes(external_model('weights.bin', '4'))
    (tmp_path / 'weights.bin').write_bytes(b'HEAD' + struct.pack('<ff', 1, 2) + b'TAIL')
    tensor = Onnx(tolerant=False).open_fpath(str(path)).tensor('w')
    assert tensor.external_data()['location'] == 'weights.bin'
    np.testing.assert_array_equal(tensor.as_numpy(), [1, 2])
    (tmp_path / 'weights.bin').unlink()
    with pytest.raises(FileNotFoundError):
        tensor.get_data_bytes()


def test_scanner_groups_external_companion(tmp_path):
    (tmp_path / 'model.onnx').write_bytes(external_model('weights.bin'))
    (tmp_path / 'weights.bin').write_bytes(struct.pack('<ff', 1, 2))
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    group, = result.groups.values()
    assert group.claim.members['weights.bin'].endswith('weights.bin')
    assert group.claim.options['init_msgtype'] == '.onnx.ModelProto'


def test_scanner_does_not_group_missing_companion(tmp_path):
    (tmp_path / 'model.onnx').write_bytes(external_model('missing.bin'))
    assert not Scanner(ScanConfig()).scan(str(tmp_path)).groups


def test_scanner_groups_large_model_with_deferred_inline_data(tmp_path):
    def varint(value):
        encoded = bytearray()
        while value >= 128:
            encoded.append((value & 127) | 128)
            value >>= 7
        encoded.append(value)
        return bytes(encoded)
    payload = bytes(8 * 1024 * 1024 + 1)
    large_tensor = b'\x10\x02' + field(8, b'inline') + b'\x4a' + varint(len(payload)) + payload
    external_graph = external_model('weights.bin')[4:]
    graph = b'\x2a' + varint(len(large_tensor)) + large_tensor + external_graph
    (tmp_path / 'model.onnx').write_bytes(b'\x08\x07\x3a' + varint(len(graph)) + graph)
    (tmp_path / 'weights.bin').write_bytes(bytes(8))
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    group, = result.groups.values()
    assert 'weights.bin' in group.claim.members


def test_external_symlink_cannot_escape_model_directory(tmp_path):
    directory = tmp_path / 'model'
    directory.mkdir()
    (tmp_path / 'outside').write_bytes(bytes(8))
    (directory / 'weights.bin').symlink_to(tmp_path / 'outside')
    path = directory / 'model.onnx'
    path.write_bytes(external_model('weights.bin'))
    with pytest.raises(ValueError):
        Onnx(tolerant=False).open_fpath(str(path)).tensor('w').get_data_bytes()


@pytest.mark.parametrize('location,offset,length', [
    ('../outside', '0', '8'), ('/tmp/outside', '0', '8'),
    ('weights.bin', '-1', '8'), ('weights.bin', '0', '1000'),
])
def test_invalid_external_reference(tmp_path, location, offset, length):
    path = tmp_path / 'model.onnx'
    path.write_bytes(external_model(location, offset, length))
    (tmp_path / 'weights.bin').write_bytes(bytes(8))
    tensor = Onnx(tolerant=False).open_fpath(str(path)).tensor('w')
    with pytest.raises(ValueError):
        tensor.get_data_bytes()
