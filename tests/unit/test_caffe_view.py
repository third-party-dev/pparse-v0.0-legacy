"""Caffe NetParameter binary and text regressions."""

from io import BytesIO
import struct

from pparse_fixtures import roundtrip
from test_load_order import _field
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.view.caffe import Caffe


def test_v2_blobs_and_inplace_graph():
    blob = _field(7, _field(1, b'\x02')) + _field(5, struct.pack('<ff', 1, 2))
    first = _field(1, b'conv') + _field(2, b'Convolution') + _field(3, b'x') + _field(4, b'y') + _field(7, blob)
    second = _field(1, b'relu') + _field(2, b'ReLU') + _field(3, b'y') + _field(4, b'y')
    third = _field(1, b'end') + _field(2, b'Identity') + _field(3, b'y') + _field(4, b'z')
    model = _field(3, b'x') + _field(100, first) + _field(100, second) + _field(100, third)
    view = Caffe(tolerant=False).from_bytesio(BytesIO(model), 'model.caffemodel')
    tensor, = view.tensors()
    assert tensor['shape'] == [2] and tensor['values'] == [1, 2]
    assert view.graph()['edges'] == [dict(producer=0, tensor='y', consumer=1),
                                     dict(producer=1, tensor='y', consumer=2)]
    assert audit(view._extraction).ok
    for fidelity in ('index', 'values', 'resume'):
        roundtrip(view._extraction, fidelity=fidelity)


def test_v1_and_v0_layers():
    old = _field(1, b'old') + _field(2, b'Convolution')
    v0 = _field(1, old) + _field(2, b'x') + _field(3, b'y')
    v1 = _field(2, b'y') + _field(3, b'z') + _field(4, b'legacy') + _field(5, 18)
    view = Caffe(tolerant=False).from_bytesio(BytesIO(_field(3, b'x') + _field(2, v0) + _field(2, v1)), 'old.caffemodel')
    graph = view.graph()
    assert [node['name'] for node in graph['nodes']] == ['old', 'legacy']
    assert graph['nodes'][1]['op_type'] == 'RELU'
    assert graph['edges'] == [dict(producer=0, tensor='y', consumer=1)]


def test_text_graph():
    raw = b'input: "x"\nlayer { name: "relu" type: "ReLU" bottom: "x" top: "y" }\n'
    view = Caffe(tolerant=False).from_bytesio(BytesIO(raw), 'model.prototxt')
    assert view.graph()['nodes'][0]['op_type'] == 'ReLU'
    assert view.graph()['errors'] == []


def test_legacy_shape_and_double_data():
    blob = (_field(1, 1) + _field(2, 1) + _field(3, 1) + _field(4, 2)
            + _field(8, struct.pack('<dd', 1.5, -2.5)))
    layer = _field(1, b'legacy') + _field(2, b'Foo') + _field(7, blob)
    view = Caffe(tolerant=False).from_bytesio(BytesIO(_field(100, layer)), 'model.caffemodel')
    tensor, = view.tensors()
    assert tensor['shape'] == [1, 1, 1, 2]
    assert tensor['type'] == 'F64' and tensor['values'] == [1.5, -2.5]
