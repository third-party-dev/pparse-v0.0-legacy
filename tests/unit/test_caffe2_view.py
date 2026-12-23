"""Caffe2 NetDef parsing and companion join regressions."""
import struct
from io import BytesIO

from thirdparty.pparse.view.caffe2 import Caffe2
from thirdparty.pparse.lazy.protobuf import probe
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.lib.audit import audit
from pparse_fixtures import roundtrip


def field(number, value):
    if isinstance(value, int):
        return bytes([number << 3, value])
    assert len(value) < 128
    return bytes([(number << 3) | 2, len(value)]) + value


def test_predict_init_join_and_inplace_edges(tmp_path):
    shape = field(1, b'shape') + field(6, 2)
    values = field(1, b'values') + b'\x2d' + struct.pack('<f', 1.5) + b'\x2d' + struct.pack('<f', 2.5)
    init_op = field(2, b'w') + field(4, b'GivenTensorFill') + field(5, shape) + field(5, values)
    (tmp_path / 'init_net.pb').write_bytes(field(2, init_op))
    op1 = field(1, b'x') + field(1, b'w') + field(2, b'y') + field(4, b'Add')
    op2 = field(1, b'y') + field(2, b'y') + field(4, b'Relu')
    op3 = field(1, b'y') + field(2, b'z') + field(4, b'Identity')
    model = field(2, op1) + field(2, op2) + field(2, op3) + field(7, b'x') + field(7, b'w') + field(8, b'z')
    path = tmp_path / 'predict_net.pb'
    path.write_bytes(model)
    view = Caffe2(tolerant=False).open_fpath(str(path))
    tensor, = view.tensors()
    assert tensor['name'] == 'w' and tensor['data'].tolist() == [1.5, 2.5]
    graph = view.graph()
    assert graph['inputs'] == ['x'] and graph['initializers'] == ['w']
    assert graph['edges'] == [dict(producer=0, tensor='y', consumer=1),
                              dict(producer=1, tensor='y', consumer=2)]
    assert not graph['errors']
    match = probe(ProbeInput('predict_net.pb', 'predict_net.pb', len(model), model))
    assert match.rank == Rank.STRUCTURE and match.options['init_msgtype'] == '.caffe2.NetDef'
    assert probe(ProbeInput('predict_net.pb', 'predict_net.pb', 2, b'\x12\x00')) is None
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    group, = result.groups.values()
    assert group.claim.members['init_net'].endswith('init_net.pb')
    assert audit(view._extraction).ok
    for fidelity in ('index', 'values', 'resume'):
        roundtrip(view._extraction, fidelity=fidelity)


def test_text_predict_joins_binary_initializers(tmp_path):
    (tmp_path / 'init_net.pb').write_bytes(field(2, field(2, b'w') + field(4, b'GivenTensorFill')
        + field(5, field(1, b'shape') + field(6, 1))
        + field(5, field(1, b'values') + b'\x2d' + struct.pack('<f', 2.5))))
    path = tmp_path / 'predict_net.pbtxt'
    path.write_text('op { input: "x" input: "w" output: "y" type: "Add" }\n'
                    'external_input: "x"\nexternal_input: "w"\nexternal_output: "y"\n')
    view = Caffe2(tolerant=False).open_fpath(str(path))
    assert view.graph()['inputs'] == ['x']
    assert next(view.tensors())['data'].tolist() == [2.5]


def test_unknown_binary_field_is_preserved_as_region():
    data = field(3, b'private')
    view = Caffe2(tolerant=False).from_bytesio(BytesIO(field(13, data)), 'test.pb')
    region, = view.regions()
    assert region['kind'] == 'opaque' and region['name'] == 'net.field_13'
