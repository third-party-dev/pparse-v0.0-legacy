"""Acuity JSON graph fixtures built from the documented field shapes."""
from io import BytesIO
import json

from pparse_fixtures import roundtrip
from thirdparty.pparse.lazy.acuity import probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.acuity import Acuity


def document():
    return {'Layers': {
        'input_0': {'name': 'input', 'op': 'input', 'inputs': [], 'outputs': ['out0']},
        'relu_1': {'name': 'relu', 'op': 'relu', 'inputs': ['@input_0:out0'], 'outputs': ['out0'],
                   'parameters': {'alpha': 0}},
        'output_2': {'name': 'output', 'op': 'output', 'inputs': ['@relu_1:out0'], 'outputs': []},
    }, 'MetaData': {'AcuityVersion': '6', 'Name': 'fixture', 'Platform': 'tensorflow'}}


def test_graph_probe_audit_and_xml(tmp_path):
    raw = json.dumps(document()).encode()
    match = probe(ProbeInput('model.json', 'model.json', len(raw), raw))
    assert match.rank == Rank.STRUCTURE
    path = tmp_path / 'model.json'
    path.write_bytes(raw)
    view = Acuity(tolerant=False).open_fpath(str(path))
    graph = view.graph()
    assert graph['inputs'] == ['input_0'] and graph['outputs'] == ['output_2']
    assert len(graph['edges']) == 2 and graph['errors'] == []
    assert view.metadata()['AcuityVersion'] == '6'
    assert view.regions()[0]['kind'] == 'missing'
    (tmp_path / 'model.data').write_bytes(b'opaque')
    assert view.regions()[0]['length'] == 6
    (tmp_path / 'model_uint8.quantize').write_bytes(b'quant')
    assert view.regions()[1]['reference'] == 'model_uint8.quantize'
    assert audit(view._extraction).ok
    for fidelity in ('index', 'values', 'resume'):
        roundtrip(view._extraction, fidelity=fidelity)


def test_probe_discrimination_and_unresolved_edge():
    assert probe(ProbeInput('x.json', 'x.json', 2, b'{}')) is None
    doc = document()
    doc['Layers']['relu_1']['inputs'] = ['@missing:out0']
    view = Acuity(tolerant=False).from_bytesio(BytesIO(json.dumps(doc).encode()))
    assert 'missing output' in view.graph()['errors'][0]
