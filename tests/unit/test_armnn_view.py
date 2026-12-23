"""ARMN fixture generated with the official schema and flatc."""
from pathlib import Path
import struct

from pparse_fixtures import roundtrip
from thirdparty.pparse.lazy.flatbuffers import probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.armnn import Armnn

FIXTURE = Path(__file__).resolve().parent.parent / 'labs' / 'armnn' / 'small.armnn'


def test_graph_inline_struct_and_constant():
    data = FIXTURE.read_bytes()
    match = probe(ProbeInput('small.armnn', 'small.armnn', len(data), data))
    assert match.rank == Rank.MAGIC
    view = Armnn(tolerant=False).open_fpath(str(FIXTURE))
    graph = view.graph()
    assert graph['edges'] == [dict(producer=1, tensor='1:0', consumer=2)]
    assert graph['errors'] == []
    assert graph['feature_versions']['bindingIdsScheme'] == 1
    activation, constant = view.tensors()
    assert activation['shape'] == [2] and activation['type'] == 'F32'
    assert constant['storage'] == 'IntData'
    assert struct.unpack('<ff', view.tensor_data(constant)) == (1.0, 2.0)
    assert audit(view._extraction).ok
    for fidelity in ('index', 'values', 'resume'):
        roundtrip(view._extraction, fidelity=fidelity)
