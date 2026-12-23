"""Generated ET12 fixtures exercise inline and appended constants."""
from io import BytesIO
from pathlib import Path
import struct

import pytest
import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import probe
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.executorch import ExecuTorch
from thirdparty.pparse.lib.audit import audit
from pparse_fixtures import roundtrip

FIXTURES = Path(__file__).resolve().parent.parent / 'labs' / 'executorch'


def test_inline_and_segment_tensors():
    inline = ExecuTorch(tolerant=False).open_fpath(str(FIXTURES / 'inline.pte'))
    segment = ExecuTorch(tolerant=False).open_fpath(str(FIXTURES / 'segment.pte'))
    for view in (inline, segment):
        tensor, = view.tensors()
        assert (tensor['type'], tensor['shape'], tensor['nbytes']) == ('F32', [2], 8)
        assert struct.unpack('<ff', view.tensor_data(tensor)) == (1.0, 2.0)
    assert segment.header['segment_base'] == segment.segments()[0]['offset']
    assert segment.regions()[0]['kind'] == 'opaque'
    assert audit(segment._extraction).ok
    for fidelity in ('index', 'values', 'resume'):
        roundtrip(segment._extraction, fidelity=fidelity)


def test_instruction_projection_and_probe():
    data = (FIXTURES / 'graph.pte').read_bytes()
    match = probe(ProbeInput('graph.pte', 'graph.pte', len(data), data))
    assert match.rank == Rank.MAGIC and match.options['relative_path'] == 'fbs/executorch/schema.json'
    view = ExecuTorch(tolerant=False).from_bytesio(BytesIO(data), 'graph.pte')
    instruction, = view.graph()['plans'][0]['chains'][0]['instructions']
    assert instruction == dict(kind='KernelCall', args=[0], operator='aten::relu')


def test_inline_delegate_is_bounded_and_uninterpreted():
    view = ExecuTorch(tolerant=False).open_fpath(str(FIXTURES / 'delegate.pte'))
    delegate, = view.delegates()
    assert delegate['backend'] == 'XnnpackBackend'
    assert bytes(delegate['data'].value) == b'\x01\x02\x03\x04'


def test_invalid_extended_header_is_rejected():
    data = bytearray((FIXTURES / 'segment.pte').read_bytes())
    struct.pack_into('<I', data, 12, 8)
    with pytest.raises(pparse.UnsupportedFormatException):
        ExecuTorch(tolerant=False).from_bytesio(BytesIO(data), 'broken.pte')


def test_flatbuffer_reference_cannot_enter_appended_segment():
    data = bytearray((FIXTURES / 'segment.pte').read_bytes())
    base, = struct.unpack_from('<Q', data, 24)
    struct.pack_into('<I', data, 0, base)
    view = ExecuTorch().from_bytesio(BytesIO(data), 'broken.pte')
    assert view.errors
