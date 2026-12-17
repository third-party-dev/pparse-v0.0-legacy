import io

from fixtures_xir_hailo_nnef import field, xmodel
from pparse_fixtures import bytes_extraction

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.protobuf import XMODEL_OPTIONS, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.xmodel import XModel


def test_xmodel_identifies_and_resolves_lazy_tensors():
    raw = xmodel()
    assert probe(ProbeInput("model.raw", "model.raw", len(raw), raw)).options == XMODEL_OPTIONS
    tf = field(1, field(1, b"x") + field(2, b"data")) + field(5, field(1, b"x") + field(2, b"data"))
    assert probe(ProbeInput("graph.pb", "graph.pb", len(tf), tf)) is None
    assert probe(ProbeInput("cut.xmodel", "cut.xmodel", 1, b"\x0a")).rank == Rank.EXTENSION
    view = XModel(tolerant=False).from_bytesio(io.BytesIO(raw))
    graph = view.graph()
    assert graph["inputs"] == ["x"] and graph["outputs"] == ["z"] and graph["errors"] == []
    assert graph["edges"][-1] == {"producer": "c", "tensor": "weight", "consumer": "sum"}
    tensor = list(view.tensors())[1]
    assert (tensor["type"], tensor["shape"], tensor["stored_nbytes"]) == ("F32", [2], 8)
    assert not tensor["data"].is_complete()
    assert tensor["data"].value == bytes(8)


def test_xmodel_xml_and_audit(tmp_path):
    extraction = bytes_extraction(xmodel(), "graph.xmodel")
    root = pparse.default_registry().parser(XModel.PARSER_MODULE)(**XMODEL_OPTIONS)(extraction, "protobuf").new_result_root()
    root.load()
    assert audit(extraction).ok
    path = tmp_path / "xmodel.xml"
    pparse.save_xml(extraction, path, fidelity="resume")
    restored = XModel(extraction=pparse.load_xml(path))
    assert restored.graph()["outputs"] == ["z"]
    assert list(restored.tensors())[1]["data"].value == bytes(8)


def test_model_probes_do_not_claim_other_unit_fixtures():
    from test_load_order import CASES
    from thirdparty.pparse.lazy.hailo import probe as hailo_probe
    from thirdparty.pparse.lazy.nnef import probe as nnef_probe

    for name, case in CASES.items():
        sample = ProbeInput(case.name, case.name, len(case.doc), case.doc[:4096])
        if name != "xmodel":
            match = probe(sample)
            assert match is None or match.options != XMODEL_OPTIONS, name
        if not name.startswith("hailo"):
            assert hailo_probe(sample) is None, name
        if not name.startswith("nnef"):
            assert nnef_probe(sample) is None, name
