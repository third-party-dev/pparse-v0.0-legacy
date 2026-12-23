"""Fixtures of the day 7/8 formats, shared by the load-order, audit and resume tests."""

from pathlib import Path
from typing import Any, Dict, Tuple

import fixtures_cambricon
import fixtures_tf
import fixtures_vnnmodel
from fixtures_barracuda import model as barracuda_model
from fixtures_mediapipe import BUNDLE as MEDIAPIPE_BUNDLE
from fixtures_mslite import MSL0, MSW, encrypted as mslite_encrypted
from fixtures_qnn import CONTEXT as qnn_context, net as qnn_net
from fixtures_circle import classic as circle_classic, modern as circle_modern
from fixtures_espresso import net as espresso_net, weights as espresso_weights

from thirdparty.pparse.lazy.flatbuffers import CIRCLE_OPTIONS, PYTORCH_MOBILE_OPTIONS

DATA = Path(__file__).resolve().parent.parent / "data"

# case name -> (parser package below lazy/, result key, extraction name, bytes, options)
BATCH: Dict[str, Tuple[str, str, str, bytes, Dict[str, Any]]] = {}


def _add(name: str, module: str, key: str, fname: str, doc: bytes, **options: Any) -> None:
    BATCH[name] = (module, key, fname, doc, options)


_add("lightgbm", "lightgbm", "lightgbm", "model.txt", (DATA / "lightgbm" / "categorical.txt").read_bytes())
_add("catboost", "catboost", "catboost", "model.cbm", (DATA / "catboost" / "categorical.cbm").read_bytes())
_add("paddle-lite", "paddle_lite", "paddle_lite", "model.nb", (DATA / "paddle_lite" / "tiny_v2.nb").read_bytes())
_add("imgdnn", "imgdnn", "imgdnn", "model.dnn", (DATA / "imgdnn" / "tiny.json").read_bytes())
_add("imgdnn-params", "imgdnn", "imgdnn", "params", (DATA / "imgdnn" / "tiny.params").read_bytes())
_add("paddle-lite-v1", "paddle_lite", "paddle_lite", "model.nb", (DATA / "paddle_lite" / "tiny_v1.nb").read_bytes())
_add("espresso-net", "espresso", "espresso", "model.espresso.net", espresso_net(), kind="net")
_add("espresso-weights", "espresso", "espresso", "model.espresso.weights", espresso_weights(), kind="weights")
_add("barracuda", "barracuda", "barracuda", "model.nn", barracuda_model())
_add("openvino", "openvino", "openvino", "model.xml", (DATA / "openvino" / "branch.xml").read_bytes())
_add("qnn-net", "qnn", "qnn", "m_net.json", qnn_net())
_add("qnn-context", "qnn", "qnn", "model.serialized.bin", qnn_context)
_PACKAGE = DATA / "coreml" / "program.mlpackage"
_add("coreml-network", "coreml", "coreml", "network.mlmodel", (DATA / "coreml" / "network.mlmodel").read_bytes())
_add("coreml-program", "coreml", "coreml", "model.mlmodel", (_PACKAGE / "Data/com.apple.CoreML/model.mlmodel").read_bytes())
_add("coreml-weights", "coreml", "coreml", "weight.bin", (_PACKAGE / "Data/com.apple.CoreML/weights/weight.bin").read_bytes())
_add("coreml-manifest", "coreml", "coreml", "Manifest.json", (_PACKAGE / "Manifest.json").read_bytes())
_add("flax-state", "flax", "flax", "flax_model.msgpack", (DATA / "flax" / "state.msgpack").read_bytes())
_add("flax-chunked", "flax", "flax", "chunked.msgpack", (DATA / "flax" / "chunked.msgpack").read_bytes())
_add("flax-metadata", "flax", "flax", "_METADATA", (DATA / "flax" / "orbax" / "_METADATA").read_bytes())
_add("transformers-config", "transformers", "transformers", "config.json",
     b'{"architectures": ["BertModel"], "model_type": "bert", "transformers_version": "4.18.0"}\n')
_add("transformers-bin-index", "transformers", "transformers", "pytorch_model.bin.index.json",
     b'{"metadata": {"total_size": 4}, "weight_map": {"w": "pytorch_model-00001-of-00001.bin"}}\n')
_add("lasagne-p2", "lasagne", "lasagne", "net-p2.pkl", (DATA / "lasagne" / "net-p2.pkl").read_bytes())
_add("lasagne-p4", "lasagne", "lasagne", "net-p4.pkl", (DATA / "lasagne" / "net-p4.pkl").read_bytes())
_add("lasagne-joblib", "lasagne", "lasagne", "net.joblib", (DATA / "lasagne" / "net.joblib").read_bytes())
_add("dot-grammar", "dot", "dot", "grammar.dot", (DATA / "dot" / "grammar.dot").read_bytes())
_add("dot-onnx", "dot", "dot", "onnx.dot", (DATA / "dot" / "onnx.dot").read_bytes())
_add("dot-fx", "dot", "dot", "fx.dot", (DATA / "dot" / "fx.dot").read_bytes())
_add("dot-undirected", "dot", "dot", "undirected.gv", (DATA / "dot" / "undirected.gv").read_bytes())
_add("espdl-model", "espdl", "espdl", "m.espdl", (DATA / "espdl" / "gemm_c.espdl").read_bytes())
_add("espdl-package", "espdl", "espdl", "p.espdl", (DATA / "espdl" / "pdl3.espdl").read_bytes())
_add("dlc-archive", "dlc", "dlc", "m.dlc", (DATA / "dlc" / "nr64.dlc").read_bytes())
_add("dlc-member", "dlc", "dlc", "model", (DATA / "dlc" / "model").read_bytes())
_add("sklearn", "sklearn", "sklearn", "m.pkl", (DATA / "sklearn" / "pipeline-p4.pkl").read_bytes())
_add("cntk-v1", "cntk", "cntk", "m.cmf", (DATA / "cntk" / "tiny_v1.cmf").read_bytes())
_add("cntk-v2", "cntk", "cntk", "m.model", (DATA / "cntk" / "tiny_v2.model").read_bytes())
_add("uff", "uff", "uff", "m.uff", (DATA / "uff" / "tiny.uff").read_bytes())
_add("megengine", "megengine", "megengine", "m.mge", (DATA / "megengine" / "tiny.mge").read_bytes())
_add("tengine", "tengine", "tengine", "m.tmfile", (DATA / "tengine" / "tiny.tmfile").read_bytes())
_add("kmodel-v4", "kmodel", "kmodel", "m.kmodel", (DATA / "kmodel" / "v4.kmodel").read_bytes())
_add("kmodel-v7", "kmodel", "kmodel", "m7.kmodel", (DATA / "kmodel" / "v7.kmodel").read_bytes())
_add("ncnn", "ncnn", "ncnn", "m.param", (DATA / "ncnn" / "tiny.param").read_bytes())
_add("ncnn-binary", "ncnn", "ncnn", "m.param.bin", (DATA / "ncnn" / "tiny.param.bin").read_bytes())
_add("torch7", "torch7", "torch7", "m.t7", (DATA / "torch7" / "tiny.t7").read_bytes())
_add("torch7-ascii", "torch7", "torch7", "m.t7", (DATA / "torch7" / "tiny_ascii.t7").read_bytes())
_add("torch7-gmodule", "torch7", "torch7", "g.t7", (DATA / "torch7" / "gmodule.t7").read_bytes())
_add("circle", "flatbuffers", "flatbuffers", "m.circle", circle_classic(), **CIRCLE_OPTIONS)
_add("circle-modern", "flatbuffers", "flatbuffers", "m.circle", circle_modern(), **CIRCLE_OPTIONS)
_add("mslite", "mslite", "mslite", "m.ms", (DATA / "mslite" / "msl2.ms").read_bytes())
_add("mslite-msl0", "mslite", "mslite", "m.ms", MSL0)
_add("mslite-encrypted", "mslite", "mslite", "e.ms", mslite_encrypted((40, 8)))
_add("mslite-msw", "mslite", "mslite", "m.msw", MSW)
_add("mediapipe-bundle", "mediapipe", "mediapipe", "m.task", MEDIAPIPE_BUNDLE)
_add("mediapipe-graph", "mediapipe", "mediapipe", "g.binarypb", (DATA / "mediapipe" / "graph.binarypb").read_bytes())
_add("mediapipe-text", "mediapipe", "mediapipe", "g.pbtxt", (DATA / "mediapipe" / "graph.pbtxt").read_bytes())
for _kind, _file in (("json", "gbtree.json"), ("ubj", "categorical.ubj"), ("binary", "dart.model"), ("text", "gbtree.txt")):
    _add(f"xgboost-{_kind}", "xgboost", "xgboost", _file, (DATA / "xgboost" / _file).read_bytes())
for _name in ("packed.tnnproto", "packed.tnnmodel"):
    _add(f"tnn-{_name[-5:]}", "tnn", "tnn", _name, (DATA / "tnn" / _name).read_bytes())
for _kind, _file in (("graph", "frozen.pb"), ("text", "frozen.pbtxt"), ("meta", "saver/model.ckpt.meta"), ("saved", "saved/saved_model.pb")):
    _add(f"tf-{_kind}", "tf", "tf", _file.rsplit("/")[-1], (DATA / "tf" / _file).read_bytes())
_add("vnnmodel", "vnnmodel", "vnnmodel", "m.vnnmodel", fixtures_vnnmodel.model())
for _kind in ("text", "binary"):
    _add(f"cambricon-{_kind}", "cambricon", "cambricon", "m.cambricon", getattr(fixtures_cambricon, _kind)())
_add("tf-memmapped", "tf", "tf", "m.pbmm", fixtures_tf.memmapped())
for _name in ("views_legacy.pt", "script.pt", "export.pt2"):
    _add(f"pytorch-{_name.split('.')[0]}", "pytorch", "pt", _name, (DATA / "pytorch" / _name).read_bytes())
_add("flatbuffers-pytorch-mobile", "flatbuffers", "flatbuffers", "lite.ptl", (DATA / "pytorch" / "lite_fb.ptl").read_bytes(), **PYTORCH_MOBILE_OPTIONS)
