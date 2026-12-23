"""Table-driven ``view`` commands for every format.

Each format's ``view`` command (``pparse json view PATH``, ...) is described by
a ``ViewCommand`` in ``VIEWS`` and executed by ``run_view``. Format CLI modules
(``pparse_json.py``, ...) keep their entry-point registrars: they call
``register_format`` and add any format-specific commands (pytorch ``nn-calls``,
safetensors ``header``, ...) to the subparser it returns.

Every generated view command supports ``--print`` (dump), ``--save-xml``/
``--fidelity``/``--hash``, http(s) URLs as the path, and the global
``--breakpoint`` (drops into pdb with ``obj``/``root`` and per-format
convenience names).
"""

from __future__ import annotations

import importlib
import logging
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

Arg = Tuple[Tuple[str, ...], Dict[str, Any]]


@dataclass(frozen=True)
class ViewCommand:
    """One ``view``-style subcommand.

    Attributes:
        name: Subcommand name (``"view"``).
        help: Subcommand help.
        view: View class as ``"module:Class"`` (imported when the command runs).
        label: Name used in the banner (``Parsing <label> from: <path>``).
        banner: Banner format (``{label}``, ``{path}``); ``None`` logs it instead.
        args: Extra arguments, added before ``path`` (``((flags...), kwargs)``).
        open_args: Argument names passed to ``open_fpath`` after the path.
        view_kwargs: Argument names passed to the view constructor.
        locals: ``f(obj) -> dict`` of convenience names for ``--breakpoint``.
        hints: Lines printed before entering pdb.
    """

    name: str
    help: str
    view: str
    label: str
    banner: Optional[str] = "Parsing {label} from: {path}"
    args: Tuple[Arg, ...] = ()
    open_args: Tuple[str, ...] = ()
    view_kwargs: Tuple[str, ...] = ()
    locals: Optional[Callable[[Any], Dict[str, Any]]] = None
    hints: Tuple[str, ...] = ()


@dataclass(frozen=True)
class FormatCommands:
    """A format's top-level command and its view subcommands."""

    command: str
    help: str
    views: Tuple[ViewCommand, ...] = field(default_factory=tuple)


VIEWS: Dict[str, FormatCommands] = {
    "snapml": FormatCommands(
        "snapml", "inspect SnapML (Lens Studio) .dnn models",
        (ViewCommand("view", "inspect SnapML (Lens Studio) .dnn models", "thirdparty.pparse.view.snapml:SnapML", "snapml",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata", "regions")}),)),
    "circle": FormatCommands(
        "circle", "inspect Samsung ONE Circle models",
        (ViewCommand("view", "inspect Samsung ONE Circle models", "thirdparty.pparse.view.circle:Circle", "circle",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "mslite": FormatCommands(
        "mslite", "inspect MindSpore Lite models",
        (ViewCommand("view", "inspect MindSpore Lite models", "thirdparty.pparse.view.mslite:Mslite", "mslite",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "mediapipe": FormatCommands(
        "mediapipe", "inspect MediaPipe bundles and graphs",
        (ViewCommand("view", "inspect MediaPipe bundles and graphs", "thirdparty.pparse.view.mediapipe:MediaPipe", "mediapipe",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "xgboost": FormatCommands(
        "xgboost", "inspect XGBoost models",
        (ViewCommand("view", "inspect XGBoost models", "thirdparty.pparse.view.xgboost:Xgboost", "xgboost",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "tnn": FormatCommands(
        "tnn", "inspect Tencent TNN models",
        (ViewCommand("view", "inspect Tencent TNN models", "thirdparty.pparse.view.tnn:Tnn", "tnn",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "tf": FormatCommands(
        "tf", "inspect TensorFlow graphs and SavedModels",
        (ViewCommand("view", "inspect TensorFlow graphs and SavedModels", "thirdparty.pparse.view.tf:Tf", "tf",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "vnnmodel": FormatCommands(
        "vnnmodel", "JOYY VNN model",
        (ViewCommand("view", "JOYY VNN model", "thirdparty.pparse.view.vnnmodel:Vnn", "vnnmodel",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "cambricon": FormatCommands(
        "cambricon", "Cambricon offline model",
        (ViewCommand("view", "Cambricon offline model", "thirdparty.pparse.view.cambricon:Cambricon", "cambricon",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "torch7": FormatCommands(
        "torch7", "inspect Lua Torch7 files (.t7)",
        (ViewCommand("view", "inspect a Lua Torch7 object file: tensors and module graph", "thirdparty.pparse.view.torch7:Torch7",
                     "torch7", locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata")}),)),
    "ncnn": FormatCommands(
        "ncnn", "inspect ncnn and PNNX models",
        (
            ViewCommand("view", "inspect an ncnn or PNNX graph (.param, .param.bin)", "thirdparty.pparse.view.ncnn:Ncnn", "ncnn",
                        locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata")}),
            ViewCommand("weights", "inspect ncnn weights laid out by their graph", "thirdparty.pparse.view.ncnn:NcnnWeights",
                        "ncnn weights",
                        args=((("--param",), {"default": None, "help": "graph file (default: the .param beside the weights)"}),),
                        view_kwargs=("param",), hints=("  obj.tensors()", "  obj.status()")),
        )),
    "uff": FormatCommands(
        "uff", "inspect NVIDIA UFF graphs",
        (ViewCommand("view", "inspect NVIDIA UFF graphs", "thirdparty.pparse.view.uff:Uff", "uff",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "cntk": FormatCommands(
        "cntk", "inspect CNTK models",
        (ViewCommand("view", "inspect CNTK models", "thirdparty.pparse.view.cntk:Cntk", "cntk",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "sklearn": FormatCommands(
        "sklearn", "inspect pickled scikit-learn models",
        (ViewCommand("view", "inspect pickled scikit-learn models", "thirdparty.pparse.view.sklearn:Sklearn", "sklearn",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "megengine": FormatCommands(
        "megengine", "inspect MegEngine graph dumps",
        (ViewCommand("view", "inspect MegEngine graph dumps", "thirdparty.pparse.view.megengine:MegEngine", "megengine",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "tengine": FormatCommands(
        "tengine", "inspect Tengine tm2 models",
        (ViewCommand("view", "inspect Tengine tm2 models", "thirdparty.pparse.view.tengine:Tengine", "tengine",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "kmodel": FormatCommands(
        "kmodel", "inspect Kendryte KModel files",
        (ViewCommand("view", "inspect Kendryte KModel files", "thirdparty.pparse.view.kmodel:KModel", "kmodel",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "mindir": FormatCommands(
        "mindir", "inspect MindSpore MindIR graphs",
        (ViewCommand("view", "inspect MindSpore MindIR graphs", "thirdparty.pparse.view.mindir:Mindir", "mindir",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "dlc": FormatCommands(
        "dlc", "inspect SNPE/QAIRT DLC models",
        (ViewCommand("view", "inspect SNPE/QAIRT DLC models", "thirdparty.pparse.view.dlc:Dlc", "dlc",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "espdl": FormatCommands(
        "espdl", "inspect ESP-DL models",
        (ViewCommand("view", "inspect ESP-DL models", "thirdparty.pparse.view.espdl:Espdl", "espdl",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "kann": FormatCommands(
        "kann", "inspect Kalray KaNN graphs",
        (ViewCommand("view", "inspect Kalray KaNN graphs", "thirdparty.pparse.view.kann:Kann", "kann",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "dot": FormatCommands(
        "dot", "inspect Graphviz DOT graphs",
        (ViewCommand("view", "inspect Graphviz DOT graphs", "thirdparty.pparse.view.dot:Dot", "dot",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "lasagne": FormatCommands(
        "lasagne", "inspect pickled nolearn/Lasagne networks",
        (ViewCommand("view", "inspect pickled nolearn/Lasagne networks", "thirdparty.pparse.view.lasagne:Lasagne", "lasagne",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "transformers": FormatCommands(
        "transformers", "inspect Hugging Face Transformers model directories",
        (ViewCommand("view", "inspect Hugging Face Transformers model directories", "thirdparty.pparse.view.transformers:Transformers", "transformers",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "flax": FormatCommands(
        "flax", "inspect Flax msgpack, shard index and Orbax checkpoints",
        (ViewCommand("view", "inspect Flax msgpack, shard index and Orbax checkpoints", "thirdparty.pparse.view.flax:Flax", "flax",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "coreml": FormatCommands(
        "coreml", "inspect Apple Core ML models, packages and weight files",
        (ViewCommand("view", "inspect Apple Core ML models, packages and weight files", "thirdparty.pparse.view.coreml:CoreMl", "coreml",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "qnn": FormatCommands(
        "qnn", "inspect Qualcomm QNN graphs and context binaries",
        (ViewCommand("view", "inspect Qualcomm QNN graphs and context binaries", "thirdparty.pparse.view.qnn:Qnn", "qnn",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "openvino": FormatCommands(
        "openvino", "inspect OpenVINO IR",
        (ViewCommand("view", "inspect OpenVINO IR", "thirdparty.pparse.view.openvino:OpenVino", "openvino",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "barracuda": FormatCommands(
        "barracuda", "inspect Unity Barracuda .nn models",
        (ViewCommand("view", "inspect Unity Barracuda .nn models", "thirdparty.pparse.view.barracuda:Barracuda", "barracuda",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "espresso": FormatCommands(
        "espresso", "inspect Apple Espresso networks",
        (ViewCommand("view", "inspect Apple Espresso networks", "thirdparty.pparse.view.espresso:Espresso", "espresso",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "catboost": FormatCommands(
        "catboost", "inspect CatBoost .cbm models",
        (ViewCommand("view", "inspect CatBoost .cbm models", "thirdparty.pparse.view.catboost:CatBoost", "catboost",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "lightgbm": FormatCommands(
        "lightgbm", "inspect LightGBM text models",
        (ViewCommand("view", "inspect LightGBM text models", "thirdparty.pparse.view.lightgbm:LightGbm", "lightgbm",
                     locals=lambda obj: {name: getattr(obj, name) for name in ("tensors", "graph", "metadata") if hasattr(obj, name)}),)),
    "flux": FormatCommands("flux", "Flux command",
        (ViewCommand("view", "Inspect Flux BSON", "thirdparty.pparse.view.flux:Flux", "Flux",
                     locals=lambda obj: {"tensors": obj.tensors, "graph": obj.graph}),)),
    "hickle": FormatCommands("hickle", "Hickle command",
        (ViewCommand("view", "Inspect a Hickle dump", "thirdparty.pparse.view.hickle:Hickle", "Hickle",
                     locals=lambda obj: {"tensors": obj.tensors, "objects": obj.objects}),)),
    "rknn": FormatCommands("rknn", "RKNN command",
        (ViewCommand("view", "Inspect a Rockchip RKNN model", "thirdparty.pparse.view.rknn:Rknn", "RKNN"),)),
    "tosa": FormatCommands("tosa", "TOSA command",
        (ViewCommand("view", "Inspect a TOSA graph", "thirdparty.pparse.view.tosa:Tosa", "TOSA",
                     locals=lambda obj: {"tensors": obj.tensors, "graph": obj.graph}),)),
    "tvm": FormatCommands("tvm", "TVM command",
        (ViewCommand("view", "Inspect a TVM artifact", "thirdparty.pparse.view.tvm:Tvm", "TVM"),)),
    "mxnet": FormatCommands(
        "mxnet", "MXNet command",
        (ViewCommand("view", "Inspect an MXNet checkpoint", "thirdparty.pparse.view.mxnet:Mxnet", "MXNet"),),
    ),
    "nnr": FormatCommands("nnr", "MPEG NNR command",
        (ViewCommand("view", "Inspect an MPEG NNR bitstream", "thirdparty.pparse.view.nnr:NNR", "NNR"),)),
    "nnc": FormatCommands(
        "nnc", "Samsung NNC command",
        (ViewCommand("view", "Inspect a Samsung .nnc model", "thirdparty.pparse.view.nnc:NNC", "NNC"),),
    ),
    "litertlm": FormatCommands(
        "litertlm", "LiteRT-LM command",
        (ViewCommand("view", "Inspect a LiteRT-LM bundle", "thirdparty.pparse.view.litertlm:LiteRtLm", "LiteRT-LM"),),
    ),
    "jax-export": FormatCommands(
        "jax-export", "JAX Export command",
        (ViewCommand("view", "Inspect a JAX export", "thirdparty.pparse.view.jax_export:JaxExport", "JAX Export"),),
    ),
    "json": FormatCommands(
        "json",
        "json command",
        (ViewCommand("view", "json view command", "thirdparty.pparse.view.json:Json", "json", banner=None),),
    ),
    "7z": FormatCommands(
        "7z", "7z command", (ViewCommand("view", "7z view command", "thirdparty.pparse.view.sevenzip:SevenZip", "7z"),)
    ),
    "rar": FormatCommands(
        "rar", "rar command", (ViewCommand("view", "rar view command", "thirdparty.pparse.view.rar:Rar", "rar"),)
    ),
    "xz": FormatCommands(
        "xz", "xz command", (ViewCommand("view", "xz view command", "thirdparty.pparse.view.xz:Xz", "xz"),)
    ),
    "bzip2": FormatCommands(
        "bzip2", "bzip2 command", (ViewCommand("view", "bzip2 view command", "thirdparty.pparse.view.bzip2:Bzip2", "bzip2"),)
    ),
    "tar": FormatCommands(
        "tar", "tar command", (ViewCommand("view", "tar view command", "thirdparty.pparse.view.tar:Tar", "tar"),)
    ),
    "gzip": FormatCommands(
        "gzip",
        "gzip command",
        (ViewCommand("view", "gzip view command", "thirdparty.pparse.view.gzip:Gzip", "gzip"),),
    ),
    "zip": FormatCommands(
        "zip", "zip command", (ViewCommand("view", "zip view command", "thirdparty.pparse.view.zip:Zip", "zip"),)
    ),
    "bson": FormatCommands(
        "bson",
        "bson command",
        (
            ViewCommand(
                "view",
                "bson view command",
                "thirdparty.pparse.view.bson:Bson",
                "bson",
                locals=lambda obj: {"documents": obj.documents, "document": obj.document},
                hints=("Example:", "  list(obj.payloads())", "  obj.coverage()"),
            ),
        ),
    ),
    "protobuf-text": FormatCommands(
        "protobuf-text",
        "Protocol Buffers text format",
        (
            ViewCommand(
                "view",
                "Inspect protobuf text fields",
                "thirdparty.pparse.view.protobuf_text:ProtobufText",
                "protobuf text",
                hints=("  list(obj.fields('node'))", "  obj.to_python()"),
            ),
        ),
    ),
    "macho": FormatCommands(
        "macho",
        "Mach-O image command",
        (ViewCommand("view", "inspect Mach-O sections and symbols",
                     "thirdparty.pparse.view.macho:MachO", "Mach-O"),),
    ),
    "pe": FormatCommands(
        "pe",
        "Portable Executable image command",
        (ViewCommand("view", "inspect PE headers, sections and exports", "thirdparty.pparse.view.pe:Pe", "PE"),),
    ),
    "elf": FormatCommands(
        "elf",
        "ELF command",
        (
            ViewCommand(
                "view",
                "ELF byte ranges and symbols",
                "thirdparty.pparse.view.elf:Elf",
                "elf",
                locals=lambda obj: {"header": obj.header},
                hints=("  obj.sections(); obj.segments(); obj.coverage()", "  obj.symbol('__tvm_dev_mblob')"),
            ),
        ),
    ),
    "hdf5": FormatCommands(
        "hdf5",
        "hdf5 command",
        (
            ViewCommand(
                "view",
                "hdf5 view command",
                "thirdparty.pparse.view.hdf5:Hdf5",
                "hdf5",
                locals=lambda obj: {"superblock": obj.superblock, "root": obj.root},
                hints=(
                    "Example:",
                    "  [path for path, node in obj.walk()]",
                    "  obj.attrs('/'); list(obj.datasets()); obj.read('/path/to/dataset')",
                    "  obj.coverage(); obj.problems(); obj.unsupported()",
                ),
            ),
        ),
    ),
    "keras": FormatCommands(
        "keras",
        "Keras command",
        (
            ViewCommand(
                "view",
                "Keras layers, tensors, graph and provenance",
                "thirdparty.pparse.view.keras:Keras",
                "keras",
                locals=lambda obj: {"kind": obj.kind, "layout": obj.layout()},
                hints=(
                    "Example:",
                    "  obj.metadata(); [(t.name, t.get_type(), t.get_shape()) for t in obj.tensors()]",
                    "  obj.graph(); obj.check_graph(); obj.coverage(); obj.shards()",
                ),
            ),
        ),
    ),
    "java-serialization": FormatCommands(
        "java-serialization",
        "Java object stream command",
        (
            ViewCommand(
                "view",
                "inspect Java object stream records",
                "thirdparty.pparse.view.java_serialization:JavaSerialization",
                "java_serialization",
                args=((("--collection-profile",), {"action": "store_true", "help": "interpret verified JDK collection slots"}),),
                view_kwargs=("collection_profile",),
                hints=("  list(obj.roots())", "  list(obj.references())", "  obj.coverage()"),
            ),
        ),
    ),
    "weka": FormatCommands(
        "weka",
        "Weka model command",
        (
            ViewCommand(
                "view",
                "inspect Weka model classifier, header and numeric arrays",
                "thirdparty.pparse.view.weka:Weka",
                "java_serialization",
                hints=("  obj.metadata()", "  obj.classifier(); obj.header()", "  [t.name for t in obj.tensors()]", "  obj.coverage()"),
            ),
        ),
    ),
    "zarr": FormatCommands(
        "zarr",
        "Zarr command",
        (
            ViewCommand(
                "view",
                "inspect Zarr arrays and shards",
                "thirdparty.pparse.view.zarr:Zarr",
                "zarr",
                hints=("  obj.arrays", "  obj.array().chunk((0,))", "  obj.coverage()"),
            ),
        ),
    ),
    "gguf": FormatCommands(
        "gguf",
        "GGUF command",
        (
            ViewCommand(
                "view",
                "inspect GGUF metadata, tensors and regions",
                "thirdparty.pparse.view.gguf:Gguf",
                "gguf",
                hints=("  obj.metadata()", "  obj.tensor_names()", "  obj.regions()", "  obj.coverage()"),
            ),
        ),
    ),
    "dl4j": FormatCommands(
        "dl4j",
        "DL4J command",
        (
            ViewCommand(
                "view",
                "inspect a DL4J model zip: layers, ND4J arrays and parameter tensors",
                "thirdparty.pparse.view.dl4j:Dl4j",
                "dl4j",
                hints=("  obj.metadata()", "  obj.layers()", "  obj.arrays()", "  obj.tensor_names()", "  obj.regions()"),
            ),
        ),
    ),
    "darknet": FormatCommands(
        "darknet",
        "Darknet command",
        (
            ViewCommand(
                "view",
                "inspect Darknet weights laid out by a cfg",
                "thirdparty.pparse.view.darknet:Darknet",
                "darknet",
                args=((("--cfg",), {"default": None, "help": "network description (default: group member or <stem>.cfg)"}),),
                view_kwargs=("cfg",),
                hints=("  obj.header()", "  obj.layers()", "  obj.tensor_names()", "  obj.status()"),
            ),
            ViewCommand(
                "cfg",
                "inspect a Darknet cfg: sections, layout and graph",
                "thirdparty.pparse.view.darknet:DarknetCfg",
                "darknet cfg",
                hints=("  obj.sections()", "  obj.layout()", "  obj.expected_bytes()", "  obj.graph()"),
            ),
        ),
    ),
    "paddle": FormatCommands(
        "paddle",
        "PaddlePaddle command",
        (
            ViewCommand(
                "view",
                "inspect a Paddle program with its parameters (.pdmodel/.json + .pdiparams)",
                "thirdparty.pparse.view.paddle:PaddleModel",
                "paddle",
                hints=("  obj.program_format()", "  obj.mapping()", "  obj.tensor_names()", "  obj.status()", "  obj.info()"),
            ),
            ViewCommand(
                "tensors",
                "inspect a .pdiparams record stream (dtype, dims, offsets; names need the program)",
                "thirdparty.pparse.view.paddle:PaddleTensors",
                "paddle tensors",
                hints=("  obj.records()", "  obj.tensors()", "  obj.status()", "  obj.coverage()"),
            ),
            ViewCommand(
                "program",
                "inspect a Paddle ProgramDesc (.pdmodel, __model__)",
                "thirdparty.pparse.view.paddle:PaddleProgram",
                "paddle program",
                hints=("  obj.blocks()", "  obj.vars()", "  obj.ops()", "  obj.persistable()", "  obj.graph()"),
            ),
            ViewCommand(
                "lite",
                "inspect a Paddle Lite optimized model (.nb)",
                "thirdparty.pparse.view.paddle_lite:PaddleLite",
                "paddle lite",
                hints=("  obj.header()", "  obj.records()", "  obj.tensors()", "  obj.graph()", "  obj.metadata()", "  obj.coverage()"),
            ),
        ),
    ),
    "ocdbt": FormatCommands(
        "ocdbt",
        "TensorStore OCDBT command",
        (
            ViewCommand(
                "view",
                "inspect OCDBT generations and values",
                "thirdparty.pparse.view.tensorstore_ocdbt:Ocdbt",
                "tensorstore_ocdbt",
                hints=("  obj.versions()", "  obj.snapshot()", "  obj.coverage()"),
            ),
        ),
    ),
    "tf-table": FormatCommands(
        "tf-table",
        "sorted-string table command",
        (
            ViewCommand(
                "view",
                "inspect a sorted-string table",
                "thirdparty.pparse.view.tf_table:TfTable",
                "tf_table",
                hints=("  list(obj.entries())", "  obj.checkpoint()", "  obj.coverage()"),
            ),
        ),
    ),
    "tfrecord": FormatCommands(
        "tfrecord",
        "TFRecord command",
        (
            ViewCommand(
                "view",
                "inspect TFRecord framing",
                "thirdparty.pparse.view.tfrecord:TfRecord",
                "tfrecord",
                locals=lambda obj: {"records": obj.records},
                hints=("  obj.coverage()", "  obj.payload(0)", "  obj.graphs()"),
            ),
        ),
    ),
    "ubjson": FormatCommands(
        "ubjson",
        "ubjson command",
        (
            ViewCommand(
                "view",
                "ubjson view command",
                "thirdparty.pparse.view.ubjson:Ubjson",
                "ubjson",
                locals=lambda obj: {"values": obj.values, "document": obj.document},
                hints=("Example:", "  list(obj.typed_arrays())", "  obj.coverage()"),
            ),
        ),
    ),
    "flexbuffers": FormatCommands(
        "flexbuffers",
        "flexbuffers command",
        (
            ViewCommand(
                "view",
                "flexbuffers view command",
                "thirdparty.pparse.view.flexbuffers:Flexbuffers",
                "flexbuffers",
                locals=lambda obj: {"document": obj.document},
                hints=("Example:", "  obj.to_python(load=True)", "  obj.coverage()"),
            ),
        ),
    ),
    "msgpack": FormatCommands(
        "msgpack",
        "msgpack command",
        (
            ViewCommand(
                "view",
                "msgpack view command",
                "thirdparty.pparse.view.msgpack:Msgpack",
                "msgpack",
                locals=lambda obj: {"objects": obj.objects, "document": obj.document},
                hints=("Example:", "  list(obj.payloads())", "  obj.coverage()"),
            ),
        ),
    ),
    "pickle": FormatCommands(
        "pickle",
        "pickle command",
        (
            ViewCommand(
                "view",
                "pickle parse command",
                "thirdparty.pparse.view.pickle:Pickle",
                "pickle",
                locals=lambda obj: {"history": obj.root_node().value[0].ctx().history},
            ),
        ),
    ),
    "xml": FormatCommands(
        "xml",
        "xml command",
        (
            ViewCommand(
                "view",
                "xml view command",
                "thirdparty.pparse.view.xml:Xml",
                "xml",
                locals=lambda obj: {"et": obj.as_etree()},
            ),
        ),
    ),
    "om": FormatCommands(
        "om",
        "om command",
        (
            ViewCommand(
                "view",
                "om view command",
                "thirdparty.pparse.view.om:Om",
                "om",
                banner="Parsing {label} from: {path}",
                locals=lambda obj: {"header": obj.root_node(), "om": obj, **{n: getattr(obj, n) for n in ("tensors", "graph", "metadata", "regions")}},
                hints=("Example:", "  print(header.dumps())", "  print(metadata())", "  print(len(graph()['nodes']))"),
            ),
        ),
    ),
    "cuda-fatbin": FormatCommands(
        "cuda-fatbin",
        "CUDA fatbinary command",
        (
            ViewCommand("view", "inspect CUDA fatbinary image ranges",
                        "thirdparty.pparse.view.cuda_fatbin:CudaFatbin", "CUDA fatbinary"),
        ),
    ),
    "tensorrt": FormatCommands(
        "tensorrt",
        "TensorRT plan commands",
        (
            ViewCommand(
                "view",
                "inspect TensorRT plan headers and ranges",
                "thirdparty.pparse.view.tensorrt:TensorRT",
                "tensorrt",
                locals=lambda obj: {"metadata": obj.metadata, "regions": list(obj.regions())},
            ),
            ViewCommand(
                "payload",
                "inspect compiled NGNE metadata, plan layers and embedded CUDA bundles",
                "thirdparty.pparse.view.tensorrt:TensorRTPayload",
                "tensorrt payload",
            ),
        ),
    ),
    "onnx": FormatCommands(
        "onnx",
        "onnx command",
        (ViewCommand("view", "onnx parse command", "thirdparty.pparse.view.onnx:Onnx", "onnx"),),
    ),
    "tflite": FormatCommands(
        "tflite",
        "tflite command",
        (
            ViewCommand(
                "view",
                "tflite view command",
                "thirdparty.pparse.view.tflite:TFLite",
                "tflite",
                locals=lambda obj: {"tflite": obj.root_node().value},
            ),
        ),
    ),
    "mlir": FormatCommands(
        "mlir",
        "MLIR bytecode command",
        (
            ViewCommand(
                "view",
                "inspect MLIR bytecode sections, tensors and IR",
                "thirdparty.pparse.view.mlir:Mlir",
                "mlir",
                locals=lambda obj: {"sections": obj.sections()},
                hints=("  obj.tensor_names()", "  obj.graph()", "  obj.metadata()", "  obj.coverage()"),
            ),
        ),
    ),
    "mnn": FormatCommands(
        "mnn",
        "mnn command",
        (
            ViewCommand(
                "view",
                "mnn view command",
                "thirdparty.pparse.view.mnn:MNN",
                "mnn",
                locals=lambda obj: {"mnn": obj.root_node().value},
            ),
        ),
    ),
    "flatbuffers": FormatCommands(
        "flatbuffers",
        "flatbuffers command",
        (
            ViewCommand(
                "view",
                "flatbuffers view command",
                "thirdparty.pparse.view.flatbuffers:Flatbuffers",
                "flatbuffers",
                args=((("--offset",), {"type": int, "default": 0}), (("json_schema_path",), {})),
                open_args=("json_schema_path",),
            ),
        ),
    ),
    "protobuf": FormatCommands(
        "protobuf",
        "protobuf command",
        (
            ViewCommand(
                "view",
                "protobuf parse command",
                "thirdparty.pparse.view.protobuf:Parser",
                "protobuf",
                args=((("pbpath",), {}), (("msgtype",), {})),
                open_args=("pbpath", "msgtype"),
                hints=(
                    "Example:",
                    "  root.value['graph'].value['initializer'][4].value",
                    "Pattern:",
                    "  root.value[_field1_].value[_field2_].value[_field3_].value ...",
                ),
            ),
        ),
    ),
    "acuity": FormatCommands(
        "acuity", "inspect Acuity graph descriptions",
        (ViewCommand("view", "inspect Acuity graph descriptions", "thirdparty.pparse.view.acuity:Acuity", "acuity"),),
    ),
    "armnn": FormatCommands(
        "armnn", "inspect Arm NN serialized graphs",
        (ViewCommand("view", "inspect Arm NN serialized graphs", "thirdparty.pparse.view.armnn:Armnn", "armnn"),),
    ),
    "executorch": FormatCommands(
        "executorch", "inspect ExecuTorch programs",
        (ViewCommand("view", "inspect ExecuTorch programs", "thirdparty.pparse.view.executorch:ExecuTorch", "executorch"),),
    ),
    "caffe": FormatCommands(
        "caffe", "inspect Caffe NetParameter models",
        (ViewCommand("view", "inspect Caffe NetParameter models", "thirdparty.pparse.view.caffe:Caffe", "caffe"),),
    ),
    "caffe2": FormatCommands(
        "caffe2", "inspect Caffe2 NetDef models",
        (ViewCommand("view", "inspect Caffe2 NetDef models", "thirdparty.pparse.view.caffe2:Caffe2", "caffe2"),),
    ),
    "xmodel": FormatCommands(
        "xmodel", "inspect Xilinx XIR model graphs",
        (ViewCommand("view", "inspect Xilinx XIR model graphs", "thirdparty.pparse.view.xmodel:XModel", "xmodel"),),
    ),
    "hailo": FormatCommands(
        "hailo", "inspect Hailo HEF, HN, HAR and manifests",
        (ViewCommand("view", "inspect Hailo HEF, HN, HAR and manifests", "thirdparty.pparse.view.hailo:Hailo", "hailo"),),
    ),
    "onednn": FormatCommands(
        "onednn", "inspect oneDNN Graph API dumps",
        (ViewCommand("view", "inspect oneDNN Graph API dumps", "thirdparty.pparse.view.onednn:OneDnn", "onednn"),),
    ),
    "nnef": FormatCommands(
        "nnef", "inspect NNEF graphs, quantization and tensors",
        (ViewCommand("view", "inspect NNEF graphs, quantization and tensors", "thirdparty.pparse.view.nnef:Nnef", "nnef"),),
    ),
    "sentencepiece": FormatCommands(
        "sentencepiece",
        "inspect SentencePiece .model tokenizer files",
        (
            ViewCommand(
                "view",
                "parse a SentencePiece model",
                "thirdparty.pparse.view.sentencepiece:SentencePiece",
                "sentencepiece",
            ),
            ViewCommand(
                "lite",
                "parse a SentencePiece Lite .spm.fb model",
                "thirdparty.pparse.view.sentencepiece_lite:SentencePieceLite",
                "SentencePiece Lite",
            ),
        ),
    ),
    "bigdl": FormatCommands(
        "bigdl",
        "inspect native BigDL models and weight files",
        (
            ViewCommand("view", "parse a BigDL model", "thirdparty.pparse.view.bigdl:BigDL", "BigDL model"),
            ViewCommand("weights", "parse companion weights", "thirdparty.pparse.view.bigdl:BigDLWeights", "BigDL weights"),
        ),
    ),
    "nnabla": FormatCommands(
        "nnabla", "inspect NNabla NNP, NNTXT and NNB",
        (
            ViewCommand(
                "view", "inspect NNabla model data", "thirdparty.pparse.view.nnabla:Nnabla", "NNabla",
                hints=("  obj.graphs()", "  list(obj.tensors())", "  obj.metadata()"),
            ),
        ),
    ),
    "mlnet": FormatCommands(
        "mlnet", "inspect ML.NET model archives, components, and schemas",
        (
            ViewCommand(
                "view", "inspect ML.NET model data", "thirdparty.pparse.view.mlnet:Mlnet", "ML.NET",
                hints=("  obj.graph()", "  list(obj.tensors())", "  obj.metadata()"),
            ),
        ),
    ),
    "numpy": FormatCommands(
        "numpy",
        "inspect NumPy arrays and archives",
        (
            ViewCommand(
                "view", "inspect NPY or NPZ", "thirdparty.pparse.view.numpy:Numpy", "NumPy",
                hints=("  obj.tensor().as_numpy()", "  obj.array_names()", "  obj.tensor('weight').as_numpy()"),
            ),
        ),
    ),
    "safetensors": FormatCommands(
        "safetensors",
        "safetensors command",
        (
            ViewCommand(
                "view",
                "safetensors view command",
                "thirdparty.pparse.view.safetensors:SafeTensors",
                "safetensors",
                banner=None,
            ),
            ViewCommand(
                "index",
                "safetensors index view command",
                "thirdparty.pparse.view.safetensors:SafeTensorsIndex",
                "safetensors index",
                banner=None,
            ),
        ),
    ),
    "pytorch": FormatCommands(
        "pytorch",
        "pytorch command",
        (
            ViewCommand(
                "view",
                "pytorch view command",
                "thirdparty.pparse.view.pytorch:PyTorch",
                "pytorch",
                args=((("--force_traverse",), {"action": "store_true", "default": False}),),
                view_kwargs=("force_traverse",),
                locals=lambda obj: {"pt": obj.root_node()._value, **{n: getattr(obj, n) for n in ("tensors", "modules", "graph", "metadata")}},
            ),
        ),
    ),
}


def _load_view_class(spec: str) -> Any:
    module_name, _, cls_name = spec.partition(":")
    return getattr(importlib.import_module(module_name), cls_name)


def add_view_command(format_subparsers: Any, cmd: ViewCommand) -> Any:
    """Add one generated view command to a format's subparsers."""
    from thirdparty.pparse.cli.xmlstate import add_dump_indent_arg, add_save_xml_args

    parser = format_subparsers.add_parser(cmd.name, help=cmd.help)
    parser.add_argument("--print", action="store_true", help="print to stdout")
    add_dump_indent_arg(parser)
    for flags, kwargs in cmd.args:
        parser.add_argument(*flags, **kwargs)
    parser.add_argument("path", help="file path or http(s) URL")
    add_save_xml_args(parser)
    parser.set_defaults(func=lambda args, _cmd=cmd: run_view(_cmd, args))
    return parser


def register_format(subparsers: Any, command: str) -> Any:
    """Register ``command`` and its generated view commands; return its subparsers for extra commands."""
    fmt = VIEWS[command]
    format_parser = subparsers.add_parser(fmt.command, help=fmt.help)
    format_subparsers = format_parser.add_subparsers(dest=f"{fmt.command}_command", required=True)
    for cmd in fmt.views:
        add_view_command(format_subparsers, cmd)
    return format_subparsers


def view_command(command: str, name: str = "view") -> ViewCommand:
    """Look up a ``ViewCommand`` (for the per-format compatibility wrappers)."""
    return next(v for v in VIEWS[command].views if v.name == name)


def run_view(cmd: ViewCommand, args: Any) -> Any:
    """Run a generated view command; return the view object (or ``None`` if it could not be created)."""
    from thirdparty.pparse.cli.xmlstate import dump_indent_from_args, save_xml_from_args
    from thirdparty.pparse.utils import activate_logging

    activate_logging(args)

    if cmd.banner is None:
        log.info(f"Parsing {cmd.label} from: {args.path}")
    else:
        print(cmd.banner.format(label=cmd.label, path=args.path))

    obj = None
    try:
        view_cls = _load_view_class(cmd.view)
        obj = view_cls(**{name: getattr(args, name) for name in cmd.view_kwargs})
        extra = [getattr(args, name) for name in cmd.open_args]
        if args.path.startswith(("http://", "https://")):
            if extra:
                raise ValueError(f"pparse {cmd.label} {cmd.name} does not support URLs")
            obj.open_url(args.path)
        else:
            obj.open_fpath(args.path, *extra)
        obj.print_errors()
        save_xml_from_args(args, obj)
        if getattr(args, "print", False):
            with dump_indent_from_args(args):
                obj.root_node().dump()
    except Exception as e:
        print(e)
        traceback.print_exc()

    if getattr(args, "breakpoint", False):
        names: Dict[str, Any] = {"obj": obj}
        if obj is not None:
            try:
                names["root"] = obj.root_node()
                if cmd.locals is not None:
                    names.update(cmd.locals(obj))
            except Exception as e:  # convenience names only; keep going into pdb
                print(f"(convenience locals unavailable: {e})")
        print(f"Locals: {list(names)}")
        for line in cmd.hints:
            print(line)
        _enter_pdb(names)
    return obj


def _enter_pdb(names: Dict[str, Any]) -> None:
    """``breakpoint()`` in a frame where ``names`` (obj, root, ...) are variables."""
    exec("breakpoint()", {"__builtins__": __builtins__, **names})


__all__: List[str] = ["ViewCommand", "FormatCommands", "VIEWS", "register_format", "run_view", "view_command"]
