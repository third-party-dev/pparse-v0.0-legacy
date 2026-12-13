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
                banner="Parsing {label} header from: {path}",
                locals=lambda obj: {"header": obj.root_node()},
                hints=("Example:", "  print(header.dumps())", "  print(modeldef.dumps())"),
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
                locals=lambda obj: {"pt": obj.root_node()._value, "zip": obj.root_node()._value["zip"]._value},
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
