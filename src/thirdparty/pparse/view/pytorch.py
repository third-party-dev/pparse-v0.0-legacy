#!/usr/bin/env python3
"""PyTorch view: tensors, module tree, graph, metadata and file map of every PyTorch container.

Layouts and evidence: ``docs/formats/FORMAT-pytorch.md``. ``kind()`` says which container it is: ``checkpoint``,
``torchscript``, ``mobile``, ``package``, ``export`` (zip files), ``legacy`` (before PyTorch 1.6) or
``mobile-flatbuffer`` (``PTMF``, read with the flatbuffers parser). Nothing in a file is imported or executed.
"""

from __future__ import annotations

import json
import logging
import struct
from typing import Any, Dict, List, Optional, Tuple

import numpy

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import PYTORCH_MOBILE_OPTIONS
from thirdparty.pparse.lazy.pytorch.meta import DTYPES, MOBILE_IDENTIFIER, SCALAR_TYPES_BY_ID
from thirdparty.pparse.lib.derive import SourceWindow, source_window
from thirdparty.pparse.view import fbs
from thirdparty.pparse.view.base import View

MAX_TEXT = 1 << 20
MAX_PROGRAM = 256 << 20
# c10::QScheme
QSCHEMES = ("per_tensor_affine", "per_channel_affine", "per_tensor_symmetric", "per_channel_symmetric", "per_channel_affine_float_qparams")
# torch/csrc/jit/runtime/instruction.h, in enum order
INSTRUCTIONS = (
    "OP OPN LOAD MOVE STOREN STORE DROP DROPR LOADC JF JMP LOOP RET WAIT CALL GUARD TYPECHECK FAIL_GUARD PROFILE_OP TAIL_CALL "
    "INTERFACE_CALL GET_ATTR SET_ATTR LIST_UNPACK TUPLE_CONSTRUCT NAMED_TUPLE_CONSTRUCT LIST_CONSTRUCT DICT_CONSTRUCT CREATE_OBJECT "
    "ISINSTANCE TUPLE_SLICE TUPLE_INDEX RAISE_EXCEPTION DICT_INDEX UNCHECKED_CAST __IS__ UN_INITIALIZED __ISNOT__ FORMAT DEVICE DTYPE "
    "DIM __NOT__ TO_LIST NUM_TO_TENSOR IS_CUDA FORK WARN ENTER EXIT AWAITABLE"
).split()


class Tensor(pparse.Tensor):
    """One tensor: a strided window on a storage that other tensors may share."""

    def __init__(self, name: str, tensor_node: Any, big_endian: bool = False) -> None:
        self._name: str = name
        self._tensor: Any = tensor_node
        self._big_endian = big_endian

    def _field(self, key: str, default: Any = None) -> Any:
        value = self._tensor.value if isinstance(self._tensor, pparse.Node) else self._tensor
        return value.get(key, default)

    @property
    def name(self) -> str:
        return self._name

    # Return (safetensors equivalent) type
    def get_type(self) -> str:
        return self._field("type")

    # Return (safetensors equivalent) shape
    def get_shape(self) -> List[int]:
        return list(self._field("shape"))

    @property
    def nbytes(self) -> int:
        """Bytes of the elements in row-major order (not of the storage)."""
        return self._field("nbytes")

    def as_dict(self) -> Dict[str, Any]:
        """The tensor's description without its data or its pickle nodes."""
        value = self._tensor.value if isinstance(self._tensor, pparse.Node) else self._tensor
        return {key: item for key, item in value.items() if key not in ("reduce_call", "data")}

    def get_data_bytes(self) -> bytes:
        """The elements in row-major order, in the file's byte order (a lazy ``conj``/``neg`` flag is not applied)."""
        shape, stride, size = self.get_shape(), self._field("stride"), self._field("itemsize")
        if self._field("elem_count") == 0:
            return b""
        data = self._field("data")
        if data is None:
            raise ValueError(f"{self._name}: the file does not hold this tensor's data")
        start = self._field("storage_offset") * size
        length = (sum((dim - 1) * step for dim, step in zip(shape, stride)) + 1) * size
        raw = _read_range(data, start, length)
        if len(raw) != length:
            raise pparse.UnsupportedFormatException(f"{self._name}: bytes {start}+{length} lie outside its storage")
        if length == self.nbytes and _contiguous(shape, stride):
            return raw
        pparse.memory.admit(self.nbytes, "tensor")
        if self.nbytes > max(1 << 30, 64 * length):  # an expanded view can be any size
            raise pparse.UnsupportedFormatException(f"{self._name}: expands {length} stored bytes to {self.nbytes}")
        cells = numpy.frombuffer(raw, dtype=f"V{size}")
        return numpy.lib.stride_tricks.as_strided(cells, shape, [step * size for step in stride], writeable=False).tobytes()

    # Return raw data as python array of dtype
    def as_array(self) -> Any:
        buffer = self.get_data_bytes()
        code = pparse.Tensor.STTYPE_STRUCT[self.get_type()]
        return struct.unpack(f"{'>' if self._big_endian else '<'}{len(buffer) // struct.calcsize('<' + code)}{code}", buffer)

    # Return raw data as numpy array of dtype
    def as_numpy(self) -> Any:
        dtype = numpy.dtype(pparse.Tensor.STTYPE_NP_MAP[self.get_type()]).newbyteorder(">" if self._big_endian else "<")
        array = numpy.frombuffer(self.get_data_bytes(), dtype=dtype).reshape(self.get_shape())
        if self._field("conj"):
            array = array.conj()
        return -array if self._field("neg") else array


def _contiguous(shape: List[int], stride: List[int]) -> bool:
    expected = 1
    for size, step in zip(reversed(shape), reversed(stride)):
        if size != 1 and step != expected:
            return False
        expected *= size
    return True


def _read_range(node: Any, start: int, length: int) -> bytes:
    """Part of a storage node's bytes. An unloaded node stays unloaded: only the range is read."""
    if isinstance(node, tuple):  # (window, offset, size) of a FlatBuffers byte vector
        window, offset, size = node
        return window.read(window.start + offset + start, min(length, max(0, size - start)))
    if node.is_loaded():
        return bytes(node.value.getbuffer()[start : start + length])
    reader = node.ctx().reader().dup()
    origin = reader.start()
    if start + length > reader.length():
        return b""
    reader.seek(origin + start)
    return bytes(reader.read(length))


class PyTorch(View):
    """PyTorch files: ``torch.save``, TorchScript, PyTorch Mobile, ``torch.package`` and ``torch.export``."""

    PARSER_MODULE = "thirdparty.pparse.lazy.pytorch"
    RESULT_KEY = "pt"
    DEFAULT_NAME = "unnamed.pt"


    def __init__(
        self, extraction: Optional[pparse.BytesExtraction] = None, force_traverse: bool = False, tolerant: bool = True
    ) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self._forced_traversal: bool = force_traverse
        self._mobile: Optional[Dict[str, Any]] = None


    def from_data(self, data: Any, fname: Optional[str] = None, recursion: Any = None) -> Any:
        self._mobile = None
        flat = bytes(data.open().peek(8)[4:8]) == MOBILE_IDENTIFIER
        self.PARSER_MODULE = "thirdparty.pparse.lazy.flatbuffers" if flat else type(self).PARSER_MODULE
        self.RESULT_KEY = "flatbuffers" if flat else type(self).RESULT_KEY
        return super().from_data(data, fname=fname, recursion=recursion)


    def parser_options(self, fname: str) -> Dict[str, Any]:
        return dict(PYTORCH_MOBILE_OPTIONS) if self.RESULT_KEY == "flatbuffers" else {}


    # ----- containers -----
    def _root(self) -> Dict[str, Any]:
        return self.root_node().value


    def kind(self) -> Optional[str]:
        return "mobile-flatbuffer" if self.RESULT_KEY == "flatbuffers" else self._root().get("kind")


    def _roots(self) -> List[Dict[str, Any]]:
        """This file's result and those of the ``torch.save`` files a ``.pt2`` nests."""
        root = self._root()
        return [root, *(node.value for node in root.get("nested", {}).values())]


    def problems(self) -> List[str]:
        """What the parse left out, and why."""
        return [problem for root in self._roots() for problem in root.get("problems", [])]


    def _members(self) -> Dict[str, Any]:
        return self._root().get("by_fname", {})


    def member(self, name: str, limit: int = MAX_TEXT) -> Optional[bytes]:
        """A small member of the zip by its full name; ``None`` when absent."""
        from thirdparty.pparse.lazy.pytorch.state import member_bytes

        entry = self._members().get(name)
        return None if entry is None else member_bytes(self._root()["zip"].ctx().parser(), entry, limit)


    def _archive_root(self) -> str:
        return self._root().get("layout", {}).get("root", "")


    # ----- tensors -----
    def _table(self) -> Dict[str, Any]:
        if self.RESULT_KEY == "flatbuffers":
            return self._flat()["tensors"]
        tables = [root.get("tensors", {}) for root in self._roots()]
        return tables[0] if len(tables) == 1 else {name: node for table in tables for name, node in table.items()}


    def tensor_names(self) -> List[str]:
        return list(self._table())


    def tensor(self, name: str) -> Tensor:
        table = self._table()
        if name not in table:
            raise KeyError("Tensor name not found.")
        return Tensor(name, table[name], self.byteorder() == "big")


    def tensors(self) -> List[Tensor]:
        big = self.byteorder() == "big"
        return [Tensor(name, node, big) for name, node in self._table().items()]


    def storages(self) -> Dict[str, Dict[str, Any]]:
        """Every storage and the tensors that use it. Two users mean shared memory (tied weights or views)."""
        if self.RESULT_KEY == "flatbuffers":
            return self._flat()["storages"]
        return {key: {k: v for k, v in record.items() if k != "data"} for root in self._roots() for key, record in root.get("storages", {}).items()}


    def aliases(self) -> Dict[str, str]:
        """Second paths to a container already listed under its first path."""
        return {path: first for root in self._roots() for path, first in root.get("aliases", {}).items()}


    def byteorder(self) -> str:
        if self.kind() == "legacy":
            return "big" if self._root().get("system", {}).get("little_endian") is False else "little"
        return "big" if self.member(self._archive_root() + "byteorder") == b"big" else "little"


    # ----- modules -----
    def _objects(self) -> List[Tuple[str, Any]]:
        """``(prefix, unpickled object)`` of the file's object pickles."""
        root = self._root()
        if root.get("kind") == "legacy":
            streams = root["pkl"].value
            return [("", streams[3].value[0])] if len(streams) > 3 and streams[3].value else []
        pickles = root.get("layout", {}).get("pickles", {})
        return [(prefix, root["pickles"][name].value[0].value[0]) for name, prefix in pickles.items()
                if prefix not in ("CONSTANTS", "bytecode") and root["pickles"][name].value and root["pickles"][name].value[0].value]


    def modules(self) -> List[Dict[str, Any]]:
        """The ``nn.Module`` tree of a pickled or scripted model: path, class, tensor names, plain attributes."""
        from thirdparty.pparse.lazy.pytorch.walk import find_modules

        if self.RESULT_KEY == "flatbuffers":
            return self._flat()["modules"]
        return [module for prefix, value in self._objects() for module in find_modules(value, prefix)]


    def sources(self) -> Dict[str, str]:
        """Source text in the file: TorchScript or packaged ``.py`` members, or the classes a legacy file embeds."""
        if self.RESULT_KEY == "flatbuffers":
            return {fbs.get(item, "name", ""): fbs.get(item, "content", "") for item in fbs.items(fbs.root_table(self), "jit_sources")}
        found = {}
        for name in self._members():
            if name.endswith(".py"):
                found[name] = (self.member(name, 16 * MAX_TEXT) or b"").decode("utf-8", "replace")
        if self.kind() == "legacy":
            from thirdparty.pparse.lazy.pytorch.walk import dotted, find_modules, text

            for _, value in self._objects():
                for module in find_modules(value, keep_class=True):
                    arg = module["class_ref"]
                    if arg is not None and len(arg) >= 4 and isinstance(arg[3], (str, bytes)):
                        found[dotted(arg[1])] = text(arg[3])
        return found


    # ----- graph -----
    def graph(self, method: str = "forward") -> Dict[str, Any]:
        """Operators and edges (``producer -> tensor -> consumer``).

        TorchScript and mobile zips: from the ``code/`` source. ``torch.export``: from its JSON program.
        ``PTMF``: the operators of each method in program order, without edges. A plain checkpoint or eager module
        holds no graph (its ``forward`` is Python code outside the file): the lists are empty and ``errors`` says so.
        """
        kind = self.kind()
        if kind in ("torchscript", "mobile"):
            return self._script_graph(method)
        if kind == "export":
            return self._export_graph()
        if kind == "mobile-flatbuffer":
            return self._flat_graph()
        return dict(nodes=[], edges=[], inputs=[], outputs=[], errors=["this kind of file holds no graph"])


    def _script_graph(self, method: str) -> Dict[str, Any]:
        from thirdparty.pparse.lazy.pickle.node import CallNode
        from thirdparty.pparse.view.torchscript import Module, TorchScriptGraph, Value

        objects = self._objects()
        if not objects or not isinstance(objects[0][1], CallNode):
            return dict(nodes=[], edges=[], inputs=[], outputs=[], errors=["data.pkl holds no module"])
        code = self._archive_root() + "code/"
        sources = {name[len(code) : -3].replace("/", "."): text for name, text in self.sources().items() if name.startswith(code)}
        known = self._table()

        def wrap(path: str, item: Any) -> Any:
            if isinstance(item, CallNode):
                if path in known:
                    return Value(path)
                kind = f"{item.module}.{item.function}"
                return Module(path, kind, item.state if isinstance(item.state, dict) else {})
            return item if isinstance(item, (bool, int, float, str)) else None

        def submodule(owner: Any, name: str) -> Any:
            return wrap(f"{owner.path}.{name}".lstrip("."), owner.state.get(name))

        return TorchScriptGraph(sources, submodule).build(wrap("", objects[0][1]) or Module("", "", {}), method)


    def program(self) -> Dict[str, Any]:
        """The JSON program of a ``torch.export`` archive."""
        root = self._archive_root()
        names = [name for name in self._members() if name.startswith(root + "models/") and name.endswith(".json")]
        name = names[0] if names else root + "serialized_exported_program.json"
        try:
            document = json.loads(self.member(name, MAX_PROGRAM) or b"{}")
        except (ValueError, RecursionError) as error:
            raise pparse.UnsupportedFormatException(f"{name}: {error}") from error
        return document if isinstance(document, dict) else {}


    def _export_graph(self) -> Dict[str, Any]:
        nodes: List[Dict[str, Any]] = []
        errors: List[str] = []
        names: Dict[str, str] = {}
        try:
            module = self.program()["graph_module"]
            for spec in module["signature"]["input_specs"]:
                for kind, key in (("parameter", "parameter_name"), ("buffer", "buffer_name"), ("tensor_constant", "tensor_constant_name")):
                    if kind in spec:
                        names[spec[kind]["arg"]["name"]] = spec[kind][key]
            _export_nodes(module["graph"], nodes, names, None, None)
            inputs = [name for item in module["graph"]["inputs"] for name in _argument_names(item, names) if name not in names.values()]
            outputs = [name for item in module["graph"]["outputs"] for name in _argument_names(item, names)]
        except (KeyError, TypeError, AttributeError, IndexError, RecursionError, pparse.UnsupportedFormatException) as error:
            errors.append(f"{type(error).__name__}: {error}")
            inputs = outputs = []
        producers = {name: node["index"] for node in nodes for name in node["outputs"]}
        edges = [dict(producer=producers[name], tensor=name, consumer=node["index"]) for node in nodes for name in node["inputs"] if name in producers]
        return dict(nodes=nodes, edges=edges, inputs=inputs, outputs=outputs, errors=errors)


    # ----- PyTorch Mobile FlatBuffers -----
    def _flat(self) -> Dict[str, Any]:
        """Tensors, storages and module objects of a ``PTMF`` module, named by their path from ``state_obj``."""
        if self._mobile is not None:
            return self._mobile
        table = fbs.root_table(self)
        window = SourceWindow(self._extraction)
        values = fbs.get(table, "ivalues", [])
        types = fbs.items(table, "object_types")
        storages: Dict[str, Dict[str, Any]] = {}
        for index, entry in enumerate(fbs.get(table, "storage_data", [])):
            offset, size = fbs.vector_span(window, entry, 0)
            storages[str(index)] = dict(key=str(index), offset=offset, nbytes=size, stored_nbytes=size, users=[])
        tensors: Dict[str, Any] = {}
        modules: List[Dict[str, Any]] = []
        problems: List[str] = []
        roots = [("", fbs.get(table, "state_obj", 0))] + [
            (f"CONSTANTS.c{i}", index) for i, index in enumerate(fbs.get(table, "jit_constants", []) or [])
        ]
        stack = list(reversed(roots))
        seen = set()
        while stack:
            path, index = stack.pop()
            if not isinstance(index, int) or not 0 <= index < len(values):
                problems.append(f"{path}: value {index} does not exist")
                continue
            value = fbs.unwrap(values[index])
            node = value.get("val_type") if isinstance(value, dict) else None
            kind, body = fbs.union_type(node) if node is not None else "", fbs.unwrap(node)
            if kind == "TensorMetadata":
                found = self._flat_tensor(path, body, storages, window)
                if found is not None:
                    tensors[path or "tensor"] = found
                else:
                    problems.append(f"{path}: tensor metadata does not fit the file")
                continue
            if index in seen or not isinstance(body, dict):
                continue
            seen.add(index)
            following: List[Tuple[str, int]] = []
            if kind == "Object":
                position = fbs.get(body, "type_index", 0)
                described = types[position] if 0 <= position < len(types) else {}
                attributes = [fbs.unwrap(name) for name in fbs.get(described, "attr_names", [])]
                modules.append(dict(path=path, type=fbs.get(described, "type_name", ""), attributes=attributes))
                following = list(zip(attributes, fbs.get(body, "attrs", [])))
                if not fbs.get(body, "attrs", []) and fbs.get(body, "state", 0):
                    following = [("state", fbs.get(body, "state", 0))]
            elif kind in ("List", "Tuple"):
                following = [(str(i), item) for i, item in enumerate(fbs.get(body, "items", []))]
            elif kind == "Dict":
                following = [(str(i), item) for i, item in enumerate(fbs.get(body, "values", []))]
            stack.extend(reversed([(f"{path}.{name}".lstrip("."), item) for name, item in following]))
        self._mobile = dict(tensors=tensors, storages=storages, modules=modules, problems=problems)
        return self._mobile


    @staticmethod
    def _flat_tensor(path: str, body: Dict[str, Any], storages: Dict[str, Dict[str, Any]], window: Any) -> Optional[Dict[str, Any]]:
        storage = storages.get(str(fbs.get(body, "storage_location_index", 0)))
        dtype = SCALAR_TYPES_BY_ID.get(fbs.get(body, "scalar_type", 0))
        shape, stride = list(fbs.get(body, "sizes", [])), list(fbs.get(body, "strides", []))
        offset = fbs.get(body, "storage_offset", 0)
        if storage is None or dtype is None or len(shape) != len(stride) or any(n < 0 for n in (*shape, *stride, offset)):
            return None
        count = 1
        for size in shape:
            count *= size
        name, itemsize = DTYPES[dtype]
        storage["users"].append(path)
        found = dict(name=path, type=name, torch_dtype=dtype, shape=shape, elem_count=count, nbytes=count * itemsize, itemsize=itemsize,
                     stride=stride, storage_offset=offset, data_key=storage["key"], storage=storage["key"],
                     requires_grad=bool(fbs.get(body, "requires_grad", False)), data=(window, storage["offset"], storage["nbytes"]))
        schema = fbs.get(body, "quantized_schema")
        if isinstance(schema, dict):
            code = fbs.get(schema, "qscheme", 0)
            found["quantization"] = dict(scheme=QSCHEMES[code] if 0 <= code < len(QSCHEMES) else str(code), scale=fbs.get(schema, "scale", 0.0),
                                         zero_point=fbs.get(schema, "zero_point", 0), axis=fbs.get(schema, "axis", 0))
        return found


    def functions(self) -> List[Dict[str, Any]]:
        """The bytecode functions of a ``PTMF`` module: name, operators, ``(opcode, X, N)`` instructions."""
        table = fbs.root_table(self)
        values = fbs.get(table, "ivalues", [])
        found = []
        for value in values:
            node = (fbs.unwrap(value) or {}).get("val_type")
            if node is None or fbs.union_type(node) != "Function":
                continue
            body = fbs.unwrap(node)
            operators = []
            for item in fbs.items(body, "operators"):
                overload = fbs.get(item, "overload_name", "")
                operators.append(fbs.get(item, "name", "") + (f".{overload}" if overload else ""))
            instructions = []
            for item in fbs.items(body, "instructions"):
                code = fbs.get(item, "op", 0)
                instructions.append((INSTRUCTIONS[code] if 0 <= code < len(INSTRUCTIONS) else code, fbs.get(item, "x", 0), fbs.get(item, "n", 0)))
            found.append(dict(name=fbs.get(body, "qn", ""), operators=operators, instructions=instructions))
        return found


    def _flat_graph(self) -> Dict[str, Any]:
        nodes = []
        for function in self.functions():
            for position, (code, x, n) in enumerate(function["instructions"]):
                if code in ("OP", "OPN") and 0 <= x < len(function["operators"]):
                    nodes.append(dict(index=len(nodes), name=f"{function['name']}:{position}", op_type=function["operators"][x], inputs=[], outputs=[],
                                      attributes={"arguments": n} if code == "OPN" else {}, scope=function["name"]))
        return dict(nodes=nodes, edges=[], inputs=[], outputs=[], errors=["bytecode is a stack program: operators are listed in order, without edges"])


    # ----- metadata and file map -----
    def metadata(self) -> Dict[str, Any]:
        """Versions, producer strings, extra files and the plain values of a checkpoint dictionary."""
        info: Dict[str, Any] = {"kind": self.kind()}
        if self.RESULT_KEY == "flatbuffers":
            table = fbs.root_table(self)
            info.update(bytecode_version=fbs.get(table, "bytecode_version", 0), operator_version=fbs.get(table, "operator_version", 0))
            info["extra_files"] = {fbs.get(item, "name", ""): fbs.get(item, "content", "") for item in fbs.items(table, "extra_files")}
            return info
        root = self._archive_root()
        for name, key in (("version", "version"), (".data/version", "version"), ("archive_version", "archive_version"),
                          (".format_version", "format_version"), (".storage_alignment", "storage_alignment"), ("byteorder", "byteorder"),
                          (".data/serialization_id", "serialization_id"), (".data/python_version", "python_version"),
                          (".data/extern_modules", "extern_modules")):  # fmt: skip
            raw = self.member(root + name)
            if raw is not None:
                info.setdefault(key, raw.decode("utf-8", "replace").strip())
        extra = {}
        for name, entry in self._members().items():
            if name.startswith(root + "extra/"):
                try:
                    extra[name[len(root) + 6 :]] = (self.member(name) or b"").decode("utf-8", "replace")
                except ValueError as error:  # larger than a text file should be
                    extra[name[len(root) + 6 :]] = str(error)
        if extra:
            info["extra_files"] = extra
        if self.kind() == "legacy":
            info["system"] = self._root().get("system", {})
        if self.kind() == "export":
            program = self.program()
            info.update({key: program[key] for key in ("opset_version", "schema_version", "torch_version") if key in program})
        for prefix, value in self._objects():
            if isinstance(value, dict):
                info["values"] = {str(key): item for key, item in value.items() if item is None or isinstance(item, (bool, int, float, str))}
        return info


    def regions(self) -> List[Dict[str, Any]]:
        """The file map: every byte of the file in one region (interim ``pparse-regions`` shape)."""
        if self.RESULT_KEY == "flatbuffers":
            window = SourceWindow(self._extraction)
            found, _ = fbs.extents(window, self.root_node().ctx().parser().schema)
            return fbs.file_map(window, found)
        root = self._root()
        data, base, size = source_window(self._extraction)
        if size is None:
            raise pparse.EndOfDataException("file size is not known yet")
        pieces: List[Dict[str, Any]] = []
        if root.get("kind") == "legacy":
            streams = root["pkl"].value
            for name, stream in zip(("magic", "protocol", "system info", "object", "storage keys"), streams):
                pieces.append(dict(kind="structure", name=name, offset=stream.tell() - base, length=stream.length(), evidence="E5"))
            for key in root.get("keys", []):
                record = root["storages"].get(key)
                if record and record["offset"] is not None:
                    pieces.append(dict(kind="structure", name=f"storage {key} size", offset=record["offset"] - 8, length=8, evidence="E5"))
                    pieces.append(dict(kind="data", name=f"storage {key}", offset=record["offset"], length=record["stored_nbytes"], evidence="E5"))
        else:
            storages = {member for found in self._roots() for member in found.get("storages", {})}
            end = 0
            for name, entry in self._members().items():
                value = entry.value
                start = entry.tell() - 4 - base  # the entry node starts after its signature
                body, length = value["data_offset"] - base, value["comp_len"]
                pieces.append(dict(kind="structure", name="zip local header", offset=start, length=body - start, evidence="E5"))
                pieces.append(dict(kind="data" if name in storages else "structure", name=name, offset=body, length=length, evidence="E5"))
                end = entry.tell() - base + entry.length()
                if end > body + length:
                    pieces.append(dict(kind="structure", name="zip data descriptor", offset=body + length, length=end - body - length, evidence="E5"))
            if end and data.open(base + end).read(4) == b"PK\1\2":
                pieces.append(dict(kind="structure", name="zip central directory", offset=end, length=size - end, evidence="E5"))
        return fbs.file_map(SourceWindow(self._extraction), [], extra=[p for p in pieces if p["length"]], head=0)


    def coverage(self) -> Dict[str, Any]:
        return fbs.coverage(self.regions())


    # ----- exports -----
    def as_arc_hash(self, hashed_data_path: Optional[str] = None, keep_lm_head: bool = False) -> str:
        import hashlib
        import json
        from collections import OrderedDict

        result = OrderedDict()

        '''
        PyTorch files can be saved in a number of different formats and layouts. Three
        conventions that I've seen include:
        - 1. state_dict() only - Similar to the data in a safetensors. No compute graph.
        - 2. Graph with embedded parameters (i.e. `torch.save(model, 'model.pt')`).
        - 3. A combo of state_dict() and graph mapped into a top level dictionary:
             `{'model_architecture': model, 'model_state_dict': model.state_dict()}`
        - 4. A checkpoint dictionary:

             ```
             torch.save({
                 "epoch": epoch,
                 "model_state_dict": model.state_dict(),
                 "optimizer_state_dict": optimizer.state_dict(),
                 "loss": loss
             }, "checkpoint.pt")
             ```

        The following code was only written for #1. ... TODO: We _can_ try harder to detect
        the kind of data to improve the process. (See traverse_pt() above.)
        '''

        if len(self.tensor_names()) == 0:
            # This is not a weights_only pt file!
            raise Exception("No tensors found, likely not a weights only pt file.")

        for tensor_name in sorted(self.tensor_names()):
            if tensor_name == "lm_head.weight" and not keep_lm_head:
                continue

            tensor = self.tensor(tensor_name)
            result[tensor_name] = OrderedDict()
            result[tensor_name]["dtype"] = tensor.get_type()
            result[tensor_name]["shape"] = tensor.get_shape()

        sane_json = json.dumps(result, indent=None, separators=(",", ":"))
        if hashed_data_path is not None:
            with open(hashed_data_path, "wb") as fobj:
                fobj.write(sane_json.encode("utf-8"))
        print(f"Based on {len(self.tensor_names())} tensors seen.")
        return hashlib.sha256(sane_json.encode("utf-8")).hexdigest()


    def as_safetensors(
        self,
        out_fpath: str = "converted_output.safetensors",
        keep_lm_head: bool = False,
        alignment_boundary: int = 8,
    ) -> None:
        import json
        import struct
        from collections import OrderedDict

        result = OrderedDict()
        result["__metadata__"] = OrderedDict([("format", "pt")])

        # Calculate offsets
        current_offset = 0
        for tensor_name in sorted(self.tensor_names()):
            if tensor_name == "lm_head.weight" and not keep_lm_head:
                continue

            tensor = self.tensor(tensor_name)
            result[tensor_name] = OrderedDict()
            result[tensor_name]["dtype"] = tensor.get_type()
            result[tensor_name]["shape"] = tensor.get_shape()
            tensor_size = len(tensor.get_data_bytes())
            result[tensor_name]["data_offsets"] = [
                current_offset,
                current_offset + tensor_size,
            ]
            current_offset += tensor_size

        # Initially open file with truncation
        hdr_len = 0
        with open(out_fpath, "wb") as fobj:
            # Write 8 zeros
            fobj.write(struct.pack("<Q", hdr_len))
            # Write header
            json_str = json.dumps(result, indent=None, separators=(",", ":"))
            fobj.write(json_str.encode("utf-8"))

            # Padding between header and tensor data
            tensor_start = fobj.tell() + (alignment_boundary - 1)
            tensor_start //= alignment_boundary
            tensor_start *= alignment_boundary
            padding = (" " * (tensor_start - fobj.tell())).encode("utf-8")
            fobj.write(padding)
            # Update size (minus u64 size bytes themselves)
            hdr_len = fobj.tell() - 8

            # Write each tensor data section
            for tensor_name in result:
                if tensor_name == "__metadata__":
                    continue
                tensor = self.tensor(tensor_name)
                fobj.write(tensor.get_data_bytes())

        # Re-open file and overwrite first 8 bytes.
        with open(out_fpath, "r+b") as fobj:
            fobj.seek(0)
            fobj.write(struct.pack("<Q", hdr_len))




def _argument_names(argument: Any, names: Dict[str, str]) -> List[str]:
    """Names of the values an ``Argument`` of the export schema refers to, in order; a loop, as the JSON may nest deeply."""
    found: List[str] = []
    pending = [argument]
    while pending:
        argument = pending.pop()
        if isinstance(argument, list):
            pending.extend(reversed(argument))
        elif not isinstance(argument, dict):
            continue
        elif isinstance(argument.get("name"), str):
            found.append(names.get(argument["name"], argument["name"]))
        elif isinstance(argument.get("as_name"), str):  # a symbolic size
            found.append(argument["as_name"])
        else:
            pending.extend(reversed([item for key, item in argument.items()
                                     if key.startswith("as_") and key not in ("as_graph", "as_string", "as_strings")]))
    return found


def _export_nodes(graph: Dict[str, Any], nodes: List[Dict[str, Any]], names: Dict[str, str], parent: Optional[int], block: Optional[str]) -> None:
    for item in graph["nodes"]:
        index = len(nodes)
        attributes, inputs, graphs = {}, [], []
        for entry in item["inputs"]:
            argument = entry["arg"]
            if "as_graph" in argument:
                graphs.append((argument["as_graph"].get("name", ""), argument["as_graph"]["graph"]))
                continue
            found = _argument_names(argument, names)
            inputs += found
            if not found:
                attributes[entry["name"]] = next(iter(argument.values()), None)
        outputs = [name for output in item["outputs"] for name in _argument_names(output, {})]
        stack = (item.get("metadata") or {}).get("nn_module_stack") or ""
        nodes.append(dict(index=index, name=item.get("name") or (outputs[0] if outputs else str(index)), op_type=item["target"], inputs=inputs,
                          outputs=outputs, attributes=attributes, scope=stack.split(";")[-1].split(",")[1] if stack.count(",") else "",
                          parent=parent, block=block))
        for name, inner in graphs:
            _export_nodes(inner, nodes, names, index, name)
