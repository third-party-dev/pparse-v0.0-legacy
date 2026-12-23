"""PaddlePaddle views (docs/formats/FORMAT-paddle.md).

- ``PaddleProgram``: a ``ProgramDesc`` (``.pdmodel``, ``__model__``): blocks, variables, operators,
  the persistable variables and a name-edge graph.

Name lookups for enums come from the shipped schema; parsed values stay integers.
"""

from __future__ import annotations

from importlib import resources
from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.paddle import meta
from thirdparty.pparse.lazy.protobuf import PADDLE_PROGRAM_OPTIONS
from thirdparty.pparse.lazy.protobuf.meta import PbImport
from thirdparty.pparse.lib.plain import resolved
from thirdparty.pparse.steps import Steps, drive
from thirdparty.pparse.view.base import View

NS = ".paddle.framework.proto."
_SCHEMA: Optional[PbImport] = None

# ``Attr.type`` (AttrType) -> the ``Attr`` field that holds the value.
ATTR_FIELDS = {
    "INT": "i", "FLOAT": "f", "STRING": "s", "INTS": "ints", "FLOATS": "floats", "STRINGS": "strings",
    "BOOLEAN": "b", "BOOLEANS": "bools", "BLOCK": "block_idx", "LONG": "l", "BLOCKS": "blocks_idx",
    "LONGS": "longs", "FLOAT64S": "float64s", "VAR": "var_name", "VARS": "vars_name", "FLOAT64": "float64",
    "SCALAR": "scalar", "SCALARS": "scalars",
}  # fmt: skip
LIST_ATTRS = {"INTS", "FLOATS", "STRINGS", "BOOLEANS", "BLOCKS", "LONGS", "FLOAT64S", "VARS"}


def schema() -> PbImport:
    """The shipped Paddle descriptor (loaded once)."""
    global _SCHEMA
    if _SCHEMA is None:
        _SCHEMA = PbImport(resources.files("thirdparty.pparse.data") / "proto/paddle_framework.pb")
    return _SCHEMA


def enum_name(type_name: str, value: Any) -> Optional[str]:
    return schema().enum_name(NS + type_name, value) if isinstance(value, int) else None


def plain(node: Any) -> Any:
    """The value of a parse node, with nested nodes resolved (messages become dicts, lists stay lists)."""
    return resolved(node)


def repeated(value: Any) -> List[Any]:
    """A repeated scalar field as one flat list: unpacked items and packed runs (one node each) are joined."""
    out: List[Any] = []
    for item in value or []:
        item = item.value if isinstance(item, pparse.Node) else item
        if isinstance(item, (list, tuple)):
            out.extend(item)
        else:
            out.append(item)
    return out


def version_text(number: int) -> str:
    """``major*1_000_000 + minor*1_000 + patch`` as ``major.minor.patch``."""
    return f"{number // 1_000_000}.{number // 1000 % 1000}.{number % 1000}"


class RootView(View):
    """A view that can also sit on a parse root made elsewhere (a member of a ``PaddleModel`` group)."""

    _root: Optional[pparse.Node] = None

    @classmethod
    def from_root(cls, root: pparse.Node, extraction: Any = None) -> Any:
        view = cls()
        view._root = root
        view._extraction = extraction
        return view

    def root_node(self) -> pparse.Node:
        return self._root if self._root is not None else super().root_node()


class PaddleProgram(RootView):
    """A Paddle ``ProgramDesc`` (``.pdmodel``, ``__model__``)."""

    PARSER_MODULE = "thirdparty.pparse.lazy.protobuf"
    RESULT_KEY = "protobuf"
    DEFAULT_NAME = "unnamed.pdmodel"
    PARSER_OPTIONS = PADDLE_PROGRAM_OPTIONS

    # ----- structure -----
    def program(self) -> Dict[str, Any]:
        """The whole program as plain data (large programs: use ``blocks()``/``vars()``/``ops()``)."""
        return plain(self.root_node())

    def blocks(self) -> List[Dict[str, Any]]:
        out = []
        for index, block in enumerate(self.root_node().value.get("blocks", [])):
            value = block.value
            out.append(
                {
                    "idx": value.get("idx", index),
                    "parent_idx": value.get("parent_idx", -1),
                    "forward_block_idx": value.get("forward_block_idx", -1),
                    "var_count": len(value.get("vars", [])),
                    "op_count": len(value.get("ops", [])),
                }
            )
        return out

    def _block(self, index: int) -> Dict[str, Any]:
        return self.root_node().value["blocks"][index].value

    def vars(self, block: int = 0) -> List[Dict[str, Any]]:
        """Variables of ``block``: ``name``, ``kind`` (``VarType.Type`` name), ``persistable``, ``dtype``/``dims`` when a tensor."""
        out = []
        for var in self._block(block).get("vars", []):
            value = plain(var)
            vtype = value.get("type", {})
            kind = vtype.get("type")
            entry: Dict[str, Any] = {
                "name": value.get("name"),
                "kind": enum_name("VarType.Type", kind) or kind,
                "persistable": bool(value.get("persistable", 0)),
                "need_check_feed": bool(value.get("need_check_feed", 0)),
                "is_parameter": bool(value.get("is_parameter", 0)),
                "dtype": None,
                "dims": None,
            }
            desc = vtype.get("dense_tensor", {}).get("tensor") or vtype.get("selected_rows")
            if desc is not None:
                code = desc.get("data_type")
                entry["dtype"] = (meta.dtype_info(code) or (None,))[0] if isinstance(code, int) else None
                entry["dims"] = repeated(desc.get("dims"))
            out.append(entry)
        return out

    def ops(self, block: int = 0) -> List[Dict[str, Any]]:
        """Operators of ``block`` in order: ``index``, ``type``, ``inputs``/``outputs`` (slot -> names), ``attrs``."""
        out = []
        for index, node in enumerate(self._block(block).get("ops", [])):
            value = plain(node)
            out.append(
                {
                    "index": index,
                    "type": value.get("type"),
                    "inputs": {v["parameter"]: repeated(v.get("arguments")) for v in value.get("inputs", [])},
                    "outputs": {v["parameter"]: repeated(v.get("arguments")) for v in value.get("outputs", [])},
                    "attrs": {a["name"]: self._attr(a) for a in value.get("attrs", [])},
                    "is_target": bool(value.get("is_target", 0)),
                }
            )
        return out

    @staticmethod
    def _attr(attr: Dict[str, Any]) -> Any:
        kind = enum_name("AttrType", attr.get("type"))
        key = ATTR_FIELDS.get(kind or "")
        if key is None:
            return None
        value = attr.get(key)
        if kind in LIST_ATTRS:
            value = repeated(value)
            return [bool(v) for v in value] if kind == "BOOLEANS" else value
        return bool(value) if kind == "BOOLEAN" and value is not None else value

    def persistable(self) -> List[Dict[str, Any]]:
        """Persistable variables of block 0 without FEED_MINIBATCH, FETCH_LIST and RAW, in Python ``sorted()``
        name order: the order of the records of a ``.pdiparams`` file (E3, FORMAT-paddle.md)."""
        out = []
        for var in self._block(0).get("vars", []):
            value = plain(var)
            vtype = value.get("type", {})
            if not value.get("persistable", 0) or vtype.get("type") in meta.NON_PARAMETER_VAR_TYPES:
                continue
            desc = vtype.get("dense_tensor", {}).get("tensor", {})
            code = desc.get("data_type")
            out.append(
                {
                    "name": value["name"],
                    "dtype": (meta.dtype_info(code) or (None,))[0] if isinstance(code, int) else None,
                    "dims": repeated(desc.get("dims")),
                }
            )
        return sorted(out, key=lambda entry: entry["name"])

    def version(self) -> Optional[Dict[str, Any]]:
        """``ProgramDesc.version``: ``{"raw": int, "text": "major.minor.patch"}``; ``None`` when absent."""
        version = self.root_node().value.get("version")
        if version is None:
            return None
        raw = version.value.get("version", 0)
        return {"raw": raw, "text": version_text(raw)}

    def op_versions(self) -> Dict[str, int]:
        """``op_version_map``: operator type -> version."""
        mapping = self.root_node().value.get("op_version_map")
        out: Dict[str, int] = {}
        for pair in (mapping.value.get("pair", []) if mapping is not None else []):
            value = plain(pair)
            out[value["op_name"]] = value["op_version"].get("version", 0)
        return out

    def op_compatible_map(self) -> Optional[Dict[str, Any]]:
        """Field 3 of Paddle 1.x programs (restored in the shipped schema), else ``None``."""
        compat = self.root_node().value.get("op_compatible_map")
        return plain(compat) if compat is not None else None

    # ----- graph -----
    def graph(self) -> Dict[str, Any]:
        """Operators as nodes with name edges (``producer -> tensor -> consumer``), per block.

        Interim shape until the shared Graph view (pparse-graph) exists. Paddle names are not SSA: a name
        can be written by several operators; ``producers`` lists all of them in program order.
        ``unresolved`` lists consumed names with no producer that are neither a persistable variable nor a feed.
        """
        blocks = []
        for position, info in enumerate(self.blocks()):
            ops = self.ops(position)
            variables = {v["name"]: v for v in self.vars(position)}
            producers: Dict[str, List[int]] = {}
            consumers: Dict[str, List[int]] = {}
            feeds, fetches, subblocks = [], [], []
            for op in ops:
                for names in op["outputs"].values():
                    for name in names:
                        producers.setdefault(name, []).append(op["index"])
                for names in op["inputs"].values():
                    for name in names:
                        consumers.setdefault(name, []).append(op["index"])
                if op["type"] == "feed":
                    feeds += [{"name": n, "col": op["attrs"].get("col")} for n in op["outputs"].get("Out", [])]
                elif op["type"] == "fetch":
                    fetches += [{"name": n, "col": op["attrs"].get("col")} for n in op["inputs"].get("X", [])]
                for key in ("sub_block", "block"):
                    if isinstance(op["attrs"].get(key), int):
                        subblocks.append({"op": op["index"], "block": op["attrs"][key]})
            fed = {f["name"] for f in feeds}
            unresolved = sorted(
                name for name in consumers
                if name not in producers and name not in fed and not variables.get(name, {}).get("persistable")
            )  # fmt: skip
            blocks.append(
                {
                    "idx": info["idx"],
                    "parent_idx": info["parent_idx"],
                    "nodes": [
                        {"index": o["index"], "op_type": o["type"], "inputs": o["inputs"], "outputs": o["outputs"],
                         "attributes": o["attrs"]}
                        for o in ops
                    ],  # fmt: skip
                    "edges": [
                        {"tensor": name, "producers": producers.get(name, []), "consumers": consumers.get(name, [])}
                        for name in sorted(set(producers) | set(consumers))
                    ],
                    "inputs": feeds,
                    "outputs": fetches,
                    "subgraphs": subblocks,
                    "unresolved": unresolved,
                }
            )
        return {"kind": "paddle-program", "blocks": blocks}


# ----- tensor streams (.pdiparams) -----

RAW_NUMPY = {"BF16": "<u2", "F8_E4M3": "u1", "F8_E5M2": "u1"}  # no numpy dtype: raw integers of the same width
RECORD_KIND = "record"


class PaddleTensor(pparse.Tensor):
    """One DenseTensor record: dtype, shape and a data node read on demand. ``name`` is set when a program named it."""

    def __init__(self, record: pparse.Node, name: Optional[str] = None) -> None:
        self._record = record
        self.name: Optional[str] = name
        self.index: int = record._value["index"]

    def _info(self) -> Dict[str, Any]:
        return self._record.value

    def get_type(self) -> str:
        dtype = self._info().get("dtype")
        if dtype is None:
            raise pparse.UnsupportedFormatException(f"Paddle record {self.index} has no known dtype")
        return dtype

    def get_shape(self) -> List[int]:
        return list(self._info()["dims"])

    def get_offsets(self) -> List[int]:
        """``[start, end)`` of the data, relative to the stream start."""
        info = self._info()
        return [info["data_offset"], info["data_offset"] + info["nbytes"]]

    def lod(self) -> List[Dict[str, Any]]:
        return list(self._info()["lod"])

    def get_data_bytes(self) -> bytes:
        return self._info()["data"].value

    def as_numpy(self) -> Any:
        import numpy

        dtype = self.get_type()
        if dtype in RAW_NUMPY:
            kind = numpy.dtype(RAW_NUMPY[dtype])
        elif dtype in pparse.Tensor.STTYPE_NP_MAP:
            kind = numpy.dtype(pparse.Tensor.STTYPE_NP_MAP[dtype]).newbyteorder("<")
        else:
            raise pparse.UnsupportedFormatException(f"no numpy type for {dtype}")
        return numpy.frombuffer(self.get_data_bytes(), dtype=kind).reshape(self.get_shape())


class PaddleTensors(RootView):
    """A Paddle DenseTensor stream: ``.pdiparams``, ``__params__``, a per-variable file."""

    PARSER_MODULE = "thirdparty.pparse.lazy.paddle.tensors"
    RESULT_KEY = "paddle_tensors"
    DEFAULT_NAME = "unnamed.pdiparams"
    KNOWN_KINDS = (RECORD_KIND,)

    def _record_nodes(self) -> List[pparse.Node]:
        return self.root_node()._value.get("records", [])

    def records(self) -> List[Dict[str, Any]]:
        """One entry per record that has parsed far enough: layout facts only, no payload reads."""
        out = []
        for node in self._record_nodes():
            value = node._value
            out.append(
                {
                    "index": value["index"], "offset": value["offset"], "dtype": value.get("dtype"),
                    "dims": value.get("dims"), "elem_count": value.get("elem_count"), "nbytes": value.get("nbytes"),
                    "data_offset": value.get("data_offset"), "end": value.get("end"), "lod_level": value.get("lod_level"),
                    "complete": node.is_complete(),
                }
            )  # fmt: skip
        return out

    def tensor(self, index: int) -> PaddleTensor:
        return PaddleTensor(self._record_nodes()[index])

    def tensors(self) -> List[PaddleTensor]:
        return [PaddleTensor(node) for node in self._record_nodes() if node.is_complete()]

    def status(self) -> Dict[str, Any]:
        """``present`` records, whether the last one is ``partial`` (cut short), and whether the stream ended."""
        nodes = self._record_nodes()
        done = sum(1 for node in nodes if node.is_complete())
        return {"present": done, "partial": len(nodes) > done, "ended": "end_offset" in self.root_node()._value}

    def size(self) -> Optional[int]:
        from thirdparty.pparse.lib.derive import source_window

        return source_window(self._extraction)[2]

    def regions(self) -> List[Dict[str, Any]]:
        """Interim region shape (``bd recall pparse-regions``): every complete record, then bytes after the last one."""
        out = []
        end = 0
        for node in self._record_nodes():
            if not node.is_complete():
                break
            value = node._value
            out.append(
                dict(kind=RECORD_KIND, name=f"#{value['index']}", offset=value["offset"], length=value["end"] - value["offset"],
                     evidence="E4: records tile the stream")  # fmt: skip
            )
            end = value["end"]
        size = self.size()
        if size is not None and size > end:
            out.append(dict(kind="opaque", name="unparsed tail", offset=end, length=size - end, evidence="no record parsed there"))
        return out

    def coverage(self) -> Dict[str, Optional[int]]:
        """Bytes by class over the regions: ``known``, ``padding``, ``opaque``, plus ``size``."""
        known = opaque = 0
        for region in self.regions():
            if region["kind"] in self.KNOWN_KINDS:
                known += region["length"]
            else:
                opaque += region["length"]
        return dict(known=known, padding=0, opaque=opaque, size=self.size())


# ----- state dicts (.pdparams, .pdopt) -----

BOOKKEEPING_KEYS = ("StructuredToParameterName@@", "UnpackBigParamInfor@@")
NUMPY_TO_DTYPE = {
    "f2": "F16", "f4": "F32", "f8": "F64", "i1": "I8", "i2": "I16", "i4": "I32", "i8": "I64",
    "u1": "U8", "u2": "U16", "u4": "U32", "u8": "U64", "b1": "BOOL", "c8": "C64", "c16": "C128",
}  # fmt: skip


class PaddleStateTensor(pparse.Tensor):
    """One array of a state dict. BF16 is stored by Paddle as ``uint16``, so it reads as ``U16`` here."""

    def __init__(self, name: str, specs: List[Any], shape: Optional[List[int]] = None) -> None:
        self.name = name
        self._specs = specs  # one spec, or the slices of a big parameter
        first = specs[0]
        self._shape = list(shape) if shape is not None else list(first.shape)
        self.dtype_str: str = first.dtype_str
        self.fortran_order: bool = first.fortran_order and len(specs) == 1

    def get_type(self) -> str:
        return NUMPY_TO_DTYPE[self.dtype_str.lstrip("<>|=")]

    def get_shape(self) -> List[int]:
        return list(self._shape)

    def nbytes(self) -> int:
        return sum(spec.nbytes() for spec in self._specs)

    def get_data_bytes(self) -> bytes:
        from thirdparty.pparse.lazy.pickle.ndarray import spec_bytes

        return b"".join(spec_bytes(spec) for spec in self._specs)

    def as_numpy(self) -> Any:
        import numpy

        array = numpy.frombuffer(self.get_data_bytes(), dtype=numpy.dtype(self.dtype_str))
        return array.reshape(self._shape, order="F" if self.fortran_order else "C")


class PaddleStateDict(View):
    """A ``paddle.save`` / ``paddle.static.save`` pickle: a dict of numpy arrays plus bookkeeping keys."""

    PARSER_MODULE = "thirdparty.pparse.lazy.pickle"
    RESULT_KEY = "pkl"
    DEFAULT_NAME = "unnamed.pdparams"

    def _top(self) -> Dict[Any, Any]:
        """The top-level dict of the first pickle stream. While the stream is cut short this is the dict as far
        as the VM got: the entries of its last ``SETITEMS`` batch that were read, from the VM stack."""
        for stream in self.root_node().value:
            items = stream.value if isinstance(stream, pparse.Node) else stream
            if items and isinstance(items[-1], dict):
                return items[-1]
            stack = getattr(stream.ctx(), "stack", None) if isinstance(stream, pparse.Node) else None
            if stack:
                return self._partial_dict(stack)
        return {}

    @staticmethod
    def _partial_dict(stack: List[Any]) -> Dict[Any, Any]:
        """A dict that is still being built: ``[..., {}, MARK, k, v, k, v ...]`` (the open ``SETITEMS`` batch)."""
        marks = [i for i, item in enumerate(stack) if type(item).__name__ == "MarkNode"]
        if not marks:
            return next((dict(item) for item in reversed(stack) if isinstance(item, dict)), {})
        first = marks[0]
        out = dict(stack[first - 1]) if first and isinstance(stack[first - 1], dict) else {}
        # The batch ends at the next MARK: what follows belongs to an object still being built (an array's state).
        batch = stack[first + 1 : marks[1] if len(marks) > 1 else len(stack)]
        for key, value in zip(batch[0::2], batch[1::2]):
            out[key] = value
        return out

    @staticmethod
    def _array(value: Any) -> Optional[Any]:
        from thirdparty.pparse.lazy.pickle.ndarray import ndarray_spec

        spec = ndarray_spec(value)
        if spec is None and isinstance(value, (tuple, list)) and len(value) == 2 and isinstance(value[0], str):
            spec = ndarray_spec(value[1])  # (name, ndarray) as Paddle writes a Tensor in some versions
        return spec

    def _big(self) -> Dict[str, Any]:
        info = self._top().get("UnpackBigParamInfor@@")
        return info if isinstance(info, dict) else {}

    def tensor_names(self) -> List[str]:
        """Names of the arrays, in file order (a big parameter appears once, under its own name)."""
        big = self._big()
        slices = {name for entry in big.values() if isinstance(entry, dict) for name in entry.get("slices", [])}
        names = []
        for key, value in self._top().items():
            if key in BOOKKEEPING_KEYS or key in slices or not isinstance(key, str):
                continue
            if self._array(value) is not None:
                names.append(key)
        names.extend(key for key in big if key not in names)
        return names

    def tensor(self, name: str) -> PaddleStateTensor:
        top = self._top()
        big = self._big().get(name)
        if isinstance(big, dict):
            specs = [self._array(top.get(part)) for part in big.get("slices", [])]
            shape = big.get("OriginShape")
            if specs and all(s is not None for s in specs) and isinstance(shape, (tuple, list)):
                total = 1
                for dim in shape:
                    total *= dim
                if len({s.dtype_str for s in specs}) == 1 and sum(s.elem_count() for s in specs) == total:
                    return PaddleStateTensor(name, specs, list(shape))
            raise pparse.UnsupportedFormatException(f"big parameter {name!r} does not join from its slices")
        spec = self._array(top.get(name))
        if spec is None:
            raise KeyError(name)
        return PaddleStateTensor(name, [spec])

    def structured_names(self) -> Dict[str, str]:
        """``StructuredToParameterName@@``: the key of each array -> its program variable name."""
        mapping = self._top().get("StructuredToParameterName@@")
        return dict(mapping) if isinstance(mapping, dict) else {}

    def values(self) -> Dict[str, Any]:
        """Entries that are not arrays or bookkeeping (optimizer scalars, ``LR_Scheduler``): as parsed."""
        out = {}
        for key, value in self._top().items():
            if key not in BOOKKEEPING_KEYS and self._array(value) is None and key not in self._big():
                out[key] = value
        return out


class PaddleParamInfo(RootView):
    """``<prefix>.pdiparams.info`` from ``paddle.jit.save``: ``{parameter name: {structured_name, stop_gradient, trainable}}``."""

    PARSER_MODULE = "thirdparty.pparse.lazy.pickle"
    RESULT_KEY = "pkl"
    DEFAULT_NAME = "unnamed.pdiparams.info"

    def entries(self) -> Dict[str, Dict[str, Any]]:
        for stream in self.root_node().value:
            items = stream.value if isinstance(stream, pparse.Node) else stream
            if items and isinstance(items[-1], dict):
                return {k: dict(v) for k, v in items[-1].items() if isinstance(v, dict)}
        return {}


# ----- program + parameters -----

# Statuses of a name: ``present`` (its record is finished and checked), ``partial`` (its record is cut short),
# ``missing`` (no record yet, or no file for a per-variable layout).


class PaddleModel(RootView):
    """A program with its parameters: names for the records of a ``.pdiparams`` (or per-variable files).

    The mapping is derived here from the records that are finished so far (plan decision D6): nothing reads a
    child that is still incomplete, and nothing is stored in saved state. ``mapping()["mapping"]`` is

    - ``verified``: every persistable name has a finished record and every dtype/dims agree;
    - ``partial``: the verified names so far; more records or files are expected;
    - ``unverified``: a record disagrees with its name (first error in ``mapping_errors``) or the counts differ;
      only the verified prefix is named, nothing is guessed;
    - ``unnamed``: the program's names are not available; records are named ``#<i>``.
    """

    PARSER_MODULE = "thirdparty.pparse.lazy.paddle"
    RESULT_KEY = "paddle"
    DEFAULT_NAME = "unnamed.pdmodel"

    def program(self) -> PaddleProgram:
        """The program as a ``PaddleProgram`` (blocks, ops, graph) over the group's own parse."""
        return PaddleProgram.from_root(self.root_node()._value["program"])

    def program_format(self) -> str:
        return self.root_node()._value["program_format"]

    def params(self) -> Optional[PaddleTensors]:
        node = self.root_node()._value.get("params")
        return PaddleTensors.from_root(node) if node is not None else None

    def info(self) -> Dict[str, Dict[str, Any]]:
        node = self.root_node()._value.get("info")
        return PaddleParamInfo.from_root(node).entries() if node is not None else {}

    def persistable(self) -> Optional[List[Dict[str, Any]]]:
        """Sorted persistable variables ``[{name, dtype, dims}]``; ``None`` when the program is not loaded far enough."""
        from thirdparty.pparse.lazy.paddle import program as program_helpers

        value = self.root_node()._value
        if value.get("persistable") is not None:
            return value["persistable"]
        root = value.get("program")
        if root is None or not root.is_complete():
            return None
        if value["program_format"] == "pir":
            return program_helpers.pir_persistables(root)
        return self.program().persistable()

    @staticmethod
    def _check(entry: Dict[str, Any], record: Dict[str, Any]) -> Optional[str]:
        if entry["dtype"] is not None and record["dtype"] != entry["dtype"]:
            return f"dtype {record['dtype']} but the program says {entry['dtype']}"
        if entry["dims"] != record["dims"]:
            return f"dims {record['dims']} but the program says {entry['dims']}"
        return None

    def mapping(self) -> Dict[str, Any]:
        """``{"tensors": {name: {"record", "var", "status"}}, "mapping": ..., "mapping_errors": [...]}``."""
        value = self.root_node()._value
        names = self.persistable()
        errors: List[Dict[str, Any]] = []
        tensors: Dict[str, Dict[str, Any]] = {}
        params = value.get("params")
        per_var = value.get("vars") or {}
        if names is None:
            records = self._records(params)
            for record in records:
                tensors[f"#{record['index']}"] = {"record": record["index"], "var": None, "status": "present" if record["complete"] else "partial"}
            return {"tensors": tensors, "mapping": "unnamed", "mapping_errors": errors}
        if per_var or params is None:
            return self._by_name(names, per_var)
        records = self._records(params)
        finished = [r for r in records if r["complete"]]
        verified = True
        for position, record in enumerate(finished):
            if position >= len(names):
                errors.append({"index": record["index"], "error": f"{len(finished)} records but {len(names)} persistable variables"})
                verified = False
                break
            problem = self._check(names[position], record)
            if problem:
                errors.append({"index": record["index"], "name": names[position]["name"], "error": problem})
                verified = False
                break
            tensors[names[position]["name"]] = {"record": record["index"], "var": names[position], "status": "present"}
        if verified:
            for position in range(len(finished), len(names)):
                cut = position < len(records)  # a record exists but is cut short
                tensors[names[position]["name"]] = {"record": position if cut else None, "var": names[position], "status": "partial" if cut else "missing"}
            ended = "end_offset" in params._value
            if ended and len(finished) < len(names):
                errors.append({"index": len(finished), "error": f"{len(finished)} records but {len(names)} persistable variables"})
                verified = False
        state = "unverified" if not verified else ("verified" if len(finished) == len(names) else "partial")
        return {"tensors": tensors, "mapping": state, "mapping_errors": errors}

    def _by_name(self, names: List[Dict[str, Any]], per_var: Dict[str, pparse.Node]) -> Dict[str, Any]:
        """Per-variable files: paired by name, not by order."""
        tensors: Dict[str, Dict[str, Any]] = {}
        errors: List[Dict[str, Any]] = []
        state = "verified"
        for entry in names:
            root = per_var.get(entry["name"])
            if root is None:
                tensors[entry["name"]] = {"record": None, "var": entry, "status": "missing"}
                state = "partial" if state == "verified" else state
                continue
            records = self._records(root)
            if not records or not records[0]["complete"]:
                tensors[entry["name"]] = {"record": 0 if records else None, "var": entry, "status": "partial" if records else "missing"}
                state = "partial" if state == "verified" else state
                continue
            problem = self._check(entry, records[0])
            if problem:
                errors.append({"index": 0, "name": entry["name"], "error": problem})
                state = "unverified"
                continue
            tensors[entry["name"]] = {"record": 0, "var": entry, "status": "present"}
        return {"tensors": tensors, "mapping": state, "mapping_errors": errors}

    @staticmethod
    def _records(root: Optional[pparse.Node]) -> List[Dict[str, Any]]:
        if root is None:
            return []
        return PaddleTensors.from_root(root).records()

    def tensor_names(self) -> List[str]:
        """Named tensors with a finished record (the verified prefix when the mapping is unverified)."""
        return [name for name, item in self.mapping()["tensors"].items() if item["status"] == "present"]

    def tensor(self, name: str) -> PaddleTensor:
        item = self.mapping()["tensors"].get(name)
        if item is None or item["status"] != "present":
            raise KeyError(name)
        value = self.root_node()._value
        root = value["vars"][name] if value.get("vars") else value["params"]
        node = PaddleTensors.from_root(root)._record_nodes()[item["record"]]
        return PaddleTensor(node, name)

    def status(self) -> Dict[str, Any]:
        mapping = self.mapping()
        counts: Dict[str, int] = {}
        for item in mapping["tensors"].values():
            counts[item["status"]] = counts.get(item["status"], 0) + 1
        return {"mapping": mapping["mapping"], "tensors": counts, "errors": mapping["mapping_errors"]}


# ----- PIR programs (.json) -----


def _pir_attr(item: Any) -> Any:
    """A PIR attribute ``{"AT": {"#": type, "D": data}, "N": name}`` as data; arrays become lists."""
    box: List[Any] = [None]
    work: List[Any] = [(item, box, 0)]  # a loop: arrays of arrays nest as deep as the JSON does
    while work:
        source, target, key = work.pop()
        data = source["D"] if isinstance(source, dict) and "D" in source else source
        if isinstance(source, dict) and "D" in source and isinstance(data, list):
            target[key] = copy = [None] * len(data)
            work.extend((x, copy, index) for index, x in enumerate(data))
        else:
            target[key] = data
    return box[0]


def _pir_ids(values: Any) -> List[int]:
    items = values if isinstance(values, list) else ([values] if isinstance(values, dict) else [])
    return [v["%"] for v in items if isinstance(v, dict) and isinstance(v.get("%"), int)]


class PaddlePirProgram(RootView):
    """A Paddle >= 3.0 PIR program (``.json``): operators by ``#`` name, nested regions, value-id edges."""

    PARSER_MODULE = "thirdparty.pparse.lazy.json"
    RESULT_KEY = "json"
    DEFAULT_NAME = "unnamed.json"

    def document(self) -> Dict[str, Any]:
        return plain(self.root_node())

    def base_code(self) -> Dict[str, Any]:
        """``{"magic": "pir", "trainable": bool, "version": int}``."""
        return dict(self.document().get("base_code", {}))

    def _ops(self, ops: List[Any], out: List[Dict[str, Any]], path: str) -> None:
        """Operators and, nested in their regions, the operators of every block; run from one loop (``drive``)."""
        drive(self._ops_steps(ops, out, path))

    def _ops_steps(self, ops: List[Any], out: List[Dict[str, Any]], path: str) -> Steps:
        for index, op in enumerate(ops):
            name = op.get("#", "")
            dialect, _, short = str(name).partition(".")
            attrs = op.get("A", [])
            entry: Dict[str, Any] = {
                "index": len(out), "path": f"{path}/{index}", "op_type": short if short else name, "dialect": dialect if short else None,
                "inputs": _pir_ids(op.get("I")), "outputs": _pir_ids(op.get("O")), "regions": [],
            }  # fmt: skip
            if name == "p":  # parameter op: positional [is_distributed, is_parameter, need_clip, name]
                entry["attributes"] = {"is_distributed": attrs[0], "is_parameter": attrs[1], "need_clip": attrs[2], "name": attrs[3]} if len(attrs) >= 4 else {}
                entry["dialect"], entry["op_type"] = None, "parameter"
            else:
                entry["attributes"] = {a["N"]: _pir_attr(a["AT"]) for a in attrs if isinstance(a, dict) and "N" in a and "AT" in a}
            out.append(entry)
            for r, region in enumerate(op.get("regions", [])):
                entry["regions"].append((yield self._region_steps(region, f"{path}/{index}/regions/{r}")))

    def _region_steps(self, region: Dict[str, Any], path: str) -> Steps:
        blocks = []
        for b, block in enumerate(region.get("blocks", [])):
            nodes: List[Dict[str, Any]] = []
            yield self._ops_steps(block.get("ops", []), nodes, f"{path}/blocks/{b}/ops")
            blocks.append({"args": _pir_ids(block.get("args")), "nodes": nodes})
        return {"blocks": blocks}

    def ops(self) -> List[Dict[str, Any]]:
        """Operators of the first block of the first region (nested regions are under ``regions``)."""
        regions = self.document().get("program", {}).get("regions", [])
        if not regions:
            return []
        out: List[Dict[str, Any]] = []
        blocks = regions[0].get("blocks", [])
        if blocks:
            self._ops(blocks[0].get("ops", []), out, "program/regions/0/blocks/0/ops")
        return out

    def parameters(self) -> List[Dict[str, Any]]:
        """Parameter (``p``) ops in program order: ``name``, ``id``, ``dtype``, ``dims``. Records of the params file are in sorted-name order."""
        out = []
        for op in self.document().get("program", {}).get("regions", [{}])[0].get("blocks", [{}])[0].get("ops", []):
            if op.get("#") != "p" or len(op.get("A", [])) < 4:
                continue
            try:
                desc = op["O"]["TT"]["D"]
                dtype, dims = str(desc[0]["#"]).split(".t_", 1)[-1], list(desc[1])
            except (KeyError, IndexError, TypeError):
                dtype, dims = None, None
            out.append({"name": op["A"][3], "id": op["O"].get("%") if isinstance(op["O"], dict) else None, "dtype": dtype, "dims": dims})
        return out

    def graph(self) -> Dict[str, Any]:
        """Nodes with numeric value-id edges (SSA: each id has one producer), nested regions as subgraphs."""
        ops = self.ops()
        produced: Dict[int, int] = {}
        consumed: Dict[int, List[int]] = {}
        for op in ops:
            for value in op["outputs"]:
                produced[value] = op["index"]
            for value in op["inputs"]:
                consumed.setdefault(value, []).append(op["index"])
        regions = self.document().get("program", {}).get("regions", [])
        args = _pir_ids(regions[0]["blocks"][0].get("args")) if regions and regions[0].get("blocks") else []
        unresolved = sorted(v for v in consumed if v not in produced and v not in args)
        return {
            "kind": "paddle-pir",
            "nodes": ops,
            "edges": [{"value": v, "producer": produced.get(v), "consumers": consumed.get(v, [])} for v in sorted(set(produced) | set(consumed))],
            "inputs": args,
            "outputs": [op["inputs"] for op in ops if op["op_type"] == "fetch"],
            "unresolved": unresolved,
        }  # fmt: skip
