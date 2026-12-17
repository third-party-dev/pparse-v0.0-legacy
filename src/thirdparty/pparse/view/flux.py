"""Static BSON.jl object, array and Flux Chain views."""

from __future__ import annotations

import io
import math

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.bson import Bson

MAX_DEPTH = 96
MAX_VISITS = 100_000
DTYPES = {"Bool": "BOOL"}
for julia, canonical, sizes in (
    ("Int", "I", (8, 16, 32, 64)),
    ("UInt", "U", (8, 16, 32, 64)),
    ("Float", "F", (16, 32, 64)),
):
    DTYPES.update({f"{julia}{size}": f"{canonical}{size}" for size in sizes})

FIELDS = {
    ("Flux", "Chain"): ("layers",),
    ("Flux", "Dense"): ("weight", "bias", "activation"),
    ("Tracker", "TrackedArray"): ("tracker", "data", "grad"),
    ("Tracker", "Tracked"): ("ref", "f", "isleaf", "grad"),
}
JULIA_TAGS = {"symbol", "tuple", "svec", "ref", "datatype", "unionall", "array", "struct", "backref", "jl_bottom_type"}


def _value(item):
    if isinstance(item, pparse.Node):
        ctx = item.ctx()
        if ctx.kind == "str" and ctx.size <= 4096:
            return item.value
        if ctx.kind in ("document", "array") and item.is_loaded() and not ctx.pairs:
            return item.value
        return None
    return item


def _tag(item):
    tag = _value(item.get("tag")) if isinstance(item, dict) else None
    return tag if isinstance(tag, str) else None


def _list(item):
    value = _value(item)
    return value if isinstance(value, list) else []


def _type_parts(record):
    if _tag(record) != "datatype":
        return ()
    names = tuple(_value(value) for value in _list(record.get("name")))
    return names if all(isinstance(part, str) for part in names) else ()


def probe_bson_head(head):
    """A bounded structural Flux check for the shared BSON probe."""
    head = head[:4096]
    if b"Flux" not in head or b"datatype" not in head:
        return False
    view = Bson(defer_bytes=0).from_bytesio(io.BytesIO(head), recursion=pparse.RecursionControl(max_depth=12))
    for _, node in view._walk():
        parts = _type_parts(_value(node))
        if len(parts) >= 2 and parts[0] == "Flux":
            return True
    return False


class FluxTensor(pparse.Tensor):
    def __init__(self, record):
        self.record = record
        self.name = record["name"]

    def get_type(self):
        return self.record["type"]

    def get_shape(self):
        return list(self.record["shape"])

    def get_data_bytes(self):
        data = self.record["data"]
        return bytes(data.value if isinstance(data, pparse.Node) else data)

    def as_array(self):
        return self.as_numpy().tolist()

    def as_numpy(self):
        import numpy

        name = self.get_type()
        dtype = self.STTYPE_NP_MAP.get(name) or self.STTYPE_STRUCT.get(name)
        if dtype is None or self.record["size_matches"] is not True:
            raise pparse.UnsupportedFormatException(f"BSON.jl array {self.name} has no supported native dtype")
        return numpy.frombuffer(self.get_data_bytes(), numpy.dtype(dtype).newbyteorder("<")).reshape(
            self.get_shape(), order="F"
        )


class _Document:
    def __init__(self, root, base):
        self.root = root
        self.base = base
        self.refs = _list(root.get("_backrefs"))
        self.errors = []

    def resolve(self, node):
        """Return a local BSON node and the first table index used to reach it."""
        indexes = set()
        first = None
        while _tag(value := _value(node)) == "backref":
            index = value.get("ref")
            if type(index) is not int or not 1 <= index <= len(self.refs):
                self.errors.append(f"invalid BSON.jl backref {index!r}")
                return None, first
            if index in indexes or len(indexes) >= MAX_DEPTH:
                self.errors.append(f"cyclic or over-deep BSON.jl backref {index}")
                return None, first
            indexes.add(index)
            if first is None:
                first = index
            node = self.refs[index - 1]
        return node, first

    def unwrap(self, node):
        return _value(self.resolve(node)[0])

    def typename(self, node):
        value = self.unwrap(node)
        if _tag(value) == "ref":
            parts = tuple(_value(part) for part in _list(value.get("path")))
            return parts if all(isinstance(part, str) for part in parts) else ()
        return _type_parts(self.unwrap(value.get("type"))) if isinstance(value, dict) else ()

    def _named_fields(self, type_node):
        desc = self.unwrap(type_node)
        if _type_parts(desc)[-2:] != ("Core", "NamedTuple"):
            return ()
        params = _list(desc.get("params"))
        fields = self.unwrap(params[0]) if params else None
        if _tag(fields) != "tuple":
            return ()
        names = []
        for node in _list(fields.get("data")):
            symbol = self.unwrap(node)
            if _tag(symbol) != "symbol" or not isinstance(name := _value(symbol.get("name")), str):
                return ()
            names.append(name)
        return names

    def children(self, value):
        if isinstance(value, list):
            return enumerate(value)
        if not isinstance(value, dict):
            return ()
        tag = _tag(value)
        if tag == "struct":
            parts = _type_parts(self.unwrap(value.get("type")))
            fields = FIELDS.get(parts) or self._named_fields(value.get("type"))
            return ((fields[i] if i < len(fields) else i, item) for i, item in enumerate(_list(value.get("data"))))
        if tag in ("tuple", "svec", "array"):
            return enumerate(_list(value.get("data")))
        if tag is None:
            return value.items()
        return ()

    def array(self, value, name, reference):
        if _tag(value) != "array":
            return None
        shape = [_value(item) for item in _list(value.get("size"))]
        if not isinstance(_value(value.get("size")), list) or len(shape) > 1024:
            self.errors.append(f"invalid BSON.jl array rank at {name}")
            return None
        if any(type(dim) is not int or dim < 0 for dim in shape):
            self.errors.append(f"invalid BSON.jl array dimensions at {name}")
            return None
        desc = self.unwrap(value.get("type"))
        parts = _type_parts(desc)
        core = parts[-2:] if len(parts) >= 2 else ()
        dtype = DTYPES.get(core[1]) if core and core[0] in ("Core", "Base") else None
        if core == ("Base", "Complex"):
            params = _list(desc.get("params"))
            inner = _type_parts(self.unwrap(params[0]))[-2:] if len(params) == 1 else ()
            dtype = {("Core", "Float32"): "C64", ("Core", "Float64"): "C128"}.get(inner)
        data = value.get("data")
        if isinstance(data, bytes):
            nbytes, offset = len(data), None
        elif isinstance(data, pparse.Node) and data.ctx().kind == "bytes":
            nbytes, offset = data.ctx().size, data.tell() - self.base
        else:
            return None
        n = math.prod(shape)
        width = pparse.Tensor.STTYPE_SIZE.get(dtype)
        matches = None if width is None else n * width == nbytes
        return {
            "name": name,
            "julia_type": ".".join(parts),
            "shape": shape,
            "type": dtype,
            "offset": offset,
            "nbytes": nbytes,
            "elem_count": n,
            "size_matches": matches,
            "backref": reference,
            "data": data,
            "order": "F",
        }

    def inventory(self):
        pending = [
            (item, (key,), frozenset(), None) for key, item in reversed(tuple(self.root.items())) if key != "_backrefs"
        ]
        output = []
        visits = 0
        seen_data = {}
        while pending:
            node, path, active, alias = pending.pop()
            name = "/".join(map(str, path))
            target, reference = self.resolve(node)
            value = _value(target)
            if not isinstance(value, (dict, list)):
                continue
            key = id(target)
            if key in active:
                self.errors.append(f"cyclic BSON.jl data reference at {name}")
                continue
            visits += 1
            if visits > MAX_VISITS:
                self.errors.append("BSON.jl logical traversal limit exceeded")
                break
            if len(path) > MAX_DEPTH:
                self.errors.append(f"BSON.jl object nesting limit exceeded at {name}")
                continue
            resolved_ref = reference if reference is not None else alias
            tensor = self.array(value, name, resolved_ref)
            if tensor is not None:
                data = tensor["data"]
                tensor["alias_of"] = seen_data.setdefault(id(data), name) if isinstance(data, pparse.Node) else name
                if tensor["alias_of"] == name:
                    tensor["alias_of"] = None
                output.append(tensor)
                continue
            pending.extend(
                (child, (*path, part), active | {key}, resolved_ref)
                for part, child in reversed(list(self.children(value)))
            )
        return output

    def chain(self, node, name, tensors, depth=0, active=frozenset()):
        if depth >= 32:
            return {"errors": ["Flux Chain nesting limit exceeded"], "nodes": []}
        target = self.resolve(node)[0]
        if id(target) in active:
            return {"errors": ["cyclic Flux Chain reference"], "nodes": []}
        value = _value(target)
        if self.typename(target) != ("Flux", "Chain"):
            return {}
        fields = _list(value.get("data"))
        chain = self.unwrap(fields[0]) if fields else None
        if not isinstance(chain, (dict, list)):
            return {"errors": ["Flux Chain has no layer sequence"], "nodes": []}
        layers = list(self.children(chain))
        graph = {"name": name, "nodes": [], "edges": [], "inputs": [0], "outputs": [len(layers)], "errors": []}
        for i, (part, layer) in enumerate(layers):
            layer_name = f"{name}/layers/{part}"
            parts = self.typename(layer)
            layer_value = self.unwrap(layer)
            attributes = {}
            inputs = []
            if parts == ("Flux", "Dense"):
                data = _list(layer_value.get("data"))
                if len(data) >= 3:
                    attributes["activation"] = ".".join(self.typename(data[2]))
                for role in ("weight", "bias"):
                    prefix = f"{layer_name}/{role}"
                    found = next((t for t in tensors if t["name"] in (prefix, prefix + "/data")), None)
                    if found is not None:
                        inputs.append({"name": found["name"], "role": role, "offset": found["offset"]})
            subgraph = (
                self.chain(layer, layer_name, tensors, depth + 1, active | {id(target)})
                if parts == ("Flux", "Chain")
                else {}
            )
            graph["nodes"].append(
                {
                    "index": i,
                    "name": layer_name,
                    "op_type": ".".join(parts) or None,
                    "inputs": [i],
                    "outputs": [i + 1],
                    "parameters": inputs,
                    "attributes": attributes,
                    "subgraphs": [subgraph] if subgraph else [],
                }
            )
            graph["edges"].append({"producer": i - 1 if i else None, "tensor": i, "consumer": i})
        graph["edges"].append(
            {"producer": len(layers) - 1 if layers else None, "tensor": len(layers), "consumer": None}
        )
        return graph


class Flux(Bson):
    """Layout and arrays for a Flux or BSON.jl document."""

    def __init__(self, extraction=None, tolerant=True):
        super().__init__(extraction=extraction, tolerant=tolerant, defer_bytes=0)

    def _after_load(self):
        document = self._document()
        if document is None or not any(_tag(_value(node)) in JULIA_TAGS for _, node in self._walk()):
            raise pparse.UnsupportedFormatException("Missing BSON.jl tagged objects")

    def _document(self):
        docs = self.documents
        root = _value(docs[0]) if len(docs) == 1 else None
        return _Document(root, source_window(self._extraction)[1]) if isinstance(root, dict) else None

    def tensors(self):
        document = self._document()
        return [FluxTensor(item) for item in document.inventory()] if document is not None else []

    def tensor(self, name):
        for tensor in self.tensors():
            if tensor.name == name:
                return tensor
        raise KeyError(name)

    def metadata(self):
        doc = self._document()
        return (
            {}
            if doc is None
            else {"backref_count": len(doc.refs), "variables": [key for key in doc.root if key != "_backrefs"]}
        )

    def diagnostics(self):
        doc = self._document()
        if doc is None:
            return []
        doc.inventory()
        return doc.errors

    def graph(self, name="model"):
        doc = self._document()
        if doc is None or name not in doc.root:
            return {}
        return doc.chain(doc.root[name], name, doc.inventory())

    def opaque_regions(self):
        doc = self._document()
        if doc is None:
            return []
        known = {item["offset"] for item in doc.inventory() if item["size_matches"] is True}
        # Include typed array copies physically stored in the reference table.
        for _, node in self._walk():
            value = _value(node)
            if isinstance(value, dict):
                item = doc.array(value, "", None)
                if item is not None and item["size_matches"] is True:
                    known.add(item["offset"])
        return [
            {
                "kind": "opaque",
                "name": "/".join(map(str, payload.path)),
                "offset": payload.offset - doc.base,
                "length": payload.length,
                "evidence": "BSON.jl binary outside supported typed arrays",
            }
            for payload in self.payloads()
            if payload.kind == "binary" and payload.offset - doc.base not in known
        ]
