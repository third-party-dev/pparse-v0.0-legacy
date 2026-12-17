"""Keras view: layers, tensors, graph and provenance over ``lazy/keras`` (docs/formats/FORMAT-keras.md).

The tree holds the carrier's parse (zip, HDF5, JSON). This view reads the layer structure out of it:

- legacy HDF5 model or weights: root attributes ``model_config`` / ``keras_version`` / ``backend``, group
  ``model_weights`` with ``layer_names`` and per-layer ``weight_names`` (``legacy_h5_format.py``);
- Keras 3 weights (``.weights.h5``, the member of ``.keras``, a shard): every group named ``vars`` holds the
  variables of one layer as datasets ``0``, ``1``, ...; its ``name`` attribute is the layer name;
- ``.keras``: ``config.json`` is the model config and ``metadata.json`` the provenance;
- ``.weights.json``: the shard index; shards are looked for beside it.

Nothing is executed or imported from Keras. JSON is read with the standard library under a byte limit.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.keras import meta
from thirdparty.pparse.lib.derive import SourceWindow, source_window
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.hdf5 import Hdf5

# Longest chain of nested models (a layer that is itself a model) the graph follows.
MAX_NESTING = 64
# Biggest dataset a tensor reads at once.
MAX_TENSOR = 1 << 30
# HDF5 dtype attribute values Keras 3 writes for variables HDF5 has no type for (``saving_lib.py``: bfloat16).
ATTR_DTYPES = {"bfloat16": "BF16"}


def _text(value: Any) -> str:
    return value.decode("utf-8", "replace") if isinstance(value, (bytes, bytearray)) else str(value)


def _strings(value: Any) -> List[str]:
    """A string-array attribute as a list of ``str`` (``[]`` for an empty or scalar-less value)."""
    if isinstance(value, (list, tuple)):
        out: List[str] = []
        for item in value:
            out.extend(_strings(item))
        return out
    if value is None or isinstance(value, dict):
        return []
    return [_text(value)]


def _json(raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        return None


class KerasTensor(pparse.Tensor):
    """One variable of a Keras file.

    Attributes:
        name: ``<layer>/<weight>`` (legacy: the weight name Keras stored, e.g. ``seq/d1/kernel``;
            Keras 3: ``<layer name>/<index>``).
        layer: The layer name, ``None`` for an optimizer variable of a legacy file.
        role: ``weight``, ``optimizer`` or ``metric``.
        path: The dataset's path in the HDF5 file.
    """

    def __init__(self, keras: Keras, hdf5: Hdf5, name: str, layer: Optional[str], role: str, path: str, dataset: Any) -> None:
        self._keras = keras
        self._hdf5 = hdf5
        self.name = name
        self.layer = layer
        self.role = role
        self.path = path
        self._dataset = dataset
        self._attrs: Optional[Dict[str, Any]] = None
        dtype = dataset.dtype or {}
        self.nbytes: Optional[int] = None
        if dataset.shape is not None and "size" in dtype:
            self.nbytes = dtype["size"] * _count(dataset.shape)


    def get_type(self) -> str:
        dtype = self._dataset.dtype or {}
        if dtype.get("class") == "opaque":
            if self._attrs is None:
                self._attrs = self._hdf5.attrs(self.path)
            declared = self._attrs.get("dtype")
            if isinstance(declared, str) and declared in ATTR_DTYPES:
                return ATTR_DTYPES[declared]
            return f"OPAQUE{dtype.get('size', 0)}"
        return dtype.get("name") or f"{dtype.get('class', 'unknown')}{dtype.get('size', 0)}".upper()


    def get_shape(self) -> List[int]:
        return list(self._dataset.shape or [])


    def get_offsets(self) -> List[int]:
        ranges = self._dataset.ranges or []
        return [ranges[0][0], ranges[0][0] + sum(length for _, length in ranges)] if ranges else []


    def get_data_bytes(self) -> bytes:
        return self._hdf5.read(self.path)


    def as_array(self) -> Any:
        return self.as_numpy().ravel().tolist()


    def as_numpy(self) -> numpy.ndarray:
        raw = self.get_data_bytes()
        kind = self.get_type()
        shape = self.get_shape()
        if kind == "BF16":
            wide = numpy.frombuffer(raw, dtype="<u2").astype(numpy.uint32) << 16
            return wide.view(numpy.float32).reshape(shape)
        info = self._dataset.dtype or {}
        if info.get("class") not in ("float", "fixed"):
            raise pparse.UnsupportedFormatException(f"{self.path}: no numpy type for {kind}")
        letter = "f" if info["class"] == "float" else ("i" if info.get("signed") else "u")
        return numpy.frombuffer(raw, dtype=f"{info['order']}{letter}{info['size']}").reshape(shape)


def _count(shape: List[int]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total


class Keras(View):
    """Keras files: ``.keras``, legacy ``.h5``, ``.weights.h5`` and ``.weights.json`` shard indexes."""

    PARSER_MODULE = "thirdparty.pparse.lazy.keras"
    RESULT_KEY = "keras"
    DEFAULT_NAME = "unnamed.keras"


    def __init__(self, extraction: Optional[pparse.BytesExtraction] = None, tolerant: bool = True) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self._h5: Optional[Hdf5] = None
        self._tensors: Optional[List[KerasTensor]] = None
        self._notes: List[str] = []


    # ----- what the file is -----


    def _value(self) -> Dict[str, Any]:
        value = self.root_node()._value
        return value if isinstance(value, dict) else {}


    @property
    def kind(self) -> Optional[str]:
        """The carrier: ``hdf5``, ``zip`` or ``index``."""
        return self._value().get("kind")


    def hdf5(self) -> Optional[Hdf5]:
        """The HDF5 view of the weights (the file, or the ``model.weights.h5`` member), or ``None``."""
        if self._h5 is None:
            node = self._value().get("hdf5")
            if not isinstance(node, pparse.Node):
                return None
            self._h5 = Hdf5(node.ctx().parser().source(), tolerant=self.tolerant)
        return self._h5


    def layout(self) -> Optional[str]:
        """``native`` (a ``.keras`` zip), ``legacy`` (HDF5 model/weights with attributes), ``weights`` (Keras 3 store) or ``index``."""
        kind = self.kind
        if kind == "zip":
            return "native"
        if kind == "index":
            return "index"
        h5 = self.hdf5()
        root = h5.root if h5 is not None else None
        value = h5._loaded(root) if h5 is not None else None
        if not value:
            return None
        links = value.get("links", {})
        if "model_weights" in links or "layer_names" in value["attributes"] or "keras_version" in value["attributes"]:
            return "legacy"
        if "vars" in links or "layers" in links or "_layer_checkpoint_dependencies" in links:
            return "weights"
        return None


    def members(self) -> Dict[str, Dict[str, Any]]:
        """The zip members of a ``.keras``: ``name``, ``child``, ``compression``, ``size``."""
        return dict(self._value().get("members", {}))


    def _member(self, name: str) -> Optional[bytes]:
        member = self._value().get("members", {}).get(name)
        if not member or member["child"] is None:
            return None
        zip_node = self._value()["zip"]
        child = zip_node.ctx().parser().source().children()[member["child"]]
        size = source_window(child)[2]
        if size is None or size > meta.MAX_JSON:
            self._notes.append(f"{name}: too large or of unknown size")
            return None
        window = SourceWindow(child)
        return window.read(window.start, size)


    # ----- model config and provenance -----


    def config(self) -> Optional[Dict[str, Any]]:
        """The model config: ``config.json`` (``.keras``) or the ``model_config`` attribute (legacy). ``None`` for weights only."""
        layout = self.layout()
        if layout == "native":
            document = _json(self._member(meta.CONFIG_MEMBER) or b"")
        elif layout == "legacy":
            h5 = self.hdf5()
            text = self._joined(h5.attrs("/"), "model_config") if h5 is not None else None
            document = _json(text.encode()) if text else None
        else:
            return None
        return document if isinstance(document, dict) else None


    @staticmethod
    def _joined(attrs: Dict[str, Any], name: str) -> Optional[str]:
        """An attribute, or its ``name0``, ``name1`` ... chunks joined (Keras splits values over 64512 bytes)."""
        if name in attrs:
            return _text(attrs[name])
        chunks, index = [], 0
        while f"{name}{index}" in attrs and index < 1 << 16:
            chunks.append(_text(attrs[f"{name}{index}"]))
            index += 1
        return "".join(chunks) if chunks else None


    def metadata(self) -> Dict[str, Any]:
        """Provenance: ``layout``, ``keras_version``, ``backend``, ``date_saved``, ``training_config``, model ``class_name`` and ``name``."""
        out: Dict[str, Any] = {"layout": self.layout()}
        layout = out["layout"]
        if layout == "native":
            document = _json(self._member(meta.METADATA_MEMBER) or b"")
            if isinstance(document, dict):
                out.update({key: document[key] for key in ("keras_version", "date_saved") if key in document})
        elif layout in ("legacy", "weights"):
            h5 = self.hdf5()
            if h5 is not None:
                attrs = h5.attrs("/")
                for key in ("keras_version", "backend"):
                    if key in attrs:
                        out[key] = _text(attrs[key])
                text = self._joined(attrs, "training_config")
                training = _json(text.encode()) if text else None
                if training is not None:
                    out["training_config"] = training
        config = self.config()
        if config:
            out["class_name"] = config.get("class_name")
            inner = config.get("config")
            if isinstance(inner, dict):
                out["name"] = inner.get("name")
            if "compile_config" in config:
                out["compile_config"] = config["compile_config"]
        return out


    # ----- tensors -----


    def _hdf5_tensors(self, h5: Hdf5) -> Iterator[KerasTensor]:
        by_path = {dataset.path: dataset for dataset in h5.datasets()}
        layout = self.layout()
        seen = set()
        if layout == "legacy":
            for name, layer, role, path in self._legacy_names(h5, by_path):
                if path in by_path and path not in seen:
                    seen.add(path)
                    yield KerasTensor(self, h5, name, layer, role, path, by_path[path])
            return
        for path, dataset in sorted(by_path.items(), key=lambda item: _sort_key(item[0])):
            parent, _, leaf = path.rpartition("/")
            if not (parent.endswith("/vars") or parent == "/vars"):
                continue
            attrs = self._group_name(h5, parent)
            role = "optimizer" if parent.startswith("/optimizer/") else "metric" if parent.startswith("/metrics") else "weight"
            name = f"{attrs}/{leaf}" if attrs else path.lstrip("/")
            yield KerasTensor(self, h5, name, attrs, role, path, dataset)


    @staticmethod
    def _group_name(h5: Hdf5, path: str) -> Optional[str]:
        try:
            value = h5.attrs(path).get("name")
        except KeyError:
            return None
        return _text(value) if value is not None else None


    def _legacy_names(self, h5: Hdf5, by_path: Dict[str, Any]) -> Iterator[Tuple[str, Optional[str], str, str]]:
        """``(weight name, layer, role, dataset path)`` from ``layer_names`` / ``weight_names`` (legacy files)."""
        base = "/model_weights" if h5.get("/model_weights") is not None else ""
        scope = h5.attrs(base or "/")
        for layer in _strings(self._joined_list(scope, "layer_names")):
            try:
                names = _strings(self._joined_list(h5.attrs(f"{base}/{layer}"), "weight_names"))
            except KeyError:
                continue
            for weight in names:
                yield weight, layer, "weight", f"{base}/{layer}/{weight}"
        if h5.get("/optimizer_weights") is not None:
            for weight in _strings(self._joined_list(h5.attrs("/optimizer_weights"), "weight_names")):
                yield weight, None, "optimizer", f"/optimizer_weights/{weight}"


    @staticmethod
    def _joined_list(attrs: Dict[str, Any], name: str) -> Any:
        if name in attrs:
            return attrs[name]
        parts: List[Any] = []
        index = 0
        while f"{name}{index}" in attrs and index < 1 << 16:
            parts.append(attrs[f"{name}{index}"])
            index += 1
        return parts


    def shards(self) -> List[Dict[str, Any]]:
        """For a ``.weights.json`` index: ``{"file", "path", "present", "variables"}`` per shard file, in index order."""
        if self.kind != "index":
            return []
        node = self._value().get("json")
        document = _plain(node.value) if isinstance(node, pparse.Node) else None
        weight_map = document.get("weight_map") if isinstance(document, dict) else None
        if not isinstance(weight_map, dict):
            return []
        order: Dict[str, List[str]] = {}
        for variable, files in weight_map.items():
            for file in files if isinstance(files, list) else [files]:
                if isinstance(file, str):
                    order.setdefault(file, []).append(variable)
        base = os.path.dirname(self._extraction.name() or "")
        out = []
        for file, variables in order.items():
            # A shard is a plain file name beside the index: no separators, no parent references.
            safe = file == os.path.basename(file) and file not in ("", ".", "..")
            path = os.path.join(base, file) if safe else None
            out.append({"file": file, "path": path, "present": bool(path and os.path.isfile(path)), "variables": variables})
        return out


    def tensors(self) -> List[KerasTensor]:
        """Every variable: weights, then optimizer variables. For an index, those of the shards that are present."""
        if self._tensors is None:
            found: List[KerasTensor] = []
            if self.kind == "index":
                for shard in self.shards():
                    if shard["present"]:
                        child = Keras(tolerant=self.tolerant).open_fpath(shard["path"])
                        found.extend(child.tensors())
            else:
                h5 = self.hdf5()
                if h5 is not None:
                    found.extend(self._hdf5_tensors(h5))
            self._tensors = found
        return self._tensors


    # ----- graph -----


    def layers(self) -> List[Dict[str, Any]]:
        """The layers of the model config: ``index``, ``name``, ``class_name``, ``config``. Empty without a config."""
        config = self.config()
        inner = config.get("config") if config else None
        layers = inner.get("layers") if isinstance(inner, dict) else None
        if not isinstance(layers, list):
            return []
        return [_layer(index, layer) for index, layer in enumerate(layers) if isinstance(layer, dict)]


    def graph(self) -> Optional[Dict[str, Any]]:
        """Nodes, edges, inputs and outputs of the model config (the interim ``pparse-graph`` shape of darknet and tflite).

        ``nodes`` carry ``index``, ``op`` (the layer class), ``name``, ``inputs`` (source node indexes), ``attributes``
        (the layer config), ``tensors`` (names of its variables) and, for a layer that is itself a model, ``subgraph``.
        ``edges`` are ``source``, ``target``, ``position``, ``output`` (tensor index of the source) and ``call``.
        ``None`` when the file has no model config.
        """
        config = self.config()
        if not config:
            return None
        by_layer: Dict[str, List[str]] = {}
        for tensor in self.tensors():
            if tensor.layer:
                by_layer.setdefault(tensor.layer, []).append(tensor.name)
        root = _graph_of(config)
        pending: List[Tuple[Dict[str, Any], int]] = [(root, 0)]
        while pending:
            graph, depth = pending.pop()
            for node in graph["nodes"]:
                node["tensors"] = by_layer.get(node["name"], [])
                sub = node.pop("_config")
                if sub is not None:
                    if depth + 1 >= MAX_NESTING:
                        node["subgraph"] = None
                        self._notes.append(f"{node['name']}: nesting deeper than {MAX_NESTING}")
                    else:
                        node["subgraph"] = _graph_of(sub)
                        pending.append((node["subgraph"], depth + 1))
        root["class_name"] = config.get("class_name")
        return root


    def check_graph(self, graph: Optional[Dict[str, Any]] = None) -> List[str]:
        """Consistency problems of a graph and its subgraphs: an edge to a node that does not exist, a missing input or output."""
        graph = graph if graph is not None else self.graph()
        problems: List[str] = []
        pending = [("", graph)] if graph else []
        while pending:
            path, current = pending.pop()
            count = len(current["nodes"])
            for edge in current["edges"]:
                if not (0 <= edge["source"] < count and 0 <= edge["target"] < count):
                    problems.append(f"{path or 'model'}: edge {edge['source']} -> {edge['target']} outside {count} nodes")
            for key in ("inputs", "outputs"):
                for index in current[key]:
                    if not 0 <= index < count:
                        problems.append(f"{path or 'model'}: {key[:-1]} {index} outside {count} nodes")
            pending.extend((f"{path}/{n['name']}", n["subgraph"]) for n in current["nodes"] if n.get("subgraph"))
        return problems


    # ----- regions and coverage -----


    def regions(self) -> List[Tuple[int, int, str]]:
        """``(offset, length, name)`` of what is located, offsets in the file. HDF5 regions of the weights come from the HDF5 view."""
        found: List[Tuple[int, int, str]] = []
        h5 = self.hdf5()
        if self.kind == "zip":
            for name, member in self.members().items():
                if name == meta.WEIGHTS_MEMBER and h5 is not None:
                    continue
                child = self._member_range(member)
                if child:
                    found.append((child[0], child[1], f"zip member {name}"))
        if h5 is not None:
            found.extend(h5.regions())
        return sorted(found)


    def _member_range(self, member: Dict[str, Any]) -> Optional[Tuple[int, int]]:
        if member["child"] is None:
            return None
        child = self._value()["zip"].ctx().parser().source().children()[member["child"]]
        _data, start, size = source_window(child)
        return None if size is None else (start, size)


    def gap_regions(self) -> List[Dict[str, Any]]:
        """Unlocated bytes of the weights HDF5 as ``opaque`` regions (see ``Hdf5.gap_regions``)."""
        h5 = self.hdf5()
        return h5.gap_regions() if h5 is not None else []


    def coverage(self) -> Dict[str, int]:
        """``total``, ``parsed`` and ``unparsed`` bytes of the file.

        For a ``.keras`` the zip's own structure (headers, central directory) and the JSON members count as parsed;
        the unparsed bytes are the HDF5 gaps and any member that is not read (``assets/``).
        """
        total = source_window(self._extraction)[2] or 0
        if self.kind == "hdf5":
            return self.hdf5().coverage()
        unparsed = sum(region["length"] for region in self.gap_regions())
        for name, member in self.members().items():
            if name.startswith(meta.ASSETS_PREFIX) and not name.endswith("/"):
                span = self._member_range(member)
                unparsed += span[1] if span else 0
        return {"total": total, "parsed": total - unparsed, "unparsed": unparsed}


# ----- graph building (no recursion: one level per call) -----


def _sort_key(path: str) -> Tuple[Any, ...]:
    return tuple((0, int(part), "") if part.isdigit() else (1, 0, part) for part in path.split("/"))


def _plain(value: Any) -> Any:
    """Project loaded JSON nodes to plain values without Python recursion."""
    result: List[Any] = [None]
    pending: List[Tuple[Any, Any, Any]] = [(result, 0, value)]
    while pending:
        parent, key, item = pending.pop()
        if isinstance(item, pparse.Node):
            item = item._value
        if isinstance(item, list):
            target: List[Any] = [None] * len(item)
            parent[key] = target
            pending.extend((target, i, child) for i, child in enumerate(item))
        elif isinstance(item, dict):
            mapping: Dict[Any, Any] = dict.fromkeys(item)
            parent[key] = mapping
            pending.extend((mapping, name, child) for name, child in item.items())
        else:
            parent[key] = item
    return result[0]


def _layer(index: int, layer: Dict[str, Any]) -> Dict[str, Any]:
    config = layer.get("config") if isinstance(layer.get("config"), dict) else {}
    return {"index": index, "name": layer.get("name") or config.get("name"), "class_name": layer.get("class_name"), "config": config}


def _history(call: Any) -> Iterator[Tuple[str, int, int]]:
    """``(layer name, call index, output index)`` of every tensor a layer call consumes, in argument order.

    Keras 3 stores a call as ``{"args": [...], "kwargs": {...}}`` with ``__keras_tensor__`` objects whose ``keras_history``
    names the producer; Keras 2 stores a list of ``[name, call, output, kwargs]``.
    """
    if isinstance(call, list):
        for entry in call:
            if isinstance(entry, list) and len(entry) >= 3 and isinstance(entry[0], str):
                yield entry[0], int(entry[1]), int(entry[2])
        return
    stack: List[Any] = [call.get("args", []) if isinstance(call, dict) else []]
    stack.append(call.get("kwargs", {})) if isinstance(call, dict) else None
    stack.reverse()
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            history = item.get("config", {}).get("keras_history") if item.get("class_name") == "__keras_tensor__" else None
            if isinstance(history, list) and len(history) >= 3 and isinstance(history[0], str):
                yield history[0], int(history[1]), int(history[2])
            elif history is None:
                stack.extend(reversed(list(item.values())))
        elif isinstance(item, list):
            stack.extend(reversed(item))


def _graph_of(config: Dict[str, Any]) -> Dict[str, Any]:
    """The graph of one model config (its direct layers only; a nested model is left as ``_config``)."""
    inner = config.get("config") if isinstance(config.get("config"), dict) else {}
    layers = [layer for layer in inner.get("layers", []) if isinstance(layer, dict)] if isinstance(inner.get("layers"), list) else []
    index_of = {layer.get("name") or (layer.get("config") or {}).get("name"): i for i, layer in enumerate(layers)}
    functional = any("inbound_nodes" in layer for layer in layers)
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    for i, layer in enumerate(layers):
        item = _layer(i, layer)
        sub = layer if isinstance(layer.get("config"), dict) and isinstance(layer["config"].get("layers"), list) else None
        nodes.append({"index": i, "op": item["class_name"], "name": item["name"], "inputs": [],
                      "attributes": item["config"], "tensors": [], "subgraph": None, "_config": sub})  # fmt: skip
        if functional:
            for call, entry in enumerate(layer.get("inbound_nodes") or []):
                for position, (source, source_call, output) in enumerate(_history(entry)):
                    if source in index_of:
                        edges.append({"source": index_of[source], "target": i, "position": position, "output": output, "call": call, "source_call": source_call})  # fmt: skip
                        nodes[i]["inputs"].append(index_of[source])
                    else:
                        edges.append({"source": -1, "target": i, "position": position, "output": output, "call": call, "source_call": source_call, "unresolved": source})  # fmt: skip
        elif i > 0:
            edges.append({"source": i - 1, "target": i, "position": 0, "output": 0, "call": 0, "source_call": 0})
            nodes[i]["inputs"].append(i - 1)
    # An edge whose producer is not a layer of this model is reported by ``check_graph``.
    if functional:
        inputs = _endpoints(inner.get("input_layers"), index_of)
        outputs = _endpoints(inner.get("output_layers"), index_of)
    else:
        inputs, outputs = ([0], [len(layers) - 1]) if layers else ([], [])
    return {"name": inner.get("name"), "nodes": nodes, "edges": edges, "inputs": inputs, "outputs": outputs}


def _endpoints(value: Any, index_of: Dict[Any, int]) -> List[int]:
    """Layer indexes of ``input_layers`` / ``output_layers``: a list of ``[name, call, output]``, or one such triple."""
    if isinstance(value, list) and value and isinstance(value[0], str):
        value = [value]
    out = []
    for entry in value if isinstance(value, list) else []:
        if isinstance(entry, list) and entry and entry[0] in index_of:
            out.append(index_of[entry[0]])
        else:
            out.append(-1)
    return out
