"""Espresso: join ``.net``, ``.shape`` and ``.weights`` into tensors and a graph."""

from __future__ import annotations

import io
import os
from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.base import View

_WIDTH = {"F32": 4, "F16": 2, "I8": 1}


def _plain(value: Any) -> Any:
    """A lazy JSON tree as plain dicts and lists (iterative)."""
    out: List[Any] = [None]
    work: List[Any] = [(value, out, 0)]
    while work:
        item, target, key = work.pop()
        while isinstance(item, pparse.Node):
            item = item.value
        if isinstance(item, dict):
            target[key] = copy = dict.fromkeys(item)
            work.extend((child, copy, name) for name, child in item.items())
        elif isinstance(item, list):
            target[key] = copy = [None] * len(item)
            work.extend((child, copy, index) for index, child in enumerate(item))
        else:
            target[key] = item
    return out[0]


def _names(text: Any) -> List[str]:
    return [name for name in str(text or "").split(",") if name]


class _Part(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.espresso"
    RESULT_KEY = "espresso"

    def __init__(self, kind: str, tolerant: bool = True) -> None:
        super().__init__(tolerant=tolerant)
        self.kind = kind

    def parser_options(self, fname: str) -> Dict[str, Any]:
        return {"kind": self.kind}


class Espresso(View):
    """Open the ``.net``; ``weights``/``shape`` default to the files beside it (by ``storage`` and stem)."""

    PARSER_MODULE = "thirdparty.pparse.lazy.espresso"
    RESULT_KEY = "espresso"
    DEFAULT_NAME = "model.espresso.net"
    PARSER_OPTIONS = {"kind": "net"}

    def __init__(self, weights: Any = None, shape: Any = None, tolerant: bool = True) -> None:
        super().__init__(tolerant=tolerant)
        self._companions = {"weights": weights, "shape": shape}
        self._parts: Dict[str, _Part] = {}
        self._directory: Optional[str] = None
        self._net: Optional[Dict[str, Any]] = None

    def open_fpath(self, fpath: str, recursion: Any = None) -> Any:
        self._directory = os.path.dirname(os.path.abspath(fpath))
        self._stem = os.path.basename(fpath).rsplit(".", 1)[0]
        return super().open_fpath(fpath, recursion=recursion)

    def net(self) -> Dict[str, Any]:
        if self._net is None:
            value = self.root_node().value
            document = _plain(value["json"]) if "json" in value else {}
            self._net = document if isinstance(document, dict) else {}
        return self._net

    def _companion(self, kind: str) -> Optional[_Part]:
        if kind not in self._parts:
            given = self._companions[kind]
            if given is None and self._directory is not None:
                # ``storage`` comes from the file: only its base name is used, inside the net's directory.
                name = os.path.basename(str(self.net().get("storage") or "")) if kind == "weights" else ""
                for candidate in (name, f"{self._stem}.{kind}"):
                    path = os.path.join(self._directory, candidate)
                    if candidate and os.path.isfile(path):
                        given = path
                        break
            if given is None:
                return None
            part = _Part(kind, tolerant=self.tolerant)
            if isinstance(given, (bytes, bytearray)):
                part.from_bytesio(io.BytesIO(bytes(given)), f"model.espresso.{kind}")
            else:
                part.open_fpath(str(given))
            self.errors.extend(part.errors)
            self._parts[kind] = part
        return self._parts[kind]

    def metadata(self) -> Dict[str, Any]:
        net = self.net()
        return {key: net[key] for key in ("format_version", "storage", "properties", "metadata_in_weights") if key in net}

    def regions(self) -> List[Dict[str, Any]]:
        found = [dict(region) for region in self.root_node().value.get("regions", [])]
        weights = self._companion("weights")
        if weights is not None:
            found += [dict(region, file="weights") for region in weights.root_node().value.get("regions", [])]
        return found

    def shapes(self) -> Dict[str, List[Any]]:
        """Per-tensor output shapes ``[n, k, w, h]`` from the ``.shape`` file."""
        part = self._companion("shape")
        if part is None or "json" not in part.root_node().value:
            return {}
        table = _plain(part.root_node().value["json"])
        table = table.get("layer_shapes") if isinstance(table, dict) else None
        return {
            name: [entry.get(key) for key in ("n", "k", "w", "h")]
            for name, entry in (table or {}).items()
            if isinstance(entry, dict)
        }

    def blobs(self) -> Dict[int, Dict[str, Any]]:
        part = self._companion("weights")
        if part is None:
            return {}
        return {blob["key"]: blob for blob in part.root_node().value.get("blobs", [])}

    def layers(self) -> List[Dict[str, Any]]:
        return [layer for layer in self.net().get("layers") or [] if isinstance(layer, dict)]

    @staticmethod
    def _expected(layer: Dict[str, Any], role: str) -> Optional[List[int]]:
        kind, biases = layer.get("type"), role == "blob_biases"
        if kind == "convolution":
            keys = ("C",) if biases else ("C", "K", "Nx", "Ny")
        elif kind == "inner_product":
            keys = ("nC",) if biases else ("nC", "nB")
        elif role == "blob_batchnorm_params":
            keys = ("C",)
        else:
            return None
        shape = [layer.get(key) for key in keys]
        if any(not isinstance(n, int) or n < 0 for n in shape):
            return None
        if kind == "convolution" and not biases:
            groups = layer.get("n_groups", 1)
            if isinstance(groups, int) and groups > 1 and shape[1] % groups == 0:
                shape[1] //= groups
        return [4, *shape] if role == "blob_batchnorm_params" else shape

    def tensors(self) -> List[Dict[str, Any]]:
        """One record per blob reference; ``offset``/``nbytes`` are in the weights file."""
        blobs, records = self.blobs(), []
        for number, layer in enumerate(self.layers()):
            references = {key: value for key, value in layer.items() if key.startswith("blob_")}
            if isinstance(layer.get("weights"), dict):
                references.update(layer["weights"])
            for role, key in references.items():
                if not isinstance(key, int):
                    continue
                if role.endswith("_f16"):
                    dtype = "F16"
                elif role.endswith(("_S8", "_int8")):
                    dtype = "I8"
                elif role.startswith("blob_"):
                    dtype = "F32"
                else:
                    dtype = None
                shape = self._expected(layer, role.replace("_f16", ""))
                blob = blobs.get(key)
                record = dict(
                    name=f"{layer.get('name', number)}.{role}", type=dtype, shape=shape, blob=key, offset=None, nbytes=None,
                    data=None,
                )
                if blob is not None:
                    record.update(offset=blob["offset"], data=blob.get("data"), blob_size=blob["size"])
                    needed = None
                    if shape is not None and dtype is not None:
                        needed = _WIDTH[dtype]
                        for n in shape:
                            needed *= n
                    if needed is not None and needed <= blob["size"]:
                        # Compiled biases are padded with zeros to four times their length.
                        record.update(nbytes=needed, padding_bytes=blob["size"] - needed)
                    else:
                        record.update(shape=None, nbytes=blob["size"])
                records.append(record)
        return records

    def graph(self) -> Dict[str, Any]:
        nodes, edges, produced, consumed, free = [], [], {}, set(), []
        for index, layer in enumerate(self.layers()):
            inputs, outputs = _names(layer.get("bottom")), _names(layer.get("top"))
            for name in inputs:
                consumed.add(name)
                if name in produced:
                    edges.append(dict(producer=produced[name], tensor=name, consumer=index))
                elif name not in free:
                    free.append(name)
            for name in outputs:
                produced[name] = index
            attributes = {
                key: value for key, value in layer.items() if key not in ("type", "name", "top", "bottom", "weights")
            }
            nodes.append(
                dict(index=index, name=layer.get("name"), op_type=layer.get("type"), inputs=inputs, outputs=outputs, attributes=attributes)
            )
        errors = []
        shapes = self.shapes()
        return dict(
            nodes=nodes, edges=edges, inputs=free, outputs=[name for name in produced if name not in consumed],
            shapes=shapes, errors=errors,
        )
