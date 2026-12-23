"""MegEngine graph dumps: constants, operator list and graph. See docs/formats/FORMAT-megengine.md."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.fbs import get, items, union_type, unwrap

# dtype.fbs DTypeEnum -> (dtype name, element bits)
_DTYPES = (
    ("F32", 32), ("U8", 8), ("I8", 8), ("I16", 16), ("I32", 32), ("I1", 1), ("I2", 2), ("I4", 4), ("BYTE", 8),
    ("F16", 16), ("U4", 4), ("U8", 8), ("I32", 32), ("I8", 8), ("U4", 4), ("I4", 4), ("I16", 16), ("BF16", 16),
    ("BOOL", 8), ("U16", 16), ("I1", 1), ("C64", 64),
)
_QUANTIZED = (11, 12, 13, 14, 15, 16, 20)


def _text(value: Any) -> Any:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else value


def _scalars(table: Any, key: str) -> list:
    return [unwrap(item) for item in get(table, key, [])]


def _plain(value: Any, depth: int = 0) -> Any:
    value = unwrap(value)
    if isinstance(value, dict):
        return {key: _plain(child, depth + 1) for key, child in value.items()} if depth < 3 else "..."
    if isinstance(value, (list, tuple)):
        return [_plain(child, depth + 1) for child in value] if len(value) <= 64 else f"<{len(value)} values>"
    return _text(value)


def _dtype(table: Any) -> Dict[str, Any]:
    dtype = get(table, "dtype")
    if dtype is None:
        return dict(type=None)
    code = get(dtype, "type", 0)
    if isinstance(code, str):
        return dict(type=code)
    record = dict(type=_DTYPES[code][0] if 0 <= code < len(_DTYPES) else None, dtype_code=code)
    if code in _QUANTIZED:
        param = get(dtype, "param_type") or get(dtype, "param")
        record["quant"] = dict(scale=get(param, "scale"), zero_point=get(param, "zero_point", 0))
    return record


class MegEngine(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.megengine"
    RESULT_KEY = "megengine"
    DEFAULT_NAME = "unnamed.mge"

    def _value(self) -> Dict[str, Any]:
        return self.root_node().value

    def _model(self) -> dict:
        """The ``Model`` table; ``{}`` for v1 dumps and packed containers."""
        value = self._value()
        model = value.get("model")
        if value.get("format") != "fbs-v2" or model is None:
            return {}
        return unwrap(get(model, "root_table")) or {}

    def metadata(self) -> Dict[str, Any]:
        value = self._value()
        found = {key: value.get(key) for key in ("format", "test_cases")}
        if value.get("format") == "packed":
            found["models"] = [
                {key: _text(child) for key, child in (_plain(get(entry, "header")) or {}).items()}
                for entry in items(get(value.get("model"), "root_table"), "models")
            ]
            return found
        model = self._model()
        if not model:
            return found
        version = get(model, "mge_version", 0)
        metadata = get(model, "metadata")
        user_info = (metadata or {}).get("user_info")
        user_info = unwrap(user_info)
        found.update(
            mge_version=f"{version // 100000}.{version // 100 % 1000}.{version % 100}",
            model_version=get(model, "model_version"), operators=len(items(model, "oprs")),
            tensors=len(items(model, "middle_tensors")), graph_modified=get(metadata, "graph_modified"),
            optimize_options=get(metadata, "optimize_options"),
            # A pickle; reported as bytes, never unpickled.
            user_info=user_info.encode() if isinstance(user_info, str) else user_info,
        )
        return found

    def regions(self) -> List[Dict[str, Any]]:
        value = self._value()
        window = SourceWindow(self._extraction)
        found = [dict(region) for region in value.get("regions", [])]
        for region in found:
            if region["length"] is None:
                region["length"] = window.remaining(window.start + region["offset"])
        if value.get("format") == "packed" and value.get("model") is not None:
            for number, entry in enumerate(items(get(value["model"], "root_table"), "models")):
                for part in ("info", "data"):
                    node = (get(entry, part) or {}).get("data")
                    span = self._span(value["model"], node)
                    if span:
                        found.append(dict(kind="embedded", name=f"model{number}.{part}", offset=span[0],
                                          length=span[1], evidence="pack_model.fbs; may be encrypted"))
        return found

    def _span(self, model: pparse.Node, node: Any) -> Optional[tuple]:
        """``(offset in the file, length)`` of a byte vector inside the embedded buffer."""
        if not isinstance(node, pparse.Node):
            return None
        window = SourceWindow(model.ctx().parser().source())
        head = window.read(node.tell(), 4)
        if len(head) != 4:
            return None
        return node.tell() + 4 - SourceWindow(self._extraction).start, int.from_bytes(head, "little")

    def _names(self) -> list:
        return [_text(get(t, "name", "")) or f"#{i}" for i, t in enumerate(items(self._model(), "middle_tensors"))]

    def tensors(self) -> List[Dict[str, Any]]:
        """Tensors stored with their operators (constants). ``offset`` is in the file."""
        model = self._model()
        names = self._names()
        found = []
        window = SourceWindow(self._extraction)
        for op in items(model, "oprs"):
            outputs = _scalars(op, "outputs")
            for position, tensor in enumerate(items(op, "tensors")):
                name = _text(get(tensor, "name"))
                if not name and position < len(outputs) and outputs[position] < len(names):
                    name = names[outputs[position]]
                shape = _scalars(tensor, "shape")
                record = dict(name=name, shape=shape, op=_text(get(op, "name")), offset=None, nbytes=None, data=None)
                record.update(_dtype(tensor))
                span = self._span(self._value()["model"], tensor.get("data"))
                if span:
                    record.update(offset=span[0], nbytes=span[1])
                    data = window.read(window.start + span[0], span[1])
                    record["data"] = data if len(data) == span[1] else None
                    code = record.get("dtype_code")
                    if code is not None and 0 <= code < len(_DTYPES):
                        count = 1
                        for dim in shape[:16]:
                            count *= dim
                        expected = (count * _DTYPES[code][1] + 7) // 8
                        if expected != span[1]:
                            record["size_mismatch"] = expected
                found.append(record)
        return found

    def graph(self) -> Dict[str, Any]:
        model = self._model()
        names = self._names()
        nodes, edges, errors = [], [], []
        producer: Dict[int, int] = {}

        def name(index: int) -> str:
            if not 0 <= index < len(names):
                errors.append(f"tensor id {index} is out of range")
                return f"#{index}"
            return names[index]

        for index, op in enumerate(items(model, "oprs")):
            inputs, outputs = _scalars(op, "inputs"), _scalars(op, "outputs")
            for tensor in inputs:
                if tensor in producer:
                    edges.append(dict(producer=producer[tensor], tensor=name(tensor), consumer=index))
                else:
                    errors.append(f"tensor {name(tensor)} of operator {index} has no producer")
            for tensor in outputs:
                producer[tensor] = index
            param = op.get("param_type")
            attributes = _plain(param) if isinstance(unwrap(param), dict) else {}
            node = dict(
                index=index, name=_text(get(op, "name")) or (name(outputs[0]) if outputs else f"op{index}"),
                op_type=_text(get(op, "type", "")), op_version=get(op, "opr_version", 0),
                inputs=[name(i) for i in inputs], outputs=[name(i) for i in outputs], attributes=attributes,
            )
            if isinstance(unwrap(param), dict):
                node["param_type"] = union_type(param)
            nodes.append(node)
        graph_inputs = [n for node in nodes if node["op_type"] == "Host2DeviceCopy" for n in node["outputs"]]
        outputs = [name(get(v, "compact_id", 0)) for v in items(model, "output_vars_idx")]
        return dict(nodes=nodes, edges=edges, inputs=graph_inputs, outputs=outputs, errors=errors)
