"""Kalray KaNN graphs (``.kgraph``) over the schema-driven FlatBuffers reader. See docs/formats/FORMAT-kann.md.

The file is ``kann.Model``: graphs of named arcs and nodes. Weights are node ``params``; the public zoo
files declare them (name, type, shape) without values.
"""

from __future__ import annotations

from typing import Any, Dict, List

from thirdparty.pparse.lazy.flatbuffers import KANN_OPTIONS
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.fbs import get, items, root_table

_DTYPES = dict(
    float16="F16", float32="F32", float64="F64", bfloat16="BF16", int8="I8", int16="I16", int32="I32",
    int64="I64", uint8="U8", uint16="U16", uint32="U32", uint64="U64",
)
_FIELDS = ("list_string", "list_float", "list_int", "list_uint", "value_string", "value_float", "value_int", "value_uint")
MAX_DEPTH = 32


def _data(data: Any) -> Any:
    """The value of a ``kann.Data`` table. FlatBuffers omits scalars equal to 0, so ``type`` decides."""
    if not data:
        return None
    for field in _FIELDS:
        value = get(data, field)
        if value is not None:
            return [get({"v": item}, "v") for item in value] if field.startswith("list_") else value
    kind = get(data, "type", "")
    if kind.endswith("[]"):
        return []
    if kind == "string":
        return ""
    return 0 if kind else None


def _attributes(table: Any, depth: int = 0) -> Dict[str, Any]:
    found = {}
    for item in items(table, "attributes"):
        name = get(item, "name", "")
        if get(item, "type") == "attributes":
            found[name] = _attributes(item, depth + 1) if depth < MAX_DEPTH else {}
        else:
            found[name] = _data(get(item, "value"))
    return found


class Kann(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.flatbuffers"
    RESULT_KEY = "flatbuffers"
    DEFAULT_NAME = "model.kgraph"
    PARSER_OPTIONS = KANN_OPTIONS

    def _nodes(self):
        """``(graph number, node table)`` over every graph."""
        for number, graph in enumerate(items(root_table(self), "graph")):
            for node in items(graph, "nodes"):
                yield number, node

    def metadata(self) -> Dict[str, Any]:
        graphs = items(root_table(self), "graph")
        return dict(
            graphs=len(graphs),
            arcs=sum(len(get(g, "arcs", [])) for g in graphs),
            nodes=sum(len(get(g, "nodes", [])) for g in graphs),
        )

    def arcs(self) -> List[Dict[str, Any]]:
        return [
            dict(graph=number, name=get(arc, "name"), type=get(arc, "type"), attributes=_attributes(arc))
            for number, graph in enumerate(items(root_table(self), "graph"))
            for arc in items(graph, "arcs")
        ]

    def tensors(self) -> List[Dict[str, Any]]:
        records = []
        for number, node in self._nodes():
            for param in items(node, "params"):
                kind = get(param, "type")
                record = dict(
                    name=f"{get(node, 'name', '')}/{get(param, 'name', '')}",
                    type=_DTYPES.get(kind),
                    source_type=kind,
                    shape=list(get(param, "shape", [])),
                    data=_data(get(param, "value")),
                )
                scale = _data(get(param, "scale"))
                if scale is not None:
                    record.update(scale=scale, zero_point=_data(get(param, "zero_point")))
                records.append(record)
        return records

    def graph(self) -> Dict[str, Any]:
        nodes, errors, producer = [], [], {}
        for index, (number, node) in enumerate(self._nodes()):
            outputs = [get({"v": v}, "v") for v in get(node, "outputs", [])]
            for name in outputs:
                if (number, name) in producer:
                    errors.append(f"arc {name} has two producers")
                producer[number, name] = index
            nodes.append(
                dict(
                    index=index, graph=number, name=get(node, "name"), op_type=get(node, "type"),
                    inputs=[get({"v": v}, "v") for v in get(node, "inputs", [])], outputs=outputs,
                    params=[get(p, "name") for p in items(node, "params")],
                    relu=bool(get(node, "relu", False)), attributes=_attributes(node),
                )
            )
        edges = [
            dict(producer=producer[n["graph"], name], tensor=name, consumer=n["index"])
            for n in nodes
            for name in n["inputs"]
            if (n["graph"], name) in producer
        ]
        inputs, outputs = [], []
        for number, graph in enumerate(items(root_table(self), "graph")):
            declared = [get({"v": v}, "v") for v in get(graph, "inputs", [])]
            consumed = [name for n in nodes if n["graph"] == number for name in n["inputs"]]
            # The zoo files leave the graph lists empty: an arc nothing produces is an input.
            inputs += declared or list(dict.fromkeys(name for name in consumed if (number, name) not in producer))
            outputs += [get({"v": v}, "v") for v in get(graph, "outputs", [])]
        return dict(nodes=nodes, edges=edges, inputs=inputs, outputs=outputs, errors=errors)
