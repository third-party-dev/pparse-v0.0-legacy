"""Resolve MLIR bytecode tables: names, attribute and type text, tensors, graph.

The parse tree keeps references as indices. ``Tables`` reads the loaded table
nodes of a root and resolves them, with depth caps and visited sets because
references in a hostile file can be cyclic. The finish state uses it for the
tensor list, provenance and coverage; the view uses it for everything else.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.mlir import meta
from thirdparty.pparse.lazy.mlir.meta import Cursor, Short

MAX_DEPTH = 16
MAX_TEXT = 2048
MAX_VISITS = 4096  # entries visited per resolved text: bounds fan-out in hostile (cyclic) references
MAX_PROVENANCE = 256


def _loaded(value: dict, key: str) -> Any:
    node = value.get(key)
    if node is None:
        return {}
    return node.value if isinstance(node, pparse.Node) else node


class Tables:
    """The decoded tables of one MLIR bytecode root (all table nodes loaded)."""

    def __init__(self, root: dict) -> None:
        self.root = root
        self.version = root.get("version") or 0
        self.strings: List[str] = _loaded(root, "strings").get("strings", [])
        dialects = _loaded(root, "dialects")
        self.dialects: List[dict] = dialects.get("dialects", [])
        self.dialect_names = [self.string(d["name"]) for d in self.dialects]
        self.op_names: List[dict] = []
        for entry in dialects.get("op_names", []):
            dialect = self.dialect_names[entry["dialect"]] if entry["dialect"] < len(self.dialect_names) else None
            self.op_names.append(dict(name=f"{dialect}.{self.string(entry['name'])}", registered=entry["registered"]))
        entries = _loaded(root, "entries")
        self.attrs: List[dict] = entries.get("attrs", [])
        self.types: List[dict] = entries.get("types", [])
        self.resources: List[dict] = _loaded(root, "resources").get("resources", [])
        self.dialect_resources = [r for r in self.resources if r["group"] == "dialect"]
        self.properties: List[dict] = _loaded(root, "properties").get("entries", [])

    # ----- names -----

    def string(self, index: Optional[int]) -> Optional[str]:
        if index is None or not 0 <= index < len(self.strings):
            return None
        return self.strings[index]

    def dialect_name(self, index: int) -> Optional[str]:
        return self.dialect_names[index] if 0 <= index < len(self.dialect_names) else None

    def op_name(self, index: int) -> str:
        return self.op_names[index]["name"] if 0 <= index < len(self.op_names) else f"<op {index}>"

    def op_registered(self, index: int) -> Optional[bool]:
        return self.op_names[index]["registered"] if 0 <= index < len(self.op_names) else None

    def dialect_version(self, name: str) -> Optional[int]:
        """The varint version payload of a dialect (builtin, func), when it is one varint."""
        for dname, d in zip(self.dialect_names, self.dialects):
            raw = (d.get("version") or {}).get("raw")
            if dname == name and raw:
                try:
                    value, end = meta.decode_varint(raw, 0)
                except Short:
                    return None
                return value if end == len(raw) else None
        return None

    def attr(self, index: Optional[int]) -> Optional[dict]:
        return self.attrs[index] if index is not None and 0 <= index < len(self.attrs) else None

    def type(self, index: Optional[int]) -> Optional[dict]:
        return self.types[index] if index is not None and 0 <= index < len(self.types) else None

    # ----- types -----

    def scalar(self, index: Optional[int], depth: int = 0) -> Optional[str]:
        """Element type name of a scalar or complex type entry."""
        t = self.type(index)
        if t is None or depth > MAX_DEPTH:
            return None
        if t.get("kind") == "scalar":
            return t["scalar"]
        if t.get("kind") == "complex":
            inner = self.scalar(t.get("element"), depth + 1)
            return None if inner is None else f"complex<{inner}>"
        return None

    def shaped(self, index: Optional[int]) -> Tuple[Optional[List[int]], Optional[str], Optional[str]]:
        """``(shape, element, kind)`` of a ranked tensor or vector type entry."""
        t = self.type(index)
        if t is None or t.get("kind") not in ("tensor", "vector"):
            return None, None, None if t is None else t.get("kind")
        return t["shape"], self.scalar(t.get("element")), t["kind"]

    def type_text(self, index: Optional[int], depth: int = 0, budget: Optional[List[int]] = None) -> str:
        """Text of a type entry; references resolve to depth MAX_DEPTH and MAX_VISITS entries."""
        budget = [MAX_VISITS] if budget is None else budget
        budget[0] -= 1
        t = self.type(index)
        if t is None:
            return f"<type {index}>"
        if "asm" in t:
            return t["asm"]
        if depth > MAX_DEPTH or budget[0] < 0 or "kind" not in t:
            return f"<type {index}>"
        kind = t["kind"]
        if kind == "scalar":
            return t["scalar"]
        sub = lambda i: self.type_text(i, depth + 1, budget)  # noqa: E731
        if kind == "complex":
            return f"complex<{sub(t['element'])}>"
        if kind in ("tensor", "vector", "memref"):
            dims = ["?" if d < 0 else str(d) for d in t["shape"]]
            return f"{kind}<{'x'.join(dims + [sub(t['element'])])}>"
        if kind == "unranked_tensor":
            return f"tensor<*x{sub(t['element'])}>"
        if kind == "unranked_memref":
            return f"memref<*x{sub(t['element'])}>"
        if kind == "function":
            ins = ", ".join(sub(i) for i in t["inputs"])
            outs = ", ".join(sub(i) for i in t["results"])
            return f"({ins}) -> ({outs})"[:MAX_TEXT]
        if kind == "tuple":
            return f"tuple<{', '.join(sub(i) for i in t['types'])}>"[:MAX_TEXT]
        return f"<type {index}>"

    # ----- attributes -----

    def attr_text(self, index: Optional[int], depth: int = 0, budget: Optional[List[int]] = None) -> str:
        """Text of an attr entry; references resolve to depth MAX_DEPTH and MAX_VISITS entries."""
        budget = [MAX_VISITS] if budget is None else budget
        budget[0] -= 1
        a = self.attr(index)
        if a is None:
            return f"<attr {index}>"
        if "asm" in a:
            return a["asm"]
        if depth > MAX_DEPTH or budget[0] < 0 or "kind" not in a:
            return f"<{self.dialect_name(a['dialect'])} attr {index}>"
        kind = a["kind"]
        sub = lambda i: self.attr_text(i, depth + 1, budget)  # noqa: E731
        ty = lambda i: self.type_text(i, depth + 1, budget)  # noqa: E731
        q = lambda i: f'"{self.string(i)}"'  # noqa: E731
        text: str
        if kind == "string":
            text = q(a["string"])
        elif kind == "string_typed":
            text = f"{q(a['string'])} : {ty(a['type'])}"
        elif kind == "flat_symbol_ref":
            text = f"@{self.string(a['string'])}"
        elif kind == "symbol_ref":
            text = "::".join(f"@{self.string(i)}" for i in [a["string"]] + a["nested"])
        elif kind == "array":
            text = f"[{', '.join(sub(i) for i in a['elements'])}]"
        elif kind == "dictionary":
            text = "{" + ", ".join(f"{self.key(k, depth + 1, budget)} = {sub(v)}" for k, v in a["items"]) + "}"
        elif kind == "type":
            text = ty(a["type"])
        elif kind == "unit":
            text = "unit"
        elif kind == "integer":
            text = f"{a['value']} : {ty(a['type'])}"
        elif kind == "float":
            text = f"bits(0x{a['bits']:x}) : {ty(a['type'])}"
        elif kind == "file_line_col_loc":
            text = f"loc({sub(a['filename'])}:{a['line']}:{a['column']})"
        elif kind == "file_line_col_range":
            text = f"loc({sub(a['filename'])}:{':'.join(map(str, a['positions']))})"
        elif kind == "name_loc":
            text = f"loc({sub(a['name'])}({sub(a['child'])}))"
        elif kind == "unknown_loc":
            text = "loc(unknown)"
        elif kind in ("fused_loc", "fused_loc_metadata"):
            text = f"loc(fused[{', '.join(sub(i) for i in a['locations'])}])"
        elif kind == "callsite_loc":
            text = f"loc(callsite({sub(a['callee'])} at {sub(a['caller'])}))"
        elif kind in ("dense", "vhlo_tensor"):
            text = f"dense<{a['blob_len']} bytes> : {ty(a['type'])}"
        elif kind == "dense_array":
            text = f"array<{ty(a['type'])}: {a['count']} elements>"
        elif kind == "dense_resource":
            text = f"dense_resource<{self.resource_key(a['handle'])}> : {ty(a['type'])}"
        elif kind == "dense_string":
            text = f"dense<{len(a['strings'])} strings> : {ty(a['type'])}"
        else:
            text = f"#builtin.{kind}"
        return text[:MAX_TEXT]

    def key(self, index: int, depth: int = 0, budget: Optional[List[int]] = None) -> str:
        """Name of a dictionary key (a StringAttr) as plain text; another key kind keeps the caller's depth and budget."""
        a = self.attr(index)
        if a and a.get("kind") == "string":
            return self.string(a["string"]) or f"<attr {index}>"
        return self.attr_text(index, depth, budget)

    def plain(self, index: Optional[int]) -> Any:
        """A plain Python value for simple attributes (strings, integers, bools); text otherwise."""
        a = self.attr(index)
        if a is not None and a.get("kind") == "string":
            return self.string(a["string"])
        if a is not None and a.get("kind") == "integer":
            return a["value"]
        if a is not None and self.dialect_name(a["dialect"]) == "vhlo" and a.get("opaque"):
            return self._vhlo_plain(index)
        return self.attr_text(index)

    def _vhlo_plain(self, index: int) -> Any:
        """VHLO StringV1Attr (code 14) is a string reference (FORMAT §VHLO, E2)."""
        a = self.attr(index)
        raw = (a or {}).get("raw")
        if raw:
            try:
                c = Cursor(raw)
                if c.varint() == 14:
                    return self.string(c.varint())
            except Short:
                pass
        return self.attr_text(index)

    def resource_key(self, handle: int) -> Optional[str]:
        if 0 <= handle < len(self.dialect_resources):
            return self.string(self.dialect_resources[handle]["key"])
        return None

    def dictionary(self, index: Optional[int]) -> Dict[str, int]:
        a = self.attr(index)
        if not a or a.get("kind") != "dictionary":
            return {}
        return {self.key(k): v for k, v in a["items"]}


# ----- per-op properties (bytecode v5+; FORMAT §Properties section, E2) -----

# Op -> ordered inherent attributes, as (name or None, optional). Validated
# against the v4 twins in tests/data/mlir (attr dicts) and vhlo.mlirbc.
PROPERTY_LAYOUTS: Dict[str, List[Tuple[Optional[str], bool]]] = {
    "builtin.module": [("sym_name", True), ("sym_visibility", True)],
    "func.func": [("arg_attrs", True), ("function_type", False), (None, True), ("res_attrs", True), ("sym_name", False)],
    "stablehlo.constant": [("value", False)],
    "vhlo.func_v1": [("arg_attrs", False), ("function_type", False), ("res_attrs", False), ("sym_name", False),
                     ("sym_visibility", False)],
    "vhlo.constant_v1": [("value", False)],
}


def decode_properties(name: str, raw: Optional[bytes], tables: Tables) -> Dict[str, int]:
    """Attribute references named by a known per-op property layout; {} when unknown."""
    layout = PROPERTY_LAYOUTS.get(name)
    if layout is None or raw is None:
        return {}
    out: Dict[str, int] = {}
    c = Cursor(raw)
    try:
        for key, optional in layout:
            value = c.varint()
            if optional:
                if not value & 1:
                    continue
                value >>= 1
            if not 0 <= value < len(tables.attrs):
                return {}
            if key:
                out[key] = value
    except Short:
        return {}
    return out


def op_attributes(op: dict, tables: Tables) -> Dict[str, int]:
    """Named attribute references of an op: attr dict, then decodable properties."""
    out = dict(tables.dictionary(op.get("attrs")))
    if "props" in op:
        name = tables.op_name(op["name"])
        if tables.version >= meta.V_NATIVE_PROPERTIES and tables.op_registered(op["name"]):
            entry = tables.properties[op["props"]] if 0 <= op["props"] < len(tables.properties) else None
            out.update(decode_properties(name, (entry or {}).get("raw"), tables))
        else:
            out.update(tables.dictionary(op["props"]))
    return out


# ----- tensors -----


def build_tensors(tables: Tables) -> List[dict]:
    tensors: List[dict] = []
    for index, a in enumerate(tables.attrs):
        kind = a.get("kind")
        if kind in ("dense", "vhlo_tensor"):
            shape, scalar, shaped = tables.shaped(a["type"])
            layout = meta.dense_layout(scalar, shape, a["blob_len"])
            tensors.append(_tensor(f"attr{index}", kind, index, tables, a["type"], shape, scalar, layout,
                                   offset=a["blob_offset"], stored=a["blob_len"], data=a.get("data")))
        elif kind == "dense_array":
            scalar = tables.scalar(a["type"])
            layout = meta.dense_layout(scalar, [a["count"]], a["blob_len"])
            tensors.append(_tensor(f"attr{index}", kind, index, tables, a["type"], [a["count"]], scalar, layout,
                                   offset=a["blob_offset"], stored=a["blob_len"], data=a.get("data")))
        elif kind == "dense_resource":
            shape, scalar, _ = tables.shaped(a["type"])
            res = tables.dialect_resources[a["handle"]] if 0 <= a["handle"] < len(tables.dialect_resources) else None
            stored = None if res is None else res.get("blob_size")
            layout = meta.dense_layout(scalar, shape, stored if stored is not None else -1)
            name = tables.resource_key(a["handle"]) or f"attr{index}"
            tensors.append(_tensor(name, kind, index, tables, a["type"], shape, scalar, layout,
                                   offset=None if res is None else res.get("blob_offset"), stored=stored,
                                   data=None if res is None else res.get("data")))
        elif kind == "dense_string":
            shape, scalar, _ = tables.shaped(a["type"])
            tensors.append(dict(name=f"attr{index}", source=kind, attr=index, mlir_type=tables.type_text(a["type"]),
                                type=None, shape=shape, elem_count=None, nbytes=None, offset=None,
                                strings=len(a["strings"]), splat=a["splat"], data=None))
        elif "asm" in a:
            m = meta.IREE_PARAMETER.search(a["asm"])
            if m:
                shape, scalar = meta.parse_tensor_text(m.group(3))
                size = meta.element_bytes(scalar)
                count = None if shape is None or any(d < 0 for d in shape) else _product(shape)
                tensors.append(dict(
                    name=m.group(2), source="external_parameter", attr=index, mlir_type=f"tensor<{m.group(3)}>",
                    type=meta.REGISTRY_DTYPES.get(scalar or ""), scalar=scalar, shape=shape, elem_count=count,
                    nbytes=None if count is None or size is None else count * size, offset=None,
                    data=dict(kind="missing", name="external parameter", scope=m.group(1), key=m.group(2),
                              evidence="IREE #stream.parameter.named, archive not in this file"),
                ))
    return tensors


def _product(shape: List[int]) -> int:
    out = 1
    for d in shape:
        out *= d
    return out


def _tensor(name, source, index, tables, type_index, shape, scalar, layout, offset, stored, data) -> dict:
    return dict(
        name=name, source=source, attr=index, mlir_type=tables.type_text(type_index),
        type=meta.REGISTRY_DTYPES.get(scalar or ""), scalar=scalar, shape=shape,
        elem_count=layout["elem_count"], nbytes=layout["nbytes"], stored_bytes=stored, offset=offset,
        splat=layout["splat"], packing=layout["packing"], status=layout["status"], data=data,
    )


# ----- provenance and coverage -----


def provenance(tables: Tables, ir: dict) -> dict:
    meta_out: Dict[str, Any] = dict(
        producer=tables.root.get("producer"), bytecode_version=tables.version,
        dialects=[dict(name=n, version=tables.dialect_version(n)) for n in tables.dialect_names],
    )
    blocks = ir.get("blocks") or []
    top = blocks[0]["ops"] if blocks else []
    if top:
        module = top[0]
        meta_out["module_op"] = tables.op_name(module["name"])
        attrs = op_attributes(module, tables)
        if "sym_name" in attrs:
            meta_out["module_name"] = tables.plain(attrs.pop("sym_name"))
        meta_out["module_attributes"] = {k: tables.plain(v) for k, v in attrs.items()}
    files, names = [], []
    for a in tables.attrs:
        kind = a.get("kind")
        if kind in ("file_line_col_loc", "file_line_col_range"):
            text = tables.plain(a["filename"])
            if text not in files and len(files) < MAX_PROVENANCE:
                files.append(text)
        elif kind == "name_loc":
            text = tables.plain(a["name"])
            if text not in names and len(names) < MAX_PROVENANCE:
                names.append(text)
    meta_out["location_files"] = files
    meta_out["location_names"] = names
    return meta_out


def finish_root(node: pparse.Node) -> None:
    """Fill the root's tensors, metadata, regions and coverage."""
    from thirdparty.pparse.lib.derive import source_window

    value = node._value
    _, _, size = source_window(node.ctx().parser().source())
    tables = Tables(value)
    ir = _loaded(value, "ir")
    value["tensors"] = build_tensors(tables)
    value["metadata"] = provenance(tables, ir)
    for key in ("strings", "dialects", "attr_index", "resources", "properties"):
        error = _loaded(value, key).get("error")
        if error:
            value["diagnostics"].append(f"{key}: {error}")
    errors = [e for e in tables.attrs + tables.types if "error" in e]
    if errors:
        value["diagnostics"].append(f"{len(errors)} attr/type entries did not decode exactly")
    regions = list(value["regions"])
    opaque_bytes = 0
    for e in tables.attrs + tables.types:
        if e.get("opaque") or "error" in e:
            opaque_bytes += e["size"]
            if len(regions) < 4096:
                why = e.get("reason") or e.get("error") or f"{tables.dialect_name(e['dialect'])} custom encoding"
                regions.append(dict(kind="opaque", name="attr/type entry", offset=e["offset"], length=e["size"],
                                    evidence=why))
    for p in tables.properties:
        opaque_bytes += p["size"]
    if tables.properties and len(regions) < 4096:
        section = _loaded(value, "properties")
        regions.append(dict(kind="opaque", name="op properties payloads", offset=section.get("offset"),
                            length=section.get("length"), evidence="per-op encodings; known ops decode in the view"))
    for r in value["regions"]:
        if r["kind"] == "opaque" and r["length"]:
            opaque_bytes += r["length"]
    padding = sum(r["length"] for r in value["regions"] if r["kind"] == "padding")
    if ir.get("opaque"):
        regions.append(ir["opaque"])
        opaque_bytes += ir["opaque"]["length"]
    value["regions"] = regions
    value["coverage"] = dict(
        total=size, padding=padding, opaque=opaque_bytes,
        known=None if size is None else size - padding - opaque_bytes,
        missing_tensors=sum(1 for t in value["tensors"] if isinstance(t.get("data"), dict)),
    )


# ----- text form -----

MODULE_NAME = re.compile(r"^\s*module\s+@([\w$.-]+)", re.M)


def text_summary(head: bytes, size: Optional[int]) -> dict:
    text = head.decode("utf-8", "replace")
    m = MODULE_NAME.search(text)
    lines = text.splitlines()[:4096]
    signals = sum(1 for line in lines for p in meta.TEXT_SIGNALS if p.search(line))
    return dict(
        form="text", version=None, producer=None, module_name=m.group(1) if m else None, text_signals=signals,
        regions=[dict(kind="opaque", name="MLIR text", offset=0, length=size,
                      evidence="textual IR is identified only (FORMAT §Resolution)")],
        coverage=dict(total=size, known=0, padding=0, opaque=size),
    )


# ----- graph (FORMAT §Graph) -----


def iter_region_ops(region: dict) -> Iterator[Tuple[int, dict]]:
    for b, block in enumerate(region.get("blocks", [])):
        for op in block["ops"]:
            yield b, op


def build_graph(tables: Tables, ir: dict, load: bool = True) -> dict:
    """Ops, values and producer -> value -> consumer edges, with nested regions.

    Values are numbered per region in block order (block args, then op
    results) from the scope offset; isolated regions open a new scope
    (FORMAT §IR section, E3). With ``load=False`` unloaded lazy regions are
    reported instead of loaded.
    """
    nodes: List[dict] = []
    values: Dict[str, dict] = {}
    errors: List[str] = []
    functions: List[dict] = []
    edges: List[List[Any]] = []
    unloaded: List[int] = []
    scope_counter = [0]
    # Work list of (region value, scope id, scope base list, parent node id, path).
    stack: List[Tuple[dict, int, List[int], Optional[int], str, bool]] = [(ir, 0, [0], None, "", True)]
    while stack:
        region, scope, top, parent, path, isolated = stack.pop()
        if isolated:
            scope_counter[0] += 1
            scope, top = scope_counter[0], [0]
        base = top[0]
        top[0] += region.get("num_values") or sum(
            len(b["args"]) + sum(len(op.get("results", [])) for op in b["ops"]) for b in region.get("blocks", []))
        next_id = base
        region_nodes: List[Tuple[dict, int]] = []
        block_args: List[List[str]] = []
        for b, block in enumerate(region.get("blocks", [])):
            args = []
            for a, (type_index, _) in enumerate(block["args"]):
                vid = f"%{scope}.{next_id}"
                values[vid] = dict(id=vid, type=tables.type_text(type_index), producer=None, arg=[parent, b, a])
                args.append(vid)
                next_id += 1
            block_args.append(args)
            for op in block["ops"]:
                nid = len(nodes)
                outs = []
                for r, type_index in enumerate(op.get("results", [])):
                    vid = f"%{scope}.{next_id}"
                    values[vid] = dict(id=vid, type=tables.type_text(type_index), producer=[nid, r])
                    outs.append(vid)
                    next_id += 1
                name = tables.op_name(op["name"])
                attrs = op_attributes(op, tables)
                node = dict(
                    id=nid, op_type=name, path=f"{path}/{name}#{nid}", parent=parent, block=b, offset=op["offset"],
                    inputs=[], outputs=outs, successors=op.get("successors", []),
                    attributes={k: tables.attr_text(v) for k, v in attrs.items()},
                    attribute_refs=attrs, regions=[],
                )
                node["_operands"] = op.get("operands", [])
                node["_scope"] = (scope, base, top)
                nodes.append(node)
                region_nodes.append((op, nid))
        if parent is not None:
            nodes[parent]["regions"].append(dict(blocks=len(block_args), args=block_args))
        for op, nid in reversed(region_nodes):
            for child in reversed(op.get("regions", [])):
                if not child.is_loaded() and not load:
                    unloaded.append(nid)
                    continue
                stack.append((child.value, scope, top, nid, nodes[nid]["path"], op["isolated"]))
    for node in nodes:
        scope, _, _ = node.pop("_scope")
        for slot, index in enumerate(node.pop("_operands")):
            vid = f"%{scope}.{index}"
            node["inputs"].append(vid)
            if vid not in values:
                errors.append(f"{node['path']}: operand {index} is not a value in scope {scope}")
                continue
            producer = values[vid]["producer"]
            edges.append([producer[0] if producer else None, vid, node["id"], slot])
    for node in nodes:
        if node["op_type"].endswith(".func") or re.search(r"\.func_v\d+$", node["op_type"]):
            name = node["attribute_refs"].get("sym_name")
            regions = node["regions"]
            entry = regions[0]["args"][0] if regions and regions[0]["args"] else []
            returns = [n for n in nodes if n["parent"] == node["id"] and _is_return(n["op_type"])]
            functions.append(dict(
                node=node["id"], name=tables.plain(name) if name is not None else None, inputs=entry,
                outputs=returns[-1]["inputs"] if returns else [],
            ))
    return dict(nodes=nodes, values=values, edges=edges, functions=functions, errors=errors, unloaded=unloaded)


def _is_return(op_type: str) -> bool:
    short = op_type.split(".", 1)[-1]
    return short == "return" or bool(re.fullmatch(r"return_v\d+", short))
