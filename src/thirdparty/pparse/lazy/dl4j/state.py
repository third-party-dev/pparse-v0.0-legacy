from __future__ import annotations

from typing import Any, Dict, List

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.dl4j import meta
from thirdparty.pparse.lib.derive import source_window


class Dl4jBlobContext(pparse.NodeContext):
    XML_FIELDS = ("blob_length",)
    blob_length = None


class Dl4jParsingState(pparse.State):
    """Base class of DL4J parser states."""


class Dl4jParsingComplete(Dl4jParsingState, pparse.CompleteState):
    """Terminal state."""


def region(kind: str, name: str, offset: Any, length: Any, evidence: str, member: str | None = None) -> Dict[str, Any]:
    out = {"kind": kind, "name": name, "offset": offset, "length": length, "evidence": evidence}
    if member:
        out["member"] = member       # offsets are relative to the decompressed member
    return out


class Dl4jParsingZip(Dl4jParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        from thirdparty.pparse.lazy.zip import configure_pparser

        zip_parser = configure_pparser().from_reader(ctx.reader(), parent=node)
        node._value["zip"] = zip_parser.new_result_root(parent=node)
        ctx.queue(node._value["zip"], required=True)
        ctx._next_state(Dl4jParsingMembers)
        return pparse.AGAIN


class Dl4jParsingMembers(Dl4jParsingState):
    """Index the zip members; the two ModelSerializer members must exist."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        entries = {}
        for elem in node._value["zip"].value:
            meta_ = elem.value
            entries[meta_["fname"]] = elem
        if meta.MEMBER_CONFIG not in entries or meta.MEMBER_COEFFICIENTS not in entries:
            raise pparse.UnsupportedFormatException("zip lacks configuration.json and coefficients.bin")
        members = {}
        for name, elem in entries.items():
            v = elem.value
            length = v.get("uncomp_size") or None
            members[name] = {"length": length, "compressed": v.get("comp_len"), "method": v.get("compression")}
        node._value["members"] = members
        node._value["_entries"] = entries
        ctx._next_state(Dl4jParsingConfig)
        return pparse.AGAIN


def member_window(node: pparse.Node, name: str):
    """``(data, start, size)`` of a member's decompressed bytes (a child extraction of the zip)."""
    zip_parser = node._value["zip"].ctx().parser()
    entry = node._value["_entries"][name].value
    if entry.get("data_child") is None:
        raise pparse.UnsupportedFormatException(f"zip member {name!r} has no data")
    data, start, size = source_window(zip_parser.source().children()[entry["data_child"]])
    declared = node._value["members"][name]["length"]
    return data, start, (declared if declared is not None else size)


class Dl4jParsingConfig(Dl4jParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        data, start, size = member_window(node, meta.MEMBER_CONFIG)
        if size is None or size > meta.MAX_CONFIG_BYTES:
            node._value["config"] = {"kind": "unknown", "error": f"configuration.json size {size} not readable", "layers": []}
        else:
            raw = data.open(start).read(size)
            if len(raw) < size:
                raise ctx.not_enough(size, len(raw), "DL4J configuration.json")
            node._value["config"] = meta.summarize_config(raw)
            node._value["config"]["nbytes"] = size
        ctx._next_state(Dl4jParsingArrays)
        return pparse.AGAIN


class Dl4jParsingArrays(Dl4jParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        arrays: Dict[str, Any] = {}
        regions: List[Dict[str, Any]] = []
        for name in meta.ARRAY_MEMBERS:
            if name not in node._value["members"]:
                continue
            data, start, size = member_window(node, name)
            if size is None:
                size = meta.MAX_HEADER_BYTES
            want = min(size, 64)
            while True:
                buf = data.open(start).read(min(size, want))
                try:
                    header = meta.parse_array_header(buf)
                    break
                except meta.NeedMore as more:
                    if more.needed > min(size, meta.MAX_HEADER_BYTES):
                        header = {"error": "truncated ND4J header"}
                        break
                    want = max(more.needed, want + 1)
                except ValueError as exc:
                    header = {"error": str(exc)}
                    break
            info = dict(header)
            info["member_length"] = size
            if "error" not in header:
                nbytes = None if header["elem_size"] is None else header["count"] * header["elem_size"]
                off = header["data_offset"]
                info["nbytes"] = nbytes
                info["available"] = max(0, min(nbytes, size - off)) if nbytes is not None else None
                info["complete"] = nbytes is not None and off + nbytes <= size
                regions.append(region("known", "ND4J header", 0, off, "E4", name))
                if nbytes is None:
                    regions.append(region("opaque", "data (unsupported type)", off, max(0, size - off), "E1", name))
                else:
                    if info["available"]:
                        regions.append(region("data", "array data", off, info["available"], "E3", name))
                    if off + nbytes > size:
                        regions.append(region("missing", "array data past member end", max(off, size), off + nbytes - max(off, size), "E3", name))
                    if size > off + nbytes:
                        regions.append(region("opaque", "trailing bytes", off + nbytes, size - off - nbytes, "E1", name))
            else:
                regions.append(region("opaque", "unparsed array", 0, size, "E0", name))
            arrays[name] = info
        node._value["arrays"] = arrays
        node._value["regions"] = regions
        ctx._next_state(Dl4jParsingTensors)
        return pparse.AGAIN


class Dl4jParsingTensors(Dl4jParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()
        v = node._value
        tensors: Dict[str, Any] = {}
        info: Dict[str, Any] = {}
        diagnostics: List[str] = []
        coeff = v["arrays"].get(meta.MEMBER_COEFFICIENTS, {})
        diagnostics.extend(
            f"{n}: {a['error']}" for n, a in v["arrays"].items() if "error" in a
        )
        diagnostics.extend(
            f"configuration.json: {v['config']['error']}" for _ in [0] if v["config"].get("error")
        )
        for name, array in v["arrays"].items():
            if "error" not in array and array["dtype"] is not None and name != meta.MEMBER_COEFFICIENTS:
                pass
        slices: List[Dict[str, Any]] = []
        if "error" not in coeff and coeff.get("dtype"):
            slices, problem = meta.plan_tensors(v["config"]["layers"], coeff["count"])
            if problem:
                diagnostics.append(problem)
            data, start, _ = member_window(node, meta.MEMBER_COEFFICIENTS)
            size = coeff["elem_size"]
            for s in slices:
                begin = coeff["data_offset"] + s["elem_offset"] * size
                nbytes = s["elem_count"] * size
                entry = dict(s, type=coeff["dtype"], offset=begin, nbytes=nbytes, order_evidence="E1")
                info[s["name"]] = entry
                if begin + nbytes <= coeff["member_length"]:
                    tensors[s["name"]] = parser.new_node(
                        node,
                        reader=data.open(start + begin),
                        length=nbytes,
                        state=Dl4jParsingBlob,
                        ctx_class=Dl4jBlobContext,
                        blob_length=nbytes,
                    )
                else:
                    entry["data"] = "missing: coefficients.bin ends before this slice"
        v["tensors"] = tensors
        v["tensor_info"] = info
        v["updater_tensors"], v["updater_info"] = {}, {}
        state = v["arrays"].get(meta.MEMBER_UPDATER, {})
        if info and len(info) == len(slices) and "error" not in state and state.get("dtype"):
            planned, problem = meta.plan_updater(v["config"]["layers"], slices, state["count"])
            if problem:
                diagnostics.append(f"{meta.MEMBER_UPDATER}: {problem}")
            data, start, _ = member_window(node, meta.MEMBER_UPDATER)
            size = state["elem_size"]
            for s in planned:
                begin = state["data_offset"] + s["elem_offset"] * size
                nbytes = s["elem_count"] * size
                entry = dict(s, type=state["dtype"], offset=begin, nbytes=nbytes)
                v["updater_info"][s["name"]] = entry
                if begin + nbytes <= state["member_length"]:
                    v["updater_tensors"][s["name"]] = parser.new_node(
                        node,
                        reader=data.open(start + begin),
                        length=nbytes,
                        state=Dl4jParsingBlob,
                        ctx_class=Dl4jBlobContext,
                        blob_length=nbytes,
                    )
                else:
                    entry["data"] = "missing: updaterState.bin ends before this slice"
        v["diagnostics"] = diagnostics
        v["metadata"] = {
            "kind": v["config"].get("kind"),
            "alloc": coeff.get("alloc"),
            "data_type": coeff.get("dtype"),
            "parameter_count": coeff.get("count"),
            "has_updater_state": meta.MEMBER_UPDATER in v["arrays"],
            "layer_order_source": v["config"].get("order_source"),
            "extra_members": sorted(
                n for n in v["members"] if n not in (meta.MEMBER_CONFIG, meta.MEMBER_COEFFICIENTS, meta.MEMBER_UPDATER)
            ),
        }
        v.pop("_entries", None)
        ctx._next_state(Dl4jParsingComplete)
        return pparse.ASCEND


class Dl4jParsingBlob(Dl4jParsingState):
    """A parameter slice: raw big-endian bytes, read on demand."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        length = ctx.blob_length if ctx.blob_length is not None else ctx.left()
        node._value = ctx.read_exact(length, "DL4J parameter data")
        ctx.finish(node, advance_parent=False)
        ctx._next_state(Dl4jParsingComplete)
        return pparse.ASCEND
