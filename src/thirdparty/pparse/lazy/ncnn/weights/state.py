"""ncnn weights states: the graph is loaded first, then one buffer per step is laid out from it."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.ncnn import meta
from thirdparty.pparse.lib.derive import SourceWindow, source_window


class NcnnWeightsState(pparse.State):
    """Base class of ncnn weights parser states."""


class Complete(NcnnWeightsState, pparse.CompleteState):
    """Terminal state."""


class TensorData(NcnnWeightsState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        node._value = ctx.read_exact(ctx.left(), "ncnn tensor")
        ctx._next_state(Complete)
        return pparse.ASCEND


def graph_names(path: str) -> list:
    """The graph files a weights file may belong to, most likely first."""
    lower = path.lower()
    if lower.endswith(".weights.ncnn"):
        return [path[: -len(".weights.ncnn")] + ".cfg.ncnn"]
    if lower.endswith(".bin") and not lower.endswith(".param.bin"):
        stem = path[: -len(".bin")]
        return [stem + ".param", stem + ".param.bin"]
    return []


class FindGraph(NcnnWeightsState):
    """The graph: a scan group member, the ``param`` option, or the file of the same stem."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        parser = ctx.parser()
        from thirdparty.pparse.lazy.ncnn import configure_pparser as graph_factory

        root = node._value
        root.update(graph=None, graph_source=None, tensors=[], regions=[], custom_layers=[], next_layer=0, next_buffer=0)
        members = parser.members()
        path = parser.options().get("param")
        if "param" in members:
            graph = graph_factory()(members["param"], "ncnn_graph")
            root["graph_source"] = "member"
        else:
            source = "option" if path else "sibling"
            if not path and parser.options().get("find_param", True):
                path = self._sibling(ctx)
            graph = graph_factory().from_fpath(str(path), parent=node) if path else None
            root["graph_source"] = source if graph else None
        if graph is None:
            ctx._next_state(NoGraph)
            return pparse.AGAIN
        root["graph"] = graph.new_result_root(parent=node)
        ctx.queue(root["graph"], required=True)  # the next state reads it
        ctx._next_state(Buffer)
        return pparse.AGAIN

    @staticmethod
    def _sibling(ctx: Any) -> Optional[str]:
        """Only for a whole file on disk (not a slice or an archive member)."""
        data, start, size = source_window(ctx.parser().source())
        path = data.path() if hasattr(data, "path") else None
        if not path or start != 0 or size != getattr(data, "length", None):
            return None
        return next((name for name in graph_names(str(path)) if os.path.isfile(name)), None)


class Buffer(NcnnWeightsState):
    """One weight buffer per step."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        root = node._value
        layers = root["graph"].value["layers"]
        if root["next_layer"] >= len(layers):
            ctx._next_state(End)
            return pparse.AGAIN
        layer = layers[root["next_layer"]]
        try:
            plan = meta.weight_plan(layer["type"], layer["params"])
        except ValueError as error:
            return self._stop(node, layer, str(error))
        if root["next_buffer"] >= len(plan):
            if not plan and layer["type"] not in meta.LAYER_TYPES:
                root["custom_layers"].append(layer["index"])
            root.update(next_layer=root["next_layer"] + 1, next_buffer=0)
            return pparse.AGAIN
        buffer = plan[root["next_buffer"]]
        window = SourceWindow(ctx.parser().source())
        start = ctx.tell()
        flag, before = None, 0
        if buffer.dtype is None:
            flag = ctx.peek_int("u32")
            dtype, table, nbytes = meta.flagged_layout(flag, buffer.elements)
            if table and root["custom_layers"]:
                # Any flag may introduce a lookup table, but an unknown layer that had weights ends up here too.
                return self._stop(node, layer, f"flag {flag:#010x} after layers whose weights are unknown")
            before = 4 + table
        else:
            dtype, nbytes = buffer.dtype, meta.stored_bytes(buffer)
        total = before + meta.align4(nbytes)
        if total and not window.read(start + total - 1, 1):
            raise ctx.not_enough(total, window.remaining(start) or 0, f"ncnn {layer['name']}.{buffer.name}")
        offset = start - window.start
        record: Dict[str, Any] = dict(
            name=f"{layer['name']}.{buffer.name}", layer=layer["index"], type=dtype, shape=list(buffer.shape),
            offset=offset + before, nbytes=nbytes,
        )
        if flag is not None:
            record["flag"] = flag
            if before > 4:
                record["table_offset"] = offset + 4
        reader = window.data.open(start + before)
        record["data"] = ctx.parser().new_node(node, reader=reader, length=nbytes, state=TensorData)
        root["tensors"].append(record)
        if total > before + nbytes:
            root["regions"].append(
                dict(
                    kind="padding", name=record["name"], offset=offset + before + nbytes, length=total - before - nbytes,
                    evidence="modelbin.cpp aligns to 4 bytes",
                )
            )
        ctx.skip(total)
        root["next_buffer"] += 1
        return pparse.AGAIN

    @staticmethod
    def _stop(node: pparse.Node, layer: Dict[str, Any], reason: str) -> object:
        node._value["unsupported"] = dict(layer=layer["index"], type=layer["type"], error=reason)
        node.ctx()._next_state(End)
        return pparse.AGAIN


class End(NcnnWeightsState):
    """Bytes the layout does not reach: a graph of another model, or a layer type with unknown weights."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        root = node._value
        window = SourceWindow(ctx.parser().source())
        length = window.remaining(ctx.tell())
        if length is None:
            raise ctx.not_enough(1, 0, "ncnn weights length")
        if length:
            evidence = root["unsupported"]["error"] if "unsupported" in root else "the graph's layers need no more weights"
            root["regions"].append(
                dict(
                    kind="opaque", name="weights not laid out", offset=ctx.tell() - window.start, length=length,
                    evidence=evidence,
                )
            )
        root.pop("next_layer")
        root.pop("next_buffer")
        ctx._next_state(Complete)
        return pparse.ASCEND


class NoGraph(NcnnWeightsState):
    """Without the graph nothing says where a buffer ends."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        root = node._value
        root["regions"].append(
            dict(kind="missing", name="graph", offset=None, length=None, evidence="no .param beside the weights")
        )
        root["unsupported"] = dict(layer=None, type=None, error="the graph file is missing")
        ctx._next_state(End)
        return pparse.AGAIN
