"""Hailo executable headers, HN graph edges and HAR members."""

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tar.container import entry_extraction
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.numpy import Numpy


def _value(item):
    while isinstance(item, pparse.Node):
        item = item.value
    return item


class Hailo(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.hailo"
    RESULT_KEY = "hailo"
    DEFAULT_NAME = "unnamed.hef"

    def members(self):
        root = self.root_node().value
        if "tar" not in root:
            return {}
        members = {}
        for entry in root["tar"].value["entries"]:
            value = entry.value
            child = entry_extraction(self._extraction, value)
            if child is not None:
                members[value["path"]] = child
        return members

    def _member(self, name, view_class, options=None):
        child = self.members()[name]
        view = view_class(extraction=child, tolerant=self.tolerant)
        root = child.results().get(view.RESULT_KEY)
        if root is None:
            factory = pparse.default_registry().parser(view.PARSER_MODULE)
            root = factory(**(options or {}))(child, view.RESULT_KEY).new_result_root()
        root.load()
        return view

    def _manifest(self):
        for name in self.members():
            if name.endswith(".metadata.json"):
                return name, self._member(name, Hailo, {"encoding": "manifest"}).metadata()
        return None, {}

    @staticmethod
    def _reference(manifest, name):
        if not isinstance(name, str):
            return None
        parent = manifest.rpartition("/")[0]
        return f"{parent}/{name}" if parent else name

    def weights(self):
        """Open the named NPZ using the generic array view."""
        manifest, meta = self._manifest()
        roles = {
            "quantized_model": "params_translated",
            "compiled_model": "params_translated",
            "fp_optimized_model": "params_fp_opt",
        }
        role = roles.get(meta.get("state"), "params")
        path = self._reference(manifest, meta.get(role))
        return self._member(path, Numpy) if path in self.members() else None

    def streams(self):
        """Describe the stream interfaces stored in HEF contexts."""
        root = self.root_node().value
        if root.get("format") != "hef":
            return
        for group in self.graph()["network_groups"]:
            contexts = list(group["contexts"])
            for operation in group["nodes"]:
                if operation["op_type"] == "core_op":
                    contexts.extend((_value(operation["attributes"]) or {}).get("contexts", []))
            for context in contexts:
                context = _value(context)
                metadata = _value(context.get("metadata")) or {}
                for entry in metadata.get("edge_layers", []):
                    edge = _value(entry)
                    info = _value(edge.get("layer_info") or edge.get("layer_mux") or edge.get("layer_planes")) or {}
                    layout = _value(info.get("edge_layer_base")) or {}
                    shape = [layout.get(key) for key in ("height", "width", "features")]
                    yield dict(
                        network_group=group["name"],
                        context=context.get("context_index", 0),
                        name=info.get("name"),
                        direction=edge.get("direction", 0),
                        pad_index=edge.get("pad_index"),
                        shape=shape if layout else None,
                        layout=layout,
                        numeric_info=_value(info.get("numeric_info")),
                        record=edge,
                    )

    def metadata(self):
        root = self.root_node().value
        if root["format"] == "hef":
            payload = _value(root.get("protobuf")) or {}
            return dict(header=root.get("header", {}), producer=_value(payload.get("header")) or {})
        if root["format"] == "har":
            return self._manifest()[1]
        doc = _value(root.get("json")) or {}
        return (
            {key: _value(value) for key, value in doc.items()}
            if root["format"] == "manifest"
            else {"name": doc.get("name"), **(_value(doc.get("net_params")) or {})}
        )

    def regions(self):
        return self.root_node().value.get("regions", [])

    def graph(self):
        root = self.root_node().value
        if root["format"] == "har":
            manifest, meta = self._manifest()
            path = self._reference(manifest, meta.get("hn"))
            return self._member(path, Hailo, {"encoding": "hn"}).graph() if path in self.members() else None
        if root["format"] == "hef":
            plan = _value(root.get("protobuf")) or {}
            return {"network_groups": [_hef_graph(group) for group in plan.get("network_groups", [])]}
        if root["format"] != "hn":
            return None

        doc = _value(root["json"])
        layers = _value(doc.get("layers")) or {}
        nodes, edges, errors, inputs, outputs = [], [], [], [], []
        for index, (name, entry) in enumerate(layers.items()):
            layer = _value(entry)
            kind = _value(layer.get("type"))
            if kind == "input_layer":
                inputs.append(name)
            if kind == "output_layer":
                outputs.append(name)
            sources = _value(layer.get("input")) or []
            for producer in sources:
                if producer in layers:
                    edges.append(dict(producer=producer, consumer=name))
                else:
                    errors.append(f"{name}: missing producer {producer}")
            nodes.append(
                dict(
                    index=index,
                    name=name,
                    op_type=kind,
                    inputs=sources,
                    outputs=_value(layer.get("output")) or [],
                    attributes=layer,
                )
            )
        return dict(name=doc.get("name"), nodes=nodes, edges=edges, errors=errors, inputs=inputs, outputs=outputs)


def _hef_graph(group):
    """Resolve edges between unique output and input pads in this network group."""
    group = _value(group)
    nodes, edges, errors = [], [], []
    inputs, outputs = {}, {}
    used_inputs, used_outputs = set(), set()
    for index, operation in enumerate(group.get("ops", [])):
        operation = _value(operation)
        kind = next((key for key in ("core_op", "nms_op", "logits_op") if key in operation), None)
        entry = {"index": index, "name": operation.get("name"), "op_type": kind, "attributes": operation.get(kind)}
        for key, pads in (("input_pads", inputs), ("output_pads", outputs)):
            entry[key] = []
            for record in operation.get(key, []):
                pad = _value(record)
                identifier = pad.get("index", 0)
                if identifier in pads:
                    errors.append(f"duplicate HEF {key} index {identifier}")
                else:
                    pads[identifier] = {"node": index, "tensor": pad}
                entry[key].append(identifier)
        nodes.append(entry)
    for edge in group.get("pad_edges", []):
        edge = _value(edge)
        src, dst = edge.get("src", 0), edge.get("dst", 0)
        if src not in outputs or dst not in inputs:
            errors.append(f"unresolved HEF pad edge {src} -> {dst}")
            continue
        used_outputs.add(src)
        used_inputs.add(dst)
        edges.append(dict(producer=outputs[src]["node"], tensor=src, consumer=inputs[dst]["node"], input_pad=dst))
    meta = _value(group.get("network_group_metadata")) or {}
    return {
        "name": group.get("network_group_name", meta.get("network_group_name")),
        "nodes": nodes,
        "edges": edges,
        "errors": errors,
        "inputs": [pad for pad in inputs if pad not in used_inputs],
        "outputs": [pad for pad in outputs if pad not in used_outputs],
        "input_pads": inputs,
        "output_pads": outputs,
        "contexts": group.get("contexts", []),
    }
