"""Xilinx XIR serial_v2 model graphs."""

from math import prod

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.protobuf import XMODEL_OPTIONS
from thirdparty.pparse.lazy.protobuf.state import UNKNOWN_FIELDS
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View

_DTYPES = {
    0: ("I", (8, 16, 32, 64)),
    1: ("U", (8, 16, 32, 64)),
    2: ("I", (8, 16, 32, 64)),
    3: ("U", (8, 16, 32, 64)),
    4: ("F", (16, 32, 64)),
    5: ("BF", (16,)),
}


def _attributes(message, key):
    return {
        entry.value["key"]: entry.value["value"].value
        for entry in message.get(key, [])
        if "key" in entry.value and "value" in entry.value
    }


class XModel(View):
    """A protobuf XIR graph with lazy constant and DPU byte fields."""

    PARSER_MODULE = "thirdparty.pparse.lazy.protobuf"
    RESULT_KEY = "protobuf"
    DEFAULT_NAME = "unnamed.xmodel"
    PARSER_OPTIONS = XMODEL_OPTIONS

    def metadata(self):
        root = self.root_node().value
        return {"name": root.get("graph_name"), "schema": "serial_v2", **_attributes(root, "graph_attr")}

    def tensors(self):
        base = source_window(self._extraction)[1]
        for entry in self.root_node().value.get("op_node", []):
            op = entry.value
            output = op.get("output_tensor")
            if output is None:
                continue
            tensor = output.value
            raw_type, bits = tensor.get("data_type", 0), tensor.get("tensor_bit_width")
            prefix, widths = _DTYPES.get(raw_type, (None, ()))
            shape = []
            for dim in tensor.get("tensor_dim", []):
                if isinstance(dim, pparse.Node):
                    shape.extend(dim.value)
                else:
                    shape.append(dim)
            count = prod(shape)
            data = _attributes(op, "op_attr").get("data", {}).get("bytes_value")
            data = data.value.get("value") if isinstance(data, pparse.Node) else None
            nbytes = count * bits // 8 if bits in widths else None
            length = data.length() if isinstance(data, pparse.Node) else None
            yield {
                "name": tensor.get("tensor_name"),
                "producer": op.get("op_name"),
                "shape": shape,
                "type": f"{prefix}{bits}" if bits in widths else None,
                "dtype_id": raw_type,
                "bits": bits,
                "elem_count": count,
                "nbytes": nbytes,
                "data": data,
                "offset": data.tell() - base if length is not None else None,
                "stored_nbytes": length,
                "length_mismatch": length is not None and nbytes is not None and length != nbytes,
                "attributes": _attributes(tensor, "tensor_attr"),
            }

    def graph(self):
        root = self.root_node().value
        tensors = {item["producer"]: item["name"] for item in self.tensors()}
        nodes = []
        edges = []
        used = set()
        names = {entry.value.get("op_name") for entry in root.get("op_node", [])}
        errors = []
        for index, entry in enumerate(root.get("op_node", [])):
            op = entry.value
            name = op.get("op_name")
            args = []
            for argument in op.get("args", []):
                arg = argument.value
                sources = arg.get("arg_ops", [])
                args.append({"name": arg.get("arg_name"), "sources": sources})
                for producer in sources:
                    used.add(producer)
                    if producer in names:
                        edges.append({"producer": producer, "tensor": tensors.get(producer), "consumer": name})
                    else:
                        errors.append(f"{name}: missing producer {producer}")
            nodes.append(
                {
                    "index": index,
                    "name": name,
                    "op_type": op.get("op_type"),
                    "inputs": args,
                    "outputs": [tensors[name]] if name in tensors else [],
                    "attributes": _attributes(op, "op_attr"),
                }
            )
        return {
            "name": root.get("graph_name"),
            "nodes": nodes,
            "edges": edges,
            "errors": errors,
            "inputs": [out for node in nodes if node["op_type"] in ("data", "data-fix") for out in node["outputs"]],
            "outputs": [out for node in nodes if node["name"] not in used for out in node["outputs"]],
            "subgraph": root.get("subg_root"),
        }

    def regions(self):
        """Give offsets for compiled DPU blobs and schema-unknown fields."""
        base = source_window(self._extraction)[1]
        todo = [("graph", self.root_node().value, False)]
        while todo:
            path, message, opaque = todo.pop()
            label = message.get("key")
            if label in ("mc_code", "reg_id_to_parameter_value"):
                path, opaque = f"{path}.{label}", True
            for entry in message.get(UNKNOWN_FIELDS, []):
                yield dict(
                    kind="opaque",
                    name=f"{path}.field_{entry['number']}",
                    offset=entry["offset"] - base,
                    length=entry["length"],
                    evidence="Unknown protobuf field",
                )
            for name, item in message.items():
                for child in item if isinstance(item, list) else [item]:
                    if not isinstance(child, pparse.Node):
                        continue
                    child_path = f"{path}.{name}"
                    if child.is_complete() and isinstance(child.value, dict):
                        todo.append((child_path, child.value, opaque))
                    elif opaque and child.has_length():
                        yield dict(
                            kind="opaque",
                            name=child_path,
                            offset=child.tell() - base,
                            length=child.length(),
                            evidence="XIR DPU subgraph attribute",
                        )
