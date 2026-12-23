"""oneDNN Graph dump: logical tensors and the op graph (no weights exist in the file)."""

from thirdparty.pparse.lazy.onednn.meta import DTYPES, UNKNOWN
from thirdparty.pparse.lazy.onednn.state import resolve
from thirdparty.pparse.view.base import View


def _list(item):
    item = resolve(item)
    return [resolve(x) for x in item] if isinstance(item, list) else []


def _tensor(raw):
    return {k: resolve(v) if not isinstance(resolve(v), list) else _list(v) for k, v in raw.items()}


class OneDnn(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.onednn"
    RESULT_KEY = "onednn"
    DEFAULT_NAME = "unnamed.json"

    def _doc(self):
        return resolve(self.root_node().value["json"])

    def metadata(self):
        return dict(self.root_node().value.get("metadata", {}))

    def regions(self):
        return []  # the whole file is the JSON tree

    def _ops(self):
        for raw in _list(self._doc().get("graph")):
            op = {k: resolve(v) for k, v in raw.items() if k not in ("inputs", "outputs", "attrs")}
            op["inputs"] = [_tensor(resolve(t)) for t in _list(raw.get("inputs"))]
            op["outputs"] = [_tensor(resolve(t)) for t in _list(raw.get("outputs"))]
            attrs = resolve(raw.get("attrs")) or {}
            op["attrs"] = {}
            for name, entry in attrs.items():
                entry = resolve(entry)
                value = resolve(entry.get("value"))
                op["attrs"][name] = dict(type=resolve(entry.get("type")), value=_list(value) if isinstance(value, list) else value)
            yield op

    def tensors(self):
        """One record per logical tensor id; ``conflicts`` lists ids whose repeats disagree."""
        found, conflicts = {}, []
        for op in self._ops():
            for tensor in op["inputs"] + op["outputs"]:
                known = found.setdefault(tensor.get("id"), tensor)
                if known != tensor and tensor.get("id") not in conflicts:
                    conflicts.append(tensor.get("id"))
        records = []
        for ident, tensor in found.items():
            shape = tensor.get("shape")
            stride = tensor.get("stride")
            records.append(
                dict(
                    id=ident,
                    name=str(ident),
                    type=DTYPES.get(tensor.get("dtype")),
                    dtype=tensor.get("dtype"),
                    shape=None if shape == UNKNOWN else shape,
                    stride=None if stride == UNKNOWN else stride,
                    layout_type=tensor.get("layout_type"),
                    property_type=tensor.get("property_type"),
                    nbytes=None,
                )
            )
        self.conflicts = conflicts
        return records

    def graph(self):
        doc = self._doc()
        nodes, edges, errors, producers = [], [], [], {}
        ops = list(self._ops())
        for index, op in enumerate(ops):
            nodes.append(
                dict(
                    index=index,
                    id=op.get("id"),
                    name=op.get("name"),
                    op_type=op.get("kind"),
                    inputs=[t.get("id") for t in op["inputs"]],
                    outputs=[t.get("id") for t in op["outputs"]],
                    attributes=op["attrs"],
                )
            )
            for tensor in op["outputs"]:
                if tensor.get("id") in producers:
                    errors.append(f"tensor {tensor.get('id')} has two producers")
                producers[tensor.get("id")] = index
        consumed = set()
        for node in nodes:
            for tensor in node["inputs"]:
                consumed.add(tensor)
                if tensor in producers:
                    edges.append(dict(producer=producers[tensor], tensor=tensor, consumer=node["index"]))
        # Free tensors are graph inputs/outputs; `input_ports`/`output_ports` (when present) are advisory:
        # they disagree with the derived sets in 4 of 129 public dumps.
        inputs = sorted(consumed - set(producers))
        outputs = sorted(set(producers) - consumed)
        ports = dict(input_ports=_list(doc.get("input_ports")), output_ports=_list(doc.get("output_ports")))
        for key, derived in (("input_ports", inputs), ("output_ports", outputs)):
            if key in doc and sorted(set(ports[key])) != derived:
                errors.append(f"{key} differ from the free tensors")
        self.tensors()
        errors += [f"tensor {ident} repeats with different metadata" for ident in self.conflicts]
        return dict(nodes=nodes, edges=edges, errors=errors, inputs=inputs, outputs=outputs, **ports)
