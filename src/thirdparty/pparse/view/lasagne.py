"""Lasagne/nolearn: layer graph and parameters projected from the static pickle object tree."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.pickle.ndarray import ndarray_spec, spec_bytes
from thirdparty.pparse.lazy.pickle.node import CallNode, JoblibArrayNode
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View

_PLAIN_ATTRIBUTES = (bool, int, float, str, type(None))
_LINKS = ("input_layer", "input_layers", "incomings", "name", "params")


def _un(value: Any) -> Any:
    """Follow plain container nodes; call and array nodes are objects and stay."""
    while type(value).__name__ == "Node" and isinstance(value, pparse.Node):
        value = value.value
    return value


def _text(value: Any) -> str:
    value = _un(value)
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)


def _state(obj: Any) -> Dict[str, Any]:
    state = _un(getattr(obj, "state", None))
    return {_text(key): _un(value) for key, value in state.items()} if isinstance(state, dict) else {}


def _class_name(obj: Any) -> str:
    return f"{obj.module}.{obj.function}" if isinstance(obj, CallNode) else type(obj).__name__


def _attribute(value: Any, depth: int = 0) -> Any:
    """A hyper-parameter as plain data; a class or function reference becomes its dotted name."""
    value = _un(value)
    if isinstance(value, bytes):
        return _text(value)
    if isinstance(value, _PLAIN_ATTRIBUTES):
        return value
    if isinstance(value, tuple) and len(value) == 2 and all(isinstance(v, str) for v in value) and "." in value[0]:
        return ".".join(value)
    if isinstance(value, (list, tuple)) and depth < 4 and len(value) <= 64:
        return [_attribute(item, depth + 1) for item in value]
    return _class_name(value)


class Lasagne(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.lasagne"
    RESULT_KEY = "lasagne"
    DEFAULT_NAME = "model.pkl"

    def regions(self) -> List[Dict[str, Any]]:
        return [dict(region) for region in self.root_node().value.get("regions", [])]

    def network(self) -> Optional[Any]:
        """The ``NeuralNet`` object, or ``None`` if the pickle did not get that far."""
        found = self.root_node().value.get("pickle")
        for _ in range(4):
            found = _un(found)
            if not isinstance(found, list) or len(found) != 1:
                break
            found = found[0]
        if isinstance(found, CallNode) and found.function == "NeuralNet" and found.module == "nolearn.lasagne.base":
            return found
        return None

    def _layers(self) -> List[Tuple[str, Any]]:
        layers = _state(self.network()).get("layers_")
        entries = getattr(layers, "entries", None)
        if not entries:
            entries = layers if isinstance(layers, dict) else {}
        return [(_text(name), _un(layer)) for name, layer in entries.items()]

    def metadata(self) -> Dict[str, Any]:
        state = _state(self.network())
        skip = ("layers", "layers_", "train_history_", "_output_layer", "_output_layers", "_kwarg_keys")
        info = {key: _attribute(value) for key, value in state.items() if key not in skip and not key.startswith("on_")}
        history = state.get("train_history_")
        if isinstance(history, list):
            info["epochs_recorded"] = len(history)
        return info

    def _parameters(self, layer: Any) -> List[Tuple[str, Any, List[str]]]:
        """``(attribute, shared variable, tags)`` in the order the layer declares them."""
        state = _state(layer)
        params = state.get("params")
        by_identity = {id(value): key for key, value in state.items() if key != "params"}
        found = []
        for variable, tags in (getattr(params, "entries", None) or {}).items():
            variable = _un(variable)
            name = by_identity.get(id(variable)) or _text(_state(variable).get("name", "param")).rsplit(".", 1)[-1]
            tags = _un(tags)
            if isinstance(tags, CallNode) and tags.function in ("set", "frozenset") and tags.arg:
                tags = _un(tags.arg[0])  # protocols 0-3 write a set as a call over a list
            found.append((name, variable, sorted(map(_text, tags)) if isinstance(tags, (set, frozenset, list)) else []))
        return found

    def _value_of(self, variable: Any) -> Any:
        """The ndarray a Theano shared variable holds: ``container.storage[0]``."""
        storage = _un(_state(_state(variable).get("container")).get("storage"))
        return _un(storage[0]) if isinstance(storage, list) and storage else None

    def tensors(self) -> List[Dict[str, Any]]:
        records, seen = [], {}
        window = SourceWindow(self._extraction)
        for layer_name, layer in self._layers():
            for parameter, variable, tags in self._parameters(layer):
                record = dict(
                    name=f"{layer_name}.{parameter}", tags=tags, type=None, shape=None, offset=None, nbytes=None,
                    errors=[],
                )
                if id(variable) in seen:
                    record["shared_with"] = seen[id(variable)]
                seen.setdefault(id(variable), record["name"])
                array = self._value_of(variable)
                if isinstance(array, JoblibArrayNode):
                    value = array._value
                    record.update(type=value["type"], shape=list(value["shape"]), offset=value["offset"] - window.start)
                    record.update(nbytes=value["nbytes"], order=value["order"], source=array)
                else:
                    spec = ndarray_spec(array) if array is not None else None
                    if spec is None:
                        record["errors"].append("the parameter value is not a readable numpy array")
                    else:
                        kind, bits = spec.dtype_str[1], spec.itemsize() * 8
                        record.update(type=f"{dict(f='F', i='I', u='U', c='C').get(kind, kind.upper())}{bits}")
                        record.update(shape=spec.shape, nbytes=spec.nbytes(), source=spec)
                        record["order"] = "F" if spec.fortran_order else "C"
                        if isinstance(spec.data, pparse.Node):
                            record["offset"] = spec.data._reader._start - window.start
                records.append(record)
        return records

    def tensor_data(self, tensor: Dict[str, Any]) -> Optional[bytes]:
        source = tensor.get("source")
        if source is None:
            return None
        data = source.data() if isinstance(source, JoblibArrayNode) else spec_bytes(source)
        if len(data) != tensor["nbytes"]:
            raise pparse.UnsupportedFormatException(f"{tensor['name']}: stored bytes disagree with the shape")
        return data

    def graph(self) -> Dict[str, Any]:
        layers = self._layers()
        position = {id(layer): index for index, (_, layer) in enumerate(layers)}
        nodes, edges, errors, inputs = [], [], [], []
        for index, (name, layer) in enumerate(layers):
            state = _state(layer)
            sources = []
            if "input_layer" in state:
                sources = [state["input_layer"]]
            else:
                many = state.get("input_layers") or state.get("incomings")
                sources = list(many) if isinstance(many, (list, tuple)) else []
            bound = []
            for source in map(_un, sources):
                if id(source) in position:
                    producer = position[id(source)]
                    bound.append(layers[producer][0])
                    edges.append(dict(producer=producer, tensor=layers[producer][0], consumer=index))
                else:
                    errors.append(f"layer {name}: an input layer is not in layers_")
            parameters = {p for p, _, _ in self._parameters(layer)}
            attributes = {
                key: _attribute(value)
                for key, value in state.items()
                if key not in _LINKS and key not in parameters
            }
            if not sources:
                inputs.append(name)
            nodes.append(
                dict(
                    index=index, name=name, op_type=_class_name(layer), inputs=bound, outputs=[name],
                    initializers=[f"{name}.{p}" for p, _, _ in self._parameters(layer)], attributes=attributes,
                )
            )
        state = _state(self.network())
        heads = state.get("_output_layers") or [state.get("_output_layer")]
        outputs = [layers[position[id(h)]][0] for h in map(_un, heads) if id(h) in position]
        return dict(nodes=nodes, edges=edges, errors=errors, inputs=inputs, outputs=outputs)
