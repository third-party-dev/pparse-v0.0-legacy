"""scikit-learn: estimators, their hyper-parameters and arrays, projected from the static pickle tree."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.pickle.ndarray import NdarraySpec, dtype_itemsize, ndarray_spec, spec_bytes
from thirdparty.pparse.lazy.pickle.node import CallNode, JoblibArrayNode
from thirdparty.pparse.lazy.sklearn import _family
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.lasagne import _attribute, _class_name, _state, _text, _un

MAX_DEPTH = 24
MAX_VISITS = 100_000


def _frombuffer_spec(obj: Any) -> Optional[NdarraySpec]:
    """Protocol 5 writes an array as ``numpy.core.numeric._frombuffer(buffer, dtype, shape, order)``."""
    if not isinstance(obj, CallNode) or obj.function != "_frombuffer" or not obj.module.startswith("numpy."):
        return None
    arg = obj.arg
    if not isinstance(arg, tuple) or len(arg) != 4:
        return None
    data, dtype, shape, order = (_un(part) for part in arg)
    if not isinstance(dtype, CallNode) or dtype.function != "dtype" or not isinstance(shape, tuple):
        return None
    code = dtype.arg[0] if isinstance(dtype.arg, tuple) and dtype.arg else None
    state = dtype.state if isinstance(dtype.state, tuple) else ()
    endian = state[1] if len(state) > 1 and isinstance(state[1], str) else "|"
    if not isinstance(code, str) or dtype_itemsize(endian + code) is None:
        return None
    if not all(type(dim) is int and dim >= 0 for dim in shape) or order not in ("C", "F"):
        return None
    if not isinstance(data, (bytes, bytearray, pparse.Node)):
        return None
    return NdarraySpec(endian + code, list(shape), order == "F", data)


def _structured(obj: Any) -> Optional[Dict[str, Any]]:
    """A structured array (the node table of a tree): field layout is not mapped, the bytes are located."""
    if not isinstance(obj, CallNode) or not obj.module.startswith("numpy."):
        return None
    if obj.function == "_frombuffer" and isinstance(obj.arg, tuple) and len(obj.arg) == 4:
        data, dtype, shape, order = (_un(part) for part in obj.arg)
    elif obj.function == "_reconstruct" and isinstance(_un(obj.state), tuple) and len(_un(obj.state)) == 5:
        _, shape, dtype, fortran, data = (_un(part) for part in _un(obj.state))
        order = "F" if fortran else "C"
    else:
        return None
    state = getattr(dtype, "state", None)
    if not isinstance(shape, tuple) or not all(type(dim) is int and dim >= 0 for dim in shape):
        return None
    if not isinstance(state, tuple) or len(state) < 6 or type(state[5]) is not int or state[5] <= 0:
        return None
    if not isinstance(data, (bytes, bytearray, pparse.Node)):
        return None
    count = 1
    for dim in shape[:64]:
        count *= dim
    offset = data._reader._start if isinstance(data, pparse.Node) else None
    return dict(type=None, dtype=f"structured, {state[5]} bytes", shape=list(shape), order=order, offset=offset,
                nbytes=count * state[5], source=None)


def _array(obj: Any) -> Optional[Dict[str, Any]]:
    """A tensor record (without a name) for an array object, else ``None``."""
    if isinstance(obj, JoblibArrayNode):
        value = obj._value
        return dict(type=value["type"], dtype=value["dtype"], shape=list(value["shape"]), order=value["order"],
                    offset=value["offset"], nbytes=value["nbytes"], source=obj)
    spec = (ndarray_spec(obj) or _frombuffer_spec(obj)) if isinstance(obj, CallNode) else None
    if spec is None:
        return _structured(obj)
    kind, bits = spec.dtype_str[1], spec.itemsize() * 8
    name = "BOOL" if kind == "b" else f"{dict(f='F', i='I', u='U', c='C').get(kind, kind.upper())}{bits}"
    offset = spec.data._reader._start if isinstance(spec.data, pparse.Node) else None
    return dict(type=name, dtype=spec.dtype_str, shape=spec.shape, order="F" if spec.fortran_order else "C",
                offset=offset, nbytes=spec.nbytes(), source=spec)


def _is_object(obj: Any) -> bool:
    return isinstance(obj, CallNode) and _family(obj.module) and isinstance(_un(obj.state), dict)


class Sklearn(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.sklearn"
    RESULT_KEY = "sklearn"
    DEFAULT_NAME = "model.pkl"

    def regions(self) -> List[Dict[str, Any]]:
        return [dict(region) for region in self.root_node().value.get("regions", [])]

    def _walk(self) -> tuple:
        """``(estimators, tensors, edges)``; each object is reported at its first path."""
        estimators: List[Dict[str, Any]] = []
        tensors: List[Dict[str, Any]] = []
        edges: List[Dict[str, Any]] = []
        seen: Dict[int, Optional[int]] = {}
        budget = [MAX_VISITS]
        window = SourceWindow(self._extraction)

        def visit(value: Any, path: str, parent: Optional[int], depth: int) -> Optional[int]:
            """Returns the index of the estimator ``value`` is, if it is one."""
            value = _un(value)
            budget[0] -= 1
            if depth > MAX_DEPTH or budget[0] < 0 or isinstance(value, (str, bytes, int, float, type(None))):
                return None
            if id(value) in seen:
                return seen[id(value)]
            seen[id(value)] = None
            join = f"{path}." if path else ""
            array = _array(value)
            if array is not None:
                if array["offset"] is not None:
                    array["offset"] -= window.start
                tensors.append(dict(name=path or "array", estimator=parent, **array))
            elif _is_object(value):
                index = seen[id(value)] = len(estimators)
                record = dict(index=index, name=path or value.function, op_type=value.function,
                              module=value.module, parent=parent, attributes={}, fitted=[])
                estimators.append(record)
                state = _state(value)
                record["version"] = state.get("_sklearn_version")
                chain: List[int] = []
                for key, child in state.items():
                    if key == "_sklearn_version":
                        continue
                    if key.endswith("_") and not key.startswith("__"):
                        record["fitted"].append(key)
                    steps = _named(child)
                    if steps is not None:
                        for name, step in steps:
                            found = visit(step, f"{join}{name}", index, depth + 1)
                            if found is not None and key == "steps":
                                chain.append(found)
                        continue
                    before = len(tensors), len(estimators)
                    visit(child, f"{join}{key}", index, depth + 1)
                    if before == (len(tensors), len(estimators)):
                        record["attributes"][key] = _attribute(child)
                edges.extend(dict(producer=a, tensor="", consumer=b) for a, b in zip(chain, chain[1:]))
                return index
            elif isinstance(value, dict):
                for key, child in value.items():
                    visit(child, f"{join}{_text(key)}", parent, depth + 1)
            elif isinstance(value, (list, tuple)):
                only = len(value) == 1 and not path
                for position, child in enumerate(value):
                    visit(child, path if only else f"{join}{position}", parent, depth + 1)
            elif isinstance(value, CallNode):
                record = dict(name=path, estimator=parent, type=None, dtype=None, shape=None, offset=None,
                              nbytes=None, order=None, source=None)
                if value.function in ("_reconstruct", "_frombuffer"):
                    tensors.append(dict(record, error=f"unreadable numpy array ({_class_name(value)})"))
                else:
                    visit(value.arg, path, parent, depth + 1)
                    visit(value.state, path, parent, depth + 1)
            return None

        visit(self.root_node().value.get("pickle"), "", None, 0)
        return estimators, tensors, edges

    def estimators(self) -> List[Dict[str, Any]]:
        return self._walk()[0]

    def tensors(self) -> List[Dict[str, Any]]:
        return self._walk()[1]

    def tensor_data(self, tensor: Dict[str, Any]) -> Optional[bytes]:
        source = tensor.get("source")
        if source is None:
            return None
        data = source.data() if isinstance(source, JoblibArrayNode) else spec_bytes(source)
        if len(data) != tensor["nbytes"]:
            raise pparse.UnsupportedFormatException(f"{tensor['name']}: stored bytes disagree with the shape")
        return data

    def metadata(self) -> Dict[str, Any]:
        estimators = self.estimators()
        root = estimators[0] if estimators else {}
        return dict(
            class_name=f"{root['module']}.{root['op_type']}" if root else None,
            sklearn_version=next((e["version"] for e in estimators if e["version"]), None),
            estimators=len(estimators),
        )

    def graph(self) -> Dict[str, Any]:
        """Estimator composition. Edges exist only between consecutive ``Pipeline`` steps."""
        estimators, _, edges = self._walk()
        return dict(nodes=estimators, edges=edges, inputs=[], outputs=[], errors=[])


def _named(value: Any) -> Optional[List[tuple]]:
    """``[(name, estimator)]`` for the ``(name, estimator, ...)`` lists of pipelines and column transformers."""
    value = _un(value)
    if not isinstance(value, list) or not value:
        return None
    found = []
    for item in value:
        item = _un(item)
        if not isinstance(item, tuple) or len(item) < 2 or not isinstance(_un(item[0]), str):
            return None
        if not _is_object(_un(item[1])):
            return None
        found.append((_un(item[0]), _un(item[1])))
    return found
