"""Find the tensors of an unpickled PyTorch object and name them by their path. Nothing is imported or called.

The pickle VM leaves calls (``ReduceNode``/``NewNode``) and persistent ids. This walk follows dicts, lists, tuples
and object state, without recursion, visits every container once and stops at a budget, so self-referencing or
doubling structures stay cheap. Names are what ``state_dict()`` calls them: a module's ``_parameters``, ``_buffers``
and ``_modules`` do not show up in a path.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

from thirdparty.pparse.lazy.pickle.node import CallNode, NewNode, PersistentNode
from thirdparty.pparse.lazy.pytorch.meta import DTYPES, PT, STORAGE_DTYPES

MAX_VISITS = 5_000_000
MAX_DEPTH = 500
MAX_WRAPPERS = 64  # tensor rebuilds wrapped in subclass rebuilds (_rebuild_from_type_v2); real files use one or two
MAX_DIMS = 64
MODULE_TABLES = ("_parameters", "_buffers", "_modules")
_LAYOUTS = {
    "torch.sparse_coo": ("indices", "values"),
    "torch.sparse_csr": ("crow_indices", "col_indices", "values"),
    "torch.sparse_csc": ("ccol_indices", "row_indices", "values"),
    "torch.sparse_bsr": ("crow_indices", "col_indices", "values"),
    "torch.sparse_bsc": ("ccol_indices", "row_indices", "values"),
}


class StorageRef(NamedTuple):
    """A storage's persistent id. ``numel`` counts elements of ``dtype`` (bytes when ``dtype`` is ``None``)."""

    key: str
    storage_class: str
    dtype: Optional[str]
    numel: int
    location: str
    view_offset: int = 0

    def nbytes(self) -> int:
        return self.numel * (DTYPES[self.dtype][1] if self.dtype else 1)


class TensorRef(NamedTuple):
    """One tensor as the pickle describes it (shape, stride and offset count elements)."""

    call: Any
    storage: Optional[StorageRef]
    dtype: str
    shape: List[int]
    stride: List[int]
    offset: int
    extra: Dict[str, Any]


class Found(NamedTuple):
    tensors: Dict[str, TensorRef]
    aliases: Dict[str, str]  # a second path to a container already walked -> its first path
    problems: List[str]
    storages: Dict[str, StorageRef]  # storages referred to outside a tensor


def text(value: Any) -> str:
    """A name from the pickle (protocol 0-2 files of Python 2 hold bytes; ``GLOBAL`` lines keep their newline)."""
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    return value.strip() if isinstance(value, str) else str(value)


def is_global(value: Any) -> bool:
    return isinstance(value, tuple) and len(value) == 2 and all(isinstance(part, (str, bytes)) for part in value)


def dotted(value: Any) -> str:
    """``module.name`` of a pickled global."""
    return ".".join(text(part) for part in value) if is_global(value) else ""


def storage_ref(value: Any) -> StorageRef:
    """Decode ``("storage", class, key, location, numel[, view])``; ``ValueError`` when it is something else."""
    arg = value.arg if isinstance(value, PersistentNode) else None
    if not isinstance(arg, tuple) or len(arg) < 5 or text(arg[PT.TYPE_TAG]) != "storage":
        raise ValueError("the tensor's storage is not a storage reference")
    name = dotted(arg[PT.TYPE_NAME]).rsplit(".", 1)[-1]
    if name not in STORAGE_DTYPES:
        raise ValueError(f"unknown storage class {name or arg[PT.TYPE_NAME]!r}")
    numel = arg[PT.ELEM_CNT]
    view = arg[PT.VIEW] if len(arg) > PT.VIEW else None  # legacy: (view key, offset, size)
    offset = view[1] if isinstance(view, tuple) and len(view) == 3 else 0
    if not _whole(numel) or not _whole(offset):
        raise ValueError(f"storage size {numel!r}")
    return StorageRef(text(arg[PT.DATA_KEY]), name, STORAGE_DTYPES[name], numel, text(arg[PT.DATA_DEST]), offset)


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _numbers(value: Any, what: str) -> List[int]:
    if isinstance(value, CallNode) and value.function == "Size" and value.arg:
        value = value.arg[0]
    if not isinstance(value, (tuple, list)) or len(value) > MAX_DIMS or not all(_whole(item) for item in value):
        raise ValueError(f"{what} is not a list of sizes")
    return list(value)


def _strided(call: Any, arg: tuple, dtype: Optional[str], extra: Dict[str, Any]) -> TensorRef:
    storage = storage_ref(arg[PT.PERSID_CALL])
    dtype = dtype or storage.dtype
    if dtype is None or dtype not in DTYPES:
        raise ValueError(f"unknown dtype {dtype!r}")
    shape, stride = _numbers(arg[PT.SIZE], "size"), _numbers(arg[PT.STRIDE], "stride")
    if len(shape) != len(stride) or not _whole(arg[PT.OFFSET]):
        raise ValueError("size, stride and offset do not fit together")
    return TensorRef(call, storage, dtype, shape, stride, arg[PT.OFFSET] + storage.view_offset, extra)


def _flags(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return {text(key): item for key, item in value.items() if text(key) in ("conj", "neg") and item is True}
    return {}


def _torch_dtype(value: Any) -> str:
    name = dotted(value)
    if not name.startswith("torch."):
        raise ValueError(f"unknown dtype {value!r}")
    return name[6:]


def read_tensor(call: Any, wrappers: int = 0) -> Optional[Tuple[Optional[TensorRef], List[Tuple[str, Any]]]]:
    """``(tensor, parts)`` when ``call`` rebuilds a tensor, else ``None``.

    ``parts`` are ``(suffix, value)`` still to walk: what a parameter wraps (empty suffix), the component tensors of
    a sparse or quantized tensor, a tensor subclass's own state.
    """
    if not isinstance(call, CallNode) or not isinstance(call.arg, tuple) or not call.module.startswith("torch"):
        return None
    name, arg = call.function, call.arg
    if name in ("_rebuild_from_type_v2", "_rebuild_from_type") and len(arg) == 4 and is_global(arg[0]):
        if wrappers >= MAX_WRAPPERS:
            raise ValueError(f"tensor rebuilds nested deeper than {MAX_WRAPPERS}")
        inner = call.derive_call(call, arg[0], arg[2])
        found = read_tensor(inner, wrappers + 1)
        if found is not None and found[0] is not None:
            found = found[0]._replace(call=call, extra={**found[0].extra, "class": dotted(arg[1])}), found[1]
        return found if found is None else (found[0], found[1] + [("", arg[3])])
    if name in ("_rebuild_parameter", "_rebuild_parameter_with_state") and arg:
        return None, [("", arg[0])] + ([("", arg[3])] if len(arg) > 3 else [])
    if name == "_rebuild_tensor" and len(arg) >= 4:
        return _strided(call, arg, None, {}), []
    if name == "_rebuild_tensor_v2" and len(arg) >= 4:
        return _strided(call, arg, None, {"requires_grad": arg[4] is True if len(arg) > 4 else False, **_flags(arg[6] if len(arg) > 6 else None)}), []
    if name == "_rebuild_tensor_v3" and len(arg) >= 7:
        return _strided(call, arg, _torch_dtype(arg[6]), {"requires_grad": arg[4] is True, **_flags(arg[7] if len(arg) > 7 else None)}), []
    if name == "_rebuild_qtensor" and len(arg) >= 5:
        params, parts = arg[4], []
        quantization: Dict[str, Any] = {}
        if isinstance(params, tuple) and params:
            quantization["scheme"] = dotted(params[0]).rsplit(".", 1)[-1] or text(params[0])
            if len(params) == 3:
                quantization.update(scale=params[1], zero_point=params[2])
            elif len(params) == 4:
                quantization["axis"] = params[3]
                parts = [("scales", params[1]), ("zero_points", params[2])]
        return _strided(call, arg, None, {"quantization": quantization, "requires_grad": len(arg) > 5 and arg[5] is True}), parts
    if name == "_rebuild_sparse_tensor" and len(arg) == 2 and isinstance(arg[1], tuple):
        layout = arg[0].arg[0] if isinstance(arg[0], CallNode) and arg[0].arg else arg[0]
        names = _LAYOUTS.get(dotted(layout) or text(layout))
        if names is None or len(arg[1]) <= len(names):
            raise ValueError(f"unknown sparse layout {layout!r}")
        return None, list(zip(names, arg[1]))
    if name == "_rebuild_nested_tensor" and len(arg) == 4:
        return None, list(zip(("buffer", "sizes", "strides", "storage_offsets"), arg))
    if name == "_rebuild_meta_tensor_no_storage" and len(arg) >= 3:
        dtype = _torch_dtype(arg[0])
        if dtype not in DTYPES:
            raise ValueError(f"unknown dtype {dtype!r}")
        return TensorRef(call, None, dtype, _numbers(arg[1], "size"), _numbers(arg[2], "stride"), 0, {"device": "meta"}), []
    return None


def _key(value: Any) -> str:
    value = text(value) if isinstance(value, (str, bytes)) else repr(value) if isinstance(value, (int, float, tuple)) else type(value).__name__
    return value if len(value) <= 500 else value[:500] + "..."


def children(value: Any) -> Iterator[Tuple[str, Any]]:
    """``(name, value)`` of what a container or object holds; an empty name adds nothing to the path."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield _key(key), item
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield str(index), item
    elif isinstance(value, CallNode):
        for key, item in value.entries.items():
            yield _key(key), item
        for index, item in enumerate(value.appended):
            yield str(index), item
        state = value.state
        if isinstance(state, (dict, CallNode)):
            for table in MODULE_TABLES:
                if table in state:
                    yield "", state[table]
            for key, item in state.items():
                if key not in MODULE_TABLES:
                    yield _key(key), item
        elif state is not None:
            yield "", state
        # ``OrderedDict`` of Python 2 passes its items as arguments; ``partial`` and others hold tensors there too.
        if isinstance(value.arg, (tuple, list)):
            for item in value.arg:
                if isinstance(item, (dict, list, tuple, CallNode, PersistentNode)) and not is_global(item):
                    yield "", item


def find_tensors(root: Any, prefix: str = "", max_visits: int = MAX_VISITS) -> Found:
    """Every tensor reachable from ``root`` in stored order."""
    tensors: Dict[str, TensorRef] = {}
    aliases: Dict[str, str] = {}
    problems: List[str] = []
    storages: Dict[str, StorageRef] = {}
    seen: Dict[int, str] = {}
    stack: List[Tuple[str, int, Any]] = [(prefix, 0, root)]
    visits = 0
    while stack:
        path, depth, value = stack.pop()
        if isinstance(value, PersistentNode):
            try:
                ref = storage_ref(value)
                storages.setdefault(ref.key, ref)
            except ValueError:
                pass
            continue
        if not isinstance(value, (dict, list, tuple, CallNode)) or (not value and not isinstance(value, CallNode)):
            continue
        visits += 1
        if visits > max_visits:
            problems.append(f"stopped after {max_visits} objects")
            break
        if depth > MAX_DEPTH:
            problems.append(f"{path[:200]}: nested deeper than {MAX_DEPTH}")
            continue
        try:
            found = read_tensor(value)
        except (ValueError, IndexError, TypeError, RecursionError) as error:
            problems.append(f"{path[:200]}: {error}")
            continue
        if found is not None and found[0] is not None:
            name = path or "tensor"
            if name in tensors:
                if tensors[name].call is value:
                    continue
                number = 2
                while f"{name}#{number}" in tensors:
                    number += 1
                problems.append(f"two tensors are named {name[:200]!r}")
                name = f"{name}#{number}"
            tensors[name] = found[0]
            parts: Any = found[1]
        elif found is not None:  # a wrapper or a tensor made of tensors: like a tensor, listed under each of its names
            parts = found[1]
        else:
            if id(value) in seen:
                if path != seen[id(value)]:
                    aliases[path] = seen[id(value)]
                continue
            seen[id(value)] = path
            parts = children(value)
        following = [(f"{path}.{name}" if path and name else path or name, depth + 1, item) for name, item in parts]
        stack.extend(reversed(following))
    return Found(tensors, aliases, problems, storages)


def find_modules(root: Any, prefix: str = "", limit: int = 1_000_000, keep_class: bool = False) -> List[Dict[str, Any]]:
    """The module tree of a pickled ``nn.Module`` (eager or TorchScript): path, class, parameter names, plain settings."""
    out: List[Dict[str, Any]] = []
    seen = set()
    stack: List[Tuple[str, Any]] = [(prefix, root)]
    visits = 0
    while stack and visits < limit:
        path, value = stack.pop()
        visits += 1
        if id(value) in seen or not isinstance(value, (CallNode, dict, list, tuple)):
            continue
        seen.add(id(value))
        state = value.state if isinstance(value, CallNode) else None
        scripted = isinstance(value, NewNode) and (value.module + ".").startswith("__torch__.")
        names: List[str] = []
        if isinstance(state, (dict, CallNode)) and ("_modules" in state or scripted):
            tables = [state[table] for table in MODULE_TABLES if isinstance(state.get(table), (dict, CallNode))]
            for table in tables[:2] if "_modules" in state else [state]:
                names += [_key(key) for key, item in table.items() if _is_tensor(item)]
            settings = {
                _key(key): item for key, item in state.items()
                if isinstance(item, (bool, int, float, str)) and not _key(key).startswith("_")
            }
            out.append(dict(path=path, type=f"{value.module}.{value.function}", tensors=names, attributes=settings))
            if keep_class:  # legacy: the persistent id that carries the class's source
                out[-1]["class_ref"] = value.module_call.arg if isinstance(value.module_call, PersistentNode) else None
        elif read_quietly(value):
            continue
        stack.extend(reversed([(f"{path}.{name}" if path and name else path or name, item) for name, item in children(value)]))
    return out


def read_quietly(value: Any) -> Any:
    try:
        return read_tensor(value)
    except (ValueError, IndexError, TypeError, RecursionError):
        return None


def _is_tensor(value: Any) -> bool:
    return isinstance(value, CallNode) and value.function.startswith("_rebuild_")
