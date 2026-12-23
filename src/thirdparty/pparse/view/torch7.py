"""Lua Torch7 files: the saved object, its tensors, and the module graph its containers imply."""

from __future__ import annotations

from collections import Counter, deque
from typing import Any, Dict, Iterator, List, Optional, Tuple

from thirdparty.pparse.view.base import View

MAX_NODES = 100_000  # modules may be shared, so a small file can describe an exponential tree
MAX_LINKS = 1_000_000
MAX_DEPTH = 200

# Fields that nn modules fill while running; saved along, but not part of the model.
SCRATCH = frozenset(
    "output gradInput gradWeight gradBias finput fgradInput _input _output _gradInput _gradOutput _div buffer buffer2 "
    "tmp_in tmp_out grad_tmp scaleT addBuffer normsq _norm noise iSize oSize _lastInputSize".split()
)
_NUMPY = {"U8": "u1", "I8": "i1", "I16": "i2", "I32": "i4", "I64": "i8", "F16": "f2", "F32": "f4", "F64": "f8"}
_ROUTING = {"nn.Sequential": "chain", "nn.ConcatTable": "branch", "nn.ParallelTable": "parallel", "nn.SpatialLPPooling": "chain"}
_MERGING = {"nn.Concat": "branch", "nn.DepthConcat": "branch", "nn.Parallel": "parallel"}


class Torch7(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.torch7"
    RESULT_KEY = "torch7"
    DEFAULT_NAME = "unnamed.t7"

    def __init__(self, long_size: Optional[int] = None, tolerant: bool = True) -> None:
        super().__init__(tolerant=tolerant)
        self.long_size = long_size

    def parser_options(self, fname: str) -> Dict[str, Any]:
        return {"long_size": self.long_size} if self.long_size else {}

    # ----- objects -----

    def objects(self) -> Dict[int, Dict[str, Any]]:
        return self.root_node()._value.get("objects", {})

    def entry(self, value: Any) -> Optional[Dict[str, Any]]:
        """The object a value refers to; ``None`` for scalars."""
        return self.objects().get(value["ref"]) if isinstance(value, dict) else None

    def fields(self, value: Any) -> Dict[Any, Any]:
        """The entries of a table, or the fields of an object, by scalar key."""
        entry = self.entry(value)
        if entry is not None and entry["kind"] == "object":
            entry = self.entry(entry["fields"])
        if entry is None or entry["kind"] != "table":
            return {}
        return {key: item for key, item in entry["items"] if not isinstance(key, dict)}

    def sequence(self, value: Any) -> List[Any]:
        """The values at 1, 2, 3, ... of a Lua table."""
        found, table = [], self.fields(value)
        while len(found) + 1 in table:
            found.append(table[len(found) + 1])
        return found

    def walk(self) -> Iterator[Tuple[str, int, Dict[str, Any]]]:
        """``(path, index, entry)`` of every object once, nearest path first (``modules.1.weight``)."""
        start = self.root_node()._value.get("value")
        queue = deque([("", start)])
        seen = set()
        while queue:
            path, value = queue.popleft()
            entry = self.entry(value)
            if entry is None or value["ref"] in seen:
                continue
            seen.add(value["ref"])
            yield path, value["ref"], entry
            if entry["kind"] == "object":
                fields = self.entry(entry["fields"])
                if fields is not None and fields["kind"] == "table" and entry["fields"]["ref"] not in seen:
                    seen.add(entry["fields"]["ref"])
                    entry = fields
            if entry["kind"] in ("table", "list"):
                pairs = entry["items"] if entry["kind"] == "table" else enumerate(entry["items"], 1)
                for key, item in pairs:
                    label = f"[{key['ref']}]" if isinstance(key, dict) else str(key)
                    queue.append((f"{path}.{label}" if path else label, item))
                    if isinstance(key, dict):
                        queue.append((f"{path}.key{label}" if path else f"key{label}", key))
            elif entry["kind"] == "tensor":
                queue.append((f"{path}.storage" if path else "storage", entry["storage"]))
            elif entry["kind"] == "function":
                queue.append((f"{path}.upvalues" if path else "upvalues", entry["upvalues"]))

    # ----- tensors -----

    def tensors(self) -> List[Dict[str, Any]]:
        """Every tensor object, named by its path from the saved object.

        ``offset`` is the file position of the first element (``None`` for text files and tensors that are not
        contiguous; use ``values``). Tensors with the same ``storage`` share memory. ``scratch`` marks buffers
        that a module fills while running (outputs, gradients).
        """
        return [self._tensor(path, index, entry) for path, index, entry in self.walk() if entry["kind"] == "tensor"]

    def _tensor(self, path: str, index: int, entry: Dict[str, Any]) -> Dict[str, Any]:
        shape, strides, first = entry["shape"], entry["strides"], entry["storage_offset"]
        count = 1 if shape else 0  # Torch7's zero-dimensional tensor is empty
        for dim in shape:
            count *= dim
        storage = self.entry(entry["storage"])
        if storage is not None and storage["kind"] != "storage":
            storage = None
        width = int(_NUMPY[entry["type"]][1:]) if entry["type"] in _NUMPY else 0
        expected, contiguous = 1, True
        for dim, stride in zip(reversed(shape), reversed(strides)):
            contiguous = contiguous and (dim == 1 or stride == expected)
            expected *= dim
        record = dict(
            name=path, index=index, type=storage["type"] if storage else entry["type"], shape=list(shape),
            strides=list(strides), storage=entry["storage"]["ref"] if storage else None, storage_offset=first,
            contiguous=contiguous, offset=None, nbytes=count * width, data=storage["data"] if storage else None,
            scratch=any(part in SCRATCH for part in path.split(".")),
        )  # fmt: skip
        if count:
            low = first + sum((dim - 1) * stride for dim, stride in zip(shape, strides) if stride < 0)
            high = first + sum((dim - 1) * stride for dim, stride in zip(shape, strides) if stride > 0)
            if storage is None or low < 0 or high >= storage["size"]:
                record["error"] = "the tensor reaches outside its storage"
            elif contiguous and not storage["text"]:
                record["offset"] = storage["data_offset"] + first * storage["nbytes"] // storage["size"]
        return record

    def elements(self, entry: Dict[str, Any]) -> Any:
        """All elements of a storage entry as a flat NumPy array."""
        import numpy

        kind, raw = numpy.dtype(_NUMPY[entry["type"]]), entry["data"].value
        if not entry["text"]:
            return numpy.frombuffer(raw, kind.newbyteorder(">" if self.root_node()._value["byte_order"] == "big" else "<"))
        flat = numpy.array(raw.split(), dtype="i8" if kind.kind == "i" else "f8").astype(kind)
        if len(flat) != entry["size"]:
            raise ValueError(f"{len(flat)} numbers for a storage of {entry['size']} elements")
        return flat

    def values(self, record: Dict[str, Any]) -> Any:
        """A tensor of ``tensors()`` as a read-only NumPy array."""
        import numpy

        if "error" in record:
            raise ValueError(f"{record['name']}: {record['error']}")
        kind = numpy.dtype(_NUMPY[record["type"]])
        if not record["nbytes"]:
            return numpy.empty(record["shape"] or [0], kind)
        flat = self.elements(self.objects()[record["storage"]])
        return numpy.lib.stride_tricks.as_strided(
            flat[record["storage_offset"] :], record["shape"], [s * kind.itemsize for s in record["strides"]], writeable=False
        )

    # ----- metadata -----

    def metadata(self) -> Dict[str, Any]:
        root = self.root_node()._value
        entry = self.entry(root.get("value"))
        classes = Counter(e["class"] for e in self.objects().values() if "class" in e and e["kind"] in ("object", "table", "list"))
        scalars = {k: v for k, v in self.fields(root.get("value")).items() if isinstance(k, str) and not isinstance(v, dict)}
        return dict(
            encoding=root.get("encoding"), byte_order=root.get("byte_order"), long_size=root.get("long_size"),
            root=entry.get("class", entry["kind"]) if entry else None, classes=dict(classes), fields=scalars,
            lua_functions=[index for index, e in self.objects().items() if e["kind"] == "function"],
        )

    def regions(self) -> List[Dict[str, Any]]:
        return [dict(region) for region in self.root_node()._value.get("regions", [])]

    # ----- graph -----

    def graph(self) -> Dict[str, Any]:
        """Leaf modules as nodes, connected the way their containers run them.

        The file stores a module tree, not edges. The flow through ``nn.Sequential``, ``Concat``, ``ConcatTable``,
        ``Parallel``, ``ParallelTable``, ``DepthConcat``, ``Inception`` and ``gModule`` is known; the modules of
        any other container are listed without edges and named in ``errors``.
        """
        return _Wiring(self).run()


class _Wiring:
    def __init__(self, view: Torch7) -> None:
        self.view = view
        self.nodes: List[Dict[str, Any]] = []
        self.errors: List[str] = []
        self.producer: Dict[str, int] = {}
        self.names: Counter = Counter()
        self.links = 0

    def full(self, depth: int = 0) -> bool:
        if depth <= MAX_DEPTH and len(self.nodes) < MAX_NODES and self.links < MAX_LINKS:
            return False
        message = "the module tree is too large; the rest is left out"
        if message not in self.errors[-1:]:
            self.errors.append(message)
        return True

    def run(self) -> Dict[str, Any]:
        inputs, outputs = [], []
        for path, value in self._models():
            source = f"{path}.input" if path else "input"
            entry = self.view.entry(value)
            count = self.view.fields(value).get("nInputs", 1) if entry["class"] == "nn.gModule" else 1
            given: Any = source
            if isinstance(count, int) and 1 < count <= 1000:
                given = [f"{source}.{i + 1}" for i in range(count)]
            inputs += _flat(given)
            outputs += _flat(self.module(path, value, given, 0))
        edges = [
            dict(producer=self.producer[name], tensor=name, consumer=node["index"])
            for node in self.nodes
            for name in node["inputs"]
            if name in self.producer
        ]
        return dict(nodes=self.nodes, edges=edges, inputs=inputs, outputs=outputs, errors=self.errors)

    def _models(self) -> List[Tuple[str, Any]]:
        """The saved module, or the outermost modules inside saved tables."""
        found, seen = [], set()
        queue = deque([("", self.view.root_node()._value.get("value"))])
        while queue:
            path, value = queue.popleft()
            entry = self.view.entry(value)
            if entry is None or value["ref"] in seen:
                continue
            seen.add(value["ref"])
            if entry["kind"] == "object":
                if not entry["class"].startswith(("graph.", "nngraph.")):
                    found.append((path, value))
            elif entry["kind"] == "table":
                queue.extend((f"{path}.{key}" if path else str(key), item) for key, item in self.view.fields(value).items())
        return found

    def leaf(self, path: str, value: Any, given: Any) -> str:
        fields = self.view.fields(value)
        initializers, attributes = [], {}
        for key, item in fields.items():
            entry = self.view.entry(item)
            if str(key) in SCRATCH or item is None:
                continue
            if entry is None:
                attributes[str(key)] = item
            elif entry["kind"] == "tensor" and entry["shape"]:
                initializers.append(f"{path}.{key}" if path else str(key))
            elif entry["kind"] == "storage" and entry["type"] == "I64" and 0 < entry["size"] <= 64:
                attributes[str(key)] = self.view.elements(entry).tolist()  # nn.View and nn.Reshape sizes
        self.names[path] += 1
        name = path if self.names[path] == 1 else f"{path}#{self.names[path]}"
        output = f"{name}.output" if name else "output"
        index, inputs = len(self.nodes), _flat(given)
        self.links += len(inputs)
        self.nodes.append(
            dict(
                index=index, name=name, op_type=self.view.entry(value)["class"], inputs=inputs, outputs=[output],
                initializers=initializers, attributes=attributes, module=value["ref"],
            )
        )
        self.producer[output] = index
        return output

    def module(self, path: str, value: Any, given: Any, depth: int) -> Any:
        """Add ``value`` and what it contains; returns its output (a name, or a list for a Lua table)."""
        entry = self.view.entry(value)
        if entry is None or entry["kind"] != "object":
            self.errors.append(f"{path or 'the saved object'} is not a module")
            return given
        if self.full(depth):
            return given
        kind, fields = entry["class"], self.view.fields(value)
        if kind == "nn.gModule" and "forwardnodes" in fields:
            return self.gmodule(path, fields, given, depth)
        if kind == "nn.Inception" and self.view.entry(fields.get("module")):
            return self.module(_join(path, "module"), fields["module"], given, depth + 1)
        children = self.view.sequence(fields.get("modules"))
        flow = _ROUTING.get(kind) or _MERGING.get(kind)
        if not children:
            return self.leaf(path, value, given)
        if flow is None:
            self.errors.append(f"{path or 'the saved object'}: the data flow inside {kind} is not known")
            output = self.leaf(path, value, given)
            for position, child in enumerate(children, 1):
                self.module(_join(path, f"modules.{position}"), child, [], depth + 1)
            return output
        results, current = [], given
        for position, child in enumerate(children, 1):
            if flow == "parallel" and isinstance(given, list):
                source = given[position - 1] if position <= len(given) else []
            else:
                source = current if flow == "chain" else given
            current = self.module(_join(path, f"modules.{position}"), child, source, depth + 1)
            results.append(current)
            if self.full():
                break
        if flow == "chain":
            return current
        return self.leaf(path, value, results) if kind in _MERGING else results

    def gmodule(self, path: str, fields: Dict[Any, Any], given: Any, depth: int) -> Any:
        """nngraph: ``forwardnodes`` is in execution order; a node passes its output to its ``children``, and
        ``mapindex`` of the child's data says which input that is (gmodule.lua, ``runForwardFunction``)."""
        view = self.view
        slots: Dict[int, Dict[int, Any]] = {}

        def data_of(node: Any) -> Any:
            data = view.fields(node).get("data")
            return data if view.entry(data) else None

        def gather(data: Any) -> Any:
            values = [value for _position, value in sorted(slots.get(data["ref"], {}).items())]
            return values[0] if len(values) == 1 else values

        start = data_of(fields.get("innode"))
        if start is not None:
            slots[start["ref"]] = {1: given}
        labels = {item["ref"]: position for position, item in enumerate(view.sequence(fields.get("modules")), 1) if view.entry(item)}
        value = given
        for position, node in enumerate(view.sequence(fields["forwardnodes"]), 1):
            data = data_of(node)
            if data is None:
                self.errors.append(f"{_join(path, f'forwardnodes.{position}')} has no data")
                continue
            info = view.fields(data)
            value = gather(data)
            module = info.get("module")
            if view.entry(module):
                number = labels.get(module["ref"])
                label = f"modules.{number}" if number else f"forwardnodes.{position}.data.module"
                value = self.module(_join(path, label), module, value, depth + 1)
            elif isinstance(info.get("selectindex"), int):
                value = self.select(value, info["selectindex"])
            for child in view.sequence(view.fields(node).get("children")):
                target = data_of(child)
                if target is None:
                    continue
                places = view.entry(view.fields(target).get("mapindex")) or {}
                place = next((v for k, v in places.get("items", []) if k == data and isinstance(v, int)), None)
                filled = slots.setdefault(target["ref"], {})
                if place is None:
                    self.errors.append(f"{_join(path, f'forwardnodes.{position}')}: input position at its consumer is missing")
                    place = len(filled) + 1
                filled[place] = value
        end = data_of(fields.get("outnode"))
        return gather(end) if end is not None and end["ref"] in slots else value

    def select(self, value: Any, position: int) -> Any:
        if isinstance(value, list):
            if 1 <= position <= len(value):
                return value[position - 1]
            self.errors.append(f"split output {position} of {len(value)}")
            return []
        name = f"{value}[{position}]"
        if value in self.producer and name not in self.producer:
            self.producer[name] = self.producer[value]
            self.nodes[self.producer[value]]["outputs"].append(name)
        return name


def _join(path: str, label: str) -> str:
    return f"{path}.{label}" if path else label


def _flat(value: Any) -> List[str]:
    if not isinstance(value, list):
        return [value]
    found, stack = [], [value]
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(reversed(item))
        else:
            found.append(item)
    return found
