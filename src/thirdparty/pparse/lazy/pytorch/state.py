#!/usr/bin/env python3
"""PyTorch parser states. Layouts and evidence: docs/formats/FORMAT-pytorch.md.

Zip containers (checkpoint, TorchScript, mobile, torch.package, torch.export) go through ``Zip -> ZipPostProcess ->
Pickle -> TensorsMeta``; the pre-1.6 stream through ``Legacy -> LegacyObject -> LegacyStorage`` (one storage a step).
"""

from __future__ import annotations

import io
import json
import logging
import struct
from typing import Any, Dict, List

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.lazy.pytorch.meta import DTYPES, EXPORT_TYPES, LEGACY_PICKLES, LEGACY_PROTOCOL, LEGACY_SIGNATURE

MAX_JSON = 256 << 20
LEGACY_MAGIC = int.from_bytes(LEGACY_SIGNATURE[4:14], "little")


class PyTorchParsingState(pparse.State):
    """Base class of PyTorch parser states."""


class PyTorchParsingComplete(PyTorchParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


def layout(names: List[str]) -> Dict[str, Any]:
    """What a zip's member names say: ``kind``, the archive's root folder, its object pickles and JSON documents."""
    pickles = [name for name in names if name.rsplit("/", 1)[-1] == "data.pkl" and "/.data/" not in f"/{name}"]
    if any(f"/{name}".endswith("/.data/extern_modules") for name in names):
        root = next(name for name in names if f"/{name}".endswith("/.data/extern_modules"))[: -len(".data/extern_modules")]
        objects = {}
        for name in names:
            relative = name[len(root) :]
            if relative.startswith(".data/ts_code/") and relative.endswith("/data.pkl"):
                objects[name] = "ts_code/" + relative.split("/")[2]
            elif relative.endswith(".pkl") and not relative.startswith(".data/"):
                objects[name] = relative[:-4].replace("/", ".")
        return dict(kind="package", root=root, pickles=objects, documents=[])
    documents = [name for name in names if name.endswith(("model_weights_config.json", "model_constants_config.json"))]
    models = [name for name in names if "/models/" in f"/{name}" and name.endswith(".json")]
    if any(f"/{name}".endswith("/archive_format") for name in names) and (documents or models):
        root = next(name for name in names if f"/{name}".endswith("/archive_format"))[: -len("archive_format")]
        return dict(kind="export", root=root, pickles={}, documents=documents)
    if any(f"/{name}".endswith("/serialized_exported_program.json") for name in names):
        root = next(name for name in names if f"/{name}".endswith("/serialized_exported_program.json"))
        return dict(kind="export", root=root[: -len("serialized_exported_program.json")], pickles={}, documents=[])
    if not pickles:
        return dict(kind=None, root="", pickles={}, documents=[])
    main = min(pickles, key=lambda name: name.count("/"))
    root = main[: -len("data.pkl")]
    objects = {main: ""}
    kind = "checkpoint"
    if root + "constants.pkl" in names:
        objects[root + "constants.pkl"] = "CONSTANTS"  # what TorchScript source calls its first item: CONSTANTS.c0
        kind = "mobile" if root + "bytecode.pkl" in names else "torchscript"
    if root + "bytecode.pkl" in names:
        objects[root + "bytecode.pkl"] = "bytecode"
    return dict(kind=kind, root=root, pickles=objects, documents=[])


def storage_member(root: Dict[str, Any], pickle_name: str, key: str) -> str:
    """Member that holds storage ``key`` of the pickle ``pickle_name``."""
    if root["kind"] == "package":
        return f"{root['root']}.data/{key if key.endswith('.storage') else key + '.storage'}"
    if "/" in key:  # bytecode.pkl of mobile version 5 and later names the shared file: constants/<n>
        return root["root"] + key
    return f"{pickle_name[:-4]}/{key}"  # data.pkl -> data/<key>, constants.pkl -> constants/<key>


def entry_reader(parser: Any, entry: pparse.Node) -> Any:
    """The child extraction of a zip entry (``None`` for format-version-1 documents)."""
    index = entry.value.get("data_child")
    return None if index is None else parser.source().children()[index]


def member_size(value: Dict[str, Any]) -> int:
    """Decoded size of a zip entry. PyTorch's own writer leaves it to the data descriptor."""
    descriptor = value.get("zip_desc")
    if descriptor:
        return descriptor["uncomp_size"]
    if value["uncomp_size"] == 0 and value["compression"] == 0:
        return value.get("comp_len") or 0
    return value["uncomp_size"]


def member_bytes(zip_parser: Any, entry: pparse.Node, limit: int) -> bytes:
    """A small member's bytes, read through its extraction (its node stays unloaded)."""
    child = entry_reader(zip_parser, entry)
    size = member_size(entry.value)
    if child is None or size > limit:
        raise ValueError(f"{entry.value['fname']} is not read here ({size} bytes)")
    data = child.open().read(size) if size else b""
    if len(data) != size:
        raise pparse.EndOfDataException(f"{entry.value['fname']} is cut short")
    return bytes(data)


class PyTorchParsingTensorsMeta(PyTorchParsingState):
    """Build the tensor and storage tables from the parsed pickles (or the export archive's JSON)."""


    def parse_data(self, node: pparse.Node) -> int:
        from thirdparty.pparse.lazy.pytorch.walk import find_tensors

        ctx = node.ctx()
        parser = ctx.parser()
        root = node._value
        root.update(tensors={}, storages={}, aliases={}, problems=[])
        for name, prefix in root["layout"]["pickles"].items():
            # .value (not ._value): imported nodes may be unloaded until accessed.
            streams = root["pickles"][name].value
            values = streams[0].value if streams else []
            if not values:
                raise pparse.UnsupportedFormatException(f"{name} holds no object")
            found = find_tensors(values[0], prefix)
            for path, ref in found.tensors.items():
                if prefix == "CONSTANTS" and path.startswith("CONSTANTS."):
                    path = "CONSTANTS.c" + path[len("CONSTANTS.") :]
                member = None if ref.storage is None else storage_member(root["layout"], name, ref.storage.key)
                parser.add_tensor(node, path, ref, member)
            root["aliases"].update(found.aliases)
            root["problems"] += found.problems
        for name in root["layout"]["documents"]:
            self._weights(parser, node, name)
        ctx._next_state(PyTorchParsingComplete)
        return pparse.ASCEND


    @staticmethod
    def _weights(parser: Any, node: pparse.Node, name: str) -> None:
        """``model_weights_config.json``: tensor name -> file, dtype, sizes, strides."""
        from thirdparty.pparse.lazy.pytorch.walk import StorageRef, TensorRef

        root = node._value
        folder = name.rsplit("/", 1)[0]
        try:
            config = json.loads(member_bytes(root["zip"].ctx().parser(), root["by_fname"][name], MAX_JSON))["config"]
            entries = list(config.items())
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
            root["problems"].append(f"{name}: {type(error).__name__}: {error}")
            return
        for path, entry in entries:
            try:
                if entry.get("use_pickle"):
                    continue  # the payload is a torch.save file of its own (a child of the archive)
                meta, key = entry["tensor_meta"], entry["path_name"]
                dtype = EXPORT_TYPES[meta["dtype"]]
                sizes, strides = ([item["as_int"] for item in meta[field]] for field in ("sizes", "strides"))
                offset = meta["storage_offset"]["as_int"]
                if not isinstance(key, str) or any(type(item) is not int or item < 0 for item in (*sizes, *strides, offset)):
                    raise ValueError("not a size")
                member = f"{folder}/{key}"
                stored = root["by_fname"].get(member)
                size = member_size(stored.value) if stored is not None else 0
                ref = TensorRef(None, StorageRef(key, "", None, size, "cpu"), dtype, sizes, strides, offset,
                                {"requires_grad": meta.get("requires_grad") is True, "is_param": entry.get("is_param") is True})
            except (KeyError, TypeError, ValueError, AttributeError) as error:
                root["problems"].append(f"{path[:200]}: {type(error).__name__}: {error}")
                continue
            parser.add_tensor(node, path, ref, member)


class PyTorchParsingPickle(PyTorchParsingState):
    """Queue the archive's pickles, export JSON tables and nested torch.save files."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        found = root["layout"] = layout(list(root["by_fname"]))
        if found["kind"] is None:
            raise pparse.UnsupportedFormatException("No data.pkl in pytorch zip.")
        root["kind"] = found["kind"]
        root["pickles"] = {}
        for name in found["pickles"]:
            root["pickles"][name] = self._pickle(node, root["by_fname"][name])
            ctx.queue(root["pickles"][name], required=True)
        if root["pickles"]:
            root["pkl"] = next(iter(root["pickles"].values()))
        if found["kind"] == "export":
            root["nested"] = {}
            zip_parser = root["zip"].ctx().parser()
            for name in root["by_fname"]:  # PyTorch 2.1 to 2.7: whole torch.save files inside the archive
                short = name.rsplit("/", 1)[-1]
                child = entry_reader(zip_parser, root["by_fname"][name])
                if short in ("serialized_state_dict.pt", "serialized_constants.pt") and child is not None and child.open().peek(4) == b"PK\3\4":
                    root["nested"][name] = type(ctx.parser())(child).new_result_root(parent=node)
                    ctx.queue(root["nested"][name], required=True)
        ctx._next_state(PyTorchParsingTensorsMeta)
        return pparse.AGAIN


    @staticmethod
    def _pickle(node: pparse.Node, member: pparse.Node) -> pparse.Node:
        from thirdparty.pparse.lazy.pickle import configure_pparser

        # The pickle bytes are the zip entry's child extraction (decoded when read).
        zip_parser = node._value["zip"].ctx().parser()
        entry = member.value
        child = entry_reader(zip_parser, member)
        if child is not None:
            pkl_parser = configure_pparser()(child)
        else:  # a format-version-1 zip state: the entry was inflated into a BytesIO
            pkl_parser = configure_pparser().from_bytesio(
                entry["decomp_data"].value, parent=zip_parser.source(), provenance=zip_parser.entry_provenance(member), name=entry["fname"]
            )
        return pkl_parser.new_result_root(parent=node)


class PyTorchParsingZipPostProcess(PyTorchParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()

        node._value["by_fname"] = {}
        for elem in node._value["zip"].value:
            node._value["by_fname"][elem.value["fname"]] = elem

        ctx._next_state(PyTorchParsingPickle)
        return pparse.AGAIN


class PyTorchParsingZip(PyTorchParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()

        from thirdparty.pparse.lazy.zip import configure_pparser

        zip_parser = configure_pparser().from_reader(node.ctx().reader(), parent=node)
        node._value["zip"] = zip_parser.new_result_root(parent=node)
        ctx.queue(node._value["zip"], required=True)

        ctx._next_state(PyTorchParsingZipPostProcess)
        return pparse.AGAIN


class PyTorchParsingStart(PyTorchParsingState):
    """Zip archive or legacy stream."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        head = ctx.peek_exact(len(LEGACY_SIGNATURE), "PyTorch signature")
        ctx._next_state(PyTorchParsingLegacy if head == LEGACY_SIGNATURE else PyTorchParsingZip)
        return pparse.AGAIN


class PyTorchParsingLegacy(PyTorchParsingState):
    """The five pickles at the head of a pre-1.6 file."""


    def parse_data(self, node: pparse.Node) -> int:
        from thirdparty.pparse.lazy.pickle import configure_pparser

        ctx = node.ctx()
        parser = configure_pparser(max_streams=LEGACY_PICKLES).from_reader(ctx.reader(), parent=node, name="legacy.pkl")
        node._value.update(kind="legacy", pkl=parser.new_result_root(parent=node))
        ctx.queue(node._value["pkl"], required=True)
        ctx._next_state(PyTorchParsingLegacyObject)
        return pparse.AGAIN


class PyTorchParsingLegacyObject(PyTorchParsingState):
    """Read the pickles: magic, protocol, system info, the object, the storage keys in file order."""


    def parse_data(self, node: pparse.Node) -> int:
        from thirdparty.pparse.lazy.pytorch.walk import find_tensors, text

        ctx = node.ctx()
        parser = ctx.parser()
        root = node._value
        streams = root["pkl"].value
        values = [stream.value[0] if stream.value else None for stream in streams]
        if len(values) < LEGACY_PICKLES or values[0] != LEGACY_MAGIC or values[1] != LEGACY_PROTOCOL:
            raise pparse.UnsupportedFormatException("not a legacy torch.save stream (protocol 1001)")
        if not isinstance(values[4], list) or not all(isinstance(key, (str, bytes)) for key in values[4]):
            raise pparse.UnsupportedFormatException("the legacy storage key list is malformed")
        info = values[2] if isinstance(values[2], dict) else {}
        root["system"] = {text(key): value for key, value in info.items() if isinstance(value, (bool, int, str, dict))}
        root["keys"] = [text(key) for key in values[4]]
        found = find_tensors(values[3])
        root.update(tensors={}, storages={}, aliases=found.aliases, problems=list(found.problems))
        for path, ref in found.tensors.items():
            parser.add_tensor(node, path, ref, None if ref.storage is None else ref.storage.key)
        for key, ref in found.storages.items():
            parser.add_storage(node, ref, key)
        ctx.seek(streams[4].tell() + streams[4].length())
        root["storage_index"] = 0
        ctx._next_state(PyTorchParsingLegacyStorage)
        return pparse.AGAIN


class PyTorchParsingLegacyStorage(PyTorchParsingState):
    """One storage: ``i64`` element count, then the elements. The class in the persistent id gives their size."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()
        root = node._value
        if root["storage_index"] >= len(root["keys"]):
            ctx._next_state(PyTorchParsingComplete)
            return pparse.ASCEND
        key = root["keys"][root["storage_index"]]
        storage = root["storages"].get(key)
        if storage is None:
            root["problems"].append(f"storage {key} is not used by a tensor; its size is unknown, so the rest is not read")
            ctx._next_state(PyTorchParsingComplete)
            return pparse.ASCEND
        numel = struct.unpack("<q", ctx.peek_exact(8, "storage size"))[0]
        nbytes = numel * storage["itemsize"]
        if numel < 0:
            raise pparse.UnsupportedFormatException(f"storage {key} has {numel} elements")
        window = SourceWindow(parser.source())
        start = ctx.tell() + 8
        if nbytes and not window.read(start + nbytes - 1, 1):
            raise ctx.not_enough(8 + nbytes, 8, f"storage {key}")
        if numel != storage["numel"]:
            root["problems"].append(f"storage {key} holds {numel} elements, its reference says {storage['numel']}")
        storage.update(offset=start - window.start, stored_nbytes=nbytes)
        storage["data"] = parser.new_node(node, reader=pparse.Range(window.data.open(start), nbytes), state=PyTorchParsingStorageBytes)
        for name in storage["users"]:
            root["tensors"][name]._value["data"] = storage["data"]
        ctx.seek(start + nbytes)
        root["storage_index"] += 1
        return pparse.AGAIN


class PyTorchParsingStorageBytes(PyTorchParsingState):
    """A legacy storage's bytes, loaded as a ``BytesIO`` from its own range when asked for."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        size = ctx.left()
        pparse.memory.admit(size, "PyTorch storage")
        node._value = io.BytesIO(bytes(ctx.read_exact(size, "PyTorch storage")) if size else b"")
        ctx._next_state(PyTorchParsingComplete)
        return pparse.ASCEND


def tensor_value(name: str, ref: Any) -> Dict[str, Any]:
    """The value of a tensor node (``data`` is filled in by the caller)."""
    count = 1
    for size in ref.shape:
        count *= size
    dtype, itemsize = DTYPES[ref.dtype]
    return dict(
        reduce_call=ref.call, name=name, type=dtype, torch_dtype=ref.dtype, shape=ref.shape, elem_count=count, nbytes=count * itemsize,
        itemsize=itemsize, stride=ref.stride, storage_offset=ref.offset, data_key=ref.storage.key if ref.storage else None, data=None, **ref.extra,
    )
