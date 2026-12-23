from __future__ import annotations

import logging
from typing import Any, Dict, Iterator, Optional, Type

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.lazy.pytorch.meta import DTYPES, LEGACY_SIGNATURE
from thirdparty.pparse.lazy.pytorch.state import PyTorchParsingStart, PyTorchParsingState, layout, member_size, tensor_value

EXTENSIONS = (".pt", ".pth", ".ptl", ".pt2", ".ckpt")


def iter_new_calls(value: Any) -> Iterator[Any]:
    """Recursively yield every NewCall in the pickle value tree."""
    from thirdparty.pparse.lazy.pickle.node import NewNode, ReduceNode, PersistentNode

    if isinstance(value, NewNode):
        yield value
        yield from iter_new_calls(value.arg)
        if value.state is not None:
            yield from iter_new_calls(value.state)
        yield from iter_new_calls(dict(value.entries))
    elif isinstance(value, ReduceNode):
        yield from iter_new_calls(value.arg)
        if value.state is not None:
            yield from iter_new_calls(value.state)
        yield from iter_new_calls(dict(value.entries))
    elif isinstance(value, PersistentNode):
        yield from iter_new_calls(value.arg)
    elif isinstance(value, dict):
        for v in value.values():
            yield from iter_new_calls(v)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from iter_new_calls(item)


@pparse.parser_factory("thirdparty.pparse.lazy.pytorch")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    class Parser(pparse.Parser):


        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.endswith(EXTENSIONS)


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return cursor.peek(len(LEGACY_SIGNATURE)) == LEGACY_SIGNATURE


        def make_root_node(
            self, parent: Optional[pparse.Node] = None, init_state: Type[PyTorchParsingState] = PyTorchParsingStart
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)

            # Current path of pending things.
            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "pt") -> None:
            super().__init__(source, id, PyTorchParsingState)


        def add_storage(self, node: pparse.Node, ref: Any, member: str) -> Dict[str, Any]:
            """The record of a storage (made on first use): where its bytes are and which tensors use it."""
            root = node._value
            record = root["storages"].get(member)
            if record is None:
                itemsize = DTYPES[ref.dtype][1] if ref.dtype else 1
                record = root["storages"][member] = dict(
                    key=ref.key, storage_class=ref.storage_class, torch_dtype=ref.dtype, itemsize=itemsize, numel=ref.numel,
                    nbytes=ref.nbytes(), location=ref.location, offset=None, stored_nbytes=None, data=None, users=[],
                )
                entry = root["by_fname"].get(member) if "by_fname" in root else None
                if entry is not None:
                    value = entry.value
                    size = member_size(value)
                    record.update(stored_nbytes=size, data=value["decomp_data"])
                    if value["compression"] == 0:
                        record["offset"] = value["data_offset"] - source_window(self.source())[1]
                    if size != record["nbytes"]:
                        root["problems"].append(f"{member}: {size} bytes stored, {record['nbytes']} expected")
                elif "by_fname" in root:
                    root["problems"].append(f"{member}: storage is missing")
            elif (ref.numel, ref.dtype) != (record["numel"], record["torch_dtype"]):
                root["problems"].append(f"{member}: storage is described in two ways")
            return record


        def add_tensor(self, node: pparse.Node, name: str, ref: Any, member: Optional[str]) -> pparse.Node:
            """Add a tensor node; its ``data`` is the (unloaded) node of the whole storage it is a view of."""
            tensor = self.new_node(node, value=tensor_value(name, ref))
            if member is not None:
                storage = self.add_storage(node, ref.storage, member)
                storage["users"].append(name)
                tensor._value.update(storage=member, data=storage["data"])
            node._value["tensors"][name] = tensor
            return tensor

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """PyTorch: the legacy signature, or a zip whose member names are PyTorch's (STRUCTURE).

    The names come from the central directory when the sample reaches it, else
    from the local headers at the start (a truncated checkpoint).
    """
    from thirdparty.pparse.lazy.zip.container import central_directory_names, local_header_names

    if sample.head.startswith(LEGACY_SIGNATURE):
        return Match(Rank.STRUCTURE, "torch.save magic, protocol 1001", "PyTorch checkpoint (legacy)")
    names = central_directory_names(sample)
    if names is None and sample.head[:4] == b"PK\x03\x04":
        names = local_header_names(sample.head) or None
    if names is not None:
        kind = layout(names)["kind"]
        if kind is not None:
            return Match(Rank.STRUCTURE, REASONS[kind], LABELS[kind])
    if names is None and sample.head[:4] == b"PK\x03\x04" and sample.suffix in (".pt", ".pth"):
        return Match(Rank.MAGIC, f"zip with extension {sample.suffix}", "PyTorch checkpoint")
    return None


REASONS = {
    "checkpoint": "zip with data.pkl",
    "torchscript": "zip with data.pkl and constants.pkl",
    "mobile": "zip with data.pkl, constants.pkl and bytecode.pkl",
    "package": "zip with .data/extern_modules",
    "export": "zip with a torch.export program",
}
LABELS = {
    "checkpoint": "PyTorch checkpoint",
    "torchscript": "TorchScript module",
    "mobile": "PyTorch Mobile module",
    "package": "torch.package archive",
    "export": "torch.export program",
}
INFO = ParserInfo(
    "thirdparty.pparse.lazy.pytorch",
    probe=probe,
    label="PyTorch checkpoint",
    supersedes=("thirdparty.pparse.lazy.zip", "thirdparty.pparse.lazy.pickle"),
    default_load=LoadPolicy("full"),
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the PyTorch parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.pytorch", configure_pparser, INFO)
    registry.register_type(PyTorchParsingState)
