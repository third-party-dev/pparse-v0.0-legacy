from __future__ import annotations

from pathlib import Path

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.lazy.safetensors.meta import MAX_INDEX_SIZE, index_weight_map, parse_object
from thirdparty.pparse.lazy.safetensors.state import json_node, region


class SafetensorsIndexParsingState(pparse.State):
    """Base class of Safetensors index parser states."""


class SafetensorsIndexParsingComplete(SafetensorsIndexParsingState, pparse.CompleteState):
    """Terminal state."""


class SafetensorsIndexParsingIndex(SafetensorsIndexParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        _, _, size = source_window(ctx.parser().source())
        if size is not None and size > MAX_INDEX_SIZE:
            raise pparse.UnsupportedFormatException("Safetensors index exceeds the 64 MiB read limit")
        if size is None:
            raw = ctx.peek(MAX_INDEX_SIZE + 1)
            if len(raw) > MAX_INDEX_SIZE:
                raise pparse.UnsupportedFormatException("Safetensors index exceeds the 64 MiB read limit")
        else:
            raw = ctx.peek_exact(size, "Safetensors index JSON")
        try:
            index = parse_object(raw)
            mapping = index_weight_map(index)
        except ValueError as exc:
            raise pparse.UnsupportedFormatException(f"Invalid Safetensors index: {exc}") from exc

        reader = ctx.reader()
        node._value.update(
            index=pparse.Node.synthetic(reader, json_node(reader, index)),
            weight_map=mapping,
            metadata=index.get("metadata"),
        )
        ctx.skip(len(raw))
        ctx._next_state(SafetensorsIndexParsingShards)
        return pparse.AGAIN


def _weight_map(node: pparse.Node) -> dict[str, str]:
    if "weight_map" not in node.value:
        # Checkpoints from the JSON-backed index parser already hold a decoded
        # index child, but did not copy its mapping and metadata to the root.
        index = node.value["index"].value.value
        mapping = index.get("weight_map")
        metadata = index.get("metadata")
        try:
            mapping = index_weight_map({"weight_map": mapping.value if isinstance(mapping, pparse.Node) else mapping})
        except ValueError as exc:
            raise pparse.UnsupportedFormatException(f"Invalid Safetensors index: {exc}") from exc
        node._value.update(
            weight_map=mapping, metadata=metadata.value if isinstance(metadata, pparse.Node) else metadata
        )
    return node.value["weight_map"]


class SafetensorsIndexParsingShards(SafetensorsIndexParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        from thirdparty.pparse.lazy.safetensors import configure_pparser

        ctx = node.ctx()
        parser = ctx.parser()
        members = parser.members()
        data, start, size = source_window(parser.source())
        path = getattr(data, "path", None)
        directory = None
        if not members and callable(path) and start == 0 and size == data.length:
            directory = Path(path()).absolute().parent.resolve()

        factory = configure_pparser()
        shards = {}
        for shard in dict.fromkeys(_weight_map(node).values()):
            if shard in members:
                extraction = members[shard]
                existing = extraction.results().get("safetensors")
                root = existing if existing is not None else factory(extraction).new_result_root(parent=node)
            elif directory is not None:
                try:
                    candidate = (directory / shard).resolve()
                    if candidate.parent != directory or not candidate.is_file():
                        continue
                    root = factory.from_fpath(str(candidate), parent=node).new_result_root(parent=node)
                except (OSError, RuntimeError, ValueError):
                    continue
            else:
                continue

            shards[shard] = root
            if not root.is_complete():
                ctx.queue(root, required=True)

        node._value["stfiles"] = shards
        ctx._next_state(SafetensorsIndexParsingTensors)
        return pparse.AGAIN


class SafetensorsIndexParsingTensors(SafetensorsIndexParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        tensors = {}
        shards = node._value["stfiles"]
        if "weight_map" not in node.value:
            shards = {Path(path).name: root for path, root in shards.items()}
        for name, shard in _weight_map(node).items():
            root = shards.get(shard)
            record = {
                "name": name,
                "data_file": shard,
                "type": None,
                "shape": None,
                "elem_count": None,
                "offset": None,
                "nbytes": None,
                "header": None,
            }
            if root is None:
                reason = "missing or inaccessible Safetensors sibling"
            else:
                value = root.value
                header = value["header"].value.value
                record["header"] = header.get(name) if name != "__metadata__" else None
                if record["header"] is None:
                    reason = "tensor not found in its designated shard"
                else:
                    record.update(value.get("tensor_info", {}).get(name, {}))
                    data_node = value["tensors"].get(name)
                    if data_node is not None:
                        record["data"] = data_node
                        tensors[name] = record
                        continue
                    reason = record.get("error", "tensor data unavailable")
            record["data"] = region("missing", shard, record["offset"], record["nbytes"], reason)
            tensors[name] = record

        node._value["tensors"] = tensors
        ctx._next_state(SafetensorsIndexParsingComplete)
        return pparse.ASCEND
