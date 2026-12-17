from __future__ import annotations

from typing import Any

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.lazy.safetensors.meta import (
    JSON_WHITESPACE,
    MAX_FILE_OFFSET,
    MAX_HEADER_SIZE,
    header_metadata,
    parse_object,
    tensor_layout,
    tensor_offsets,
)


class SafetensorsTensorContext(pparse.NodeContext):
    XML_FIELDS = ("tensor_length",)
    tensor_length = None


class SafetensorsParsingState(pparse.State):
    """Base class of Safetensors parser states."""


class SafetensorsParsingComplete(SafetensorsParsingState, pparse.CompleteState):
    """Terminal state."""


def json_node(reader: pparse.Reader, value: Any) -> Any:
    """Keep the legacy JSON tree shape, where objects and arrays are nodes."""
    if not isinstance(value, (dict, list)):
        return value
    root = pparse.Node.synthetic(reader, {} if isinstance(value, dict) else [])
    pending = [(root.value, value)]
    while pending:
        out, src = pending.pop()
        entries = src.items() if isinstance(src, dict) else enumerate(src)
        for key, item in entries:
            if isinstance(item, (dict, list)):
                child = {} if isinstance(item, dict) else []
                pending.append((child, item))
                item = pparse.Node.synthetic(reader, child)
            if isinstance(out, list):
                out.append(item)
            else:
                out[key] = item
    return root


def region(kind: str, name: str, offset: int | None, length: int | None, evidence: str) -> dict[str, Any]:
    return {"kind": kind, "name": name, "offset": offset, "length": length, "evidence": evidence}


class SafetensorsParsingLength(SafetensorsParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        (length,) = ctx.peek_unpack("<Q", "Safetensors header length")
        if not 2 <= length <= MAX_HEADER_SIZE:
            raise pparse.UnsupportedFormatException(f"Invalid Safetensors header length: {length}")
        ctx.skip(8)
        node._value["header_length"] = length
        ctx._next_state(SafetensorsParsingHeaderSetup)
        return pparse.AGAIN


class SafetensorsParsingHeaderSetup(SafetensorsParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()
        _, _, size = source_window(parser.source())
        length = node._value["header_length"]
        available_length = length if size is None else min(length, max(0, size - 8))
        node._value["header"] = parser.new_node(
            node, length=available_length, state=SafetensorsParsingHeader, queue=True, required=True
        )
        ctx._next_state(SafetensorsParsingTensorsMeta)
        return pparse.AGAIN


class SafetensorsParsingHeader(SafetensorsParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parent = ctx.parent()
        length = parent.value["header_length"]
        available = ctx.left()
        if available < length:
            raise ctx.not_enough(length, available, "Safetensors JSON header")
        raw = ctx.peek_exact(length, "Safetensors JSON header")
        try:
            header = parse_object(raw)
            metadata = header_metadata(header)
        except ValueError as exc:
            raise pparse.UnsupportedFormatException(f"Invalid Safetensors JSON header: {exc}") from exc

        padding = length - len(raw.rstrip(JSON_WHITESPACE))
        if padding:
            tail = raw[-padding:]
            mark = region("padding", "header JSON whitespace", 8 + length - padding, padding, "after JSON object")
            if tail.count(tail[:1]) == padding:
                mark["fill"] = tail[0]
        else:
            mark = None
        node._value = json_node(ctx.reader(), header)
        parent._value.update(metadata=metadata, header_padding=mark)
        ctx.skip(length)
        ctx.finish(node)
        ctx._next_state(SafetensorsParsingComplete)
        return pparse.ASCEND


class SafetensorsParsingTensorNode(SafetensorsParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        length = getattr(ctx, "tensor_length", None)
        if length is None:  # XML state written by the earlier Safetensors parser.
            length = ctx.left()
        _, base, size = source_window(ctx.parser().source())
        if size is not None and ctx.tell() + length > base + size:
            raise ctx.not_enough(length, max(0, base + size - ctx.tell()), "Safetensors tensor data")
        node._value = ctx.read_exact(length, "Safetensors tensor data")
        ctx.finish(node, advance_parent=False)
        ctx._next_state(SafetensorsParsingComplete)
        return pparse.ASCEND


def _tensor_descriptors(header: dict[str, Any], data_offset: int, base: int) -> tuple[dict, list]:
    info, spans = {}, []
    for name, descriptor in header.items():
        if name == "__metadata__":
            continue
        record = descriptor.value if isinstance(descriptor, pparse.Node) else descriptor
        value = {"name": name, "type": None, "shape": None, "elem_count": None, "offset": None, "nbytes": None}
        info[name] = value
        if isinstance(record, dict):
            # Descriptor arrays are wrapped in JSON nodes for existing consumers.
            record = {key: item.value if isinstance(item, pparse.Node) else item for key, item in record.items()}
        try:
            begin, end = tensor_offsets(record, MAX_FILE_OFFSET - base - data_offset)
            spans.append((begin, end, name))
            value.update(offset=data_offset + begin, declared_nbytes=end - begin)

            dtype, shape, elements, length = tensor_layout(record)
            value.update(type=dtype, shape=shape, elem_count=elements, nbytes=length)
            if length is not None and length != end - begin:
                raise ValueError(f"shape and dtype imply {length} bytes, offsets declare {end - begin}")
        except ValueError as exc:
            value["error"] = str(exc)
    spans.sort()
    return info, spans


class SafetensorsParsingTensorsMeta(SafetensorsParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()
        data, base, size = source_window(parser.source())
        data_offset = 8 + node._value["header_length"]
        available = None if size is None else size - data_offset
        if getattr(data, "complete", True) is False and data.length is not None:
            buffered = max(0, data.length - base - data_offset)
            available = buffered if available is None else min(available, buffered)
        header = node._value["header"].value.value
        info, spans = _tensor_descriptors(header, data_offset, base)

        # Use the union of valid nonempty spans when accounting for coverage.
        # A gap leaves adjacent in-bounds tensors usable. An overlap invalidates
        # every nonempty interval that participates in it.
        regions, diagnostics, tensors = [], [], {}
        padding = node._value.get("header_padding")
        if padding is not None:
            regions.append(padding)
        furthest_end = 0
        known_end = known_payload = 0
        for idx, (begin, end, name) in enumerate(spans):
            tensor = info[name]
            if begin > furthest_end:
                diagnostics.append(f"Gap before tensor {name!r}")
            next_begin = spans[idx + 1][0] if idx + 1 < len(spans) else end
            if begin < furthest_end or (begin < end and next_begin < end):
                tensor.setdefault("error", "overlapping tensor offsets")
            furthest_end = max(end, furthest_end)

            if available is not None and end > available:
                tensor.setdefault("error", "tensor extends beyond the available payload")
            if "error" in tensor:
                continue

            tensors[name] = parser.new_node(
                node,
                reader=data.open(base + data_offset + begin),
                length=end - begin,
                state=SafetensorsParsingTensorNode,
                ctx_class=SafetensorsTensorContext,
                tensor_length=end - begin,
            )
            if end > begin and tensor["nbytes"] is not None and available is not None:
                if begin > known_end:
                    regions.append(
                        region(
                            "opaque",
                            "unvalidated payload",
                            data_offset + known_end,
                            begin - known_end,
                            "bytes outside validated tensor ranges",
                        )
                    )
                known_payload += end - begin
                known_end = end

        if available is not None:
            if known_end < available:
                regions.append(
                    region(
                        "opaque",
                        "unvalidated payload",
                        data_offset + known_end,
                        available - known_end,
                        "bytes outside validated tensor ranges",
                    )
                )
            if size == data_offset + available and available > furthest_end:
                diagnostics.append(f"{available - furthest_end} trailing payload bytes")
            if furthest_end > available:
                regions.append(
                    region(
                        "missing",
                        "short payload",
                        data_offset + available,
                        furthest_end - available,
                        "declared tensor extent exceeds available bytes",
                    )
                )

        diagnostics.extend(f"{name!r}: {tensor['error']}" for name, tensor in info.items() if "error" in tensor)
        diagnostics.extend(
            f"{name!r}: unsupported dtype {tensor['type']!r}"
            for name, tensor in info.items()
            if "error" not in tensor and tensor["nbytes"] is None
        )
        padding_length = padding["length"] if padding else 0
        known = data_offset - padding_length + known_payload
        node._value.update(
            tensors=tensors,
            tensor_info=info,
            diagnostics=diagnostics,
            regions=regions,
            coverage={
                "total": size,
                "known": known,
                "padding": padding_length,
                "opaque": None if available is None else available - known_payload,
            },
        )
        if available is not None and furthest_end > available:
            raise ctx.not_enough(furthest_end, available, "Safetensors payload")
        ctx._next_state(SafetensorsParsingComplete)
        return pparse.ASCEND
