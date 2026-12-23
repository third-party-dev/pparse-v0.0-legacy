"""Parse one TensorRT envelope record per state transition."""

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.cuda_fatbin import meta as fatbin
from thirdparty.pparse.lazy.cuda_fatbin.container import discover_section
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.lib.identify import PROBE_HEAD

from . import meta, payload, stream


class TensorRTContext(pparse.NodeContext):
    XML_FIELDS = ("section_order", "section_index", "region_end", "payload_cursor",
                  "tensor_staging", "weight_staging")
    section_order = None
    section_index = 0
    region_end = 0
    payload_cursor = 0
    tensor_staging = None
    weight_staging = None


class TensorRTParsingState(pparse.State):
    """Base class of TensorRT parser states."""


class TensorRTParsingComplete(TensorRTParsingState, pparse.CompleteState):
    """Terminal state."""


def _window(ctx):
    return SourceWindow(ctx.parser().source())


def _exact(ctx, window, offset, length, what):
    data = window.read(window.start + offset, length)
    if len(data) < length:
        raise ctx.not_enough(length, len(data), what)
    return data


def _size(ctx, window):
    end = window.end()
    if end is None:
        raise ctx.not_enough(1, 0, "TensorRT extraction length")
    return end - window.start


def _region(name, offset, length, kind, evidence, **fields):
    return dict(name=name, offset=offset, length=length, kind=kind, evidence=evidence, **fields)


def _gap(ctx, window, start, end, base):
    if start == end:
        return []
    length = end - start
    if end - base == meta.aligned(start - base):
        padding = _exact(ctx, window, start, length, "TensorRT alignment gap")
        if padding == bytes(length):
            return [_region("alignment", start, length, "padding", "zero fill to plan-relative alignment",
                            alignment=8, fill=0, alignment_base=base)]
    return [_region("gap", start, length, "opaque", "unclassified gap between bounded records")]


def _finish(node, size):
    counts = {"total": size, "known": 0, "opaque": 0, "padding": 0, "embedded": 0}
    for region in node._value["regions"]:
        counts[region["kind"]] += region["length"]
    node._value["coverage"] = counts
    node.ctx()._next_state(TensorRTParsingComplete)
    return pparse.ASCEND


def _check_size(ctx, window, declared):
    if declared > meta.MAX_FILE_OFFSET - window.start:
        raise pparse.UnsupportedFormatException("TensorRT size exceeds addressable data")
    end = window.end()
    if end is None:
        return
    size = end - window.start
    if declared < size:
        raise pparse.UnsupportedFormatException("TensorRT declared size is smaller than its extraction")
    if declared > size:
        # A bounded archive member cannot borrow bytes from its neighbors.
        if window.data.length is not None and end < window.data.length:
            raise pparse.UnsupportedFormatException("TensorRT declared size crosses its extraction")
        raise ctx.not_enough(declared, size, "TensorRT plan")


class TensorRTParsingStart(TensorRTParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        signature = ctx.peek_exact(4, "TensorRT signature or wrapper length")
        if signature in meta.MAGICS:
            node._value.update(plan_offset=0, regions=[], sections=[], metadata={})
            ctx._next_state(TensorRTParsingSignature)
        else:
            length, = struct.unpack("<i", signature)
            if length < 2:
                raise pparse.UnsupportedFormatException("Invalid TensorRT wrapper length")
            node._value.update(plan_offset=4 + length, regions=[], sections=[], metadata={})
            ctx.skip(4)
            ctx._next_state(TensorRTParsingWrapper)
        return pparse.AGAIN


class TensorRTParsingWrapper(TensorRTParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        window = _window(ctx)
        base = value["plan_offset"]
        tag = _exact(ctx, window, base, 4, "TensorRT wrapped signature")
        if tag not in meta.MAGICS:
            raise pparse.UnsupportedFormatException("Missing TensorRT tag at declared wrapper end")
        if base + 4 <= PROBE_HEAD:
            try:
                value["metadata"]["exporter"] = meta.wrapper_object(ctx.peek_exact(base - 4, "Ultralytics JSON"))
            except ValueError as exc:
                raise pparse.UnsupportedFormatException(str(exc)) from exc
            kind, evidence = "known", "signed length followed by a complete JSON object"
        else:
            kind, evidence = "opaque", "declared wrapper extent exceeds the JSON inspection window"
        ctx.seek(window.start + base)
        value["regions"].append(_region("Ultralytics wrapper", 0, base, kind, evidence))
        ctx._next_state(TensorRTParsingSignature)
        return pparse.AGAIN


class TensorRTParsingSignature(TensorRTParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        magic, revision = ctx.unpack("<4sI", "TensorRT signature")
        if magic not in meta.MAGICS:
            raise pparse.UnsupportedFormatException("Invalid TensorRT plan tag")
        node._value["header"] = {"magic": magic.decode(), "serialization_revision": revision}
        if magic == meta.FTRT and revision == 0:
            next_state = TensorRTParsingHeader
        elif magic == meta.PTRT and revision in meta.RAW_PTRT:
            next_state = TensorRTParsingRaw
        else:
            next_state = TensorRTParsingUnknown
        ctx._next_state(next_state)
        return pparse.AGAIN


class TensorRTParsingUnknown(TensorRTParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        size = _size(ctx, _window(ctx))
        start = node._value["plan_offset"]
        value = node._value
        value["regions"].append(_region("signature", start, 8, "known", "plan tag and revision"))
        if size > start + 8:
            value["regions"].append(_region("plan payload", start + 8, size - start - 8, "opaque",
                                            "unverified serialization revision"))
        return _finish(node, size)


class TensorRTParsingRaw(TensorRTParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        window = _window(ctx)
        value = node._value
        start = value["plan_offset"]
        revision = value["header"]["serialization_revision"]
        header_size, size_offset = meta.RAW_PTRT[revision]
        raw = _exact(ctx, window, start, header_size, "ptrt header")
        body_size, = struct.unpack_from("<Q", raw, size_offset)
        size = start + header_size + body_size
        value["header"].update(meta.ptrt_header(raw, revision, size - start, meta.RAW_PTRT))
        _check_size(ctx, window, size)
        if body_size and (revision == 0x60 or body_size < 4):
            _exact(ctx, window, size - 1, 1, "ptrt plan end")
        records = _ptrt_regions(ctx, window, start, size, header_size, revision == 0)
        value["regions"].extend(records)
        if ctx.parser().inspect_ngne and revision == 0 and records[-1]["name"] == "ptrt trailer":
            value["graph"] = _graph(window, start + header_size, size)
        return _finish(node, size)


class TensorRTParsingHeader(TensorRTParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        base = value["plan_offset"]
        count, total, producer, word = meta.FTRT_HEADER.unpack(ctx.peek_exact(meta.FTRT_HEADER.size, "ftrt header"))
        if not meta.directory_fits(count, total) or base + total > meta.MAX_FILE_OFFSET - _window(ctx).start:
            raise pparse.UnsupportedFormatException("TensorRT directory count or size exceeds the declared plan")
        value["header"].update(section_count=count, count_high_word=count >> 32,
                               size=total, producer=list(producer), word_at_28=word)
        value["metadata"]["tensorrt_version"] = ".".join(str(part) for part in producer)
        value["regions"].append(_region("ftrt header", base, meta.FTRT_HEADER_SIZE, "known",
                                        "revision-zero ftrt header"))
        ctx.skip(meta.FTRT_HEADER.size)
        ctx._next_state(TensorRTParsingEntry)
        return pparse.AGAIN


class TensorRTParsingEntry(TensorRTParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        base = value["plan_offset"]
        count = value["header"]["section_count"]
        directory_end = meta.FTRT_HEADER_SIZE + count * meta.ENTRY.size
        sections = value["sections"]
        tag, word, offset, length = meta.ENTRY.unpack(ctx.peek_exact(meta.ENTRY.size, "ftrt directory entry"))
        if not meta.section_fits(offset, length, directory_end, value["header"]["size"]):
            raise pparse.UnsupportedFormatException("TensorRT section crosses its plan or directory boundary")
        sections.append(dict(tag=tag, word_at_4=word, plan_offset=offset, offset=base + offset, length=length))
        record_offset = base + meta.FTRT_HEADER_SIZE + (len(sections) - 1) * meta.ENTRY.size
        value["regions"].append(_region("directory entry", record_offset, meta.ENTRY.size, "known",
                                        "bounded ftrt directory record"))
        ctx.skip(meta.ENTRY.size)
        if len(sections) == count:
            ctx.region_end = base + directory_end
            ctx._next_state(TensorRTParsingDirectoryReady)
        return pparse.AGAIN


class TensorRTParsingDirectoryReady(TensorRTParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        sections = node._value["sections"]
        order = sorted(range(len(sections)), key=lambda index: sections[index]["offset"])
        end = ctx.region_end
        for index in order:
            section = sections[index]
            if section["offset"] < end:
                raise pparse.UnsupportedFormatException("Overlapping TensorRT sections")
            end = section["offset"] + section["length"]
        ctx.section_order = order
        ctx._next_state(TensorRTParsingSections)
        return pparse.AGAIN


def _graph(window, start, end):
    """Layers and their tensors from the tagged stream of a ``ptrt`` body. The stream's last scalar holds the trailer."""
    walked = stream.walk(lambda offset, length: window.read(window.start + offset, length), start, end)
    layers = [dict(layer, index=index) for index, layer in enumerate(stream.layers(walked["items"]))]
    return {
        "offset": start, "length": end - start, "complete": walked["error"] is None and walked["end"] == end,
        "error": walked["error"], "objects": walked["objects"],
        "markers": [[tag, count] for tag, count in walked["markers"].items()],
        "open_tags": sorted(set(walked["open"])), "layers": layers, "blobs": stream.blobs(walked["items"]),
    }


def _ptrt_regions(ctx, window, start, end, header_size, check_trailer):
    body = start + header_size
    trailer = end - 4
    marker = check_trailer and trailer >= body and (
        _exact(ctx, window, trailer, 4, "ptrt trailer") == meta.PTRT_TRAILER
    )
    regions = [_region("ptrt header", start, header_size, "known", "verified ptrt size layout")]
    body_end = trailer if marker else end
    if body_end > body:
        regions.append(_region("ptrt payload", body, body_end - body, "opaque", "compiled plan payload"))
    if marker:
        regions.append(_region("ptrt trailer", trailer, 4, "known", "bytewise complement of ptrt"))
    return regions


def _ngne(ctx, window, section):
    start, size = section["offset"], section["length"]
    if size < 8:
        return None
    magic, revision = struct.unpack("<4sI", _exact(ctx, window, start, 8, "NGNE signature"))
    if magic != meta.PTRT:
        return None
    layout = meta.NESTED_PTRT.get(revision)
    if layout and size >= layout[0]:
        header_size, size_offset = layout
        raw = _exact(ctx, window, start, header_size, "NGNE header")
        body_size, = struct.unpack_from("<Q", raw, size_offset)
        if body_size == size - header_size:
            regions = _ptrt_regions(ctx, window, start, start + size, header_size, revision != 0x60)
            section["header"] = meta.ptrt_header(raw, revision, size, meta.NESTED_PTRT)
            return regions
    section["header"] = {"magic": "ptrt", "serialization_revision": revision}
    regions = [_region("NGNE signature", start, 8, "known", "ptrt tag and revision")]
    if size > 8:
        regions.append(_region("NGNE payload", start + 8, size - 8, "opaque", "unverified nested layout"))
    return regions


def _section_regions(ctx, window, section):
    tag, offset, length = section["tag"], section["offset"], section["length"]
    if tag == b"NGNE":
        regions = _ngne(ctx, window, section)
        if regions is not None:
            return regions
    if tag == b"NAEL":
        def read_pe(relative, size):
            return _exact(ctx, window, offset + relative, size, "NAEL PE image")

        cuda = meta.pe_cuda_sections(read_pe, length)
        if cuda is not None:
            name = f"NAEL-{offset:x}.dll"
            extraction = ctx.parser().source()
            pe = next((child for child in extraction.children() if child.name() == name), None)
            if pe is None:
                reader = pparse.Range(window.data.open(window.start + offset), length)
                pe = pparse.BytesExtraction.child_of(extraction, name, reader)
            if ctx.parser().inspect_pe_cuda:
                for start, size in cuda:
                    discover_section(pe, read_pe, start, size)
            return [_region("NAEL", offset, length, "embedded", "verified PE image extent",
                            format="pe", extraction=name)]
    return [_region(tag.decode("ascii", errors="backslashreplace"), offset, length, "opaque",
                    "bounded ftrt directory entry")]


class TensorRTParsingSections(TensorRTParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        window = _window(ctx)
        base = value["plan_offset"]
        size = base + value["header"]["size"]
        _check_size(ctx, window, size)
        if ctx.section_index < len(ctx.section_order):
            section = value["sections"][ctx.section_order[ctx.section_index]]
            offset = section["offset"]
            gap = _gap(ctx, window, ctx.region_end, offset, base)
            records = _section_regions(ctx, window, section)
            revision = section.get("header", {}).get("serialization_revision")
            if (ctx.parser().inspect_ngne and section["tag"] == b"NGNE" and "graph" not in value
                    and len(records) == 3 and records[-1]["name"] == "ptrt trailer"):
                value["graph"] = _graph(window, records[1]["offset"], records[2]["offset"] + 4)
            if (ctx.parser().inspect_ngne and revision in payload.SHAPE_LAYOUTS
                    and records[-1]["name"] == "ptrt trailer"
                    and len(records) == 3):
                body = records[1]
                weights = next((entry for entry in value["sections"] if entry["tag"] == b"THGW"), None)
                section["payload"] = ctx.parser().new_node(
                    node, reader=window.data.open(window.start + body["offset"]), length=body["length"],
                    value={"offset": body["offset"], "length": body["length"], "revision": revision,
                           "weight_section": weights},
                    state=TensorRTParsingWeightHeader, queue=True, required=True,
                )
            value["regions"].extend(gap + records)
            ctx.section_index += 1
            ctx.region_end = offset + section["length"]
            return pparse.AGAIN
        return _outer_tail(node, ctx, window, base, size)


def _outer_tail(node, ctx, window, base, size):
    end = ctx.region_end
    trailer = size - 4
    if trailer >= end and trailer - base == meta.aligned(end - base) and (
        _exact(ctx, window, trailer, 4, "ftrt trailer") == meta.FTRT_TRAILER
    ):
        tail = _gap(ctx, window, end, trailer, base)
        tail.append(_region("ftrt trailer", trailer, 4, "known", "bytewise complement of ftrt"))
    elif size > end:
        _exact(ctx, window, size - 1, 1, "ftrt plan end")
        tail = [_region("ftrt tail", end, size - end, "opaque", "unverified trailer or residual bytes")]
    else:
        tail = []
    node._value["regions"].extend(tail)
    return _finish(node, size)


def _start_tensor_table(ctx):
    ctx.weight_staging = None
    ctx._next_state(TensorRTParsingTensorCount)
    return pparse.AGAIN


class TensorRTParsingWeightHeader(TensorRTParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        target = value["weight_section"]
        # The supported 0xEF / 0xF0 ptrt header is 20 bytes.
        offset = value["offset"] - 20 + payload.WEIGHT_ARENA_TAG_OFFSET
        end = value["offset"] + value["length"]
        if target is None or offset + 28 > end:
            return _start_tensor_table(ctx)
        window = _window(ctx)
        header = _exact(ctx, window, offset, 28, "NGNE weight arena header")
        if header[:4] != payload.ARRAY_TAG or header[12:20] != payload.WEIGHT_TABLE_TAG + payload.ARRAY_TAG:
            return _start_tensor_table(ctx)
        leading, = struct.unpack_from("<Q", header, 4)
        table_length, = struct.unpack_from("<Q", header, 20)
        table_start = offset + 28
        tail_start = table_start + table_length
        if tail_start + 44 > end or leading > target["length"]:
            return _start_tensor_table(ctx)
        tail = _exact(ctx, window, tail_start, 44, "NGNE indexed arena lengths")
        if tail[:4] != payload.ARRAY_TAG or tail[12:16] != payload.RANK_TAG or (
            tail[20:24] != payload.ARRAY_TAG or tail[32:36] != payload.ARRAY_TAG
        ):
            return _start_tensor_table(ctx)
        indexed = target["length"] - leading
        if (struct.unpack_from("<Q", tail, 24)[0], struct.unpack_from("<Q", tail, 36)[0]) != (indexed, indexed):
            return _start_tensor_table(ctx)
        layout = dict(offset=target["offset"], length=target["length"],
                      leading_length=leading, indexed_length=indexed, slots=[])
        if not table_length and not indexed:
            value["weight_layout"] = layout
            return _start_tensor_table(ctx)
        slots_size = table_length - payload.WEIGHT_TABLE_FOOTER
        if slots_size <= 0 or slots_size % payload.WEIGHT_SLOT.size or not indexed:
            return _start_tensor_table(ctx)
        count, footer_size = struct.unpack(
            "<IQ", _exact(ctx, window, table_start + slots_size, 12, "NGNE weight table footer")
        )
        if count != slots_size // payload.WEIGHT_SLOT.size or footer_size != indexed:
            return _start_tensor_table(ctx)
        ctx.payload_cursor = table_start
        ctx.weight_staging = layout
        ctx.weight_staging["slot_count"] = count
        ctx._next_state(TensorRTParsingWeightSlot)
        return pparse.AGAIN


class TensorRTParsingWeightSlot(TensorRTParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        layout = ctx.weight_staging
        slots = layout["slots"]
        offset = ctx.payload_cursor
        index, relative = payload.WEIGHT_SLOT.unpack(
            _exact(ctx, _window(ctx), offset, payload.WEIGHT_SLOT.size, "NGNE weight slot")
        )
        if relative >= layout["indexed_length"] or (not slots and relative):
            return _start_tensor_table(ctx)
        absolute = layout["offset"] + layout["leading_length"] + relative
        if slots:
            previous = slots[-1]
            if index <= previous["id"] or absolute <= previous["offset"]:
                return _start_tensor_table(ctx)
            previous["capacity"] = absolute - previous["offset"]
        slots.append({"id": index, "offset": absolute, "record_offset": offset})
        ctx.payload_cursor += payload.WEIGHT_SLOT.size
        if len(slots) < layout["slot_count"]:
            return pparse.AGAIN
        slots[-1]["capacity"] = layout["offset"] + layout["length"] - absolute
        node._value["weight_layout"] = layout
        return _start_tensor_table(ctx)


class TensorRTParsingTensorCount(TensorRTParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        start, length = value["offset"], value["length"]
        data = _exact(ctx, _window(ctx), start, min(length, PROBE_HEAD), "NGNE metadata prefix")
        marker = data.find(payload.TENSOR_TAG)
        if marker >= 12 and data[marker - 12:marker - 8] == payload.COUNT_TAG:
            count, = struct.unpack_from("<Q", data, marker - 8)
            if 0 < count <= (length - marker) // payload.MIN_TENSOR_SIZE:
                value["tensor_count_offset"] = start + marker - 12
                value["tensor_count_declared"] = count
                ctx.payload_cursor = start + marker
                ctx.tensor_staging = []
                ctx._next_state(TensorRTParsingTensor)
                return pparse.AGAIN
        return _start_fatbin_search(node)


class TensorRTParsingTensor(TensorRTParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        start = ctx.payload_cursor
        end = value["offset"] + value["length"]
        ordinal = len(ctx.tensor_staging)
        more = ordinal + 1 < value["tensor_count_declared"]
        data = _exact(ctx, _window(ctx), start, min(end - start, PROBE_HEAD), "NGNE tensor record")
        record = payload.tensor_record(data, value["revision"], more)
        if record is None:
            value["tensor_table_error"] = f"unverified tensor record {ordinal}"
            return _start_fatbin_search(node)
        tensor, metadata_length, record_length = record
        tensor.update(index=ordinal, record_offset=start, record_length=record_length,
                      metadata_length=metadata_length)
        ctx.tensor_staging.append(tensor)
        ctx.payload_cursor += record_length
        if more:
            return pparse.AGAIN
        value["tensors"] = ctx.tensor_staging
        return _start_fatbin_search(node)


def _start_fatbin_search(node):
    ctx = node.ctx()
    value = node._value
    value.setdefault("tensors", [])
    value["fatbinaries"] = []
    ctx.payload_cursor = ctx.payload_cursor if value["tensors"] else value["offset"]
    ctx.tensor_staging = None
    ctx._next_state(TensorRTParsingFatbinary)
    return pparse.AGAIN


class TensorRTParsingFatbinary(TensorRTParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        window = _window(ctx)
        start = ctx.payload_cursor
        end = value["offset"] + value["length"]
        magic_length = len(fatbin.SIGNATURE)
        if end - start < magic_length:
            return _finish_payload(node)
        size = min(PROBE_HEAD, end - start)
        chunk = _exact(ctx, window, start, size, "NGNE code search")
        match = chunk.find(fatbin.SIGNATURE)
        if match < 0:
            ctx.payload_cursor += size - magic_length + 1
            return pparse.AGAIN
        offset = start + match
        length = None
        if offset >= value["offset"] + 4:
            length = payload.fatbin_length(
                lambda at, count: _exact(ctx, window, at, count, "NGNE fatbinary header"), offset, end
            )
        if length is None:
            ctx.payload_cursor = offset + 1
            return pparse.AGAIN
        name = f"NGNE-{offset:x}.fatbin"
        source = ctx.parser().source()
        if not any(child.name() == name for child in source.children()):
            reader = pparse.Range(window.data.open(window.start + offset), length)
            pparse.BytesExtraction.child_of(source, name, reader)
        value["fatbinaries"].append(_region("CUDA fatbinary", offset, length, "embedded",
                                            "outer length agrees with internally tiled entries",
                                            extraction=name, format="cuda-fatbin"))
        ctx.payload_cursor = offset + length
        return pparse.AGAIN


def _finish_payload(node):
    ctx = node.ctx()
    value = node._value
    spans = []
    tensors = value["tensors"]
    if tensors:
        spans.append(_region("tensor table count", value["tensor_count_offset"], 12, "known",
                             "declared count matches complete tensor records"))
    for tensor in tensors:
        spans.append(_region("tensor metadata", tensor["record_offset"], tensor["metadata_length"], "known",
                             "matching name lengths and shape counts", index=tensor["index"]))
    spans.extend(value["fatbinaries"])
    regions = []
    end = value["offset"]
    for span in spans:
        if span["offset"] > end:
            regions.append(_region("NGNE bytes", end, span["offset"] - end, "opaque",
                                   "no verified record layout"))
        regions.append(span)
        end = span["offset"] + span["length"]
    stop = value["offset"] + value["length"]
    if stop > end:
        regions.append(_region("NGNE bytes", end, stop - end, "opaque", "no verified record layout"))
    coverage = {"known": 0, "embedded": 0, "opaque": 0}
    for region in regions:
        coverage[region["kind"]] += region["length"]
    value.update(
        regions=regions,
        coverage=coverage,
        located_tensor_count=len(tensors),
        recovered_graph_edges=0,
        mapped_weight_bytes=0,
    )
    ctx._next_state(TensorRTParsingComplete)
    return pparse.ASCEND
