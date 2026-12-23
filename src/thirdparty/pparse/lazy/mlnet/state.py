"""ML.NET archive, Model.key, string table, and embedded-model states."""

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zip import configure_pparser as zip_factory
from thirdparty.pparse.lazy.zip.container import EOCD_MIN, MAX_COMMENT, find_eocd
from thirdparty.pparse.lib.derive import source_window

from .meta import (
    EMBEDDED,
    HEADER_FMT,
    HEADER_SIZE,
    IDV_MAGIC,
    MAX_RECORDS,
    MAX_TEXT,
    MODEL_MAGIC,
    MODEL_TAIL,
    SCHEMAS,
    ZIP_MAGIC,
    ZIP_ROOTS,
    Fields,
    path_name,
    region,
    source_reader,
)


class MlnetState(pparse.State):
    """Base state for ML.NET readers."""


class Complete(MlnetState, pparse.CompleteState):
    """Terminal state."""


class Start(MlnetState):
    def parse_data(self, node):
        from .idv import IdvHeader

        ctx = node.ctx()
        parser = ctx.parser()
        source = parser.source()
        encoding = parser.encoding
        if encoding is None:
            name = path_name(source.name() or "").rsplit("/", 1)[-1]
            if name in EMBEDDED:
                encoding = "embedded"
            elif name in SCHEMAS:
                encoding = "idv"
            else:
                prefix = ctx.peek_exact(4, "ML.NET signature")
                encoding = {ZIP_MAGIC: "archive", MODEL_MAGIC[:4]: "model", IDV_MAGIC[:4]: "idv"}.get(prefix)
        if encoding == "archive":
            archive = zip_factory()(source, "mlnet_zip").make_root_node(parent=node)
            node._value.update(format="archive", metadata={}, zip=archive, members=[], regions=[], next_entry=0)
            ctx.queue(archive, required=True)
            ctx._next_state(ArchiveEntry)
        elif encoding == "model":
            ctx._next_state(ModelHeader)
        elif encoding == "idv":
            ctx._next_state(IdvHeader)
        elif encoding == "embedded":
            ctx._next_state(Embedded)
        else:
            raise pparse.UnsupportedFormatException("unrecognized ML.NET stream")
        return pparse.AGAIN


class ArchiveEntry(MlnetState):
    def parse_data(self, node):
        ctx = node.ctx()
        parser = ctx.parser()
        source = parser.source()
        data, base, size = source_window(source)
        value = node._value
        archive = value["zip"]
        index = value["next_entry"]
        if index == len(archive.value):
            if not any(member["path"] in ZIP_ROOTS and "root" in member for member in value["members"]):
                raise pparse.UnsupportedFormatException("ZIP does not contain an ML.NET model root")
            if size is None:
                raise ctx.not_enough(EOCD_MIN, 0, "ML.NET ZIP directory")
            take = min(size, EOCD_MIN + MAX_COMMENT)
            tail = bytes(data.open(base + size - take).peek(take))
            if find_eocd(tail) is None:
                raise ctx.not_enough(EOCD_MIN, 0, "ML.NET ZIP directory")
            offset = archive.ctx().tell() - base - 4
            uncovered = sum(mark["length"] for mark in value["regions"] if mark["kind"] == "opaque")
            value["regions"].append(
                region("opaque", "ZIP directory and footer", offset, size - offset, "past the last local ZIP record")
            )
            value["coverage"] = {"total": size, "mapped": offset - uncovered}
            ctx._next_state(Complete)
            return pparse.ASCEND

        entry = archive.value[index].value
        path = path_name(entry["fname"])
        child = source.children()[entry["data_child"]]
        name = path.rsplit("/", 1)[-1]
        encoding = (
            "model"
            if name == "Model.key"
            else "idv"
            if name in SCHEMAS or name.lower().endswith(".idv")  # side streams such as a term map's DefaultMap.idv
            else "embedded"
            if name in EMBEDDED
            else None
        )
        member = {"path": path, "zip_name": entry["fname"], "child": entry["data_child"]}
        kind = "opaque"
        if encoding:
            from . import configure_pparser

            parsed = configure_pparser(encoding=encoding)(child).new_result_root(parent=node)
            member["root"] = parsed
            ctx.queue(parsed, required=True)
            kind = "embedded"
        elif path == "TrainingInfo/Version.txt" and entry["uncomp_size"] <= MAX_TEXT:
            raw = Fields(child.open()).take(entry["uncomp_size"])
            value["metadata"]["product_version"] = raw.decode("utf-8-sig", errors="replace").strip()
            kind = "metadata"
        value["members"].append(member)
        if entry["comp_len"]:
            value["regions"].append(
                region(kind, path, entry["data_offset"] - base, entry["comp_len"], "local ZIP member payload")
            )
        value["next_entry"] += 1
        return pparse.AGAIN


class ModelHeader(MlnetState):
    def parse_data(self, node):
        ctx = node.ctx()
        raw = ctx.peek_exact(HEADER_SIZE, "ML.NET Model.key header")
        (
            magic,
            written,
            readable,
            model,
            body_size,
            table,
            table_size,
            chars,
            chars_size,
            signature,
            model_written,
            model_readable,
            loader,
            alternate,
            tail,
            limit,
            assembly,
            assembly_size,
        ) = struct.unpack_from(HEADER_FMT, raw)
        if (
            magic != MODEL_MAGIC
            or not 0x10001 <= written
            or not 0x10001 <= readable <= min(written, 0x10002)
            or model != HEADER_SIZE
            or model_readable > model_written
            or body_size < 0
            or tail < model + body_size
            or limit != tail + 8
        ):
            raise pparse.UnsupportedFormatException("invalid ML.NET model header")
        cursor = model + body_size
        if table:
            if (
                table != cursor
                or not 0 < table_size <= MAX_RECORDS * 8
                or table_size % 8
                or chars != table + table_size
                or chars_size < 0
                or chars_size % 2
            ):
                raise pparse.UnsupportedFormatException("invalid ML.NET string table")
            cursor = chars + chars_size
        elif table_size or chars or chars_size:
            raise pparse.UnsupportedFormatException("absent ML.NET string table has nonzero fields")
        if written >= 0x10002 and assembly:
            if assembly != cursor or assembly_size % 2 or assembly_size > MAX_TEXT:
                raise pparse.UnsupportedFormatException("invalid ML.NET assembly name extent")
            cursor += assembly_size
        elif written >= 0x10002 and assembly_size:
            raise pparse.UnsupportedFormatException("absent ML.NET assembly name has nonzero length")
        if cursor != tail:
            raise pparse.UnsupportedFormatException("ML.NET model regions do not reach the tail")
        header_end = 156 if written >= 0x10002 else 144
        kind = "opaque" if any(raw[header_end:]) else "padding"
        value = node._value
        value.update(
            format="model",
            header={
                "written": written,
                "readable": readable,
                "signature": signature,
                "model_written": model_written,
                "model_readable": model_readable,
                "loader": loader.rstrip(b"\0").decode("latin-1"),
                "alternate_loader": alternate.rstrip(b"\0").decode("latin-1"),
                "model_offset": model,
                "model_size": body_size,
                "table_offset": table,
                "table_size": table_size,
                "chars_offset": chars,
                "chars_size": chars_size,
                "assembly_offset": assembly if written >= 0x10002 else 0,
                "assembly_size": assembly_size if written >= 0x10002 else 0,
                "tail_offset": tail,
                "limit": limit,
            },
            metadata={},
            regions=[
                region(
                    kind,
                    "reserved header",
                    header_end,
                    HEADER_SIZE - header_end,
                    "reserved bytes in the fixed 256-byte header",
                )
            ],
            strings=[],
            string_end=0,
        )
        ctx.skip(HEADER_SIZE)
        ctx._next_state(ModelStrings)
        return pparse.AGAIN


class ModelStrings(MlnetState):
    def parse_data(self, node):
        from .components import BodyStart

        ctx = node.ctx()
        value = node._value
        header = value["header"]
        count = header["table_size"] // 8
        index = len(value["strings"])
        start = value["string_end"]
        if index < count:
            position = header["table_offset"] + index * 8
            (end,) = Fields(source_reader(node, position, 8)).unpack("q")
            if (
                not start <= end <= header["chars_size"]
                or end % 2
                or end - start > MAX_TEXT
                or index + 1 == count
                and end != header["chars_size"]
            ):
                raise pparse.UnsupportedFormatException("invalid ML.NET string limit")
            raw = Fields(source_reader(node, header["chars_offset"] + start, end - start)).take(end - start)
            value["strings"].append(raw.decode("utf-16-le", errors="replace"))
            value["string_end"] = end
            return pparse.AGAIN
        if header["assembly_offset"]:
            name = Fields(source_reader(node, header["assembly_offset"], header["assembly_size"])).take(
                header["assembly_size"]
            )
            value["metadata"]["assembly"] = name.decode("utf-16-le", errors="replace")
        value["body"] = ctx.parser().new_node(
            node,
            reader=source_reader(node, header["model_offset"], header["model_size"]),
            value={"tensors": [], "inputs": [], "outputs": [], "attributes": {}, "regions": []},
            state=BodyStart,
            queue=True,
            required=True,
        )
        ctx._next_state(ModelFinish)
        return pparse.AGAIN


class ModelFinish(MlnetState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        tail = value["header"]["tail_offset"]
        if Fields(source_reader(node, tail, 8)).take(8) != MODEL_TAIL:
            raise pparse.UnsupportedFormatException("invalid ML.NET model tail")
        _, _, size = source_window(ctx.parser().source())
        limit = value["header"]["limit"]
        value["regions"].extend(value["body"].value["regions"])
        if size is not None and size > limit:
            value["regions"].append(region("opaque", "trailing bytes", limit, size - limit, "past Model.key limit"))
        value["coverage"] = {
            "total": size,
            "mapped": limit
            - sum(item["length"] for item in value["regions"] if item["kind"] == "opaque" and item["offset"] < limit),
        }
        ctx._next_state(Complete)
        return pparse.ASCEND


class Embedded(MlnetState):
    def parse_data(self, node):
        ctx = node.ctx()
        source = ctx.parser().source()
        _, _, size = source_window(source)
        name = path_name(source.name() or "").rsplit("/", 1)[-1]
        if name not in EMBEDDED:
            raise pparse.UnsupportedFormatException("unknown ML.NET embedded-model side stream")
        (length,) = ctx.peek_unpack("<i", "embedded model length")
        if length <= 0 or size is not None and length + 4 < size:
            raise pparse.UnsupportedFormatException("invalid ML.NET embedded model length")
        reader = source_reader(node, 4, length)
        child = pparse.BytesExtraction.child_of(source, EMBEDDED[name], reader)
        node._value.update(
            format="embedded",
            child=source.children().index(child),
            coverage={"total": size, "mapped": 4 + length},
            regions=[region("embedded", EMBEDDED[name], 4, length, "BinaryWriter byte-array length")],
        )
        ctx.skip(4)
        ctx._next_state(Complete)
        return pparse.ASCEND


class Bytes(MlnetState):
    def parse_data(self, node):
        ctx = node.ctx()
        node._value = bytes(ctx.read_exact(ctx.left(), "ML.NET payload"))
        ctx.finish(node, advance_parent=False)
        ctx._next_state(Complete)
        return pparse.ASCEND
