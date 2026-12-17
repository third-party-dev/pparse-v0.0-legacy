"""Progressive HEF framing and delegation of HN/manifest JSON and HAR tar."""

from struct import calcsize

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.json import configure_pparser as json_parser
from thirdparty.pparse.lazy.protobuf import configure_pparser as protobuf
from thirdparty.pparse.lazy.tar import configure_pparser as tar_parser
from thirdparty.pparse.lib.derive import SourceWindow, source_window

MAGIC = b"\x01HEF"
# Packed common + distinct fields from HailoRT hef_internal.hpp.
LAYOUTS = (
    (">4sIII16s", ("reserved", "md5")),
    (">4sIIIQI", ("crc32", "ccws_size", "reserved")),
    (">4sIIQQQQ", ("xxh3_64", "ccws_size", "reserved1", "reserved2")),
    (
        ">4sIIQQIQQQ",
        ("xxh3_64", "ccws_size_with_padding", "padding_size", "additional_info_size", "proto_xxh3_64", "reserved"),
    ),
)
HEF_OPTIONS = {
    "init_msgtype": ".hailort.ProtoHEFHef",
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "proto/hef.pb",
    "defer_bytes": 0,
    "strict_bounds": True,
}


class HailoState(pparse.State):
    """Base for Hailo states."""


class Complete(HailoState, pparse.CompleteState):
    """Terminal state."""


class Header(HailoState):
    def parse_data(self, node):
        ctx = node.ctx()
        magic, version, proto_size = ctx.peek_unpack(">4sII", "HEF common header")
        if magic != MAGIC:
            raise pparse.UnsupportedFormatException("invalid HEF magic")
        source = ctx.parser().source()
        data, base, size = source_window(source)
        if version >= len(LAYOUTS):
            if size is None:
                raise ctx.not_enough(1, 0, "HEF length")
            node._value.update(
                header={"version": version, "proto_size": proto_size},
                regions=[
                    dict(
                        kind="opaque",
                        name="unknown HEF version",
                        offset=12,
                        length=size - 12,
                        evidence="Unsupported header layout",
                    )
                ],
            )
            ctx.skip(12)
            ctx._next_state(Complete)
            return pparse.ASCEND

        fmt, keys = LAYOUTS[version]
        header_size = calcsize(fmt)
        fields = dict(zip(keys, ctx.peek_unpack(fmt, "HEF versioned header")[3:]))
        fields.update(version=version, proto_size=proto_size, header_size=header_size)
        pad = fields.get("padding_size", 0)
        stored = fields.get("ccws_size_with_padding", fields.get("ccws_size", 0))
        additional = fields.get("additional_info_size", 0)
        if not proto_size or pad > stored or pad >= 4096:
            raise pparse.UnsupportedFormatException("invalid HEF section sizes")
        proto_end = header_size + proto_size
        end = proto_end + stored + additional
        if end >= 1 << 64:
            raise pparse.UnsupportedFormatException("HEF section lengths overflow the file offsets")
        if SourceWindow(source).bound(base, end) != end:
            raise pparse.UnsupportedFormatException("HEF sections exceed the enclosing range")
        if size is not None and size > end:
            raise pparse.UnsupportedFormatException("HEF sizes do not account for the file length")

        regions = []
        for kind, name, offset, length in (
            ("padding", "HEF alignment", proto_end, pad),
            ("opaque", "CCWS", proto_end + pad, stored - pad),
            ("opaque", "external resources", proto_end + stored, additional),
        ):
            if length:
                regions.append(
                    dict(
                        kind=kind,
                        name=name,
                        offset=offset,
                        length=length,
                        evidence=f"HailoRT packed HEF v{version} header",
                    )
                )
        ctx.skip(header_size)
        cursor = pparse.Range(data.open(base + header_size), proto_size)
        parsed = protobuf(**HEF_OPTIONS).from_reader(cursor, parent=node, name="hef.pb").new_result_root(parent=node)
        node._value.update(header=fields, protobuf=parsed, regions=regions, end=end)
        ctx.queue(parsed)
        ctx._next_state(End)
        return pparse.AGAIN


class End(HailoState):
    def parse_data(self, node):
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        end = node._value["end"]
        if not window.read(window.start + end - 1, 1):
            raise ctx.not_enough(end, window.remaining(window.start) or 0, "HEF sections")
        ctx._next_state(Complete)
        return pparse.ASCEND


class Archive(HailoState):
    def parse_data(self, node):
        ctx = node.ctx()
        archive = tar_parser()(ctx.parser().source()).new_result_root(parent=node)
        node._value["tar"] = archive
        ctx.queue(archive, required=True)
        ctx._next_state(Complete)
        return pparse.ASCEND


class Document(HailoState):
    def parse_data(self, node):
        ctx = node.ctx()
        document = json_parser()(ctx.parser().source()).new_result_root(parent=node)
        node._value["json"] = document
        ctx.queue(document, required=True)
        ctx._next_state(CheckDocument)
        return pparse.AGAIN


class CheckDocument(HailoState):
    def parse_data(self, node):
        def resolve(item):
            while isinstance(item, pparse.Node):
                item = item.value
            return item

        value = resolve(node._value["json"])
        manifest = node._value["format"] == "manifest"
        expected = {"state": str, "hn": str} if manifest else {"name": str, "net_params": dict, "layers": dict}
        if not isinstance(value, dict) or any(
            not isinstance(resolve(value.get(key)), kind) for key, kind in expected.items()
        ):
            raise pparse.UnsupportedFormatException("invalid Hailo JSON fields")
        node.ctx()._next_state(Complete)
        return pparse.ASCEND
