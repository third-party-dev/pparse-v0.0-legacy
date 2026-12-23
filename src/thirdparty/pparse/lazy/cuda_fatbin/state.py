"""Resumable framing of one bounded CUDA fatbinary."""

import re
import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow

from . import meta

PTX_TARGET = re.compile(rb"(?m)^[ \t]*\.target[ \t]+sm_[0-9]+[a-z]?\b")


class FatbinState(pparse.State):
    """Base class for CUDA fatbinary states."""


class FatbinComplete(FatbinState, pparse.CompleteState):
    """Terminal state."""


def _exact(ctx, window, offset, size, what):
    data = window.read(window.start + offset, size)
    if len(data) < size:
        raise ctx.not_enough(size, len(data), what)
    return data


def _region(value, kind, name, offset, length, evidence, **fields):
    if length:
        value["regions"].append(dict(kind=kind, name=name, offset=offset, length=length, evidence=evidence, **fields))
        value["coverage"][kind] += length


class FatbinHeader(FatbinState):
    def parse_data(self, node):
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        magic, version, header_size, payload_size = ctx.peek_unpack(meta.HEADER.format, "CUDA fatbinary header")
        if (magic, version, header_size) != (meta.MAGIC, meta.VERSION, meta.HEADER.size):
            raise pparse.UnsupportedFormatException("Unsupported CUDA fatbinary header")
        size = header_size + payload_size
        end = window.end()
        if payload_size <= meta.ENTRY.size or size > meta.MAX_END - window.start:
            raise pparse.UnsupportedFormatException("Invalid CUDA fatbinary length")
        if end is not None:
            declared_end = window.start + size
            if end > declared_end or (
                end < declared_end and window.data.length is not None and end < window.data.length
            ):
                raise pparse.UnsupportedFormatException("CUDA fatbinary length differs from its extraction")
        value = node._value
        value.update(
            header=dict(version=version, header_size=header_size, payload_size=payload_size),
            entries=[],
            regions=[],
            coverage=dict(total=size, known=0, opaque=0, padding=0, embedded=0),
        )
        _region(value, "known", "bundle header", 0, header_size, "CUDA fatbinary v1 header")
        ctx.skip(header_size)
        ctx._next_state(FatbinEntry)
        return pparse.AGAIN


def _cubin_size(ctx, window, start, length):
    from thirdparty.pparse.lazy.elf import meta as elf

    header = elf.peek_header(_exact(ctx, window, start, min(64, length), "CUDA ELF header"))
    if header is None or header["e_machine"] != 190 or header["e_ident"][6] != 1:
        return None
    layout = elf.LAYOUTS[header["class"], header["byteorder"]]
    size = layout["header"].size
    if header["e_ehsize"] != size:
        return None
    for kind, key in (("program_headers", "ph"), ("section_headers", "sh")):
        offset, stride, count = (header[f"e_{key}{suffix}"] for suffix in ("off", "entsize", "num"))
        if not count and not offset:
            continue
        if count == elf.PN_XNUM or not count or offset < size or stride < layout[kind].size:
            return None
        if offset + stride * count > length:
            return None
    return length


def _ptx_size(ctx, window, start, length):
    head = _exact(ctx, window, start, min(length, 4096), "CUDA PTX prefix")
    if not PTX_TARGET.search(head.split(b"\0", 1)[0]):
        return None
    tail_length = min(length, 9)
    tail = _exact(ctx, window, start + length - tail_length, tail_length, "CUDA PTX terminator")
    zeros = len(tail) - len(tail.rstrip(b"\0"))
    if 1 <= zeros <= 8 and zeros < length:
        return length - zeros
    return None


def _image(ctx, window, kind, start, length, compressed):
    if compressed:
        return None, "entry declares compression"
    if kind == "cubin":
        size = _cubin_size(ctx, window, start, length)
    elif kind == "ptx":
        size = _ptx_size(ctx, window, start, length)
    else:
        return None, "unresolved CUDA image kind"
    return size, "bounded CUDA image" if size is not None else "unverified CUDA image payload"


class FatbinEntry(FatbinState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        window = SourceWindow(ctx.parser().source())
        offset = ctx.tell() - window.start
        remaining = value["coverage"]["total"] - offset
        if not remaining:
            ctx._next_state(FatbinComplete)
            return pparse.ASCEND
        if remaining < meta.ENTRY.size:
            raise pparse.UnsupportedFormatException("CUDA fatbinary ends with a short entry header")
        kind_id, version, header_size, stored_size = ctx.peek_unpack(meta.ENTRY.format, "CUDA entry prefix")
        if version != meta.ENTRY_VERSION:
            _exact(ctx, window, offset + remaining - 1, 1, "unresolved CUDA entry stream")
            _region(value, "opaque", "unresolved entry stream", offset, remaining, f"entry version {version:#x}")
            ctx.skip(remaining)
            return pparse.AGAIN
        if not meta.entry_fits(header_size, stored_size, remaining):
            raise pparse.UnsupportedFormatException("CUDA entry header or payload crosses the bundle boundary")

        payload = offset + header_size
        _exact(ctx, window, payload + stored_size - 1, 1, "CUDA entry extent")
        kind = meta.KINDS.get(kind_id)
        fields = dict(
            kind_id=kind_id,
            image_kind=kind,
            version=version,
            offset=offset,
            header_size=header_size,
            payload_offset=payload,
            stored_size=stored_size,
        )
        if header_size >= meta.ENTRY_BASE_SIZE:
            raw = ctx.peek_exact(meta.ENTRY_BASE_SIZE, "CUDA entry metadata")
            encoded_size = struct.unpack_from("<I", raw, 16)[0]
            flags = struct.unpack_from("<Q", raw, 40)[0]
            decoded_size = struct.unpack_from("<Q", raw, 56)[0]
            fields.update(
                architecture=struct.unpack_from("<I", raw, 28)[0],
                flags=flags,
                encoded_size=encoded_size,
                decoded_size=decoded_size,
            )
            compressed = bool(flags & meta.COMPRESSED_FLAGS or encoded_size or decoded_size)
            if encoded_size > stored_size:
                image_size, evidence = None, "encoded size crosses the stored payload boundary"
            else:
                image_size, evidence = _image(ctx, window, kind, payload, stored_size, compressed)
        else:
            image_size, evidence = None, "entry header lacks a verified metadata layout"

        _region(value, "known", "entry framing", offset, meta.ENTRY.size, "CUDA entry v0x101")
        cursor = offset + meta.ENTRY.size
        if header_size >= meta.ENTRY_BASE_SIZE:
            for at, width, name in (
                (16, 4, "encoded size"),
                (28, 4, "architecture"),
                (40, 8, "flags"),
                (56, 8, "decoded size"),
            ):
                _region(value, "opaque", "unresolved entry header", cursor, offset + at - cursor, "unresolved fields")
                _region(value, "known", name, offset + at, width, "CUDA producer and entry comparisons")
                cursor = offset + at + width
        _region(value, "opaque", "unresolved entry header", cursor, payload - cursor, "unresolved fields")

        if image_size is None:
            _region(value, "opaque", "stored image", payload, stored_size, evidence)
        else:
            name = f"image-{payload:x}.{kind}"
            source = window.extraction
            if not any(child.name() == name for child in source.children()):
                reader = pparse.Range(window.data.open(window.start + payload), image_size)
                pparse.BytesExtraction.child_of(source, name, reader)
            fields["extraction"] = name
            _region(value, "embedded", kind, payload, image_size, evidence, extraction=name)
            _region(
                value,
                "padding",
                "PTX terminator and padding",
                payload + image_size,
                stored_size - image_size,
                "bounded terminal NUL bytes",
                fill=0,
            )

        value["entries"].append(fields)
        ctx.skip(header_size + stored_size)
        return pparse.AGAIN
