"""Zip as a container: list members from the central directory (PLAN-scanner §5.3).

Listing reads only the end-of-central-directory record and the central
directory; members are sampled with a bounded inflate and opened as child
extractions with ``Slice`` (stored) or ``Derived`` (deflated) provenance, so
no member is decompressed until something reads it.

zip64 is supported for listing (zip64 end records, which torch.save always
writes, and zip64 extra fields for large sizes and offsets); other zip64
features (e.g. the zip parser's own entry decoding) are not.
"""

from __future__ import annotations

import struct
import zlib
from typing import Any, Iterator, List, NamedTuple, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.container import Container, EntryDesc
from thirdparty.pparse.lib.identify import PROBE_HEAD, PROBE_TAIL, ProbeInput

EOCD_SIG = b"PK\x05\x06"
ZIP64_LOCATOR_SIG = b"PK\x06\x07"
ZIP64_EOCD_SIG = b"PK\x06\x06"
CDH_SIG = b"PK\x01\x02"
LFH_SIG = b"PK\x03\x04"
EOCD_MIN = 22
MAX_COMMENT = 0xFFFF

# Inflate a deflated member whole for its tail sample only below this size.
TAIL_INFLATE_MAX = 4 << 20

MODULE = "thirdparty.pparse.lazy.zip"


class Eocd(NamedTuple):
    entries: int
    cd_size: int
    cd_offset: int
    pos: int  # position of the record within the searched bytes


class Member(NamedTuple):
    index: int
    name: str
    method: int
    flags: int
    crc32: int
    comp_size: int
    size: int
    header_offset: int


def find_eocd(tail: bytes) -> Optional[Eocd]:
    """Find and decode the end-of-central-directory record in the last bytes of an archive."""
    pos = tail.rfind(EOCD_SIG)
    while pos != -1:
        if len(tail) - pos >= EOCD_MIN:
            (_, _, _, entries, cd_size, cd_offset, comment_len) = struct.unpack_from("<HHHHIIH", tail, pos + 4)
            if pos + EOCD_MIN + comment_len == len(tail) or comment_len <= len(tail) - pos - EOCD_MIN:
                return Eocd(entries, cd_size, cd_offset, pos)
        pos = tail.rfind(EOCD_SIG, 0, pos)
    return None


def parse_central_directory(cd: bytes, expected: int) -> List[Member]:
    """Decode central directory records."""
    members = []
    pos = 0
    for index in range(expected):
        if cd[pos : pos + 4] != CDH_SIG or len(cd) - pos < 46:
            raise pparse.UnsupportedFormatException(f"bad zip central directory record {index} at {pos}")
        (flags, method, crc, csize, usize, nlen, xlen, clen) = struct.unpack_from("<HH4xIIIHHH", cd, pos + 8)
        (header_offset,) = struct.unpack_from("<I", cd, pos + 42)
        raw_name = cd[pos + 46 : pos + 46 + nlen]
        name = raw_name.decode("utf-8" if flags & 0x800 else "cp437", errors="replace")
        if 0xFFFFFFFF in (csize, usize, header_offset):
            usize, csize, header_offset = _zip64_extra(
                cd[pos + 46 + nlen : pos + 46 + nlen + xlen], usize, csize, header_offset, name
            )
        members.append(Member(index, name, method, flags, crc, csize, usize, header_offset))
        pos += 46 + nlen + xlen + clen
    return members


def _zip64_extra(extra: bytes, usize: int, csize: int, offset: int, name: str) -> tuple:
    """Take 64-bit values for fields set to 0xFFFFFFFF from the zip64 extra field (id 0x0001)."""
    pos = 0
    while pos + 4 <= len(extra):
        tag, length = struct.unpack_from("<HH", extra, pos)
        if tag == 0x0001:
            body = extra[pos + 4 : pos + 4 + length]
            values = [struct.unpack_from("<Q", body, i)[0] for i in range(0, len(body) - len(body) % 8, 8)]
            out = []
            for value in (usize, csize, offset):
                if value == 0xFFFFFFFF:
                    if not values:
                        raise pparse.UnsupportedFormatException(f"truncated zip64 extra field for {name!r}")
                    value = values.pop(0)
                out.append(value)
            return tuple(out)
        pos += 4 + length
    raise pparse.UnsupportedFormatException(f"zip64 member {name!r} has no zip64 extra field")


def _cd_bytes(size: int, tail: bytes, read_at: Any) -> Optional[tuple]:
    """Return ``(central directory bytes, concat)`` where ``concat`` is the zip's start offset.

    Offsets inside a zip are relative to its start; ``concat`` is non-zero when
    other data precedes the archive (e.g. a zip appended to a model file).
    """
    eocd = find_eocd(tail)
    if eocd is None:
        return None
    tail_start = size - len(tail)
    end = eocd.pos  # the central directory ends where the end records start
    cd_size, cd_offset = eocd.cd_size, eocd.cd_offset
    if eocd.pos >= 20 and tail[eocd.pos - 20 : eocd.pos - 16] == ZIP64_LOCATOR_SIG:
        z64 = tail.rfind(ZIP64_EOCD_SIG, 0, eocd.pos - 20)
        if z64 == -1 or len(tail) - z64 < 56:
            raise pparse.UnsupportedFormatException("zip64 end of central directory not found in the tail")
        _entries, cd_size, cd_offset = struct.unpack_from("<QQQ", tail, z64 + 32)
        end = z64
    elif eocd.entries == 0xFFFF or eocd.cd_offset == 0xFFFFFFFF:
        raise pparse.UnsupportedFormatException("zip64 end record expected but not found")
    cd_start = tail_start + end - cd_size
    concat = cd_start - cd_offset
    if cd_start < 0 or concat < 0:
        return None
    if cd_start >= tail_start:
        cd = tail[cd_start - tail_start : cd_start - tail_start + cd_size]
    elif read_at is not None:
        pparse.memory.admit(cd_size, "zip central directory")
        cd = read_at(cd_start, cd_size)
    else:
        return None
    return (cd, concat, _entry_count(tail, eocd)) if len(cd) == cd_size else None


def _entry_count(tail: bytes, eocd: Eocd) -> int:
    if eocd.pos >= 20 and tail[eocd.pos - 20 : eocd.pos - 16] == ZIP64_LOCATOR_SIG:
        z64 = tail.rfind(ZIP64_EOCD_SIG, 0, eocd.pos - 20)
        return struct.unpack_from("<Q", tail, z64 + 32)[0]
    return eocd.entries


def central_directory_names(sample: ProbeInput) -> Optional[List[str]]:
    """Member names from a probe sample, or ``None`` if the central directory is not reachable."""
    size = sample.size if sample.size is not None else len(sample.head)
    tail = sample.tail if sample.tail else sample.head
    try:
        found = _cd_bytes(size, tail, sample.read_at)
        if found is None:
            return None
        return [m.name for m in parse_central_directory(found[0], found[2])]
    except (pparse.UnsupportedFormatException, struct.error):
        return None


class ZipContainer(Container):
    """Lists and opens zip members (see module docstring)."""


    def _window(self, extraction: pparse.Extraction) -> tuple:
        reader = extraction.open()
        start = reader.start() if isinstance(reader, pparse.Range) else reader.tell()
        size = reader.length() if isinstance(reader, pparse.Range) else extraction.data().length - start
        return extraction.data(), start, size


    def members(self, extraction: pparse.Extraction) -> List[Member]:
        data, start, size = self._window(extraction)
        tail_len = min(size, EOCD_MIN + MAX_COMMENT)
        tail = data.open(start + size - tail_len).peek(tail_len)
        found = _cd_bytes(size, tail, lambda off, n: data.open(start + off).peek(n))
        if found is None:
            raise pparse.UnsupportedFormatException("zip central directory not found")
        cd, concat, count = found
        return [m._replace(header_offset=m.header_offset + concat) for m in parse_central_directory(cd, count)]


    def entries(self, extraction: pparse.Extraction) -> Iterator[EntryDesc]:
        base = extraction.name()
        seen: dict = {}
        for member in self.members(extraction):
            if member.name.endswith("/"):
                continue
            path = f"{base}/{member.name}"
            count = seen.get(path, 0)
            seen[path] = count + 1
            if count:
                path = f"{path}#{count}"  # duplicate names are allowed in zip
            yield EntryDesc(member.name.rsplit("/", 1)[-1], path, member.size, False, member)


    def _data_offset(self, extraction: pparse.Extraction, member: Member) -> int:
        data, start, _size = self._window(extraction)
        header = data.open(start + member.header_offset).peek(30)
        if header[:4] != LFH_SIG:
            raise pparse.UnsupportedFormatException(f"bad local header for {member.name!r}")
        nlen, xlen = struct.unpack_from("<HH", header, 26)
        return start + member.header_offset + 30 + nlen + xlen


    def _inflate_prefix(self, data: Any, offset: int, member: Member, limit: int) -> bytes:
        dec = zlib.decompressobj(-zlib.MAX_WBITS)
        out = bytearray()
        pos = 0
        pending = b""
        while len(out) < limit and (pending or pos < member.comp_size):
            if not pending:
                chunk = data.open(offset + pos).peek(min(64 * 1024, member.comp_size - pos))
                pos += len(chunk)
                if not chunk:
                    break
            else:
                chunk = pending
            out += dec.decompress(chunk, limit - len(out))
            pending = dec.unconsumed_tail
        return bytes(out[:limit])


    def sample(
        self, extraction: pparse.Extraction, entry: EntryDesc, head: int = PROBE_HEAD, tail: int = PROBE_TAIL
    ) -> ProbeInput:
        member: Member = entry.key
        data, _start, _size = self._window(extraction)
        offset = self._data_offset(extraction, member)
        if member.method == 0:
            reader = pparse.Range(data.open(offset), member.comp_size)
            return pparse.container.sample_reader(entry.name, entry.path, reader, member.size, head, tail, MODULE)
        if member.method == 8:
            if member.size <= TAIL_INFLATE_MAX:
                pparse.memory.admit(member.size, "zip sample")
                whole = self._inflate_prefix(data, offset, member, member.size)
                head_bytes = whole[:head]
                tail_bytes = whole[max(len(head_bytes), len(whole) - tail) :]


                def read_at(off: int, n: int, _w: bytes = whole) -> bytes:
                    return _w[off : off + n]

                return ProbeInput(entry.name, entry.path, member.size, head_bytes, tail_bytes, MODULE, read_at)
            return ProbeInput(
                entry.name, entry.path, member.size, self._inflate_prefix(data, offset, member, head), b"", MODULE
            )
        # Unsupported compression: probes can only use the name.
        return ProbeInput(entry.name, entry.path, member.size, b"", b"", MODULE)


    def read(self, extraction: pparse.Extraction, entry: EntryDesc, max_bytes: int) -> bytes:
        member: Member = entry.key
        if member.size > max_bytes:
            raise ValueError(f"{entry.path} is {member.size} bytes (> {max_bytes})")
        child = self._make(extraction, entry, link=False)
        reader = child.open()
        pparse.memory.admit(member.size, "read entry")
        return reader.peek(member.size)


    def _make(self, extraction: pparse.Extraction, entry: EntryDesc, link: bool) -> pparse.BytesExtraction:
        member: Member = entry.key
        data, _start, _size = self._window(extraction)
        offset = self._data_offset(extraction, member)
        if member.method == 0:
            reader = pparse.Range(data.open(offset), member.comp_size)
            provenance: pparse.Provenance = pparse.Slice(extraction, offset, member.comp_size)
        elif member.method == 8:
            recipe = pparse.provenance.RECIPE_ZIP_INFLATE
            derived = pparse.DerivedData(data, recipe, offset, member.comp_size, member.size, member.crc32)
            reader = pparse.Range(derived.open(), member.size)
            provenance = pparse.Derived(extraction, recipe, offset, member.comp_size, member.crc32)
        else:
            raise pparse.UnsupportedFormatException(f"zip compression method {member.method} is not supported yet")
        child = pparse.BytesExtraction(name=entry.path, reader=reader, provenance=provenance)
        if link:
            extraction.add_child(child)
        return child


    def open_entry(self, extraction: pparse.Extraction, entry: EntryDesc) -> pparse.Extraction:
        return self._make(extraction, entry, link=True)
