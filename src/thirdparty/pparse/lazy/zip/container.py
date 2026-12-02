"""Zip as a container: list members by walking the local headers (PLAN-scanner §5.3).

pparse reads every format from start to finish, so a truncated archive still
lists every member before the cut. Listing walks the local file headers from
the start of the archive. A member's end comes from, in order:

1. the sizes in its local header;
2. the central directory, when it is reachable (acceleration only);
3. the data itself: the deflate stream's own end, or (stored) the first data
   descriptor whose CRC-32 and sizes match the bytes before it.

The central directory, when present, only cross-checks the walk: members it
lists that the walk did not reach are added (with a warning). A member cut off
by the end of the data is listed with ``truncated=True``; reading it gives
what can be decoded and then ``EndOfDataException``.

Members are sampled with a bounded inflate and opened as child extractions
with ``Slice`` (stored) or ``Derived`` (deflated) provenance, so no member is
decompressed until something reads it.

zip64 end records (which torch.save always writes) and zip64 extra fields
(large sizes and offsets) are supported; multi-disk archives are not.
"""

from __future__ import annotations

import logging
import struct
import zlib
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zip.meta import zip64_extra_values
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
DD_SIG = b"PK\x07\x08"
WALK_CHUNK = 1 << 20

log = logging.getLogger(__name__)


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
    size: Optional[int]
    header_offset: int
    data_offset: int = -1  # absolute; -1 until the local header has been read
    truncated: bool = False  # the data ends inside this member
    source: str = "central"  # "local": found by the forward walk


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
    values = zip64_extra_values(extra)
    if values is None:
        raise pparse.UnsupportedFormatException(f"zip64 member {name!r} has no zip64 extra field")
    out = []
    for value in (usize, csize, offset):
        if value == 0xFFFFFFFF:
            if not values:
                raise pparse.UnsupportedFormatException(f"truncated zip64 extra field for {name!r}")
            value = values.pop(0)
        out.append(value)
    return tuple(out)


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


class _Truncated(Exception):
    """The data ends inside a member (internal to the walk).

    ``safe`` is how many bytes of the member are certainly data (``None``: all
    that are available); a stored member stops before a descriptor candidate
    that cannot be checked.
    """


    def __init__(self, safe: Optional[int] = None) -> None:
        super().__init__()
        self.safe = safe


def _read(data: Any, offset: int, n: int, end: Optional[int]) -> bytes:
    if end is not None:
        n = max(0, min(n, end - offset))
    try:
        return bytes(data.open(offset).peek(n)) if n else b""
    except pparse.EndOfDataException:
        return b""


def _available(data: Any, offset: int, end: Optional[int]) -> int:
    """Bytes readable from ``offset`` without reading them (the end, or the data's known length)."""
    if end is not None:
        return max(0, end - offset)
    total = getattr(data, "length", None)
    if total is None:
        known = getattr(data, "known_length", None)
        total = known() if known is not None else offset
    return max(0, total - offset)


def _deflate_end(data: Any, offset: int, end: Optional[int]) -> Tuple[int, int, int]:
    """Inflate (discarding output) to the end of a raw deflate stream: ``(comp, size, crc)``."""
    dec = zlib.decompressobj(-zlib.MAX_WBITS)
    pos = offset
    size = crc = 0
    pending = b""
    while not dec.eof:
        if pending:
            chunk = pending
        else:
            chunk = _read(data, pos, WALK_CHUNK, end)
            if not chunk:
                raise _Truncated()
            pos += len(chunk)
        try:
            out = dec.decompress(chunk, WALK_CHUNK)
        except zlib.error as e:
            raise pparse.UnsupportedFormatException(f"corrupt deflate data in zip member at {offset} ({e})") from None
        pending = dec.unconsumed_tail
        size += len(out)
        crc = zlib.crc32(out, crc)
    return pos - len(dec.unused_data) - offset, size, crc


def _stored_end(data: Any, offset: int, end: Optional[int], zip64: bool) -> Tuple[int, int, int]:
    """Find a stored member's end: the first descriptor matching the data before it."""
    desc_len, fmt = (24, "<IQQ") if zip64 else (16, "<III")
    crc = 0  # CRC-32 of data[offset:base]
    base = offset
    while True:
        buf = _read(data, base, WALK_CHUNK + desc_len, end)
        if len(buf) < 4:
            raise _Truncated(base - offset + _data_before_partial_sig(buf))
        limit = min(len(buf), WALK_CHUNK)  # candidates starting in this chunk
        p = buf.find(DD_SIG, 0, limit + 3)
        while 0 <= p < limit:
            if len(buf) - p < desc_len:
                raise _Truncated(base + p - offset)
            dcrc, comp, size = struct.unpack_from(fmt, buf, p + 4)
            total = base + p - offset
            if comp == total and size == total and zlib.crc32(buf[:p], crc) & 0xFFFFFFFF == dcrc:
                return total, total, dcrc
            p = buf.find(DD_SIG, p + 1, limit + 3)
        if len(buf) <= limit:
            raise _Truncated(base - offset + _data_before_partial_sig(buf))  # no descriptor before the end
        crc = zlib.crc32(buf[:limit], crc)
        base += limit


def _data_before_partial_sig(buf: bytes) -> int:
    """``len(buf)`` minus a trailing part of a descriptor signature (it may not be data)."""
    for k in (3, 2, 1):
        if len(buf) >= k and DD_SIG.startswith(buf[-k:]):
            return len(buf) - k
    return len(buf)


def _descriptor_len(data: Any, offset: int, end: Optional[int], zip64: bool) -> int:
    """Length of the data descriptor at ``offset`` (with or without its signature)."""
    body = 20 if zip64 else 12
    return body + 4 if _read(data, offset, 4, end) == DD_SIG else body


def walk_local_headers(data: Any, first: int, end: Optional[int], known: Dict[int, Member]) -> List[Member]:
    """List members by walking local file headers forward from ``first``.

    Args:
        data: The archive's ``Data``.
        first: Absolute offset of the first local header.
        end: Absolute end of the archive window, or ``None`` if unknown.
        known: Central directory members by absolute header offset (may be
            empty); used only for the sizes of members whose local header has none.

    Returns:
        The members found, in file order. The walk stops at the first record
        that is not a local header (the central directory, or garbage) or at
        the end of the data; a member cut off by the end is ``truncated``.
    """
    members: List[Member] = []
    pos = first
    while True:
        head = _read(data, pos, 30, end)
        if head[:4] != LFH_SIG or len(head) < 30:
            break
        (flags, method, crc, csize, usize, nlen, xlen) = struct.unpack_from("<6xHH4xIIIHH", head, 0)
        meta = _read(data, pos + 30, nlen + xlen, end)
        if len(meta) < nlen + xlen:
            break  # cut inside the header: nothing of this member is readable
        name = meta[:nlen].decode("utf-8" if flags & 0x800 else "cp437", errors="replace")
        extra = zip64_extra_values(meta[nlen:])
        zip64 = extra is not None  # a zip64 entry's descriptor has 8-byte sizes
        values = list(extra or [])
        if usize == 0xFFFFFFFF and values:
            usize = values.pop(0)
        if csize == 0xFFFFFFFF and values:
            csize = values.pop(0)
        data_off = pos + 30 + nlen + xlen
        member = Member(len(members), name, method, flags, crc, csize, usize, pos, data_off, False, "local")
        cd = known.get(pos)
        if flags & 0x08 and cd is not None:
            member = member._replace(crc32=cd.crc32, comp_size=cd.comp_size, size=cd.size)
        elif flags & 0x08 and not (csize and usize):
            try:
                if method == 8:
                    comp, size, dcrc = _deflate_end(data, data_off, end)
                elif method == 0:
                    comp, size, dcrc = _stored_end(data, data_off, end, zip64)
                else:
                    log.warning("zip member %r: method %d with a data descriptor; cannot find its end", name, method)
                    break
            except _Truncated as cut:
                avail = _available(data, data_off, end) if cut.safe is None else cut.safe
                members.append(member._replace(comp_size=avail, size=None, truncated=True))
                break
            member = member._replace(crc32=dcrc, comp_size=comp, size=size)
        nxt = data_off + member.comp_size
        avail = _available(data, data_off, end)
        if member.comp_size > avail or (member.comp_size and not _read(data, nxt - 1, 1, end)):
            # Cut inside the data: keep what is there (the full size stays as recorded).
            members.append(member._replace(comp_size=min(avail, member.comp_size), truncated=True))
            break
        if flags & 0x08:
            nxt += _descriptor_len(data, nxt, end, zip64)
        members.append(member)
        pos = nxt
    return members


def local_header_names(head: bytes) -> List[str]:
    """Member names from the local headers at the start of ``head`` (as far as sizes allow)."""
    from thirdparty.pparse.lib.data import BytesIoData

    import io

    try:
        return [m.name for m in walk_local_headers(BytesIoData(io.BytesIO(head)), 0, len(head), {})]
    except (pparse.UnsupportedFormatException, struct.error):
        return []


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
        """``(data, start, size)``; ``size`` is ``None`` while the archive's length is pending."""
        reader = extraction.open()
        start = reader.start() if isinstance(reader, pparse.Range) else reader.tell()
        if isinstance(reader, pparse.Range):
            size = reader.final_length()
        else:
            total = extraction.data().length
            size = None if total is None else total - start
        return extraction.data(), start, size


    def _central(self, data: Any, start: int, size: Optional[int]) -> Optional[List[Member]]:
        """Central directory members (absolute header offsets), or ``None`` if not reachable."""
        if size is None:
            return None
        tail_len = min(size, EOCD_MIN + MAX_COMMENT)
        try:
            tail = data.open(start + size - tail_len).peek(tail_len)
            found = _cd_bytes(size, tail, lambda off, n: data.open(start + off).peek(n))
            if found is None:
                return None
            cd, concat, count = found
            return [m._replace(header_offset=m.header_offset + start + concat) for m in parse_central_directory(cd, count)]
        except (pparse.UnsupportedFormatException, pparse.EndOfDataException, struct.error) as e:
            log.warning("zip central directory unusable (%s); using the local headers only", e)
            return None


    def _first_header(self, data: Any, start: int, end: Optional[int], central: Optional[List[Member]]) -> Optional[int]:
        """The first local header: at the start, else where the central directory says, else the first found."""
        if _read(data, start, 4, end) == LFH_SIG:
            return start
        if central:
            return min(m.header_offset for m in central)
        pos = start
        while True:  # data before the archive (e.g. a zip appended to another file)
            buf = _read(data, pos, WALK_CHUNK + 3, end)
            if len(buf) < 4:
                return None
            i = buf.find(LFH_SIG)
            if i >= 0:
                return pos + i
            pos += len(buf) - 3


    def members(self, extraction: pparse.Extraction) -> List[Member]:
        """List members by the forward walk, cross-checked with the central directory when present.

        Raises:
            UnsupportedFormatException: If neither a local header nor a central
                directory is found.
        """
        data, start, size = self._window(extraction)
        end = None if size is None else start + size
        central = self._central(data, start, size)
        first = self._first_header(data, start, end, central)
        known = {m.header_offset: m for m in central or []}
        walked = walk_local_headers(data, first, end, known) if first is not None else []
        if not walked and not central:
            head = _read(data, start if first is None else first, 30, end)
            if (first is not None and len(head) < 30) or (first is None and LFH_SIG.startswith(head) and len(head) < 4):
                raise pparse.EndOfDataException("zip local header cut short", offset=start, needed=30, available=len(head))
            raise pparse.UnsupportedFormatException("no zip local header or central directory found")
        if central is not None:
            seen = {m.header_offset: m for m in walked}
            for m in central:
                w = seen.get(m.header_offset)
                if w is None:
                    log.warning("zip member %r is in the central directory but not reached by the local headers", m.name)
                    walked.append(m)
                elif (w.name, w.method, w.comp_size, w.size) != (m.name, m.method, m.comp_size, m.size) and not w.truncated:
                    log.warning("zip member %r: local header and central directory disagree", m.name)
            extra = [m.name for m in walked if m.source == "local" and m.header_offset not in known]
            if extra:
                log.warning("zip members not in the central directory: %s", ", ".join(extra[:10]))
        return [m._replace(index=i) for i, m in enumerate(walked)]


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
        if member.data_offset >= 0:
            return member.data_offset
        data = extraction.data()
        header = data.open(member.header_offset).peek(30)
        if header[:4] != LFH_SIG:
            raise pparse.UnsupportedFormatException(f"bad local header for {member.name!r}")
        nlen, xlen = struct.unpack_from("<HH", header, 26)
        return member.header_offset + 30 + nlen + xlen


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
            size = member.comp_size if member.truncated else member.size
            return pparse.container.sample_reader(entry.name, entry.path, reader, size, head, tail, MODULE)
        if member.method == 8:
            if not member.truncated and member.size is not None and member.size <= TAIL_INFLATE_MAX:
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
        if member.size is not None and member.size > max_bytes:
            raise ValueError(f"{entry.path} is {member.size} bytes (> {max_bytes})")
        child = self._make(extraction, entry, link=False)
        reader = child.open()
        want = max_bytes if member.size is None else member.size
        pparse.memory.admit(want, "read entry")
        if not member.truncated:
            return reader.peek(want)
        try:
            return reader.peek(want)
        except pparse.EndOfDataException:
            return reader.peek(reader.known_left())  # a truncated member: what could be decoded


    def _make(self, extraction: pparse.Extraction, entry: EntryDesc, link: bool) -> pparse.BytesExtraction:
        member: Member = entry.key
        data, _start, _size = self._window(extraction)
        offset = self._data_offset(extraction, member)
        if member.method == 0:
            if member.truncated and member.size is not None:
                length = member.size  # reads past the cut are short, as for any data that ends early
            else:
                length = member.comp_size
            reader = pparse.Range(data.open(offset), length)
            provenance: pparse.Provenance = pparse.Slice(extraction, offset, length)
        elif member.method == 8:
            recipe = pparse.provenance.RECIPE_ZIP_INFLATE
            if member.truncated:
                # The rest of the stream is missing: decode what is there, length pending.
                derived = pparse.DerivedData(data, recipe, offset, member.comp_size, None)
                reader = pparse.Range.open_ended(derived.open())
            else:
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
