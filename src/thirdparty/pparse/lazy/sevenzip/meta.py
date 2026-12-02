"""7z format helpers (PLAN-7z §3): signature header, NUMBER, the header grammar, coder table.

Written from 7-Zip's ``7zFormat.txt``. ``parse_header`` turns a plain ``kHeader`` into plain
Python values; folders keep their bind pairs, so a reader follows the graph rather than
assuming a coder order.
"""

from __future__ import annotations

import lzma
import struct
import zlib
from typing import Any, Dict, List, Optional, Tuple

import thirdparty.pparse.lib as pparse

SIGNATURE = b"7z\xbc\xaf\x27\x1c"
SIGNATURE_LEN = 32
FILETIME_EPOCH = 11644473600  # seconds between 1601-01-01 and 1970-01-01

K_END, K_HEADER, K_ARCHIVE_PROPERTIES, K_ADDITIONAL_STREAMS_INFO, K_MAIN_STREAMS_INFO = 0x00, 0x01, 0x02, 0x03, 0x04
K_FILES_INFO, K_PACK_INFO, K_UNPACK_INFO, K_SUBSTREAMS_INFO, K_SIZE, K_CRC = 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A
K_FOLDER, K_CODERS_UNPACK_SIZE, K_NUM_UNPACK_STREAM = 0x0B, 0x0C, 0x0D
K_EMPTY_STREAM, K_EMPTY_FILE, K_ANTI, K_NAMES, K_CTIME, K_ATIME, K_MTIME = 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13, 0x14
K_ATTRIBUTES, K_COMMENT, K_ENCODED_HEADER, K_START_POS, K_DUMMY = 0x15, 0x16, 0x17, 0x18, 0x19

# method id -> (name, engine). "unsupported": no stdlib engine; never guessed (PLAN-7z §2).
CODERS: Dict[bytes, Tuple[str, str]] = {
    b"\x00": ("Copy", "stored"),
    b"\x03": ("Delta", "lzma"),
    b"\x03\x03\x01\x03": ("BCJ-x86", "lzma"),
    b"\x03\x03\x02\x05": ("BCJ-PowerPC", "lzma"),
    b"\x03\x03\x04\x01": ("BCJ-IA64", "lzma"),
    b"\x03\x03\x05\x01": ("BCJ-ARM", "lzma"),
    b"\x03\x03\x07\x01": ("BCJ-ARMThumb", "lzma"),
    b"\x03\x03\x08\x05": ("BCJ-SPARC", "lzma"),
    b"\x0a": ("BCJ-ARM64", "lzma"),
    b"\x03\x01\x01": ("LZMA", "lzma"),
    b"\x21": ("LZMA2", "lzma"),
    b"\x04\x01\x08": ("Deflate", "deflate-raw"),
    b"\x04\x02\x02": ("BZip2", "bzip2"),
    b"\x03\x03\x01\x1b": ("BCJ2", "unsupported"),
    b"\x03\x04\x01": ("PPMd", "unsupported"),
    b"\x04\x01\x09": ("Deflate64", "unsupported"),
    b"\x06\xf1\x07\x01": ("7zAES", "unsupported"),
}


class _Reader:
    """A cursor over header bytes; running out raises ``UnsupportedFormatException`` (the header is complete)."""


    def __init__(self, buf: bytes) -> None:
        self.buf, self.pos = buf, 0


    def byte(self) -> int:
        if self.pos >= len(self.buf):
            raise pparse.UnsupportedFormatException("7z header ends inside a structure")
        self.pos += 1
        return self.buf[self.pos - 1]


    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.buf):
            raise pparse.UnsupportedFormatException("7z header ends inside a structure")
        self.pos += n
        return self.buf[self.pos - n : self.pos]


    def number(self) -> int:
        """7z ``NUMBER``: leading 1-bits of the first byte count the extra little-endian bytes."""
        first = self.byte()
        mask, extra = 0x80, 0
        while extra < 8 and first & mask:
            extra += 1
            mask >>= 1
        value = int.from_bytes(self.take(extra), "little")
        return value + (((first & (mask - 1)) if extra < 8 else 0) << (8 * extra))


    def bits(self, n: int) -> List[bool]:
        raw = self.take((n + 7) // 8)
        return [bool(raw[i // 8] & (0x80 >> (i % 8))) for i in range(n)]


    def defined(self, n: int) -> List[bool]:
        """``AllAreDefined`` byte, then a bit vector when not all are."""
        return [True] * n if self.byte() else self.bits(n)


    def digests(self, n: int) -> List[Optional[int]]:
        flags = self.defined(n)
        return [struct.unpack("<I", self.take(4))[0] if f else None for f in flags]


def parse_signature(block: bytes) -> Dict[str, Any]:
    """Validate the 32-byte signature header; return the next-header location."""
    if block[:6] != SIGNATURE:
        raise pparse.UnsupportedFormatException(f"bad 7z signature {bytes(block[:6])!r}")
    major, minor = block[6], block[7]
    if major != 0:
        raise pparse.UnsupportedFormatException(f"unsupported 7z version {major}.{minor}")
    start_crc, offset, size, crc = struct.unpack_from("<IQQI", block, 8)
    return {
        "version": f"{major}.{minor}",
        "start_crc_ok": start_crc == zlib.crc32(block[12:32]) & 0xFFFFFFFF,
        "next_header": {"offset": offset, "size": size, "crc": crc},
    }


def _coder(r: _Reader) -> Dict[str, Any]:
    flags = r.byte()
    if flags & 0x80:
        raise pparse.UnsupportedFormatException("7z coder with alternative methods is not supported")
    method = bytes(r.take(flags & 0x0F))
    n_in, n_out = (r.number(), r.number()) if flags & 0x10 else (1, 1)
    props = bytes(r.take(r.number())) if flags & 0x20 else b""
    name, engine = CODERS.get(method, (f"unknown-{method.hex()}", "unsupported"))
    return {"id": method.hex(), "name": name, "engine": engine, "props": props, "in": n_in, "out": n_out}


def _folder(r: _Reader) -> Dict[str, Any]:
    coders = [_coder(r) for _ in range(r.number())]
    total_in, total_out = sum(c["in"] for c in coders), sum(c["out"] for c in coders)
    pairs = [(r.number(), r.number()) for _ in range(total_out - 1)]  # (in index, out index)
    n_packed = total_in - len(pairs)
    if n_packed == 1:
        bound = {i for i, _ in pairs}
        packed = [i for i in range(total_in) if i not in bound]
        if len(packed) != 1:
            raise pparse.UnsupportedFormatException("7z folder bind pairs leave no single packed input")
    elif n_packed < 1:
        raise pparse.UnsupportedFormatException("7z folder has more bind pairs than inputs")
    else:
        packed = [r.number() for _ in range(n_packed)]
    return {"coders": coders, "bind_pairs": pairs, "packed": packed, "unpack_sizes": [], "crc": None}


def main_out_stream(folder: Dict[str, Any]) -> int:
    """Index of the folder's final output: the out stream no bind pair consumes."""
    bound = {o for _, o in folder["bind_pairs"]}
    outs = [i for i in range(sum(c["out"] for c in folder["coders"])) if i not in bound]
    if len(outs) != 1:
        raise pparse.UnsupportedFormatException("7z folder has no single final output")
    return outs[0]


def _streams_info(r: _Reader) -> Dict[str, Any]:
    info: Dict[str, Any] = {"pack_pos": 0, "pack_sizes": [], "pack_crcs": [], "folders": [], "substreams": None}
    while True:
        prop = r.byte()
        if prop == K_END:
            break
        if prop == K_PACK_INFO:
            info["pack_pos"] = r.number()
            count = r.number()
            info["pack_sizes"], info["pack_crcs"] = [], [None] * count
            while True:
                p = r.byte()
                if p == K_END:
                    break
                if p == K_SIZE:
                    info["pack_sizes"] = [r.number() for _ in range(count)]
                elif p == K_CRC:
                    info["pack_crcs"] = r.digests(count)
                else:
                    raise pparse.UnsupportedFormatException(f"unexpected 7z PackInfo property {p:#x}")
        elif prop == K_UNPACK_INFO:
            if r.byte() != K_FOLDER:
                raise pparse.UnsupportedFormatException("7z UnpackInfo without Folder")
            count = r.number()
            if r.byte():
                raise pparse.UnsupportedFormatException("external 7z folder data is not supported")
            folders = [_folder(r) for _ in range(count)]
            while True:
                p = r.byte()
                if p == K_END:
                    break
                if p == K_CODERS_UNPACK_SIZE:
                    for f in folders:
                        f["unpack_sizes"] = [r.number() for _ in range(sum(c["out"] for c in f["coders"]))]
                elif p == K_CRC:
                    for f, crc in zip(folders, r.digests(count)):
                        f["crc"] = crc
                else:
                    raise pparse.UnsupportedFormatException(f"unexpected 7z UnpackInfo property {p:#x}")
            for f in folders:
                if len(f["unpack_sizes"]) != sum(c["out"] for c in f["coders"]):
                    raise pparse.UnsupportedFormatException("7z folder without its unpack sizes")
            info["folders"] = folders
        elif prop == K_SUBSTREAMS_INFO:
            info["substreams"] = _substreams(r, info["folders"])
        else:
            raise pparse.UnsupportedFormatException(f"unexpected 7z StreamsInfo property {prop:#x}")
    if sum(len(f["packed"]) for f in info["folders"]) > len(info["pack_sizes"]):
        raise pparse.UnsupportedFormatException("7z folders use more packed streams than PackInfo sizes")
    return info


def _substreams(r: _Reader, folders: List[Dict[str, Any]]) -> Dict[str, Any]:
    counts = [1] * len(folders)
    sizes: List[List[int]] = [[] for _ in folders]
    crcs: Optional[List[Optional[int]]] = None
    prop = r.byte()
    if prop == K_NUM_UNPACK_STREAM:
        counts = [r.number() for _ in folders]
        prop = r.byte()
    if prop == K_SIZE:
        for i, f in enumerate(folders):
            if counts[i]:
                known = [r.number() for _ in range(counts[i] - 1)]
                sizes[i] = known + [f["unpack_sizes"][main_out_stream(f)] - sum(known)]
        prop = r.byte()
    else:
        for i, f in enumerate(folders):
            if counts[i] == 1:
                sizes[i] = [f["unpack_sizes"][main_out_stream(f)]]
    # Streams of a folder with one substream and a folder CRC take that CRC; the rest are listed.
    listed = sum(c for c, f in zip(counts, folders) if not (c == 1 and f["crc"] is not None))
    while prop != K_END:
        if prop == K_CRC:
            crcs = r.digests(listed)
        else:
            raise pparse.UnsupportedFormatException(f"unexpected 7z SubStreamsInfo property {prop:#x}")
        prop = r.byte()
    out: List[Optional[int]] = []
    it = iter(crcs or [None] * listed)
    for c, f in zip(counts, folders):
        if c == 1 and f["crc"] is not None:
            out.append(f["crc"])
        else:
            out.extend(next(it) for _ in range(c))
    for c, s in zip(counts, sizes):
        if len(s) != c or any(n < 0 for n in s):
            raise pparse.UnsupportedFormatException("7z SubStreamsInfo sizes do not match the stream counts")
    return {"counts": counts, "sizes": sizes, "crcs": out}


def _filetime(value: int) -> float:
    return value / 1e7 - FILETIME_EPOCH


def _files_info(r: _Reader) -> List[Dict[str, Any]]:
    n = r.number()
    files = [
        {"name": "", "empty_stream": False, "empty_file": False, "anti": False, "mtime": None, "ctime": None,
         "atime": None, "attributes": None, "mode": None, "start_pos": None}
        for _ in range(n)
    ]
    empty_idx: List[int] = []
    while True:
        prop = r.byte()
        if prop == K_END:
            break
        size = r.number()
        body = _Reader(bytes(r.take(size)))
        if prop == K_EMPTY_STREAM:
            for f, flag in zip(files, body.bits(n)):
                f["empty_stream"] = flag
            empty_idx = [i for i, f in enumerate(files) if f["empty_stream"]]
        elif prop in (K_EMPTY_FILE, K_ANTI):
            key = "empty_file" if prop == K_EMPTY_FILE else "anti"
            for i, flag in zip(empty_idx, body.bits(len(empty_idx))):
                files[i][key] = flag
        elif prop == K_NAMES:
            if body.byte():
                raise pparse.UnsupportedFormatException("external 7z names are not supported")
            raw = body.buf[body.pos :]
            names = raw.decode("utf-16-le", "replace").split("\0")
            for f, name in zip(files, names[:n]):
                f["name"] = name
        elif prop in (K_CTIME, K_ATIME, K_MTIME):
            flags = body.defined(n)
            if body.byte():
                raise pparse.UnsupportedFormatException("external 7z times are not supported")
            key = {K_CTIME: "ctime", K_ATIME: "atime", K_MTIME: "mtime"}[prop]
            for f, d in zip(files, flags):
                if d:
                    f[key] = _filetime(struct.unpack("<Q", body.take(8))[0])
        elif prop == K_ATTRIBUTES:
            flags = body.defined(n)
            if body.byte():
                raise pparse.UnsupportedFormatException("external 7z attributes are not supported")
            for f, d in zip(files, flags):
                if d:
                    attr = struct.unpack("<I", body.take(4))[0]
                    f["attributes"] = attr
                    f["mode"] = attr >> 16 if attr & 0x8000 else None  # Unix mode in the high bits
        elif prop == K_START_POS:
            flags = body.defined(n)
            body.byte()
            for f, d in zip(files, flags):
                if d:
                    f["start_pos"] = struct.unpack("<Q", body.take(8))[0]
        # kDummy, kComment and unknown properties are skipped by their size
    return files


def parse_header(buf: bytes) -> Dict[str, Any]:
    """Parse a plain ``kHeader`` (``buf`` starts at ``0x01``): ``{"streams": ..., "files": [...]}``.

    Raises:
        UnsupportedFormatException: On a malformed header or an ``EncodedHeader`` (``K_ENCODED_HEADER``).
    """
    r = _Reader(buf)
    first = r.byte()
    if first == K_ENCODED_HEADER:
        raise pparse.UnsupportedFormatException("7z EncodedHeader is not supported yet")
    if first != K_HEADER:
        raise pparse.UnsupportedFormatException(f"7z next header starts with {first:#x}")
    streams: Optional[Dict[str, Any]] = None
    files: List[Dict[str, Any]] = []
    while True:
        prop = r.byte()
        if prop == K_END:
            break
        if prop == K_ARCHIVE_PROPERTIES:
            while r.byte() != K_END:
                r.take(r.number())
        elif prop == K_ADDITIONAL_STREAMS_INFO:
            _streams_info(r)
        elif prop == K_MAIN_STREAMS_INFO:
            streams = _streams_info(r)
        elif prop == K_FILES_INFO:
            files = _files_info(r)
        else:
            raise pparse.UnsupportedFormatException(f"unexpected 7z header property {prop:#x}")
    return {"streams": streams, "files": files}


# ----- folder decoding (phase 2) -----

# 7z coder name -> lzma filter constant name, for filters ahead of an LZMA coder.
_FILTER_CONST = {
    "Delta": "FILTER_DELTA",
    "BCJ-x86": "FILTER_X86",
    "BCJ-PowerPC": "FILTER_POWERPC",
    "BCJ-IA64": "FILTER_IA64",
    "BCJ-ARM": "FILTER_ARM",
    "BCJ-ARMThumb": "FILTER_ARMTHUMB",
    "BCJ-SPARC": "FILTER_SPARC",
    "BCJ-ARM64": "FILTER_ARM64",
}


def coder_chain(folder: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The folder's coders from its final output back to its packed stream (one input each).

    Raises:
        UnsupportedFormatException: If a coder has several inputs or outputs (e.g. BCJ2), or
            the bind pairs do not form a single chain.
    """
    coders = folder["coders"]
    if any(c["in"] != 1 or c["out"] != 1 for c in coders) or len(folder["packed"]) != 1:
        raise pparse.UnsupportedFormatException("multi-stream coder graph")
    feeds = {i: o for i, o in folder["bind_pairs"]}  # coder (in index) <- coder (out index)
    chain, i, seen = [], main_out_stream(folder), set()
    while True:
        if i in seen or i >= len(coders):
            raise pparse.UnsupportedFormatException("7z folder bind pairs do not form a chain")
        seen.add(i)
        chain.append(coders[i])
        if i not in feeds:
            if folder["packed"][0] != i:
                raise pparse.UnsupportedFormatException("7z folder chain does not end at its packed stream")
            break
        i = feeds[i]
    if len(chain) != len(coders):
        raise pparse.UnsupportedFormatException("7z folder has coders outside its chain")
    return chain


def folder_params(folder: Dict[str, Any]) -> Dict[str, Any]:
    """The ``7z-folder`` codec parameters of a folder: ``{"chain": [{name, props}], "size": n}``.

    ``chain`` runs from the final output to the packed stream (``lzma``'s filter order).

    Raises:
        UnsupportedFormatException: With the reason, for a folder this codec cannot decode:
            a coder without an engine, a multi-stream graph, a filter this Python's
            ``lzma`` lacks, a filter before Deflate/BZip2, or a BCJ filter before LZMA1
            (deferred: PLAN-7z-bcj-lzma1.md).
    """
    bad = [c["name"] for c in folder["coders"] if c["engine"] == "unsupported"]
    if bad:
        raise pparse.UnsupportedFormatException(", ".join(bad))
    chain = coder_chain(folder)
    last, filters = chain[-1], chain[:-1]
    if filters and last["name"] not in ("LZMA", "LZMA2"):
        raise pparse.UnsupportedFormatException(f"filter before {last['name']}")
    for f in filters:
        const = _FILTER_CONST.get(f["name"])
        if const is None:
            raise pparse.UnsupportedFormatException(f"{f['name']} as a filter")
        if not hasattr(lzma, const):
            raise pparse.UnsupportedFormatException(f"{f['name']} (not in this Python's lzma)")
        if last["name"] == "LZMA" and f["name"] != "Delta":
            raise pparse.UnsupportedFormatException("BCJ before LZMA1")
    size = folder["unpack_sizes"][main_out_stream(folder)]
    return {"chain": [{"name": c["name"], "props": c["props"].hex()} for c in chain], "size": size}


def lzma_filters(chain: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``lzma`` ``FORMAT_RAW`` filter specs for a ``folder_params`` chain ending in LZMA or LZMA2."""
    out: List[Dict[str, Any]] = []
    for c in chain:
        props = bytes.fromhex(c["props"])
        if c["name"] == "LZMA":
            if len(props) < 5 or props[0] >= 9 * 5 * 5:
                raise pparse.UnsupportedFormatException("bad 7z LZMA properties")
            d = props[0]
            out.append({"id": lzma.FILTER_LZMA1, "dict_size": struct.unpack("<I", props[1:5])[0],
                        "lc": d % 9, "lp": (d // 9) % 5, "pb": d // 45})
        elif c["name"] == "LZMA2":
            if len(props) < 1 or props[0] > 40:
                raise pparse.UnsupportedFormatException("bad 7z LZMA2 properties")
            b = props[0]
            out.append({"id": lzma.FILTER_LZMA2, "dict_size": 0xFFFFFFFF if b == 40 else (2 | (b & 1)) << (b // 2 + 11)})
        elif c["name"] == "Delta":
            out.append({"id": lzma.FILTER_DELTA, "dist": (props[0] + 1) if props else 1})
        else:
            out.append({"id": getattr(lzma, _FILTER_CONST[c["name"]])})
    return out


def parse_encoded_header(buf: bytes) -> Dict[str, Any]:
    """The StreamsInfo of a ``kEncodedHeader`` (``buf`` starts at ``0x17``): the folder holding the real header."""
    r = _Reader(buf)
    if r.byte() != K_ENCODED_HEADER:
        raise pparse.UnsupportedFormatException("not a 7z EncodedHeader")
    info = _streams_info(r)
    if len(info["folders"]) != 1:
        raise pparse.UnsupportedFormatException("7z EncodedHeader with other than one folder")
    return info


# ----- headerless recovery (PLAN-7z §8) -----

RECOVER_MIN = 4096  # output a candidate must produce, without error, to be accepted
RECOVER_SIZE = 1 << 62  # "no unpack size": the decode ends where the data does
RECOVER_DICT_MAX = 64 << 20


def _lzma2_dict_byte(dict_size: int) -> int:
    """The smallest LZMA2 dictionary-size byte whose size is at least ``dict_size``."""
    for b in range(41):
        if lzma2_dict_size(b) >= dict_size:
            return b
    return 40


def lzma2_dict_size(prop: int) -> int:
    return 0xFFFFFFFF if prop == 40 else (2 | (prop & 1)) << (prop // 2 + 11)


def recover_params(head: bytes, dict_max: int = RECOVER_DICT_MAX) -> Optional[Dict[str, Any]]:
    """Guess how a cut archive's packed data starts, from its first bytes (``None``: nothing usable).

    Tries, in order, LZMA2 (its chunk headers check themselves), LZMA1 with 7-Zip's defaults
    (lc=3, lp=0, pb=2; a valid stream starts with a zero byte), then Copy. The first candidate
    that decodes at least ``RECOVER_MIN`` bytes of the head without error wins. The result is
    a heuristic and is labelled so (``recovery`` key).

    Returns:
        ``7z-folder`` params (``chain``, ``size``) plus ``recovery`` (the method), or ``None``
        when ``head`` is shorter than ``RECOVER_MIN``.
    """
    if len(head) < RECOVER_MIN:
        return None
    pparse.memory.admit(dict_max, "7z recovery")
    candidates = [
        ("LZMA2", [{"name": "LZMA2", "props": bytes([_lzma2_dict_byte(dict_max)]).hex()}]),
    ]
    if head[0] == 0:
        props = bytes([0x5D]) + struct.pack("<I", dict_max)
        candidates.append(("LZMA1", [{"name": "LZMA", "props": props.hex()}]))
    for method, chain in candidates:
        try:
            dec = lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=lzma_filters(chain))
            out = dec.decompress(head, RECOVER_MIN * 4)
        except (lzma.LZMAError, pparse.UnsupportedFormatException):
            continue
        if len(out) >= RECOVER_MIN:
            return {"chain": chain, "size": RECOVER_SIZE, "recovery": method}
    return {"chain": [{"name": "Copy", "props": ""}], "size": RECOVER_SIZE, "recovery": "Copy"}
