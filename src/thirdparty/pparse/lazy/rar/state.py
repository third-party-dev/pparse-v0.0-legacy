"""RAR parser states (TASK-1 plan §5.1).

The root finds the signature, then walks blocks forward: main, end and unknown blocks are
handled in place, every file or service block becomes an entry child (``File``, then
``Data``). Member data is never read: ``Data`` links the data area as a child extraction and
steps over it. Both generations share the states; ``meta`` holds the two layouts.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.rar import meta
from thirdparty.pparse.lib.derive import SourceWindow

log = logging.getLogger(__name__)

DECODERS = {"rar5": 5, "rar3": 3}  # run codec -> rar-run version


class RarParsingState(pparse.State):
    """Base class of rar parser states."""


class RarParsingComplete(RarParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


def _root_defaults(value: Dict[str, Any]) -> None:
    value.setdefault("format", None)
    value.setdefault("sfx_offset", 0)
    value.setdefault("main", None)
    value.setdefault("headers_encrypted", False)
    value.setdefault("entries", [])
    value.setdefault("other_blocks", [])
    value.setdefault("end", None)
    value.setdefault("runs", [])
    value.setdefault("truncated", False)


def read_block(ctx: Any, generation: int, what: str) -> Tuple[bytes, int, Dict[str, Any]]:
    """Peek one whole block header at the current position and decode it.

    Returns ``(header bytes, header length, fields)``. Nothing is consumed. Raises
    ``EndOfDataException`` when the header is not all there, ``UnsupportedFormatException``
    for a bad size or CRC.
    """
    at = ctx.tell()
    if generation == 5:
        head = bytes(ctx.peek(7))
        frame = meta.frame5(head)
        if frame is None:
            raise ctx.not_enough(7, len(head), what)
        _crc, size, prefix = frame
        block = bytes(ctx.peek_exact(prefix + size, what))
        if not meta.crc5_ok(block):
            raise meta.bad("bad rar5 header crc", at)
        return block, prefix + size, meta.parse5(block[prefix:], at + prefix)
    head = bytes(ctx.peek(meta.FRAME4))
    frame4 = meta.frame4(head)
    if frame4 is None:
        raise ctx.not_enough(meta.FRAME4, len(head), what)
    _crc, kind, _flags, size = frame4
    block = bytes(ctx.peek_exact(size, what))
    if kind in (meta.MAIN4, meta.FILE4, meta.NEWSUB4, meta.END4) and not meta.crc4_ok(block):
        raise meta.bad("bad rar4 header crc", at)
    return block, size, meta.parse4(block, at)


_RECOVER_STEP = 4 << 20
_RECOVER_HEADER = 1 << 16  # longest header a recovery candidate may have
# A cheap first test for "a file, service or end header could start here"; the CRC decides.
_CANDIDATE5 = re.compile(rb"(?s)(?=.{4}(?:[\x00-\x7f]|[\x80-\xff][\x00-\x7f]|[\x80-\xff]{2}[\x00-\x7f])[\x02\x03\x05])")
_CANDIDATE4 = re.compile(rb"(?s)(?=..[\x74\x7a\x7b]..)")
_UNP_VERSIONS4 = (13, 15, 20, 26, 29, 36)


def _block_at(buf: bytes, pos: int, generation: int) -> Optional[Tuple[int, Dict[str, Any]]]:
    """``(header length, fields)`` of a whole, valid file, service or end header at ``buf[pos]``, else ``None``."""
    try:
        if generation == 5:
            frame = meta.frame5(buf[pos : pos + 7])
            if frame is None:
                return None
            _crc, size, prefix = frame
            block = buf[pos : pos + prefix + size]
            if not 3 <= size <= _RECOVER_HEADER or len(block) < prefix + size or not meta.crc5_ok(block):
                return None
            header = meta.parse5(block[prefix:], pos + prefix)
            return (prefix + size, header) if header["type"] in (meta.FILE5, meta.SERVICE5, meta.END5) else None
        frame4 = meta.frame4(buf[pos : pos + meta.FRAME4])
        if frame4 is None:
            return None
        _crc, kind, _flags, size = frame4
        block = buf[pos : pos + size]
        if kind not in (meta.FILE4, meta.NEWSUB4, meta.END4) or size > _RECOVER_HEADER or len(block) < size:
            return None
        if not meta.crc4_ok(block):
            return None
        header = meta.parse4(block, pos)
        # The RAR4 header CRC has 16 bits only: a file header must also make sense.
        if kind != meta.END4 and (header["version"] not in _UNP_VERSIONS4 or not 0 <= header["method"] <= 5):
            return None
        return size, header
    except (pparse.UnsupportedFormatException, KeyError, IndexError, ValueError):
        return None


def find_next_block(win: SourceWindow, start: int, generation: int, limit: int) -> Tuple[Optional[int], bool]:
    """Search from ``start`` for the next file, service or end header (``recover=True``).

    A candidate counts when its header CRC holds and what follows its data area is a valid
    header too (or the end header itself was found, or the data area runs to the end of what
    is there). Returns ``(offset | None, whether the search ran out of data before ``limit``)``.
    """
    pattern = _CANDIDATE5 if generation == 5 else _CANDIDATE4
    keep = _RECOVER_HEADER + 16
    at = start
    while at - start < limit:
        buf = win.read(at, _RECOVER_STEP + keep)
        last = len(buf) < _RECOVER_STEP + keep
        stop = min(len(buf) if last else _RECOVER_STEP, start + limit - at)
        for m in pattern.finditer(buf, 0, stop):
            found = _block_at(buf, m.start(), generation)
            if found is None:
                continue
            length, header = found
            if header["type"] in (meta.END5, meta.END4):
                return at + m.start(), False
            after = at + m.start() + length + header["data_size"]
            follow = win.read(after, keep)
            if len(follow) < meta.FRAME4 or _block_at(follow, 0, generation) is not None:
                return at + m.start(), False
        if last:
            return None, stop == len(buf)
        at += _RECOVER_STEP
    return None, False


def _recover(ctx: Any, root: Dict[str, Any], win: SourceWindow, at: int, error: Exception) -> None:
    """Move to the next valid header after the damaged one at ``at``, or raise.

    Raises ``EndOfDataException`` while more data may come, else ``error``.
    """
    limit = int(getattr(ctx.parser(), "recover_max", meta.RECOVER_MAX))
    found, ran_out = find_next_block(win, at + 1, root["format"], limit)
    if found is None:
        if ran_out and not win.ends_at(at + 1):
            raise ctx.not_enough(meta.FRAME4, 0, "rar block after a damaged header")
        raise error
    done = root.setdefault("recovered", [])
    if not any(r["offset"] == at for r in done):
        done.append({"offset": at, "skipped": found - at, "reason": str(error)})
        root["run_gap"] = True
    ctx.seek(found)


def _data_present(win: SourceWindow, end: int, size: int) -> bool:
    """Whether a data area of ``size`` bytes ending at ``end`` is all there (its last byte reads)."""
    return size == 0 or bool(win.read(end - 1, 1))


# ----- root -----


def _valid_start(window: bytes, at: int, generation: int) -> bool:
    """Whether the block after a signature candidate looks like a header (or is not all there yet)."""
    try:
        if generation == 5:
            rest = window[at + len(meta.SIG5) :]
            frame = meta.frame5(rest[:7])
            if frame is None:
                return True
            _crc, size, prefix = frame
            return len(rest) < prefix + size or meta.crc5_ok(rest[: prefix + size])
        rest = window[at + len(meta.SIG4) :]
        frame4 = meta.frame4(rest[: meta.FRAME4])
        if frame4 is None:
            return True
        _crc, kind, _flags, size = frame4
        return kind == meta.MAIN4 and (len(rest) < size or meta.crc4_ok(rest[:size]))
    except pparse.UnsupportedFormatException:
        return False


def find_signature(window: bytes) -> Optional[Tuple[int, int]]:
    """``(offset, generation)`` of the first RAR signature in ``window`` that is followed by a plausible block."""
    at = window.find(meta.SIG_COMMON)
    while at >= 0:
        tail = window[at + len(meta.SIG_COMMON) : at + len(meta.SIG_COMMON) + 2]
        generation = 5 if tail == b"\x01\x00" else 4 if tail[:1] == b"\x00" else 0
        if generation and _valid_start(window, at, generation):
            return at, generation
        at = window.find(meta.SIG_COMMON, at + 1)
    return None


class RarParsingSignature(RarParsingState):
    """Find the signature: at the start, or after a self-extractor stub of at most ``max_sfx`` bytes."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        _root_defaults(root)
        limit = int(getattr(ctx.parser(), "max_sfx", meta.MAX_SFX))
        head = bytes(ctx.peek(len(meta.SIG5)))
        if len(head) < len(meta.SIG5) and (meta.SIG5.startswith(head) or len(head) < len(meta.SIG4) and meta.SIG4.startswith(head)):
            raise ctx.not_enough(len(meta.SIG5), len(head), "rar signature")
        found = find_signature(head)
        if found is None:
            pparse.memory.admit(limit, "rar signature search")
            found = find_signature(bytes(ctx.peek(limit + len(meta.SIG5) + 16)))
        if found is None:
            raise meta.bad("no rar signature", node.tell())
        offset, generation = found
        root["format"] = generation
        root["sfx_offset"] = offset
        ctx.skip(offset + len(meta.SIG5 if generation == 5 else meta.SIG4))
        ctx._next_state(RarParsingBlock)
        return pparse.AGAIN


class RarParsingBlock(RarParsingState):
    """One block of the archive: handled here, or handed to an entry child."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        generation = root["format"]
        at = ctx.tell()
        win = SourceWindow(ctx.parser().source())
        root["truncated"] = True  # until this block is seen whole
        try:
            _block, length, header = read_block(ctx, generation, "rar block header")
        except pparse.UnsupportedFormatException as e:
            if not getattr(ctx.parser(), "recover", False):
                raise
            _recover(ctx, root, win, at, e)  # raises unless a later header was found
            return pparse.AGAIN
        kind = header["type"]
        if kind in ((meta.FILE5, meta.SERVICE5) if generation == 5 else (meta.FILE4, meta.NEWSUB4)):
            entry = ctx.parser().new_node(
                node, value={"index": len(root["entries"])}, state=RarParsingFile, queue=True, required=True
            )
            root["entries"].append(entry)
            return pparse.AGAIN
        end = at + length + header["data_size"]
        if not _data_present(win, end, header["data_size"]):
            raise ctx.not_enough(header["data_size"], 0, "rar block data")
        root["truncated"] = False
        if kind == (meta.MAIN5 if generation == 5 else meta.MAIN4):
            main = {
                "offset": at,
                "volume": header["volume"],
                "volume_number": header.get("volume_number", 0),
                "solid": header["solid"],
                "locked": header["locked"],
                "recovery_record": header["recovery_record"],
                "first_volume": header.get("first_volume"),
                "new_naming": header.get("new_naming"),
            }
            if root["main"] is None:
                root["main"] = main
            else:
                root.setdefault("volume_headers", []).append(main)  # a later volume of a joined set
            if header.get("headers_encrypted"):
                root["headers_encrypted"] = True
                raise meta.bad("encrypted rar headers", at)
        elif generation == 5 and kind == meta.CRYPT5:
            root["headers_encrypted"] = True
            crypt = dict(header["encryption"])
            root["header_encryption"] = {k: crypt[k] for k in ("cipher", "kdf_count", "password_check")}
            raise meta.bad("encrypted rar headers", at)
        elif kind == (meta.END5 if generation == 5 else meta.END4):
            root["end"] = {"offset": at, "more_volumes": header["more_volumes"]}
            ctx.seek(end)
            ctx._next_state(RarParsingAfterEnd)
            return pparse.AGAIN
        else:
            root["other_blocks"].append({"offset": at, "type": kind, "flags": header["flags"], "size": end - at})
        ctx.seek(end)
        return pparse.AGAIN


class RarParsingAfterEnd(RarParsingState):
    """After the end header: in a volume set, queue a parse of every later volume; then the archive is done.

    The later volumes are the members of a group extraction (roles ``vol2``, ``vol3``, ...).
    Each is a whole archive and is parsed by its own parser; ``volumes.join`` reads the results.
    """


    def parse_data(self, node: pparse.Node) -> int:
        from thirdparty.pparse.lazy.rar.volumes import member_volumes

        ctx = node.ctx()
        root = node._value
        parser = ctx.parser()
        root["missing_volumes"] = list(getattr(parser, "missing_volumes", []))
        roots = []
        for member in member_volumes(parser.source()):
            existing = member.results().get(parser.id())
            if existing is None:
                existing = type(parser)(member, parser.id()).new_result_root(parent=node)
                ctx.queue(existing, required=True)
            roots.append(existing)
        root["volume_roots"] = roots
        ctx._next_state(RarParsingComplete)
        return pparse.ASCEND  # the queued volumes load first


# ----- entry -----


def _codec(generation: int, version: int) -> str:
    if generation == 5:
        return "rar5" if version == 0 else "rar7" if version == 1 else f"rar5-v{version}"
    return "rar3" if version in (29, 36) else f"rar-{version}"


def _support(codec: str, v: Dict[str, Any]) -> Any:
    """``True`` when the ``rar-run`` codec can decode this file, else ``"unsupported: <reason>"``."""
    if v["encrypted"]:
        return "unsupported: encrypted"
    if codec not in DECODERS:
        return f"unsupported: no decoder for {codec} (unpack version {v['version']})"
    if v["size"] is None:
        return "unsupported: unpacked size not recorded"
    if v["split_after"]:
        return "unsupported: packed data continues in the next volume"
    return True


def _add_to_run(root: Dict[str, Any], v: Dict[str, Any]) -> None:
    """Put a compressed file in its decode run: a solid file continues the run before it.

    A run is decodable as a whole or not at all, so a solid file that cannot be decoded starts
    a run of its own (unsupported, like every solid file after it) and leaves the files before
    it readable.
    """
    runs = root["runs"]
    if v["index"] <= root.get("run_high", -1):
        # The entry is parsed again (it was unloaded): it keeps the place it has.
        for run in runs:
            if v["index"] in run["entries"]:
                v["run"] = run["index"]
                v["offset_in_run"] = run["offsets"][run["entries"].index(v["index"])]
        return
    root["run_high"] = v["index"]
    codec = _codec(root["format"], v["version"])
    support = _support(codec, v)
    last = runs[-1] if runs else None
    if not v["solid"]:
        root.pop("run_gap", None)
    elif root.get("run_gap") and support is True:
        # A header before this file was skipped (recover=True): what this file continues may be lost.
        support = "unsupported: solid file after a skipped header"
    if v["solid"] and last is not None and (support is True or last["supported"] is not True) and last["codec"] == codec:
        run = last
        run["solid"] = True
    else:
        if v["solid"] and last is not None and support is True:
            support = "unsupported: solid file after a file packed with another method version"
        elif v["solid"] and last is None:
            support = "unsupported: solid file with no file before it" if support is True else support
        run = {
            "index": len(runs), "entries": [], "offsets": [], "packed": [], "codec": codec, "solid": bool(v["solid"]),
            "unpacked": 0, "dict_size": 0, "supported": support,
        }  # fmt: skip
        runs.append(run)
    run["dict_size"] = max(run["dict_size"], v["dict_size"] or 0)
    run["packed"] = list(run["packed"]) + [[v["data_offset"], v["packed_size"]]]
    v["run"] = run["index"]
    v["offset_in_run"] = run["unpacked"]
    run["entries"] = list(run["entries"]) + [v["index"]]
    run["offsets"] = list(run["offsets"]) + [run["unpacked"]]
    if run["unpacked"] is not None:
        run["unpacked"] = None if v["size"] is None else run["unpacked"] + v["size"]


def _kind(generation: int, service: bool, header: Dict[str, Any]) -> str:
    if service:
        return "service"
    if header["is_dir"]:
        return "dir"
    redirect = header.get("redirect")
    if redirect is not None:
        return redirect["type"] if redirect["type"] in ("symlink", "hardlink") else "link"
    if generation == 4 and header["host_os"] == "unix" and header["attributes"] & 0xF000 == 0xA000:
        return "symlink"  # the target is the member's data
    return "file"


def final_status(v: Dict[str, Any], run: Optional[Dict[str, Any]] = None) -> str:
    """The status of an entry whose data area is all there (``run``: its decode run, if it has one)."""
    if v["kind"] == "dir":
        return "dir"
    if v["encrypted"]:
        return "encrypted"
    if v["method"] != 0:
        if run is None or run["supported"] is not True:
            return "unsupported"
        return "empty" if v["size"] == 0 else "ok"
    if v["split_before"] or v["split_after"]:
        return "split"  # one piece of a file split over volumes
    return "empty" if v["size"] == 0 else "ok"


class RarParsingFile(RarParsingState):
    """A file or service header: every field, and the extra area."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = ctx.parent()._value
        generation = root["format"]
        at = node.tell()
        _block, length, header = read_block(ctx, generation, "rar file header")
        ctx.skip(length)
        service = header["type"] in (meta.SERVICE5, meta.NEWSUB4)
        encryption = header["encryption"]
        v = node._value
        v.update(
            {
                "header_offset": at,
                "data_offset": ctx.tell(),
                "name": header["name"],
                "kind": _kind(generation, service, header),
                "service": header["name"] if service else None,
                "size": header["size"],
                "packed_size": header["data_size"],
                "known_packed": 0,
                "crc": header["crc"],
                "hash": header["hash"],
                "mtime": header["mtime"],
                "ctime": header["ctime"],
                "atime": header["atime"],
                "attributes": header["attributes"],
                "mode": meta.unix_mode(header),
                "host_os": header["host_os"],
                "method": header["method"],
                "version": header["version"],
                "dict_size": header["dict_size"],
                "solid": header["solid"],
                "encrypted": encryption is not None,
                "encryption": None,
                "split_before": header["split_before"],
                "split_after": header["split_after"],
                "redirect": header["redirect"],
                "owner": header["owner"],
                "file_version": header["file_version"],
                "extra_unparsed": list(header["extra_unparsed"]),
                "run": None,
                "offset_in_run": 0,
                "packed_child": None,
                "data_child": None,
                "status": "partial",  # until the data area has been seen whole
            }
        )
        if encryption is not None:
            v["encryption"] = {
                k: encryption[k] for k in ("cipher", "kdf_count", "salt", "iv", "password_check", "tweaked_checksums", "check")
            }
        if v["kind"] == "file" and v["method"] != 0 and not v["split_before"]:
            _add_to_run(root, v)
        ctx._next_state(RarParsingData)
        return pparse.AGAIN


def _slice_children(parser: Any, source: Any) -> Dict[int, int]:
    """``{data offset: child index}`` of the data areas already linked to ``source`` (kept on the parser)."""
    known = parser.__dict__.get("_rar_slices")
    if known is None:
        known = {}
        for index, child in enumerate(source.children()):
            provenance = child.provenance()
            if isinstance(provenance, pparse.Slice):
                known.setdefault(provenance.offset, index)
        parser.__dict__["_rar_slices"] = known
    return known


class RarParsingData(RarParsingState):
    """Link the data area as a child extraction (never read it), then step over it."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        v = node._value
        root = ctx.parent()._value
        source = ctx.parser().source()
        win = SourceWindow(source)
        size = v["packed_size"]
        if size and v["packed_child"] is None:
            known = _slice_children(ctx.parser(), source)
            if v["data_offset"] in known:
                v["packed_child"] = known[v["data_offset"]]  # parsed before (the entry was unloaded)
            else:
                v["packed_child"] = known[v["data_offset"]] = len(source.children())
                length = win.bound(v["data_offset"], size)
                pparse.BytesExtraction.child_of(
                    source,
                    f"{source.name()}/{v['name']}",
                    pparse.Range(source.data().open(v["data_offset"]), length),
                    provenance=pparse.Slice(source, v["data_offset"], length),
                )
            whole = not (v["split_before"] or v["split_after"])
            if v["method"] == 0 and not v["encrypted"] and v["kind"] != "dir" and whole:
                v["data_child"] = v["packed_child"]
        end = v["data_offset"] + size
        if not _data_present(win, end, size):
            remaining = win.remaining(v["data_offset"])
            v["known_packed"] = 0 if remaining is None else min(size, remaining)
            v["status"] = "partial"
            root["truncated"] = True
            raise ctx.not_enough(size, v["known_packed"], "rar member data")
        v["known_packed"] = size
        v["status"] = final_status(v, root["runs"][v["run"]] if v["run"] is not None else None)
        root["truncated"] = False
        ctx.seek(end)
        ctx.finish(node)
        ctx._next_state(RarParsingComplete)
        return pparse.ASCEND
